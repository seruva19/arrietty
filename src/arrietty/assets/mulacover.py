"""Pinned, data-only MuLaCover checkpoint layout and download helpers."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError


MULACOVER_REPO = "HeartMuLa/MuLaCover"
MULACOVER_REVISION = "bbbaef2b31835c2ef5172ff528dbe325230d46fb"
HEARTCODEC_REPO = "HeartMuLa/HeartCodec-oss-20260123"
HEARTCODEC_REVISION = "f889dab0532cfa4bf459f2a3367eb6d346b8eeda"
QWEN_REPO = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"

MULACOVER_FILES = (
    "config.json", "gen_config.json", "tokenizer.json", "SHA256SUMS",
    "model.safetensors.index.json",
    *(f"model-{index:05d}-of-00005.safetensors" for index in range(1, 6)),
)
MULACOVER_SHA256 = {
    "tokenizer.json": "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4",
    "config.json": "3d47f3548730587973c3d22a409c21d1d8d40491cfd1590dc599cd945a9bfa29",
    "gen_config.json": "dbaceef28cf9f6e8c63b65e15bad128b05f36ca9beb4706fbc5c63a8fa497cdb",
    "model.safetensors.index.json": "792a99481d13d854b85b4d59b879deb3f5334a2e33f90e727a67cec0f76064f3",
    "model-00001-of-00005.safetensors": "49e1aeef5e59b3d041a199d7b794ce109d7a4c19ddf1de007d76b6ca45db6ab1",
    "model-00002-of-00005.safetensors": "b3a7098ac8d2bc1a36bc86b06810b7f6abe9bf6e87060acf645bfce6c2fb5cad",
    "model-00003-of-00005.safetensors": "e41847e7693378c1cec04dcac791156e9f33ef8bba6ad42c0662e207ba97a95b",
    "model-00004-of-00005.safetensors": "77502e78a03432a607c4833c309b06659a1cd60b62236335735b72c148ecab52",
    "model-00005-of-00005.safetensors": "7035def91cdbf20ecc44219414b8d1fedac391bb88b732424a76fe65c8612c63",
}
HEARTCODEC_FILES = (
    "config.json", "model.safetensors.index.json",
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
)
QWEN_FILES = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
)
CHORDNET_FILES = tuple(
    f"joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s{fold}.best.sdict"
    for fold in range(5)
)


def asset_paths(checkpoint_root: Path) -> dict[str, Path]:
    root = Path(checkpoint_root).resolve()
    return {
        "root": root,
        "mulacover": root / "MuLaCover",
        "codec": root / "HeartCodec-oss",
        "qwen": root / "Qwen3-Embedding-0.6B",
        "transcriptor": root / "SymbolicTranscriptor",
    }


def missing_mulacover_assets(checkpoint_root: Path, *, require_transcriptor: bool = False) -> list[str]:
    paths = asset_paths(checkpoint_root)
    required: list[tuple[str, Path]] = []
    required.extend((f"MuLaCover/{name}", paths["mulacover"] / name) for name in MULACOVER_FILES)
    required.extend((f"HeartCodec-oss/{name}", paths["codec"] / name) for name in HEARTCODEC_FILES)
    required.extend((f"Qwen3-Embedding-0.6B/{name}", paths["qwen"] / name) for name in QWEN_FILES)
    if require_transcriptor:
        required.append(("SymbolicTranscriptor/yourmt3/last.ckpt", paths["transcriptor"] / "yourmt3" / "last.ckpt"))
        required.extend(
            (f"SymbolicTranscriptor/chord/{name}", paths["transcriptor"] / "chord" / name)
            for name in CHORDNET_FILES
        )
    return [label for label, path in required if not path.is_file()]


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Invalid MuLaCover asset JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"MuLaCover asset JSON must be an object: {path}")
    return payload


def _validate_shard_index(index_path: Path, expected: tuple[str, ...]) -> None:
    payload = _read_json_object(index_path)
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ConfigError(f"MuLaCover shard index has no weight_map: {index_path}")
    referenced = set()
    for name in weight_map.values():
        if not isinstance(name, str) or Path(name).name != name:
            raise ConfigError(f"Unsafe shard reference in {index_path}: {name!r}")
        referenced.add(name)
    if referenced != set(expected):
        raise ConfigError(
            f"MuLaCover shard index references {sorted(referenced)!r}; expected {sorted(expected)!r}"
        )


def verify_mulacover_checksums(model_dir: Path) -> None:
    manifest = model_dir / "SHA256SUMS"
    try:
        entries = {
            name: digest
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for digest, name in [line.split(maxsplit=1)]
        }
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ConfigError(f"Invalid MuLaCover checksum manifest: {manifest}") from exc
    if entries != MULACOVER_SHA256:
        raise ConfigError("MuLaCover SHA256SUMS does not match the pinned official release")
    for name, expected in MULACOVER_SHA256.items():
        path = model_dir / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            raise ConfigError(f"MuLaCover SHA-256 mismatch: {name}")


def validate_mulacover_assets(
    checkpoint_root: Path,
    *,
    require_transcriptor: bool = False,
    verify_checksums: bool = False,
) -> dict[str, Path]:
    missing = missing_mulacover_assets(checkpoint_root, require_transcriptor=require_transcriptor)
    if missing:
        raise ConfigError("Missing MuLaCover assets: " + ", ".join(missing))
    paths = asset_paths(checkpoint_root)
    _read_json_object(paths["mulacover"] / "config.json")
    _read_json_object(paths["mulacover"] / "gen_config.json")
    _read_json_object(paths["codec"] / "config.json")
    _read_json_object(paths["qwen"] / "config.json")
    _validate_shard_index(
        paths["mulacover"] / "model.safetensors.index.json",
        tuple(name for name in MULACOVER_FILES if name.endswith(".safetensors")),
    )
    _validate_shard_index(
        paths["codec"] / "model.safetensors.index.json",
        tuple(name for name in HEARTCODEC_FILES if name.endswith(".safetensors")),
    )
    if verify_checksums:
        verify_mulacover_checksums(paths["mulacover"])
    return paths


def download_mulacover_assets(checkpoint_root: Path) -> dict[str, str]:
    """Download only public model data at immutable Hub revisions.

    Reference-audio transcription assets are intentionally not fetched here:
    upstream publishes them across a Space and another Git repository without a
    single integrity manifest.  MIDI generation does not need those assets.
    """

    from huggingface_hub import snapshot_download

    paths = asset_paths(checkpoint_root)
    downloads: dict[str, str] = {}
    specs = (
        ("mulacover", MULACOVER_REPO, MULACOVER_REVISION, MULACOVER_FILES),
        ("codec", HEARTCODEC_REPO, HEARTCODEC_REVISION, HEARTCODEC_FILES),
        ("qwen", QWEN_REPO, QWEN_REVISION, QWEN_FILES),
    )
    for key, repo, revision, files in specs:
        target = paths[key]
        if any(not (target / name).is_file() for name in files):
            target.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=repo,
                revision=revision,
                repo_type="model",
                local_dir=str(target),
                allow_patterns=list(files),
            )
            downloads[key] = str(target)
    return downloads
