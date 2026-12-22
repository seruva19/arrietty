"""Pinned automatic provisioning for the three public TRIA releases."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

from arrietty.backend_environments import _rename_directory_noreplace
from arrietty.config_base import ConfigError

SOURCE_URL = "https://github.com/interactiveaudiolab/tria.git"
SOURCE_COMMIT = "332a82c3cce9f49d8004a201100325491c1ca8db"
MEDIA_ROOT = f"https://media.githubusercontent.com/media/interactiveaudiolab/tria/{SOURCE_COMMIT}"
MANIFEST_NAME = "tria-assets.json"


@dataclass(frozen=True)
class Asset:
    relative: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"{MEDIA_ROOT}/{self.relative}"


MODELS = {
    "tria-fsl": Asset("pretrained/tria/small_musdb_moises_fsl_2b/latest/model.pt", 172_260_091,
                      "5434f0c6bd26de5629179c6c209f44415ef444fa3dca9da1a672068926a1b643"),
    "tria-musdb-moises": Asset("pretrained/tria/small_musdb_moises_2b/latest/model.pt", 172_260_091,
                               "4e20c3850253ba7fb267440573137f4b6099cad1e437fcfd574b84d60138155c"),
    "tria-distilled-tiny-fsl": Asset("pretrained/tria/distilled_tiny_musdb_moises_fsl_2b/latest/model.pt", 57_925_525,
                                     "e980e5a5c4fd41ca82e9cf487d25082c6373cc7cf5f0ab891c0b47feed27e88b"),
}
UPSTREAM_VARIANTS = {
    "tria-fsl": "small_musdb_moises_fsl_2b",
    "tria-musdb-moises": "small_musdb_moises_2b",
    "tria-distilled-tiny-fsl": "distilled_tiny_musdb_moises_fsl_2b",
}
DAC = Asset("pretrained/tokenizer/dac/dac_44.1kHz_7.7kbps.pt", 306_721_572,
            "9ffa16e9cd52d67dadef026823403481930942f3fead32f44b75c4b60627246a")
NOTICES = {
    "LICENSE": (1072, "3757899908313fc75c40667effc51b788cd06c87d67703c86686296b397b2dc8"),
    "LICENSE_weights": (20849, "1349a4b6148492b44f629e64eed676612e234fe9a839e4f3b277c1482c8849f1"),
    "tria/transforms/dasp/LICENSE": (11356, "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1"),
    "README.md": (8006, "ba6875d9527135068a8c1caefe6f149618ffc1a197f6bd464d16ec0263bf5969"),
}
REQUIRED_SOURCE_FILES = (
    "tria/__init__.py",
    "tria/constants.py",
    "tria/dsp.py",
    "tria/features.py",
    "tria/model/tria.py",
    "tria/pipelines/tokenizer/tokenizer.py",
    "tria/pipelines/tokenizer/dac/__init__.py",
    "tria/pipelines/tokenizer/dac/dac.py",
    "tria/pipelines/tokenizer/dac/modules.py",
    "tria/pipelines/tokenizer/dac/nn/quantize.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file(path: Path, asset: Asset, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ConfigError(f"TRIA {label} is missing or not a regular file: {path}")
    actual_size = path.stat().st_size
    if actual_size != asset.size:
        raise ConfigError(
            f"TRIA {label} size mismatch: expected {asset.size}, found {actual_size}: {path}"
        )
    actual_sha256 = _sha256(path)
    if actual_sha256 != asset.sha256:
        raise ConfigError(
            f"TRIA {label} SHA-256 mismatch: expected {asset.sha256}, found {actual_sha256}: {path}"
        )


def _pointer(asset: Asset) -> bytes:
    return ("version https://git-lfs.github.com/spec/v1\n"
            f"oid sha256:{asset.sha256}\nsize {asset.size}\n").encode()


def _verify_source(source: Path, model: Asset) -> None:
    if source.is_symlink() or not (source / ".git").is_dir():
        raise ConfigError("Pinned TRIA source checkout is incomplete")
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True, timeout=120).stdout.strip()
    status = subprocess.run(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
                            check=True, capture_output=True, text=True, timeout=120).stdout.strip()
    if revision != SOURCE_COMMIT or status:
        raise ConfigError("TRIA source revision or tracked files differ from the pinned release")
    for relative in REQUIRED_SOURCE_FILES:
        path = source / relative
        if path.is_symlink() or not path.is_file():
            raise ConfigError(f"TRIA source is missing required code: {relative}")
    for relative, (size, digest) in NOTICES.items():
        path = source / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
            raise ConfigError(f"TRIA source notice differs from the pinned release: {relative}")
    for asset in (model, DAC):
        pointer = source / asset.relative
        if pointer.is_symlink() or not pointer.is_file() or pointer.read_bytes() != _pointer(asset):
            raise ConfigError(f"TRIA Git LFS pointer differs from the pinned release: {asset.relative}")


def canonical_paths(root: Path, model_variant: str) -> tuple[Path, Path, Path, Path]:
    if model_variant not in MODELS:
        raise ConfigError(f"Unsupported TRIA model variant: {model_variant}")
    root = root.expanduser().resolve()
    return root / "source", root / MODELS[model_variant].relative, root / DAC.relative, root / MANIFEST_NAME


def _lexical(path: Path) -> Path:
    return Path(os.path.abspath(path.expanduser()))


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def _require_canonical_inputs(root: Path, model_variant: str, source_dir: Path,
                              checkpoint_path: Path, dac_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    raw_root = _lexical(root)
    expected = canonical_paths(raw_root, model_variant)
    supplied = tuple(_lexical(Path(value)) for value in (source_dir, checkpoint_path, dac_path))
    if supplied != expected[:3]:
        raise ConfigError("TRIA automatic asset paths must select the canonical variant root")
    for path in (raw_root, *supplied):
        cursor = path
        while True:
            if _is_link(cursor):
                raise ConfigError("TRIA automatic asset paths must not contain symlinks")
            if cursor.parent == cursor:
                break
            cursor = cursor.parent
    return raw_root, *expected


def _manifest(root: Path, model_variant: str) -> dict[str, object]:
    source, model_path, dac_path, _ = canonical_paths(root, model_variant)
    model = MODELS[model_variant]
    return {"format_version": 1, "source_url": SOURCE_URL, "source_commit": SOURCE_COMMIT,
            "source_path": str(source), "model_variant": model_variant,
            "upstream_variant": UPSTREAM_VARIANTS[model_variant],
            "assets": {"model": {"url": model.url, "repository_path": model.relative,
                                    "path": str(model_path), "size": model.size, "sha256": model.sha256,
                                    "lfs_oid": model.sha256},
                       "dac": {"url": DAC.url, "repository_path": DAC.relative,
                               "path": str(dac_path), "size": DAC.size, "sha256": DAC.sha256,
                               "lfs_oid": DAC.sha256}},
            "licenses": {"source": "MIT", "dasp_subtree": "Apache-2.0",
                         "model": "CC-BY-NC-SA-4.0", "dac": "MIT",
                         "evidence": {name: {"size": size, "sha256": digest}
                                      for name, (size, digest) in NOTICES.items()}}}


def verify_tria_assets(root: Path, *, model_variant: str, source_dir: Path,
                       checkpoint_path: Path, dac_path: Path) -> None:
    root, expected_source, expected_model, expected_dac, manifest_path = _require_canonical_inputs(
        root, model_variant, source_dir, checkpoint_path, dac_path)
    model = MODELS[model_variant]
    _verify_source(expected_source, model)
    _verify_file(expected_model, model, "model")
    _verify_file(expected_dac, DAC, "DAC")
    if manifest_path.is_symlink():
        raise ConfigError("TRIA asset manifest must be a regular file")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("TRIA asset manifest is missing or invalid") from exc
    if payload != _manifest(root, model_variant):
        raise ConfigError("TRIA asset manifest does not match the pinned release")


def missing_tria_assets(root: Path, *, model_variant: str, source_dir: Path | None,
                        checkpoint_path: Path | None, dac_path: Path | None) -> list[str]:
    if source_dir is None or checkpoint_path is None or dac_path is None:
        return ["source_dir/checkpoint_path/dac_path"]
    try:
        verify_tria_assets(root, model_variant=model_variant, source_dir=source_dir,
                           checkpoint_path=checkpoint_path, dac_path=dac_path)
    except (ConfigError, OSError, subprocess.SubprocessError):
        model = MODELS.get(model_variant)
        return ["source", model.relative if model else model_variant, DAC.relative, MANIFEST_NAME]
    return []


def _download(asset: Asset, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(asset.url, timeout=120) as response, destination.open("xb") as output:
        total = 0
        while block := response.read(1 << 20):
            total += len(block)
            if total > asset.size:
                raise ConfigError("TRIA asset exceeds its pinned size")
            output.write(block)
    _verify_file(destination, asset, "download")


def provision_tria_assets(root: Path, *, model_variant: str, source_dir: Path,
                          checkpoint_path: Path, dac_path: Path) -> dict[str, str]:
    root, source, model_path, expected_dac, manifest = _require_canonical_inputs(
        root, model_variant, source_dir, checkpoint_path, dac_path)
    if root.exists():
        try:
            verify_tria_assets(root, model_variant=model_variant, source_dir=source,
                               checkpoint_path=model_path, dac_path=expected_dac)
            return {"root": str(root), "manifest": str(manifest)}
        except ConfigError as exc:
            raise ConfigError(f"Refusing to replace existing TRIA assets: {exc}") from exc
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / f".{root.name}.tria-{uuid.uuid4().hex}.tmp"
    staging_created = False
    try:
        staging.mkdir()
        staging_created = True
        staged_source, staged_model, staged_dac, staged_manifest = canonical_paths(staging, model_variant)
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
        subprocess.run(["git", "clone", "--no-hardlinks", SOURCE_URL, str(staged_source)],
                       check=True, env=env, timeout=600)
        subprocess.run(["git", "-C", str(staged_source), "checkout", "--detach", SOURCE_COMMIT],
                       check=True, env=env, timeout=120)
        _verify_source(staged_source, MODELS[model_variant])
        _download(MODELS[model_variant], staged_model)
        _download(DAC, staged_dac)
        staged_manifest.write_text(json.dumps(_manifest(root, model_variant), sort_keys=True,
                                              separators=(",", ":")) + "\n", encoding="utf-8")
        if json.loads(staged_manifest.read_text(encoding="utf-8")) != _manifest(root, model_variant):
            raise ConfigError("TRIA staged asset manifest does not match the pinned release")
        _rename_directory_noreplace(staging, root)
        staging_created = False
        verify_tria_assets(root, model_variant=model_variant, source_dir=source,
                           checkpoint_path=model_path, dac_path=expected_dac)
        return {"root": str(root), "source": str(source), "checkpoint": str(model_path),
                "dac": str(expected_dac), "manifest": str(manifest)}
    except BaseException:
        if staging_created and staging.exists():
            shutil.rmtree(staging)
        raise


def provision_tria_from_local(destination: Path, model: Path, dac: Path, *, model_variant: str,
                              source_repository: Path | None = None) -> Path:
    raw_destination, raw_model, raw_dac = map(_lexical, (destination, model, dac))
    for path in (raw_destination, raw_model, raw_dac):
        if path.is_symlink():
            raise ConfigError("TRIA local provisioning paths must not be symlinks")
    destination, model, dac = raw_destination, raw_model.resolve(strict=True), raw_dac.resolve(strict=True)
    if source_repository is not None and _is_link(_lexical(source_repository)):
        raise ConfigError("TRIA source repository must not be a symlink")
    model_asset = MODELS.get(model_variant)
    if model_asset is None:
        raise ConfigError(f"Unsupported TRIA model variant: {model_variant}")
    _verify_file(model, model_asset, "model")
    _verify_file(dac, DAC, "DAC")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.tria-local-{uuid.uuid4().hex}.tmp"
    staging_created = False
    try:
        staging.mkdir()
        staging_created = True
        source, target_model, target_dac, manifest = canonical_paths(staging, model_variant)
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
        repository = str(_lexical(source_repository).resolve(strict=True)) if source_repository else SOURCE_URL
        subprocess.run(["git", "clone", "--no-hardlinks", repository, str(source)], check=True, env=env, timeout=600)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_COMMIT], check=True, env=env, timeout=120)
        _verify_source(source, model_asset)
        target_model.parent.mkdir(parents=True); target_dac.parent.mkdir(parents=True)
        shutil.copyfile(model, target_model); shutil.copyfile(dac, target_dac)
        manifest.write_text(json.dumps(_manifest(destination, model_variant), sort_keys=True,
                                       separators=(",", ":")) + "\n", encoding="utf-8")
        if json.loads(manifest.read_text(encoding="utf-8")) != _manifest(destination, model_variant):
            raise ConfigError("TRIA staged asset manifest does not match the pinned release")
        _rename_directory_noreplace(staging, destination)
        staging_created = False
        source, target_model, target_dac, manifest = canonical_paths(destination, model_variant)
        verify_tria_assets(destination, model_variant=model_variant, source_dir=source,
                           checkpoint_path=target_model, dac_path=target_dac)
        return manifest
    except BaseException:
        if staging_created and staging.exists(): shutil.rmtree(staging)
        raise
