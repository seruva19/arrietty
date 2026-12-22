"""Identity checks for the official MuseGran Zenodo checkpoint bundle.

These checks deliberately do not load the pickle-backed ``.ckpt`` files.
Runtime deserialization must happen only after verification in an isolated
conversion step, followed by strict loading from a tensor-only format.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

SOURCE_COMMIT = "30004b8562f52c73e0a909133793cc232dbe3e9a"
ZENODO_RECORD = "22804440"
ZENODO_URL = f"https://zenodo.org/records/{ZENODO_RECORD}"

# Published by the record's files API. The SHA-256 of each downloaded file
# should additionally be recorded before it is used for restricted conversion.
FILE_PINS: dict[str, tuple[int, str]] = {
    "musegran_qo.ckpt": (4_235_942_857, "0c71f6accec529503b7a0bb18a7f59ae"),
    "musegran_co.ckpt": (4_242_309_542, "2a09019e2f00fd77b7032fed2fc624e4"),
    "vae_sr.ckpt": (624_582_308, "4113e28ac2dae7a0d0a9911e1971110b"),
    "adapter_model.safetensors": (513_877_864, "8711a08726e926f39070fe352953ac52"),
}
SOURCE_SHA256 = {
    "musegran_qo.ckpt": "6ba0d87f929c8f9e94d68c73c2cce3e1924febdbc15d4a2c7b5bb0decd5218ef",
    "musegran_co.ckpt": "014a4c7112dd4db6c5ceb1ec6a19c4fbc198217f4c00502f7b1199c4474d34aa",
    "vae_sr.ckpt": "9fd790450c3c731785434b9f20b11d93ff6b936da219aa74d5129dbc82a5b3d9",
}
VARIANT_FILES = {"musegran-qo": "musegran_qo.ckpt", "musegran-co": "musegran_co.ckpt"}
CONVERSION_FORMAT = 1


def verify_release_file(path: Path, expected_size: int, expected_md5: str) -> bool:
    """Return whether a file matches the official Zenodo size and MD5."""
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    digest = hashlib.md5()  # noqa: S324 - Zenodo's published identity checksum
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected_md5


def _verify_pinned_file(path: Path, name: str) -> bool:
    return (verify_release_file(path, *FILE_PINS[name])
            and (name not in SOURCE_SHA256 or _sha256(path) == SOURCE_SHA256[name]))


def required_files(variant: str, *, structplanner: bool = False) -> tuple[str, ...]:
    """Select only the official files required by a model/conditioning path."""
    if variant not in VARIANT_FILES:
        raise ValueError(f"Unknown MuseGran variant: {variant}")
    if structplanner and variant != "musegran-co":
        raise ValueError("StructPlanner is only supported by MuseGran-Co")
    files = [VARIANT_FILES[variant], "vae_sr.ckpt"]
    if structplanner:
        files.append("adapter_model.safetensors")
    return tuple(files)


def verify_musegran_assets(
    root: Path, variant: str, *, structplanner: bool = False,
) -> dict[str, Path]:
    """Fail closed on missing/modified official model and VAE files."""
    names = required_files(variant, structplanner=structplanner)
    root = Path(root)
    missing = [
        name for name in names
        if not _verify_pinned_file(root / name, name)
    ]
    if missing:
        raise RuntimeError("MuseGran assets failed official size/MD5 verification: " + ", ".join(missing))
    return {name: root / name for name in names}


def download_musegran_assets(
    root: Path, variant: str, *, structplanner: bool = False,
) -> dict[str, Path]:
    """Fetch only selected Zenodo assets, resuming task-local partial files.

    External T5/Qwen/GLAP dependencies are deliberately separate and must be
    provisioned at their own pinned revisions before model construction.
    """
    names = required_files(variant, structplanner=structplanner)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = root / name
        size, checksum = FILE_PINS[name]
        if _verify_pinned_file(target, name):
            continue
        partial = root / f"{name}.partial"
        for attempt in range(3):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                partial.unlink()
                offset = 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            request = Request(
                f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{name}/content",
                headers=headers,
            )
            try:
                with urlopen(request, timeout=60) as response:
                    code = response.status
                    if offset and code != 206:
                        partial.unlink(missing_ok=True)
                        offset = 0
                    if code not in {200, 206}:
                        raise RuntimeError(f"MuseGran download returned HTTP {code}: {name}")
                    with partial.open("ab" if offset else "wb") as output:
                        for block in iter(lambda: response.read(8 * 1024 * 1024), b""):
                            output.write(block)
                if _verify_pinned_file(partial, name):
                    os.replace(partial, target)
                    break
            except OSError:
                if attempt == 2:
                    raise
        else:
            raise RuntimeError(f"MuseGran official asset failed size/MD5 verification: {name}")
    return verify_musegran_assets(root, variant, structplanner=structplanner)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _restricted_state_dict(path: Path) -> dict[str, object]:
    import torch

    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"MuseGran restricted checkpoint load failed: {path.name}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"MuseGran checkpoint is not a mapping: {path.name}")
    state = loaded.get("state_dict", loaded)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"MuseGran checkpoint has no state_dict: {path.name}")
    tensors: dict[str, object] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not key or not isinstance(value, torch.Tensor):
            raise ValueError(f"MuseGran checkpoint has a non-tensor state entry: {key!r}")
        if value.layout != torch.strided:
            raise ValueError(f"MuseGran checkpoint tensor has unsupported layout: {key}")
        tensors[key] = value.detach().cpu().contiguous()
    return tensors


def convert_musegran_assets(root: Path, variant: str, output_dir: Path) -> dict[str, Path]:
    """Hash-gate and convert a variant and VAE to tensor-only files.

    Call this in a disposable, no-network/no-secret process. The restricted
    loader is defense in depth, not a substitute for process isolation.
    """
    sources = verify_musegran_assets(root, variant)
    from safetensors.torch import save_file

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="musegran-convert-", dir=output_dir.parent) as raw:
        staging = Path(raw)
        files: dict[str, dict[str, object]] = {}
        for name in (VARIANT_FILES[variant], "vae_sr.ckpt"):
            tensors = _restricted_state_dict(sources[name])
            converted_name = name.removesuffix(".ckpt") + ".safetensors"
            converted = staging / converted_name
            save_file(tensors, str(converted))
            files[name] = {
                "converted": converted_name,
                "source_size": sources[name].stat().st_size,
                "source_sha256": _sha256(sources[name]),
                "size": converted.stat().st_size,
                "sha256": _sha256(converted),
                "tensors": {key: [*value.shape] for key, value in tensors.items()},
            }
        manifest = {
            "format": CONVERSION_FORMAT,
            "source_commit": SOURCE_COMMIT,
            "zenodo_record": ZENODO_RECORD,
            "variant": variant,
            "files": files,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        for entry in files.values():
            os.replace(staging / str(entry["converted"]), output_dir / str(entry["converted"]))
        os.replace(staging / "manifest.json", output_dir / "manifest.json")
    return {"model": output_dir / (VARIANT_FILES[variant].removesuffix(".ckpt") + ".safetensors"),
            "vae": output_dir / "vae_sr.safetensors", "manifest": output_dir / "manifest.json"}


def verify_musegran_converted(output_dir: Path, variant: str) -> dict[str, Path]:
    """Verify converted files and their link to the published source identity."""
    required_files(variant)
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("format") != CONVERSION_FORMAT
            or manifest.get("source_commit") != SOURCE_COMMIT
            or manifest.get("zenodo_record") != ZENODO_RECORD
            or manifest.get("variant") != variant):
        raise RuntimeError("MuseGran converted manifest provenance mismatch")
    entries = manifest.get("files")
    expected = {VARIANT_FILES[variant], "vae_sr.ckpt"}
    if not isinstance(entries, dict) or set(entries) != expected:
        raise RuntimeError("MuseGran converted manifest file set mismatch")
    results = {}
    for name in expected:
        entry = entries[name]
        if (not isinstance(entry, dict) or entry.get("source_size") != FILE_PINS[name][0]
                or (name in SOURCE_SHA256 and entry.get("source_sha256") != SOURCE_SHA256[name])):
            raise RuntimeError(f"MuseGran converted source metadata mismatch: {name}")
        converted_name = name.removesuffix(".ckpt") + ".safetensors"
        if entry.get("converted") != converted_name:
            raise RuntimeError(f"MuseGran converted filename mismatch: {name}")
        path = output_dir / converted_name
        if path.stat().st_size != entry.get("size") or _sha256(path) != entry.get("sha256"):
            raise RuntimeError(f"MuseGran converted file integrity mismatch: {name}")
        results["vae" if name == "vae_sr.ckpt" else "model"] = path
    return results
