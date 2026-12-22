from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO


SOURCE_REVISION = "08efbbc1d4ed1a3cef96e08a931944c8b4d63bb3"
WEIGHTS_TERMS = "OpenAI Noncommercial Use License"
PROVENANCE_FILENAME = "PROVENANCE.json"
VARIANT = "1b_lyrics"


@dataclass(frozen=True, slots=True)
class JukeboxAsset:
    filename: str
    url: str
    size: int
    content_md5_b64: str
    role: str
    sha256: str | None = None


JUKEBOX_ASSETS = (
    JukeboxAsset(
        filename="prior_level_2.pth.tar",
        url="https://openaipublic.azureedge.net/jukebox/models/1b_lyrics/prior_level_2.pth.tar",
        size=1_958_829_975,
        content_md5_b64="BobK0SHlnecyNTwzSCz5iA==",
        role="released 1b_lyrics level-2 top prior",
    ),
    JukeboxAsset(
        filename="vqvae.pth.tar",
        url="https://openaipublic.azureedge.net/jukebox/models/5b/vqvae.pth.tar",
        size=7_726_329,
        content_md5_b64="Ivi2+bUbHzvuaZDR/Mno+A==",
        role="released three-level VQ-VAE for coarse previews",
        sha256="69745413a48e887f8a3fe91b972a6f7f434021a1ce911a99187b331eb48c059a",
    ),
)


def _asset_root(checkpoints_dir: Path) -> Path:
    return checkpoints_dir / VARIANT


def missing_jukebox_checkpoints(checkpoints_dir: Path, model_variant: str) -> list[str]:
    """Return the fast, non-hashing readiness view used by shared orchestration."""
    if model_variant != VARIANT:
        return [f"{VARIANT}/{asset.filename}" for asset in JUKEBOX_ASSETS]
    root = _asset_root(checkpoints_dir)
    missing = [
        f"{VARIANT}/{asset.filename}"
        for asset in JUKEBOX_ASSETS
        if not (root / asset.filename).is_file()
        or (root / asset.filename).stat().st_size != asset.size
    ]
    if not (root / PROVENANCE_FILENAME).is_file():
        missing.append(f"{VARIANT}/{PROVENANCE_FILENAME}")
    return missing


def download_jukebox_checkpoints(checkpoints_dir: Path, model_variant: str) -> dict[str, str]:
    """Provision and authenticate both assets required by the Jukebox contract."""
    if model_variant != VARIANT:
        raise ValueError(f"Jukebox supports only {VARIANT}")
    return {
        asset.filename: str(provision_jukebox_asset(checkpoints_dir, asset.filename))
        for asset in JUKEBOX_ASSETS
    }


def _hash_stream(handle: BinaryIO) -> tuple[int, str, str]:
    size = 0
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    while chunk := handle.read(1024 * 1024):
        size += len(chunk)
        md5.update(chunk)
        sha256.update(chunk)
    return size, base64.b64encode(md5.digest()).decode("ascii"), sha256.hexdigest()


def _hash_file(path: Path) -> tuple[int, str, str]:
    with path.open("rb") as handle:
        return _hash_stream(handle)


def _read_provenance(root: Path) -> dict[str, Any]:
    path = root / PROVENANCE_FILENAME
    if not path.is_file():
        return {"format": "arrietty-jukebox-assets-v1", "source_revision": SOURCE_REVISION, "assets": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid Jukebox provenance record: {path}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "arrietty-jukebox-assets-v1"
        or payload.get("source_revision") != SOURCE_REVISION
        or not isinstance(payload.get("assets"), dict)
    ):
        raise RuntimeError(f"Invalid Jukebox provenance record: {path}")
    return payload


def _trusted_sha256(spec: JukeboxAsset, provenance: dict[str, Any]) -> str | None:
    if spec.sha256 is not None:
        return spec.sha256
    record = provenance["assets"].get(spec.filename)
    if not isinstance(record, dict):
        return None
    identity = {"url": spec.url, "bytes": spec.size, "content_md5_b64": spec.content_md5_b64}
    if any(record.get(key) != value for key, value in identity.items()):
        raise RuntimeError(f"Jukebox provenance identity mismatch for {spec.filename}")
    digest = record.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError(f"Jukebox provenance lacks a valid SHA-256 for {spec.filename}")
    return digest


def inspect_jukebox_assets(checkpoints_dir: Path, *, verify_hash: bool = False) -> dict[str, dict[str, Any]]:
    root = _asset_root(checkpoints_dir)
    provenance = _read_provenance(root)
    report: dict[str, dict[str, Any]] = {}
    for spec in JUKEBOX_ASSETS:
        path = root / spec.filename
        present = path.is_file()
        actual_size = path.stat().st_size if present else None
        expected_sha256 = _trusted_sha256(spec, provenance)
        actual_md5 = actual_sha256 = None
        if present and verify_hash:
            _size, actual_md5, actual_sha256 = _hash_file(path)
        report[spec.filename] = {
            "path": str(path),
            "present": present,
            "expected_size": spec.size,
            "actual_size": actual_size,
            "size_ok": actual_size == spec.size,
            "expected_content_md5_b64": spec.content_md5_b64,
            "actual_content_md5_b64": actual_md5,
            "md5_ok": actual_md5 == spec.content_md5_b64 if actual_md5 is not None else None,
            "expected_sha256": expected_sha256,
            "actual_sha256": actual_sha256,
            "sha256_ok": actual_sha256 == expected_sha256 if actual_sha256 is not None and expected_sha256 else None,
            "url": spec.url,
            "role": spec.role,
            "terms": WEIGHTS_TERMS,
        }
    return report


def verify_jukebox_assets(checkpoints_dir: Path, *, require_vqvae: bool = True) -> dict[str, Path]:
    report = inspect_jukebox_assets(checkpoints_dir, verify_hash=True)
    required = [JUKEBOX_ASSETS[0], JUKEBOX_ASSETS[1]] if require_vqvae else [JUKEBOX_ASSETS[0]]
    invalid = []
    for spec in required:
        item = report[spec.filename]
        if not item["size_ok"] or item["md5_ok"] is not True or item["sha256_ok"] is not True:
            invalid.append(spec.filename)
    if invalid:
        raise RuntimeError("Jukebox checkpoint integrity verification failed: " + ", ".join(invalid))
    return {spec.filename: Path(report[spec.filename]["path"]) for spec in required}


def verified_jukebox_sha256(checkpoints_dir: Path, filename: str) -> str:
    """Return the recorded digest after the caller has verified the assets."""
    try:
        spec = next(asset for asset in JUKEBOX_ASSETS if asset.filename == filename)
    except StopIteration as exc:
        raise ValueError(f"Unknown Jukebox asset: {filename}") from exc
    digest = _trusted_sha256(spec, _read_provenance(_asset_root(checkpoints_dir)))
    if digest is None:
        raise RuntimeError(f"Jukebox asset has no trusted SHA-256 record: {filename}")
    return digest


def _write_provenance(root: Path, spec: JukeboxAsset, sha256: str) -> None:
    provenance = _read_provenance(root)
    provenance["assets"][spec.filename] = {
        "url": spec.url,
        "bytes": spec.size,
        "content_md5_b64": spec.content_md5_b64,
        "sha256": sha256,
    }
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f"{PROVENANCE_FILENAME}.tmp"
    temporary.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, root / PROVENANCE_FILENAME)


def provision_jukebox_asset(
    checkpoints_dir: Path,
    filename: str,
    *,
    response_factory=urllib.request.urlopen,
) -> Path:
    """Stream and authenticate one official asset without deserializing it.

    The large prior's official CDN metadata exposes an exact byte length and
    Content-MD5 but no SHA-256. Its first authenticated stream is therefore a
    bootstrap: validate both server pins, compute SHA-256 locally, atomically
    record it in PROVENANCE.json, and only then permit ``torch.load``. Every
    subsequent load is bound to that recorded SHA-256.
    """
    try:
        spec = next(asset for asset in JUKEBOX_ASSETS if asset.filename == filename)
    except StopIteration as exc:
        raise ValueError(f"Unknown Jukebox asset: {filename}") from exc
    root = _asset_root(checkpoints_dir)
    target = root / spec.filename
    root.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        temporary = target.with_suffix(target.suffix + ".part")
        request = urllib.request.Request(spec.url, headers={"User-Agent": "Arrietty/Jukebox"})
        try:
            with response_factory(request) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            observed = _hash_file(temporary)
            if observed[0] != spec.size or observed[1] != spec.content_md5_b64:
                raise RuntimeError(f"Downloaded Jukebox asset failed byte/Content-MD5 pins: {spec.filename}")
            if spec.sha256 is not None and observed[2] != spec.sha256:
                raise RuntimeError(f"Downloaded Jukebox asset failed SHA-256 pin: {spec.filename}")
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
    size, md5, sha256 = _hash_file(target)
    if size != spec.size or md5 != spec.content_md5_b64 or (spec.sha256 is not None and sha256 != spec.sha256):
        raise RuntimeError(f"Existing Jukebox asset failed integrity pins: {target}")
    _write_provenance(root, spec, sha256)
    return target


def load_verified_jukebox_checkpoint(checkpoints_dir: Path, filename: str) -> dict[str, Any]:
    """Load a tensor-only checkpoint after all byte, MD5, and SHA-256 checks."""
    import torch

    paths = verify_jukebox_assets(checkpoints_dir, require_vqvae=filename == "vqvae.pth.tar")
    if filename not in paths:
        if filename != "prior_level_2.pth.tar":
            raise ValueError(f"Unknown Jukebox asset: {filename}")
        paths = verify_jukebox_assets(checkpoints_dir, require_vqvae=False)
    payload = torch.load(paths[filename], map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise RuntimeError(f"Jukebox checkpoint has an unexpected tensor payload: {filename}")
    return payload
