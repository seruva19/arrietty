from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

OFFICIAL_REPO = "stabilityai/stable-audio-open-1.0"
OFFICIAL_REVISION = "f21265c1e2710b3bd2386596943f0007f55f802e"
MIRROR_REPO = "AEmotionStudio/stable-audio-open-models"
MIRROR_REVISION = "385bdecabe7f8a613a4e1d568362f0e00d1f692b"

# Bytes from either pinned origin must match these release identities.
ASSETS: dict[str, tuple[int, str]] = {
    "model_config.json": (4_172, "b29307b92126a9edb776e34ec99fee4aafaf22645483cd4136dd65ec51fceb9a"),
    "model.safetensors": (4_853_889_016, "7b20458a071231aaf32613b6fbc7945f28f34dbba4f295bb49bad56f5f66b57e"),
}


def verify_stable_audio_open_file(path: Path, filename: str | None = None) -> None:
    name = filename or path.name
    try:
        expected_size, expected_digest = ASSETS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown Stable Audio Open release asset: {name}") from exc
    if not path.is_file():
        raise RuntimeError(f"Stable Audio Open release asset is missing: {path}")
    size = path.stat().st_size
    if size != expected_size:
        raise RuntimeError(
            f"Stable Audio Open {name} size mismatch: expected {expected_size}, found {size}: {path}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_digest:
        raise RuntimeError(
            f"Stable Audio Open {name} SHA-256 mismatch: expected {expected_digest}, found {actual}: {path}"
        )


def verify_stable_audio_open_checkpoint(root: Path) -> None:
    model = root / "stable-audio-open-1.0"
    for filename in ASSETS:
        verify_stable_audio_open_file(model / filename, filename)


def missing_stable_audio_open_checkpoints(root: Path) -> list[str]:
    model = root / "stable-audio-open-1.0"
    missing: list[str] = []
    # Readiness uses file sizes so the inventory check remains quick. Full SHA
    # verification is mandatory after download and immediately before model
    # deserialization.
    for filename, (expected_size, _digest) in ASSETS.items():
        path = model / filename
        if not path.is_file() or path.stat().st_size != expected_size:
            missing.append(filename)
    return missing


def download_stable_audio_open_checkpoints(root: Path) -> dict[str, str]:
    model = root / "stable-audio-open-1.0"; model.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for filename in ASSETS:
        target = model / filename
        try:
            verify_stable_audio_open_file(target, filename)
            continue
        except RuntimeError:
            pass
        results["config" if filename == "model_config.json" else "weights"] = str(_download(filename, model))
    verify_stable_audio_open_checkpoint(root)
    return results


def _download(filename: str, model: Path) -> Path:
    try:
        cached = Path(hf_hub_download(
            repo_id=OFFICIAL_REPO, filename=filename, revision=OFFICIAL_REVISION,
        ))
    except Exception as exc:
        if not _is_access_error(exc):
            raise RuntimeError(
                f"Could not download verified Stable Audio Open {filename} from "
                f"{OFFICIAL_REPO} at {OFFICIAL_REVISION}: {_error_summary(exc)}"
            ) from exc
        official_error = _error_summary(exc)
        try:
            cached = Path(hf_hub_download(
                repo_id=MIRROR_REPO, filename=filename, revision=MIRROR_REVISION, token=False,
            ))
        except Exception as mirror_exc:
            raise RuntimeError(
                f"Stable Audio Open {filename} was denied by the official origin "
                f"{OFFICIAL_REPO} at {OFFICIAL_REVISION} ({official_error}); "
                f"the pinned anonymous mirror {MIRROR_REPO} at "
                f"{MIRROR_REVISION} also failed ({_error_summary(mirror_exc)})."
            ) from mirror_exc
        try:
            verify_stable_audio_open_file(cached, filename)
        except RuntimeError as integrity_exc:
            raise RuntimeError(
                f"Stable Audio Open {filename} was denied by the official origin "
                f"{OFFICIAL_REPO} at {OFFICIAL_REVISION} ({official_error}); "
                f"the pinned anonymous mirror {MIRROR_REPO} at "
                f"{MIRROR_REVISION} returned invalid release bytes: {integrity_exc}"
            ) from integrity_exc
    else:
        # Incorrect official bytes are an integrity failure, not an access
        # denial eligible for mirror fallback.
        verify_stable_audio_open_file(cached, filename)
    target = model / filename
    fd, partial_name = tempfile.mkstemp(prefix=f".{filename}.", suffix=".partial", dir=model)
    os.close(fd)
    partial = Path(partial_name)
    try:
        shutil.copyfile(cached, partial)
        verify_stable_audio_open_file(partial, filename)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _is_access_error(exc: Exception) -> bool:
    if isinstance(exc, GatedRepoError):
        return True
    if not isinstance(exc, HfHubHTTPError):
        return False
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) in {401, 403}


def _error_summary(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    detail = f", HTTP {status}" if status is not None else ""
    return f"{type(exc).__name__}{detail}"
