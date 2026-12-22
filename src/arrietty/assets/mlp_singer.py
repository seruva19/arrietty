"""Checkpoint provisioning for MLP Singer.

* **The acoustic model**, `checkpoints/default/model.pt` in `neosapience/mlp-singer` (MIT code; checkpoint terms unverified), a plain git blob at
  the pinned commit. It is a training checkpoint: besides the weights it pickles the trainer's
  `utils.EarlyStopMonitor`. After its digest is verified it is opened once, here, with only a stand-in for that
  one class allowed, and its `model` state dict is saved as safetensors. Nothing reads the pickle again.
* **The vocoder**, HiFi-GAN's universal V1 generator `g_02500000` (`jik876/hifi-gan`; code MIT, checkpoint terms unverified). MLP Singer's README
  links a Google Drive folder whose file ids are the very files in HiFi-GAN's own pretrained folder, so the source
  is HiFi-GAN's release. Fetched by id, checked by digest, and its `generator` state dict saved as safetensors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ACOUSTIC_REPO = ("neosapience/mlp-singer", "7f4621ca04ee5e35c0e0a80b1fed785a55a51891")
ACOUSTIC_FILE = "checkpoints/default/model.pt"
ACOUSTIC_PIN = (94_151_441, "1914d74820b554d566c5607afdb76f70c3885b043457a12e6c81f1ef242ae895")
VOCODER_REPO = ("jik876/hifi-gan", "4769534d45265d52a904b850da5a622601885777")
VOCODER_FILES = {
    # name -> (Google Drive id in HiFi-GAN's UNIVERSAL_V1 folder, bytes, sha256)
    "config.json": ("1pAB2kQunkDuv6W5fcJiQ0CY8xcJKB22e", 799, "c1bd98e99062ddbced38729a5252dc2aa772328d16d70097ac139dab2f269dc9"),
    "g_02500000": ("1qpgI41wNXFcH-iKq1Y42JlBC9j0je8PW", 55_788_858, "771eaf4876485a35e25577563d390c262e23c2421e4a8c929eacfde34a5b7a60"),
}
ACOUSTIC_SAFETENSORS = "mlp_singer.safetensors"
VOCODER_SAFETENSORS = "hifigan_universal_v1.safetensors"

VARIANT_DIRS = {"mlp-singer-csd": "mlp-singer-csd"}


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_mlp_singer_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in (ACOUSTIC_SAFETENSORS, VOCODER_SAFETENSORS, "vocoder_config.json", "PROVENANCE.json")
            if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, size: int, sha: str, label: str) -> str:
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{label} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
    return actual


def _download(url: str, target: Path) -> None:
    import shutil
    import urllib.request

    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)


def _drive_download(file_id: str, target: Path) -> None:
    import gdown

    if gdown.download(id=file_id, output=str(target), quiet=True) is None:
        raise RuntimeError(f"Google Drive refused file {file_id}")


class _EarlyStopMonitor:
    """Stand-in for the trainer's `utils.EarlyStopMonitor`; its state is discarded."""


_EarlyStopMonitor.__module__ = "utils"
_EarlyStopMonitor.__name__ = _EarlyStopMonitor.__qualname__ = "EarlyStopMonitor"


def convert_acoustic(pickle_path: Path, output: Path) -> int:
    """The one place the training checkpoint is unpickled; its digest has been verified by then."""
    import torch
    from safetensors.torch import save_file

    with torch.serialization.safe_globals([_EarlyStopMonitor]):
        checkpoint = torch.load(str(pickle_path), map_location="cpu", weights_only=True)
    state = {key: value.contiguous() for key, value in checkpoint["model"].items()}
    save_file(state, str(output), metadata={"source": f"{ACOUSTIC_REPO[0]}@{ACOUSTIC_REPO[1]}:{ACOUSTIC_FILE}"})
    return len(state)


def convert_vocoder(pickle_path: Path, output: Path) -> int:
    import torch
    from safetensors.torch import save_file

    checkpoint = torch.load(str(pickle_path), map_location="cpu", weights_only=True)
    state = {key: value.contiguous() for key, value in checkpoint["generator"].items()}
    save_file(state, str(output), metadata={"source": f"{VOCODER_REPO[0]} UNIVERSAL_V1 g_02500000"})
    return len(state)


def download_mlp_singer_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown MLP Singer variant: {variant}")
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    staging = target / "staging"
    staging.mkdir(exist_ok=True)

    acoustic = staging / "model.pt"
    _download(f"https://raw.githubusercontent.com/{ACOUSTIC_REPO[0]}/{ACOUSTIC_REPO[1]}/{ACOUSTIC_FILE}", acoustic)
    acoustic_sha = _check(acoustic, *ACOUSTIC_PIN, label=f"{ACOUSTIC_REPO[0]}/{ACOUSTIC_FILE}")
    acoustic_tensors = convert_acoustic(acoustic, target / ACOUSTIC_SAFETENSORS)

    vocoder_sha = {}
    for name, (file_id, size, sha) in VOCODER_FILES.items():
        path = staging / name
        _drive_download(file_id, path)
        vocoder_sha[name] = _check(path, size, sha, label=f"HiFi-GAN UNIVERSAL_V1/{name}")
    vocoder_tensors = convert_vocoder(staging / "g_02500000", target / VOCODER_SAFETENSORS)
    (target / "vocoder_config.json").write_bytes((staging / "config.json").read_bytes())
    for path in staging.iterdir():
        path.unlink()
    staging.rmdir()

    provenance = {
        "acoustic": {"repo": ACOUSTIC_REPO[0], "revision": ACOUSTIC_REPO[1], "file": ACOUSTIC_FILE, "sha256": acoustic_sha,
                     "tensors": acoustic_tensors, "terms": "MLP Singer source MIT; acoustic checkpoint terms unverified"},
        "vocoder": {"repo": VOCODER_REPO[0], "revision": VOCODER_REPO[1], "release": "UNIVERSAL_V1", "sha256": vocoder_sha,
                    "tensors": vocoder_tensors, "terms": "HiFi-GAN source MIT; vocoder checkpoint terms unverified"},
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "acoustic_tensors": str(acoustic_tensors), "vocoder_tensors": str(vocoder_tensors)}
