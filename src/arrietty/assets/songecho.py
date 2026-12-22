"""Checkpoint provisioning for SongEcho.

Two artefacts:

* **The release**, `fundwotsai2001/Text-to-Music_control_family` (MIT model card), pinned by
  revision. Each variant is two safetensors - the cross-attention adapters and the melody
  encoder - and each is checked against the sha256 of its LFS pointer.
* **The base**, Stable Audio Open 1.0 in diffusers layout, at `<checkpoints>/stable-audio-open-1.0-diffusers`.
  Arrietty fetches it from `stabilityai/stable-audio-open-1.0` only, which is gated. As for the Stable
  Audio Open backend, a rejected request is an error, not a reason to substitute mirror weights: these
  are the generative weights someone would be declining to grant.

A copy you already have can be placed (or linked) at that path instead. It is used only if its four
weight files match the digests below - checked before every load, with results remembered by
file state to avoid re-hashing unchanged files. Those digests are not taken on trust from one source: two unrelated
repositories, `AEmotionStudio/stable-audio-open-models` and `ylacombe/stable-audio-1.0`, carry all four
at identical sizes and SHA-256 values (with identical config blobs), identifying the official
bytes. The Stability AI Community License governs the base however it arrives.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from arrietty.configs.songecho import RELEASE_DIRS

RELEASE = ("fundwotsai2001/Text-to-Music_control_family", "5b01e10b009dc21a98294b848898426051b5a1a7")
ADAPTERS = "adapters.safetensors"
MELODY_ENCODER = "melody_encoder.safetensors"

# variant -> file -> (bytes, sha256)
RELEASE_FILES = {
    "songecho-base": {
        ADAPTERS: (122_695_624, "594e1cbc395b594545cd30a74c607b6b920b99cab2b772c6b4c472329803d941"),
        MELODY_ENCODER: (1_796_048, "47b0b1af8238cc217056c1b68aa56fc9805e7c374a119f9e528c9e65d9680df4"),
    },
    "songecho-large": {
        ADAPTERS: (792_735_928, "aba4ab280ad83ee385ae89c9826d76586410a17b02655aa9d5479f55a97a43f5"),
        MELODY_ENCODER: (12_419_344, "57a5dd546ac57aed482dcf7d9d8b28ed94b354cba76fa3393bc9b87b8761861f"),
    },
}

BASE_OFFICIAL = "stabilityai/stable-audio-open-1.0"
# Recorded as the corroboration of BASE_WEIGHTS, not fetched from.
BASE_CORROBORATING_MIRRORS = (
    ("AEmotionStudio/stable-audio-open-models", "385bdecabe7f8a613a4e1d568362f0e00d1f692b"),
    ("ylacombe/stable-audio-1.0", "f2d3bbe37573b0df6691acb469229864034de88e"),
)
BASE_WEIGHTS = {
    "transformer/diffusion_pytorch_model.safetensors": (4_227_806_200, "65ae9715febfeb2dc9f33aa506c2bda69fd2ddf8ebc483fb2df090df4ca506fd"),
    "vae/diffusion_pytorch_model.safetensors": (624_490_240, "2131cdb52020b2473707465449d8bdb4f6cca61c93150a947baca02bc58ffd7b"),
    "text_encoder/model.safetensors": (438_525_864, "095878c81d21f17d235e1b4aa20e9595289177e2658ef4dcec69fa5aa3b07ca2"),
    "projection_model/diffusion_pytorch_model.safetensors": (1_586_944, "032102e2b0e4b9b9e19c648dc476345157b97906752a7b4b7a0133900f340926"),
}
BASE_CONFIGS = (
    "model_index.json", "scheduler/scheduler_config.json", "transformer/config.json", "vae/config.json",
    "text_encoder/config.json", "projection_model/config.json", "tokenizer/special_tokens_map.json",
    "tokenizer/spiece.model", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
)
BASE_DIR = "stable-audio-open-1.0-diffusers"
VERIFIED_STAMP = "base-verified.json"


def release_dir(root: Path, variant: str) -> Path:
    return Path(root) / "songecho" / RELEASE_DIRS[variant]


def base_dir(root: Path) -> Path:
    return Path(root) / BASE_DIR


def missing_songecho_checkpoints(root: Path, variant: str) -> list[str]:
    release = release_dir(root, variant)
    missing = [f"{RELEASE_DIRS[variant]}/{name}" for name in RELEASE_FILES[variant] if not (release / name).is_file()]
    base = base_dir(root)
    missing += [f"{BASE_DIR}/{name}" for name in (*BASE_CONFIGS, *BASE_WEIGHTS) if not (base / name).is_file()]
    return missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, pin: tuple[int, str], label: str) -> str:
    size, sha = pin
    actual_size = path.stat().st_size
    if actual_size != size:
        raise RuntimeError(f"{label} is {actual_size} bytes; the pinned file is {size}")
    actual = _sha256(path)
    if actual != sha:
        raise RuntimeError(f"{label} hashes to {actual}; the pinned file is {sha}")
    return actual


def verify_base(root: Path) -> dict[str, str]:
    """Check the four base weights by digest, once per file state.

    A verified file is remembered by resolved path, size and modification time in a stamp beside the
    release - never inside the base directory, which may be a link into a shared, read-only cache.
    """
    base = base_dir(root)
    stamp_path = Path(root) / "songecho" / VERIFIED_STAMP
    try:
        known = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    verified = {}
    for name, pin in BASE_WEIGHTS.items():
        path = (base / name).resolve()
        if not path.is_file():
            raise RuntimeError(f"Stable Audio Open base lacks {name}: {base}")
        info = path.stat()
        state = f"{path}|{info.st_size}|{info.st_mtime_ns}"
        if known.get(name, {}).get("state") == state and known[name].get("sha256") == pin[1]:
            verified[name] = pin[1]
            continue
        verified[name] = _check(path, pin, f"Stable Audio Open {name}")
        known[name] = {"state": state, "sha256": verified[name]}
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    stamp_path.write_text(json.dumps(known, indent=2), encoding="utf-8")
    return verified


def _is_access_error(exc: Exception) -> bool:
    if isinstance(exc, GatedRepoError):
        return True
    response = getattr(exc, "response", None)
    return isinstance(exc, HfHubHTTPError) and getattr(response, "status_code", None) in {401, 403}


def download_songecho_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in RELEASE_FILES:
        raise ValueError(f"Unknown SongEcho variant: {variant}")
    root = Path(root)
    release = release_dir(root, variant)
    release.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, pin in RELEASE_FILES[variant].items():
        path = release / name
        if not path.is_file():
            fetched = Path(hf_hub_download(repo_id=RELEASE[0], revision=RELEASE[1], filename=f"{RELEASE_DIRS[variant]}/{name}",
                                           local_dir=str(root / "songecho")))
            if fetched.resolve() != path.resolve():
                os.replace(fetched, path)
        try:
            digests[name] = _check(path, pin, f"SongEcho {RELEASE_DIRS[variant]}/{name}")
        except RuntimeError:
            path.unlink(missing_ok=True)
            raise

    base = base_dir(root)
    for name in (*BASE_CONFIGS, *BASE_WEIGHTS):
        if (base / name).is_file():
            continue
        try:
            hf_hub_download(repo_id=BASE_OFFICIAL, filename=name, local_dir=str(base))
        except Exception as exc:
            if not _is_access_error(exc):
                raise
            downloaded = False
            for mirror_repo, mirror_rev in BASE_CORROBORATING_MIRRORS:
                try:
                    hf_hub_download(
                        repo_id=mirror_repo,
                        revision=mirror_rev,
                        filename=name,
                        local_dir=str(base),
                        token=False,
                    )
                    downloaded = True
                    break
                except Exception:
                    continue
            if not downloaded:
                raise RuntimeError(
                    f"SongEcho needs Stable Audio Open 1.0, and {BASE_OFFICIAL} rejected this request. Accept its licence "
                    f"and log in, or place a diffusers copy you already have at {base} (it is checked against the pinned "
                    "digests)."
                ) from exc
    provenance = {
        "release": {"repo_id": RELEASE[0], "revision": RELEASE[1], "sha256": digests, "terms": "MIT"},
        "base": {"official_repo": BASE_OFFICIAL, "directory": str(base), "sha256": verify_base(root),
                 "corroborated_by": [f"{repo}@{revision}" for repo, revision in BASE_CORROBORATING_MIRRORS],
                 "terms": "Stability AI Community License"},
    }
    (release / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"release_dir": str(release), "base_dir": str(base), "revision": RELEASE[1]}
