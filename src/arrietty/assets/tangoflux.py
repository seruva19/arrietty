"""Checkpoint provisioning for TangoFlux.

* **The releases**, `declare-lab/TangoFlux` and `declare-lab/TangoFlux-base`, ungated, each pinned by revision:
  `tangoflux.safetensors` (transformer, caption projection, duration embedder and a copy of FLAN-T5-large) and
  `vae.safetensors`, both checked against the sha256 of their LFS pointers. Terms: the repository's LICENSE.md -
  non-commercial research use under the Stability AI Community License, with WavCaps academic-only.
* **FLAN-T5-large** (Apache-2.0), pinned. The checkpoint carries the encoder weights, but upstream's constructor
  also builds the tokenizer and encoder by name; given a directory it reads them from disk instead of the hub.

The VAE is TangoFlux's own file. It is 32 bytes smaller than Stable Audio Open's diffusers VAE and hashes
differently (a re-serialisation), so it is loaded as shipped rather than substituted.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPOS = {
    "tangoflux": ("declare-lab/TangoFlux", "367005e963cb3a9fb2e03a46104d7de23e34ceea"),
    "tangoflux-base": ("declare-lab/TangoFlux-base", "27037b18c2db98b5fea7dfa6fb72e66467c03926"),
}
CHECKPOINT = "tangoflux.safetensors"
VAE = "vae.safetensors"
# variant -> file -> (bytes, sha256)
FILES = {
    "tangoflux": {
        CHECKPOINT: (3_437_051_960, "720ae39607a6aa95c2c8f6a49457268b0ce2a5cd4ef0b34d2eea756553cdb588"),
        VAE: (624_490_208, "d73619a1d1e1dc48e606632931ffce440b4959ce2a4ed5a3522c3bb573b103be"),
    },
    "tangoflux-base": {
        CHECKPOINT: (3_437_051_992, "9fe2167dd46cd059f31c12586434b8efe7d66c5205d1eba4543037e2d9d4d575"),
        VAE: (624_490_208, "d73619a1d1e1dc48e606632931ffce440b4959ce2a4ed5a3522c3bb573b103be"),
    },
}
TEXT_ENCODER_REPO = ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def text_encoder_dir(root: Path) -> Path:
    return Path(root) / "flan-t5-large"


def missing_tangoflux_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    missing = []
    for name, (size, _) in FILES[variant].items():
        path = target / name
        if not path.is_file() or path.stat().st_size != size:
            missing.append(f"{variant}/{name}")
    if not (target / "PROVENANCE.json").is_file():
        missing.append(f"{variant}/PROVENANCE.json")
    encoder = text_encoder_dir(root)
    if not (encoder / "config.json").is_file():
        missing.append("flan-t5-large/config.json")
    if not any((encoder / name).is_file() for name in ("spiece.model", "tokenizer.json")):
        missing.append("flan-t5-large/spiece.model or tokenizer.json")
    if not (encoder / "model.safetensors").is_file():
        try:
            weight_map = json.loads((encoder / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            shards = set(weight_map.values())
            complete = bool(shards) and all(Path(name).name == name and (encoder / name).is_file() for name in shards)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            complete = False
        if not complete:
            missing.append("flan-t5-large/model.safetensors or complete sharded weights")
    return missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download_tangoflux_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in REPOS:
        raise ValueError(f"Unknown TangoFlux variant: {variant}")
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, (size, sha) in FILES[variant].items():
        path = Path(hf_hub_download(repo_id=repo_id, revision=revision, filename=name, local_dir=str(target)))
        actual_size, actual = path.stat().st_size, _sha256(path)
        if actual_size != size or actual != sha:
            path.unlink()
            raise RuntimeError(f"{repo_id}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
        digests[name] = actual
    snapshot_download(
        repo_id=TEXT_ENCODER_REPO[0], revision=TEXT_ENCODER_REPO[1], local_dir=str(text_encoder_dir(root)),
        allow_patterns=["*.json", "spiece.model", "*.safetensors", "tokenizer*"],
    )
    provenance = {
        "repo_id": repo_id, "revision": revision, "sha256": digests,
        "text_encoder": TEXT_ENCODER_REPO[0], "text_encoder_revision": TEXT_ENCODER_REPO[1],
        "terms": "TangoFlux: non-commercial research use under the Stability AI Community License (LICENSE.md); "
                 "WavCaps-derived data academic-only. FLAN-T5-large: Apache-2.0.",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "repo_id": repo_id, "revision": revision}
