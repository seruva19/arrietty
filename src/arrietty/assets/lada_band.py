"""Provision the gated LaDA-Band release without redistributing its unlicensed source."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO = "sDuoluoluos/LaDA-Band"
REVISION = "6d444caee85385677b0652ecb0b2b8220436dd37"
CHECKPOINT = "checkpoints/lada_band_lm1B_total3B.ckpt"
CHECKPOINT_SIZE = 20_695_860_213
CHECKPOINT_SHA256 = "050ee4e4c67fd7e06947f475d21af3a13e183344ce790e06a79076a148ef82c5"
VARIANT_DIRS = {"lada-band-1b": "lada-band-1b"}
TERMS = "Gated non-commercial release; accept the model repository terms before downloading"
AUXILIARY_ASSET_PINS = {
    "clamp3_saas": (2_571_027_658, "5033f868e3977be3945ee416b5a1718d5589a173c7ba8982231d8c94a6441d80"),
    "mert_v1_330m": (1_261_846_489, "0c03774d821a6ad972cb48220b128a10ebea2c790116bd0fd35e5a013f8017f6"),
    "xlm_roberta_base": (1_115_567_652, "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb"),
    "mucodec_audioldm_48k": (5_359_712_103, "3f7beb1cfa40ff6ebd1e8925088ca626ec831225899d85493da0b646548f510c"),
    "mucodec": (4_291_866_472, "52ad6c046d2c67246899ea5b45cc91680b417ceab37ca150993c5f00d73b2f6e"),
    "muq": (1_319_797_418, "324f7c944607c4c3d199aa9bf404bda8b9883c545cf5dd18a2e775c6089fefe3"),
    "mert_v1_95m": (377_552_987, "a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd"),
}


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_lada_band_checkpoint(path: Path) -> bool:
    return path.is_file() and path.stat().st_size == CHECKPOINT_SIZE and _sha256(path) == CHECKPOINT_SHA256


def missing_lada_band_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    missing = [] if verify_lada_band_checkpoint(target / "lada_band_lm1B_total3B.ckpt") else ["lada_band_lm1B_total3B.ckpt"]
    if not (target / "PROVENANCE.json").is_file():
        missing.append("PROVENANCE.json")
    return missing


def download_lada_band_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown LaDA-Band variant: {variant}")
    target = variant_dir(root, variant)
    if not missing_lada_band_checkpoints(root, variant):
        return {"variant_dir": str(target), "reused": "true"}
    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        downloaded = Path(hf_hub_download(repo_id=REPO, revision=REVISION, filename=CHECKPOINT, token=True))
    except Exception as exc:  # gated repositories surface several HTTP exception subclasses
        raise RuntimeError(
            f"LaDA-Band assets are gated. Accept the non-commercial terms at https://huggingface.co/{REPO}, "
            "authenticate with `hf auth login`, then retry checkpoint provisioning."
        ) from exc
    if downloaded.stat().st_size != CHECKPOINT_SIZE or _sha256(downloaded) != CHECKPOINT_SHA256:
        raise RuntimeError("LaDA-Band checkpoint failed the pinned size/SHA-256 verification")
    output = target / "lada_band_lm1B_total3B.ckpt"
    shutil.copyfile(downloaded, output)
    provenance = {
        "repository": REPO,
        "revision": REVISION,
        "file": CHECKPOINT,
        "bytes": CHECKPOINT_SIZE,
        "sha256": CHECKPOINT_SHA256,
        "terms": TERMS,
        "source_code": "Arrietty clean-room implementation; upstream first-party source is not redistributed",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "revision": REVISION}
