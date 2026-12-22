"""Immutable checkpoint provisioning for the official VidMuse release."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

MODEL_REPO = "HKUSTAudio/VidMuse"
MODEL_REVISION = "13546f52149bff55ef2f3c3a9b164001c75582be"
CLIP_REPO = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
ENCODEC_REPO = "facebook/encodec_32khz"
ENCODEC_REVISION = "d0c45384f6c44db055f78200cfdcb9c1c8706727"
FILES = ("state_dict.bin", "compression_state_dict.bin")
FILE_PINS = {
    "state_dict.bin": (7_872_328_846, "3ef70e83c661434c931e6147a35402556bd79f6d0d3d8527205f5ce1ccd26262"),
    "compression_state_dict.bin": (1_052, "e5314124067baed992c1d8d483118d6351301dc7911d7aef3e998da2b4924123"),
}
CLIP_FILES = ("config.json", "preprocessor_config.json")
ENCODEC_MODEL_PIN = (235_972_432, "0e78f34d2ff3259f29bd51f7a99060151fe4ba5776fee216f58847f06082f1ca")


def variant_dir(root: Path, _variant: str = "vidmuse") -> Path:
    return Path(root) / "vidmuse"


def verify_release_file(path: Path, expected_size: int, expected_sha256: str) -> bool:
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected_sha256


def missing_vidmuse_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    missing = [name for name, pin in FILE_PINS.items() if not verify_release_file(target / name, *pin)]
    clip = target / "clip-vit-base-patch32"
    missing += [f"clip-vit-base-patch32/{name}" for name in CLIP_FILES if not (clip / name).is_file()]
    # CLIP parameters are embedded in state_dict.bin; only immutable config and
    # preprocessing metadata are provisioned separately.
    encodec = target / "encodec_32khz"
    if not (encodec / "config.json").is_file():
        missing.append("encodec_32khz/config.json")
    if not verify_release_file(encodec / "model.safetensors", *ENCODEC_MODEL_PIN):
        missing.append("encodec_32khz/model.safetensors")
    if not (target / "PROVENANCE.json").is_file():
        missing.append("PROVENANCE.json")
    return missing


def download_vidmuse_checkpoints(root: Path, variant: str) -> dict[str, str]:
    from huggingface_hub import snapshot_download

    target = variant_dir(root, variant)
    if not missing_vidmuse_checkpoints(root, variant):
        return {"variant_dir": str(target), "reused": "true"}
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=str(target),
        allow_patterns=list(FILES),
    )
    invalid = [name for name, pin in FILE_PINS.items() if not verify_release_file(target / name, *pin)]
    if invalid:
        raise RuntimeError("VidMuse release asset failed size/SHA-256 verification: " + ", ".join(invalid))
    clip = target / "clip-vit-base-patch32"
    snapshot_download(
        repo_id=CLIP_REPO,
        revision=CLIP_REVISION,
        local_dir=str(clip),
        allow_patterns=["config.json", "preprocessor_config.json"],
    )
    encodec = target / "encodec_32khz"
    snapshot_download(
        repo_id=ENCODEC_REPO,
        revision=ENCODEC_REVISION,
        local_dir=str(encodec),
        allow_patterns=["config.json", "model.safetensors"],
    )
    if not verify_release_file(encodec / "model.safetensors", *ENCODEC_MODEL_PIN):
        raise RuntimeError("VidMuse EnCodec model failed size/SHA-256 verification")
    provenance = {
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "files": {name: {"size": size, "sha256": digest} for name, (size, digest) in FILE_PINS.items()}, "terms": "CC-BY-NC-4.0 (stricter upstream repository terms)"},
        "visual_encoder": {"repo": CLIP_REPO, "revision": CLIP_REVISION},
        "compression_model": {"repo": ENCODEC_REPO, "revision": ENCODEC_REVISION,
                              "model.safetensors": {"size": ENCODEC_MODEL_PIN[0], "sha256": ENCODEC_MODEL_PIN[1]}},
        "safe_loading": "torch.load(weights_only=True); pickle globals are not permitted",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "revision": MODEL_REVISION}
