"""Pinned provisioning and TensorFlow-free conversion of Magenta's GANSynth release."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

SOURCE_REPO = ("magenta/magenta", "c15687ebd1c1cc12658cd468c737d3c24c02b918")
URL = "https://storage.googleapis.com/magentadata/models/gansynth/all_instruments.zip"
GENERATION = "1547676646264045"
ARCHIVE_BYTES = 182_534_204
ARCHIVE_MD5 = "khCXD0wR3gRdGGLAPlsS1w=="
ARCHIVE_SHA256 = "cd54f49fb753f4b188edd15351a535501c30122b417e9fd0c51d26a879e70985"
CHECKPOINT = "all_instruments/stage_00012/model.ckpt-11000000"
FILES = ("generator.safetensors", "generator_ema.safetensors", "discriminator.safetensors", "optimizer.safetensors", "PROVENANCE.json")
TERMS = ("The checkpoint archive carries no separate licence file. It is treated conditionally under magenta/magenta's "
         "repository-wide Apache-2.0 licence; users must review training-data and redistribution obligations.")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_gansynth_checkpoints(root: Path, variant: str) -> list[str]:
    return [name for name in FILES if not (variant_dir(root, variant) / name).is_file()]


def _archive(destination: Path) -> str:
    local = os.environ.get("GANSYNTH_CKPT_DIR")
    if local:
        source = Path(local) / "all_instruments.zip"
        if not source.is_file():
            raise FileNotFoundError(f"GANSYNTH_CKPT_DIR has no all_instruments.zip: {source}")
        shutil.copyfile(source, destination)
        return str(source)
    immutable = f"{URL}?generation={GENERATION}"
    with urllib.request.urlopen(immutable, timeout=300) as response, destination.open("wb") as handle:  # noqa: S310
        shutil.copyfileobj(response, handle, 1 << 20)
    return immutable


def _verify(path: Path) -> None:
    size = path.stat().st_size
    digest = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
            sha256.update(block)
    actual = base64.b64encode(digest.digest()).decode()
    actual_sha256 = sha256.hexdigest()
    if (size, actual, actual_sha256) != (ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_SHA256):
        path.unlink(missing_ok=True)
        raise RuntimeError(
            "GANSynth archive failed its pinned size/MD5/SHA-256 check: "
            f"{size} bytes, {actual}, {actual_sha256}"
        )


def _safe_extract(archive: Path, staging: Path) -> None:
    wanted = {f"{CHECKPOINT}.index", f"{CHECKPOINT}.data-00000-of-00001", "all_instruments/experiment.json"}
    with zipfile.ZipFile(archive) as handle:
        names = set(handle.namelist())
        if not wanted <= names:
            raise RuntimeError(f"GANSynth archive is missing {sorted(wanted - names)}")
        for name in wanted:
            target = (staging / name).resolve()
            if staging.resolve() not in target.parents:
                raise RuntimeError(f"Unsafe GANSynth archive member: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def download_gansynth_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant != "all_instruments":
        raise ValueError("Only the released all_instruments checkpoint is supported")
    from safetensors.torch import save_file
    from arrietty.training.gansynth_runtime import build_discriminator, build_generator, convert_checkpoint, load_state, read_checkpoint

    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging / "all_instruments.zip"
    source = _archive(archive)
    _verify(archive)
    _safe_extract(archive, staging)
    prefix = staging / CHECKPOINT
    converted = convert_checkpoint(read_checkpoint(prefix))
    for kind, model in (("generator", build_generator()), ("generator_ema", build_generator()), ("discriminator", build_discriminator())):
        load_state(model, converted[kind])
    metadata = {"source": source, "variant": variant}
    for kind in ("generator", "generator_ema", "discriminator", "optimizer"):
        save_file({k: v.contiguous() for k, v in converted[kind].items()}, str(target / f"{kind}.safetensors"), metadata=metadata)
    provenance = {"url": URL, "generation": GENERATION, "bytes": ARCHIVE_BYTES, "md5_base64": ARCHIVE_MD5,
                  "sha256": ARCHIVE_SHA256,
                  "checkpoint": CHECKPOINT, "code": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}",
                  "global_step": int(converted["optimizer"]["global_step"][0]), "terms": TERMS,
                  "parameters": {"generator": sum(p.numel() for p in build_generator().parameters()),
                                 "discriminator": sum(p.numel() for p in build_discriminator().parameters())}}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    shutil.rmtree(staging)
    return {"variant_dir": str(target), "global_step": str(provenance["global_step"]), "source": source}
