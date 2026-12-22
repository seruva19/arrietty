"""Pinned checkpoint acquisition for native symbolic backends."""

from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


@dataclass(frozen=True, slots=True)
class PinnedFile:
    remote_name: str
    local_name: str
    size: int
    sha256: str


RULE_GUIDED_REPO = "yjhuangcd/rule-guided-music"
RULE_GUIDED_REVISION = "e2e1e2530adffc016cb9c047f00cb49282b276a3"
RULE_GUIDED_FILES = (
    PinnedFile(
        "trained_models/VAE/epoch_14.ckpt",
        "epoch_14.ckpt",
        808_078_034,
        "2499482047f2cd669b0a943c62f5f22cc2513921d669988a008b0c32b2572bbb",
    ),
    PinnedFile(
        "trained_models/diffusion/ema_0.9999_1200000.pt",
        "ema_0.9999_1200000.pt",
        2_696_013_555,
        "96ce23edff262eee1f4090067fb7fefc69cfefa7b03f4931e10693b40ea86375",
    ),
)


def _file_matches(path: Path, asset: PinnedFile, *, cached: bool = False) -> bool:
    if (path.is_symlink() and not cached) or not path.is_file() or path.stat().st_size != asset.size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == asset.sha256


def _copy_verified(source: Path, destination: Path, asset: PinnedFile) -> None:
    if not _file_matches(source, asset, cached=True):
        raise RuntimeError(f"Pinned download identity mismatch for {asset.remote_name}")
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
    try:
        with source.open("rb") as reader, temporary.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        if not _file_matches(temporary, asset):
            raise RuntimeError(f"Copied checkpoint identity mismatch for {asset.local_name}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def download_rule_guided_music_checkpoints(
    checkpoints_dir: Path, model_variant: str, *, config: Any | None = None,
) -> dict[str, str]:
    """Acquire the two pinned official release checkpoints."""
    if model_variant != "dit-rotary-xl-8":
        raise ValueError(f"Unsupported Rule-Guided Music variant: {model_variant}")
    root = checkpoints_dir.resolve()
    configured = getattr(config, "rule_guided_music", None)
    destinations = (
        Path(configured.vae_checkpoint).expanduser().absolute()
        if configured is not None and configured.vae_checkpoint is not None
        else root / RULE_GUIDED_FILES[0].local_name,
        Path(configured.diffusion_checkpoint).expanduser().absolute()
        if configured is not None and configured.diffusion_checkpoint is not None
        else root / RULE_GUIDED_FILES[1].local_name,
    )
    if destinations[0] == destinations[1]:
        raise RuntimeError("Rule-Guided Music checkpoints require distinct destination paths")
    for destination in destinations:
        if destination.is_symlink():
            raise RuntimeError(f"Refusing a symlink checkpoint destination: {destination}")
    downloaded: dict[str, str] = {}
    for asset, destination in zip(RULE_GUIDED_FILES, destinations, strict=True):
        if _file_matches(destination, asset):
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(hf_hub_download(
            repo_id=RULE_GUIDED_REPO,
            revision=RULE_GUIDED_REVISION,
            filename=asset.remote_name,
            repo_type="model",
        ))
        _copy_verified(cached, destination, asset)
        downloaded[asset.local_name] = str(destination)
    return downloaded


def download_phraseldm_checkpoints(
    checkpoints_dir: Path, model_variant: str,
) -> dict[str, str]:
    """Fail before network access while official model repositories lack terms."""
    del checkpoints_dir
    if model_variant not in {"uncond", "lencond"}:
        raise ValueError(f"Unsupported PhraseLDM variant: {model_variant}")
    raise RuntimeError(
        "PhraseLDM automatic checkpoint download is unavailable: the official "
        "LongshenOu model and tokenizer repositories publish no license metadata. "
        "Supply reviewed local model, VAE, and tokenizer directories."
    )
