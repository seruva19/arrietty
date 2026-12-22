from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from arrietty.config_base import ConfigError
from arrietty.assets.jukebox import (
    SOURCE_REVISION,
    provision_jukebox_asset,
    verified_jukebox_sha256,
    verify_jukebox_assets,
)
from arrietty.training.jukebox_lora import ARCHITECTURE


SAMPLE_LENGTH = ARCHITECTURE.context_tokens * ARCHITECTURE.raw_to_tokens


@dataclass(slots=True)
class LoadedJukebox:
    prior: Any
    vqvae: Any
    prior_sha256: str


def _source_root(vendor_repo: Path) -> Path:
    root = vendor_repo.resolve()
    required = (
        root / "jukebox" / "make_models.py",
        root / "jukebox" / "prior" / "prior.py",
        root / "jukebox" / "transformer" / "ops.py",
        root / "jukebox" / "vqvae" / "vqvae.py",
        root / "UPSTREAM_NOTICE.md",
        root / "LICENSE",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ConfigError(f"Pinned Jukebox source is incomplete under {root}: {missing[:3]}")
    notice = (root / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    if SOURCE_REVISION not in notice:
        raise ConfigError("Jukebox source notice does not match the pinned revision")
    return root


def import_jukebox(vendor_repo: Path):
    root = _source_root(vendor_repo)
    existing = sys.modules.get("jukebox")
    if existing is not None:
        origin = Path(getattr(existing, "__file__", "")).resolve()
        if root not in origin.parents:
            raise ConfigError("A different jukebox package is already imported; start a fresh process")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    return importlib.import_module("jukebox.make_models"), importlib.import_module("jukebox.hparams")


def _ensure_assets(config: Any) -> dict[str, Path]:
    checkpoints = config.trainer.checkpoints_dir
    if config.trainer.auto_download_checkpoints:
        for filename in ("prior_level_2.pth.tar", "vqvae.pth.tar"):
            provision_jukebox_asset(checkpoints, filename)
    try:
        return verify_jukebox_assets(checkpoints, require_vqvae=True)
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc


def load_released_jukebox(config: Any, *, for_training: bool) -> LoadedJukebox:
    """Construct the pinned upstream modules and restore only verified assets."""
    if config.trainer.vendor_repo is None:
        raise ConfigError("Jukebox requires trainer.vendor_repo pointing to the pinned source")
    paths = _ensure_assets(config)
    make_models, hparams = import_jukebox(config.trainer.vendor_repo)
    vq_hps = hparams.setup_hparams(
        "vqvae",
        {
            "sample_length": SAMPLE_LENGTH,
            "restore_vqvae": str(paths["vqvae.pth.tar"]),
            "train": False,
            "prior": True,
        },
    )
    # The top prior never invokes the VQ encoder during cached-code training, so
    # keeping this small decoder on CPU avoids needless GPU residency.
    vqvae = make_models.make_vqvae(vq_hps, device="cpu")
    prior_hps = hparams.setup_hparams(
        "prior_1b_lyrics",
        {
            "sample_length": SAMPLE_LENGTH,
            "restore_prior": str(paths["prior_level_2.pth.tar"]),
            "train": for_training,
            "prior": True,
        },
    )
    prior = make_models.make_prior(prior_hps, vqvae, device=config.trainer.device)
    digest = verified_jukebox_sha256(config.trainer.checkpoints_dir, "prior_level_2.pth.tar")
    return LoadedJukebox(prior=prior, vqvae=vqvae, prior_sha256=digest)


def adapter_hyperparameters(path: Path, *, expected_base_sha256: str) -> tuple[int, int]:
    root = path if path.is_dir() else path.parent
    try:
        metadata = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
        rank, alpha = int(metadata["rank"]), int(metadata["alpha"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"Invalid Jukebox adapter metadata under {root}") from exc
    if metadata.get("base_checkpoint_sha256") != expected_base_sha256 or rank != 8 or alpha <= 0:
        raise ConfigError("Jukebox adapter does not match the verified 1b_lyrics base")
    return rank, alpha


def release_gpu_memory(*objects: Any) -> None:
    import gc

    for item in objects:
        if hasattr(item, "cpu"):
            item.cpu()
    del objects
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
