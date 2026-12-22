from __future__ import annotations

from pathlib import Path

from arrietty.assets.funmusic import provision_funmusic_assets


def download_funmusic_checkpoints(checkpoints_dir: Path, model_variant: str) -> dict[str, str]:
    """Install the reviewed ModelScope snapshot for one FunMusic variant."""
    return provision_funmusic_assets(checkpoints_dir, model_variant)
