from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from arrietty.config import ConfigError


@dataclass(slots=True)
class ResumeState:
    """Deserialized contents of training_state.pt from a prior checkpoint."""

    start_epoch: int
    global_step: int
    optimizer_state: dict[str, Any]
    scheduler_state: dict[str, Any]


def load_resume_state(resume_from: str | Path) -> tuple[Path, ResumeState]:
    """Load adapter weights and optimizer state from an Arrietty checkpoint."""
    checkpoint_dir = Path(resume_from)
    adapter_dir = checkpoint_dir / "adapter"
    state_path = checkpoint_dir / "training_state.pt"
    if not checkpoint_dir.is_dir():
        raise ConfigError(f"resume_from checkpoint directory not found: {checkpoint_dir}")
    if not adapter_dir.is_dir():
        raise ConfigError(f"resume_from checkpoint is missing adapter weights: expected {adapter_dir}")
    if not state_path.is_file():
        raise ConfigError(f"resume_from checkpoint is missing training_state.pt: expected {state_path}")

    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    for key in ("epoch", "global_step", "optimizer", "scheduler"):
        if key not in payload:
            raise ConfigError(
                f"training_state.pt at {state_path} is missing key '{key}'. "
                "The checkpoint may have been produced by an older version."
            )
    return adapter_dir, ResumeState(
        start_epoch=int(payload["epoch"]),
        global_step=int(payload["global_step"]),
        optimizer_state=payload["optimizer"],
        scheduler_state=payload["scheduler"],
    )
