"""Optional small-dataset training settings."""

import math
from dataclasses import dataclass

from arrietty.config_base import ConfigError


FEW_SHOT_PRESETS = {
    "micro_5_15": dict(
        min_tracks=5, max_tracks=15, rank=8, alpha=16, dropout=0.15, learning_rate=5e-5,
        max_epochs=12, weight_decay=0.05, multi_crop_k=4, lora_pro_recommended=True,
        max_safe_crop_seconds=30.0, spectral_diag_every=25,
    ),
    "small_16_50": dict(
        min_tracks=16, max_tracks=50, rank=16, alpha=32, dropout=0.10, learning_rate=1e-4,
        max_epochs=20, weight_decay=0.02, multi_crop_k=2, lora_pro_recommended=True,
        max_safe_crop_seconds=45.0, spectral_diag_every=50,
    ),
}


def validate_nonnegative(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ConfigError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class FewShotPolicy:
    preset: str = "none"
    vram_budget_gb: float = 0.0
    max_crop_seconds: float = 0.0
    freeze_ar_branch: bool = False
    vocal_separation_prestep: bool = False
    spectral_delta_w_diagnostics: bool = False

    def __post_init__(self):
        if type(self.preset) is not str or self.preset not in ("none", *FEW_SHOT_PRESETS):
            raise ConfigError("Unknown few-shot preset")
        validate_nonnegative("vram_budget_gb", self.vram_budget_gb)
        validate_nonnegative("max_crop_seconds", self.max_crop_seconds)
        for key in ("freeze_ar_branch", "vocal_separation_prestep", "spectral_delta_w_diagnostics"):
            if type(getattr(self, key)) is not bool:
                raise ConfigError(f"few_shot.{key} must be a boolean")
