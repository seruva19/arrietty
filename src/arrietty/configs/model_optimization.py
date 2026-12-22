"""Validate optimization controls against backends with separate CPU engines."""
from __future__ import annotations

import warnings

from arrietty.block_swap_config import block_swap_requested
from arrietty.config_base import ConfigError


def validate_native_model_engine(config, engine: str) -> None:
    if engine == "native":
        return
    trainer = config.trainer
    if getattr(trainer, "quantization_mode", "none") != "none":
        message = "Model weight quantization requires the native engine."
        if getattr(trainer, "quantization_fail_if_unsupported", True):
            raise ConfigError(message)
        warnings.warn(message + " Skipping it.", UserWarning, stacklevel=2)
        trainer.quantization_mode = "none"
    if block_swap_requested(config):
        message = "Transformer block swapping requires the native engine."
        if getattr(trainer, "block_swap_fail_if_unsupported", True):
            raise ConfigError(message)
        warnings.warn(message + " Skipping it.", UserWarning, stacklevel=2)
        trainer.block_swap_count = 0
        trainer.block_swap_resident_blocks = -1
        trainer.block_swap_resident_fraction = 1.0
