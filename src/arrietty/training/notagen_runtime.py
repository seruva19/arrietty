from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.notagen import checkpoint_path

ARCHITECTURES = {
    "notagen-small": (2048, 12, 3, 768),
    "notagen-medium": (2048, 16, 3, 1024),
    "notagen-large": (1024, 20, 6, 1280),
    "notagen-x": (1024, 20, 6, 1280),
}


def _config_module(config: RunConfig) -> ModuleType:
    module = ModuleType("config")
    length, patch_layers, char_layers, hidden = ARCHITECTURES[config.trainer.model_variant]
    values = {
        "PATCH_STREAM": True, "PATCH_SIZE": 16, "PATCH_LENGTH": length,
        "PATCH_NUM_LAYERS": patch_layers, "CHAR_NUM_LAYERS": char_layers,
        "HIDDEN_SIZE": hidden, "PATCH_SAMPLING_BATCH_SIZE": 0,
    }
    for key, value in values.items(): setattr(module, key, value)
    return module


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    assert config.trainer.vendor_repo is not None
    source = config.trainer.vendor_repo / "finetune" / "utils.py"
    if not source.is_file(): raise ConfigError(f"NotaGen finetune utilities are missing: {source}")
    previous = sys.modules.get("config"); sys.modules["config"] = _config_module(config)
    module_name = "arrietty_notagen_upstream"
    try:
        spec = importlib.util.spec_from_file_location(module_name, source)
        if spec is None or spec.loader is None: raise ConfigError("Cannot load NotaGen upstream utilities")
        module = importlib.util.module_from_spec(spec); sys.modules[module_name] = module; spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(module_name, None)
        if previous is None: sys.modules.pop("config", None)
        else: sys.modules["config"] = previous


def create_model(config: RunConfig, upstream: Any):
    from transformers import GPT2Config

    length, patch_layers, char_layers, hidden = ARCHITECTURES[config.trainer.model_variant]
    patch = GPT2Config(num_hidden_layers=patch_layers, max_length=length, max_position_embeddings=length, n_embd=hidden, num_attention_heads=hidden // 64, vocab_size=1)
    char = GPT2Config(num_hidden_layers=char_layers, max_length=17, max_position_embeddings=17, hidden_size=hidden, num_attention_heads=hidden // 64, vocab_size=128)
    return upstream.NotaGenLMHeadModel(encoder_config=patch, decoder_config=char)


def load_base(config: RunConfig, upstream: Any):
    import torch

    path = checkpoint_path(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not path.is_file(): raise ConfigError(f"NotaGen checkpoint is missing: {path}")
    model = create_model(config, upstream); payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload.get("model", payload), strict=True)
    return model, path
