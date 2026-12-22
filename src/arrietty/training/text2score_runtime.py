"""Loading Text2Score: NotaGen's vendored halves plus Arrietty's conditioning.

Text2Score's repository carries no licence, so nothing from it is vendored. It does not
need to be: the patchiliser and the character-level decoder are NotaGen's, which Arrietty
already vendors under MIT, and the only part that differs is written out in
`text2score_model`.

NotaGen's `utils.py` does `from config import *`, so loading it temporarily installs a
synthetic `config` module in `sys.modules` with Text2Score's architecture values. Those
values come from the released weights' filename, which is the available architecture
record.

`Patchilizer` is taken from there too, and extended here with the one method Text2Score
adds: `encode_plan`, which is a ModernBERT tokenizer call. Upstream truncates the plan at
4096 tokens silently, so `encode_plan` reports whether it did.
"""

from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.text2score import (
    CHAR_NUM_LAYERS,
    HIDDEN_SIZE,
    MAX_PLAN_TOKENS,
    PATCH_LENGTH,
    PATCH_NUM_LAYERS,
    PATCH_SIZE,
)
from arrietty.assets.text2score import (
    STATE_DICT, text_encoder_dir, validate_text2score_snapshot, variant_dir,
)

_UPSTREAM_MODULE = "arrietty_text2score_upstream"


def _config_module() -> ModuleType:
    module = ModuleType("config")
    values = {
        "PATCH_STREAM": True,
        "PATCH_SIZE": PATCH_SIZE,
        "PATCH_LENGTH": PATCH_LENGTH,
        "PATCH_NUM_LAYERS": PATCH_NUM_LAYERS,
        "CHAR_NUM_LAYERS": CHAR_NUM_LAYERS,
        "HIDDEN_SIZE": HIDDEN_SIZE,
        "PATCH_SAMPLING_BATCH_SIZE": 0,
    }
    for key, value in values.items():
        setattr(module, key, value)
    return module


def vendor_root(config: RunConfig) -> Path:
    """The vendored NotaGen tree, which is where the shared halves live."""
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "finetune" / "utils.py").is_file():
        raise ConfigError(
            "Text2Score builds on the vendored NotaGen source: set trainer.vendor_repo "
            "to vendor/NotaGen. Text2Score's own repository carries no licence and is "
            "therefore not vendored - see src/arrietty/assets/text2score.py."
        )
    return vendor


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    source = vendor_root(config) / "finetune" / "utils.py"
    previous = sys.modules.get("config")
    sys.modules["config"] = _config_module()
    try:
        spec = importlib.util.spec_from_file_location(_UPSTREAM_MODULE, source)
        if spec is None or spec.loader is None:
            raise ConfigError(f"Cannot load the vendored NotaGen utilities: {source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[_UPSTREAM_MODULE] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(_UPSTREAM_MODULE, None)
        if previous is None:
            sys.modules.pop("config", None)
        else:
            sys.modules["config"] = previous


class PlanEncoder:
    """The ModernBERT tokenizer, and the truncation upstream does silently."""

    def __init__(self, text_encoder: Path) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(text_encoder))

    def is_truncated(self, plan: str) -> bool:
        whole = self.tokenizer(plan, return_tensors="pt", truncation=False).input_ids
        return whole.shape[-1] > MAX_PLAN_TOKENS

    def encode(self, plan: str) -> tuple[Any, bool]:
        """Token ids, and whether the plan was cut.

        Upstream passes `truncation=True, max_length=4096` and says nothing when it
        fires. A truncated plan is not an error - the model still writes a score - it
        just stops being the plan that was asked for, silently, somewhere in the middle.
        """
        encoded = self.tokenizer(
            plan, return_tensors="pt", padding=True, truncation=True,
            max_length=MAX_PLAN_TOKENS,
        ).input_ids.squeeze(0)
        return encoded, self.is_truncated(plan)


def build_patchilizer(upstream: Any) -> Any:
    """NotaGen's patchiliser, which is Text2Score's verbatim."""
    return upstream.Patchilizer()


def load_model(config: RunConfig, upstream: Any) -> tuple[Any, Path]:
    """Construct the model and load the reduced state dict strictly."""
    import torch

    from arrietty.training.text2score_model import build_model

    base = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    try:
        validate_text2score_snapshot(base, config.trainer.model_variant)
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc
    path = base / STATE_DICT
    if not path.is_file():
        raise ConfigError(f"Text2Score checkpoint is missing: {path}")
    encoder = text_encoder_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (encoder / "config.json").is_file():
        raise ConfigError(
            f"The frozen text encoder is missing: {encoder}. It is part of the model - "
            f"without it the patch decoder has nothing to cross-attend to."
        )

    model = build_model(upstream, encoder)
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(
            f"Text2Score state dict does not match the constructed model. Missing: "
            f"{sorted(missing)[:6]}; unexpected: {sorted(unexpected)[:6]}"
        )
    return model, base
