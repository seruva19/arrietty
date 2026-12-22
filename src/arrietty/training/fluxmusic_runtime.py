from __future__ import annotations

import sys
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.fluxmusic import require_fluxmusic_weights
from arrietty.assets.fluxmusic import WEIGHTS, missing_fluxmusic_checkpoints


def prepare_fluxmusic_source(config: RunConfig) -> tuple[Path, Path]:
    require_fluxmusic_weights(config.trainer.model_variant)
    vendor, checkpoints = config.trainer.vendor_repo, config.trainer.checkpoints_dir
    if vendor is None or not (vendor / "model.py").is_file() or not (vendor / "constants.py").is_file():
        raise ConfigError("FluxMusic source is missing; fetch the pinned fluxmusic-source asset")
    if checkpoints is None:
        raise ConfigError("FluxMusic requires trainer.checkpoints_dir")
    weight = checkpoints / WEIGHTS[config.trainer.model_variant]
    missing = missing_fluxmusic_checkpoints(checkpoints, config.trainer.model_variant)
    if missing:
        raise ConfigError("FluxMusic checkpoints are incomplete: " + ", ".join(missing))
    return vendor.resolve(), weight.resolve()


@contextmanager
def fluxmusic_import_context(vendor: Path) -> Iterator[None]:
    original = list(sys.path)
    sys.path.insert(0, str(vendor))
    try:
        yield
    finally:
        sys.path[:] = original


def load_fluxmusic_bundle(config: RunConfig, *, adapter: Path | None = None) -> tuple[Any, Any, Any, Any, Any]:
    vendor, weight = prepare_fluxmusic_source(config)
    import torch
    from diffusers import AutoencoderKL
    from transformers import AutoTokenizer, SpeechT5HifiGan, T5EncoderModel, T5Tokenizer

    assert config.trainer.checkpoints_dir is not None
    root = config.trainer.checkpoints_dir
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(config.trainer.precision, torch.float32)
    # Offloaded CPU encoders use fp32.
    encoder_dtype = torch.float32 if config.trainer.offload_encoder else dtype
    with fluxmusic_import_context(vendor):
        from constants import build_model
        model = build_model(config.trainer.model_variant)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("ema", state))
    if adapter is not None:
        _load_adapter(model, adapter, config.trainer.model_variant, fluxmusic_base_identity(weight))
    vae = AutoencoderKL.from_pretrained(root / "audioldm2" / "vae", torch_dtype=dtype)
    vocoder = SpeechT5HifiGan.from_pretrained(root / "audioldm2" / "vocoder")
    t5_root = root / "t5-v1_1-xxl"
    t5_tokenizer = T5Tokenizer.from_pretrained(t5_root)
    t5 = T5EncoderModel.from_pretrained(t5_root, dtype=encoder_dtype)
    clap_tokenizer = AutoTokenizer.from_pretrained(root / "clap")
    clap = _load_clap_text_encoder(root / "clap", encoder_dtype)
    return model, vae, vocoder, (t5_tokenizer, t5), (clap_tokenizer, clap)


def encode_fluxmusic_prompts(prompts: list[str], t5_bundle: Any, clap_bundle: Any, device: Any) -> tuple[Any, Any]:
    import torch
    t5_tokenizer, t5 = t5_bundle
    clap_tokenizer, clap = clap_bundle
    t5_tokens = t5_tokenizer(prompts, max_length=256, truncation=True, padding="max_length", return_tensors="pt")
    clap_tokens = clap_tokenizer(prompts, max_length=256, truncation=True, padding="max_length", return_tensors="pt")
    with torch.no_grad():
        text = t5(**{key: value.to(device) for key, value in t5_tokens.items()}).last_hidden_state
        pooled = clap(**{key: value.to(device) for key, value in clap_tokens.items()}).pooler_output
    return text.float(), pooled.float()


def _load_adapter(model: Any, adapter: Path, variant: str, base_identity: dict[str, Any]) -> None:
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    payload = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    _validate_adapter_metadata(payload, variant, base_identity)
    inject_adapter_in_model(LoraConfig(**payload["peft"]), model)
    set_peft_model_state_dict(model, load_file(adapter / "adapter_model.safetensors"))


def _validate_adapter_metadata(payload: dict[str, Any], variant: str, base_identity: dict[str, Any]) -> None:
    if payload.get("format") != "arrietty-fluxmusic-lora-v1":
        raise ConfigError("FluxMusic adapter metadata has an unsupported format")
    if payload.get("model_variant") != variant:
        raise ConfigError(
            f"FluxMusic adapter targets variant {payload.get('model_variant')!r}, not {variant!r}"
        )
    if payload.get("base_checkpoint") != base_identity:
        raise ConfigError("FluxMusic adapter base checkpoint does not match the selected model weights")


def fluxmusic_base_identity(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _load_clap_text_encoder(root: Path, dtype: Any) -> Any:
    import torch
    from transformers import ClapConfig, ClapTextModel

    config = ClapConfig.from_pretrained(root)
    model = ClapTextModel(config.text_config)
    checkpoint = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    prefix = "text_model."
    state = {key[len(prefix):]: value for key, value in checkpoint.items() if key.startswith(prefix)}
    incompatible = model.load_state_dict(state, strict=False)
    parameter_names = {name for name, _parameter in model.named_parameters()}
    missing = sorted(parameter_names.intersection(incompatible.missing_keys))
    if missing:
        raise ConfigError("FluxMusic CLAP text encoder is incomplete: " + ", ".join(missing[:8]))
    return model.to(dtype=dtype)
