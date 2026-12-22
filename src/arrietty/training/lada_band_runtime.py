"""Clean-room LaDA-Band predictor, loss helpers, LoRA targeting, and sampler."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.lada_band import ACC_MASK, ACC_PAD, VOCAB_SIZE
from arrietty.assets.lada_band import variant_dir, verify_lada_band_checkpoint

EXPECTED_PARAMETERS = 1_041_837_057
LORA_PARAMETERS = 172_032
LORA_PATTERN = r"^lm\.layers\.(?:12|13|14|15)\.self_attn\.(?:q_proj|v_proj|o_proj)$"
ADAPTER_FORMAT = "arrietty-lada-band-lora-v1"
MOA_ADAPTER_FORMAT = "arrietty-lada-band-moa-v1"
ADAPTER_VARIANT = "lada-band-1b"


def cosine_mask_ratio(progress: Any) -> Any:
    """Released cosine remasking schedule: 1 at progress zero, 0 at one."""
    import torch

    value = torch.as_tensor(progress)
    return torch.cos(value * math.pi / 2).clamp(0.0, 1.0)


def sample_training_mask(valid: Any, progress: Any) -> Any:
    import torch

    ratios = cosine_mask_ratio(progress).to(valid.device).reshape(-1, 1)
    return (torch.rand(valid.shape, device=valid.device) < ratios) & valid.bool()


def sample_official_training_mask(valid: Any, progress: Any, *, generator: Any | None = None) -> Any:
    """Sample the released mixed/exact masking recipe without depending on upstream code."""
    import torch

    valid = valid.bool()
    ratios = cosine_mask_ratio(progress).to(valid.device).reshape(-1).clamp_(0.15, 0.5)
    result = torch.zeros_like(valid)
    span_rows = torch.rand(valid.shape[0], device=valid.device, generator=generator) < 0.4
    for row in range(valid.shape[0]):
        candidates = valid[row].nonzero(as_tuple=False).flatten()
        if candidates.numel() and candidates[0].item() == 0:
            candidates = candidates[1:]
        count = int(torch.round(ratios[row] * candidates.numel()).item())
        count = min(candidates.numel(), max(1, count)) if candidates.numel() else 0
        if count == 0:
            continue
        if not span_rows[row]:
            chosen = torch.randperm(candidates.numel(), device=valid.device, generator=generator)[:count]
            result[row, candidates[chosen]] = True
            continue

        span_count = int(torch.randint(1, min(3, count) + 1, (), device=valid.device, generator=generator).item())
        if span_count == 1:
            lengths = [count]
        else:
            cuts = torch.randperm(count - 1, device=valid.device, generator=generator)[:span_count - 1] + 1
            boundaries = [0, *sorted(cuts.tolist()), count]
            lengths = [boundaries[index + 1] - boundaries[index] for index in range(span_count)]
        free = candidates.numel() - count
        gaps = [0] * (span_count + 1)
        if free:
            buckets = torch.randint(0, span_count + 1, (free,), device=valid.device, generator=generator)
            for bucket in buckets.tolist():
                gaps[bucket] += 1
        cursor = gaps[0]
        for index, length in enumerate(lengths):
            result[row, candidates[cursor:cursor + length]] = True
            cursor += length + gaps[index + 1]
    return result


def masked_ce_rtd_loss(logits: Any, targets: Any, supervised: Any, rtd_logits: Any, rtd_labels: Any,
                       valid: Any, *, rtd_weight: float = 0.2) -> tuple[Any, Any, Any]:
    import torch.nn.functional as F

    if not supervised.any():
        raise ValueError("LaDA-Band CE needs at least one masked target")
    ce = F.cross_entropy(logits[supervised].float(), targets[supervised])
    if valid.any():
        rtd = F.binary_cross_entropy_with_logits(rtd_logits[valid].float(), rtd_labels[valid].float())
    else:
        rtd = ce.new_zeros(())
    return ce + rtd_weight * rtd, ce, rtd


def official_masked_ce_loss(logits: Any, targets: Any, supervised: Any) -> tuple[Any, Any, Any]:
    """Official MoA-recipe objective: smoothed masked-token CE, with RTD disabled."""
    import torch.nn.functional as F

    if not supervised.any():
        raise ValueError("LaDA-Band CE needs at least one masked target")
    ce = F.cross_entropy(logits[supervised].float(), targets[supervised], label_smoothing=0.1)
    rtd = ce.new_zeros(())
    return ce, ce, rtd


def _bidirectional_mask(valid: Any, prefix_mask: Any | None, dtype: Any) -> Any:
    import torch

    keys = valid.bool()
    if prefix_mask is not None:
        keys = torch.cat((prefix_mask.bool(), keys), dim=1)
    length = keys.shape[1]
    mask = torch.zeros((keys.shape[0], 1, length, length), device=keys.device, dtype=dtype)
    return mask.masked_fill(~keys[:, None, None, :], torch.finfo(dtype).min)


def predictor_parameter_count() -> int:
    layer = (2048 * 2048 * 2) + (2048 * 512 * 2) + (2048 * 8192 * 3) + (2 * 2048)
    backbone = layer * 16 + 2048 + 2048
    heads = (VOCAB_SIZE + 1) * 1024 + (VOCAB_SIZE + 2) * 1024 + 2048 * VOCAB_SIZE
    conditioning = 768 * 2048 + 2048
    rtd = 2048 + 1
    return backbone + heads + conditioning + rtd


def build_predictor(*, hidden_size: int = 2048, intermediate_size: int = 8192, num_layers: int = 16,
                    num_heads: int = 32, num_key_value_heads: int = 8, enforce_contract: bool = True) -> Any:
    import torch
    from torch import nn
    from transformers import LlamaConfig, LlamaModel

    class LadaBandPredictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = LlamaConfig(vocab_size=1, hidden_size=hidden_size, intermediate_size=intermediate_size,
                              num_hidden_layers=num_layers, num_attention_heads=num_heads,
                              num_key_value_heads=num_key_value_heads, head_dim=hidden_size // num_heads, hidden_act="silu",
                              attention_dropout=0.1, is_decoder=False)
            self.lm = LlamaModel(cfg)
            self.lm.embed_tokens.requires_grad_(False)
            track_size = hidden_size // 2
            self.voc_embed = nn.Embedding(VOCAB_SIZE + 1, track_size)
            self.acc_embed = nn.Embedding(VOCAB_SIZE + 2, track_size)
            self.to_logits = nn.Linear(hidden_size, VOCAB_SIZE, bias=False)
            self.clamp_proj = nn.Linear(768, hidden_size)
            self.rtd_head = nn.Linear(hidden_size, 1)

        def forward(self, vocal_ids: Any, accompaniment_ids: Any, valid: Any, prefixes: Any | None = None,
                    prefix_mask: Any | None = None, *, return_hidden: bool = False) -> Any:
            tracks = torch.cat((self.voc_embed(vocal_ids), self.acc_embed(accompaniment_ids)), dim=-1)
            if prefixes is not None:
                projected = self.clamp_proj(prefixes)
                tracks = torch.cat((projected, tracks), dim=1)
            mask = _bidirectional_mask(valid, prefix_mask, tracks.dtype)
            hidden = self.lm(inputs_embeds=tracks, attention_mask=mask, use_cache=False).last_hidden_state
            logits = self.to_logits(hidden)
            return (logits, hidden) if return_hidden else logits

        def compute_rtd_logits(self, hidden: Any) -> Any:
            return self.rtd_head(hidden).squeeze(-1)

    model = LadaBandPredictor()
    count = sum(parameter.numel() for parameter in model.parameters())
    if enforce_contract and count != EXPECTED_PARAMETERS:
        raise RuntimeError(f"LaDA-Band predictor contract changed: {count} parameters, expected {EXPECTED_PARAMETERS}")
    return model


def inject_lora(model: Any, config: Any) -> Any:
    from peft import LoraConfig

    for parameter in model.parameters():
        parameter.requires_grad = False
    peft = LoraConfig(r=4, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                      bias="none", target_modules=LORA_PATTERN)
    _inject_lora_without_optional_awq(peft, model)
    # Upstream's default RTD path detaches the second backbone pass and trains this head only.
    model.rtd_head.requires_grad_(True)
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    expected = [f"lm.layers.{layer}.self_attn.{projection}" for layer in range(12, 16)
                for projection in ("q_proj", "v_proj", "o_proj")]
    for target in expected:
        if not any(target in name for name in names):
            raise ConfigError(f"LaDA-Band low-VRAM LoRA missed target {target}")
    count = sum(parameter.numel() for name, parameter in model.named_parameters()
                if parameter.requires_grad and ("lora_A" in name or "lora_B" in name))
    if count != LORA_PARAMETERS:
        raise ConfigError(
            f"LaDA-Band LoRA selected {count} parameters; the custom low-VRAM target policy requires {LORA_PARAMETERS}"
        )
    return peft


def _inject_lora_without_optional_awq(peft: Any, model: Any) -> None:
    """Inject the adapter without importing optional AutoAWQ for Llama Linear layers."""
    from peft import inject_adapter_in_model
    from peft.tuners.lora import awq

    probe = getattr(awq, "is_auto_awq_available", None)
    if not callable(probe):
        inject_adapter_in_model(peft, model)
        return
    awq.is_auto_awq_available = lambda: False
    try:
        inject_adapter_in_model(peft, model)
    finally:
        awq.is_auto_awq_available = probe


def _state_dict(package: Any) -> dict[str, Any]:
    state = package.get("state_dict", package) if isinstance(package, dict) else package
    if not isinstance(state, dict):
        raise ConfigError("LaDA-Band checkpoint is not a tensor mapping")
    result = {}
    predictor_prefixes = ("lm.", "voc_embed.", "acc_embed.", "to_logits.", "clamp_proj.", "rtd_head.")
    for key, value in state.items():
        if not hasattr(value, "shape"):
            continue
        name = str(key)
        for prefix in ("model.model.", "model."):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        if name.startswith(predictor_prefixes):
            result[name] = value
    return result


def _validate_adapter_metadata(payload: Any, variant: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("format") != ADAPTER_FORMAT:
        raise ConfigError(f"LaDA-Band adapter format must be {ADAPTER_FORMAT}")
    if payload.get("variant") != variant or variant != ADAPTER_VARIANT:
        raise ConfigError(f"LaDA-Band adapter targets {payload.get('variant')!r}, not {variant!r}")
    peft = payload.get("peft")
    if not isinstance(peft, dict):
        raise ConfigError("LaDA-Band adapter metadata has no PEFT configuration")
    if payload.get("rank") != 4 or peft.get("r") != 4:
        raise ConfigError("LaDA-Band adapter must use the rank-4 low-VRAM policy")
    if peft.get("target_modules") != LORA_PATTERN:
        raise ConfigError("LaDA-Band adapter does not use the exact low-VRAM target modules")
    return peft


def _validate_adapter_state(state: Any, expected_lora: set[str], expected_rtd: set[str]) -> None:
    if not isinstance(state, dict):
        raise ConfigError("LaDA-Band adapter is not a tensor mapping")
    actual = set(state)
    expected = expected_lora | expected_rtd
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ConfigError(f"LaDA-Band adapter state mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")


def _validate_adapter_load_result(result: Any) -> None:
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    missing = [
        key for key in (getattr(result, "missing_keys", []) or [])
        if ".lora_" in key or key.startswith("lora_")
    ]
    if missing or unexpected:
        raise ConfigError(f"LaDA-Band adapter load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")


def _validate_moa_metadata(payload: Any, variant: str) -> dict[str, Any]:
    """Validate the independent MoA-v1 envelope before modifying a model."""
    import math

    if not isinstance(payload, dict) or payload.get("format") != MOA_ADAPTER_FORMAT:
        raise ConfigError(f"LaDA-Band MoA adapter format must be {MOA_ADAPTER_FORMAT}")
    if payload.get("variant") != variant or variant != ADAPTER_VARIANT:
        raise ConfigError(f"LaDA-Band MoA adapter targets {payload.get('variant')!r}, not {variant!r}")
    spec = payload.get("moa")
    if not isinstance(spec, dict):
        raise ConfigError("LaDA-Band MoA metadata has no moa configuration")
    required = {"rank", "num_experts", "alpha", "dropout", "router_temperature",
                "target_modules", "layers", "last_n_layers", "resolved_modules"}
    if set(spec) != required:
        raise ConfigError(f"LaDA-Band MoA metadata keys mismatch: missing={sorted(required - set(spec))}, "
                          f"unexpected={sorted(set(spec) - required)}")
    for key, maximum in (("rank", 1024), ("num_experts", 64)):
        value = spec[key]
        if type(value) is not int or not 1 <= value <= maximum:
            raise ConfigError(f"LaDA-Band MoA {key} must be an integer in [1, {maximum}]")
    for key in ("alpha", "dropout", "router_temperature"):
        value = spec[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigError(f"LaDA-Band MoA {key} must be a finite number")
    if spec["alpha"] <= 0 or not 0 <= spec["dropout"] < 1 or spec["router_temperature"] <= 0:
        raise ConfigError("LaDA-Band MoA alpha/temperature must be positive and dropout in [0, 1)")
    targets = spec["target_modules"]
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if not isinstance(targets, list) or not targets or any(type(item) is not str or item not in allowed for item in targets):
        raise ConfigError("LaDA-Band MoA target_modules must list supported projection names")
    if len(set(targets)) != len(targets):
        raise ConfigError("LaDA-Band MoA target_modules must be unique")
    layers = spec["layers"]
    if layers is not None and (not isinstance(layers, list) or not layers or
                               any(type(item) is not int or not 0 <= item < 16 for item in layers) or
                               len(set(layers)) != len(layers)):
        raise ConfigError("LaDA-Band MoA layers must be unique indices in [0, 15] or null")
    last_n = spec["last_n_layers"]
    if type(last_n) is not int or not 0 <= last_n <= 16 or (layers is not None and last_n):
        raise ConfigError("LaDA-Band MoA last_n_layers must be in [0, 16] and exclusive with layers")
    names = spec["resolved_modules"]
    if not isinstance(names, list) or not names or any(type(item) is not str or not item for item in names):
        raise ConfigError("LaDA-Band MoA metadata requires resolved module names")
    if len(set(names)) != len(names):
        raise ConfigError("LaDA-Band MoA resolved module names must be unique")
    selected_layers = len(layers) if layers is not None else last_n or 16
    if len(names) != selected_layers * len(targets):
        raise ConfigError("LaDA-Band MoA resolved module count does not match layer and target policy")
    return spec


def load_lada_band_adapter(model: Any, adapter: Path, variant: str) -> str:
    """Apply either saved adapter format to an already materialized base model."""
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        payload = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"LaDA-Band adapter metadata cannot be read: {adapter}") from exc
    fmt = payload.get("format") if isinstance(payload, dict) else None
    if fmt == MOA_ADAPTER_FORMAT:
        from arrietty.training.lada_band_moa import inject_lada_band_moa, load_moa_state_dict

        spec = _validate_moa_metadata(payload, variant)
        try:
            state = load_file(adapter / "adapter_model.safetensors")
        except (OSError, ValueError, SafetensorError) as exc:
            raise ConfigError(f"LaDA-Band MoA adapter weights cannot be read: {adapter}") from exc
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ConfigError("LaDA-Band MoA adapter contains non-finite weights")
        try:
            names = inject_lada_band_moa(
                model, rank=spec["rank"], num_experts=spec["num_experts"], alpha=spec["alpha"],
                dropout=spec["dropout"], router_temperature=spec["router_temperature"],
                target_modules=spec["target_modules"], layers=spec["layers"],
                last_n_layers=spec["last_n_layers"], expected_count=len(spec["resolved_modules"]),
            )
            if names != spec["resolved_modules"]:
                raise ConfigError("LaDA-Band MoA resolved modules differ from the saved model contract")
            load_moa_state_dict(model, state)
        except (RuntimeError, ValueError) as exc:
            raise ConfigError(f"LaDA-Band MoA adapter is incompatible with this model: {exc}") from exc
        return fmt
    if fmt != ADAPTER_FORMAT:
        raise ConfigError(f"Unsupported LaDA-Band adapter format: {fmt!r}")

    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

    peft = _validate_adapter_metadata(payload, variant)
    _inject_lora_without_optional_awq(LoraConfig(**peft), model)
    try:
        state = load_file(adapter / "adapter_model.safetensors")
    except (OSError, ValueError, SafetensorError) as exc:
        raise ConfigError(f"LaDA-Band LoRA adapter weights cannot be read: {adapter}") from exc
    lora_state = {key: value for key, value in state.items() if not key.startswith("rtd_head.")}
    rtd_state = {key[len("rtd_head."):]: value for key, value in state.items() if key.startswith("rtd_head.")}
    expected_lora = set(get_peft_model_state_dict(model))
    expected_rtd = {f"rtd_head.{key}" for key in model.rtd_head.state_dict()}
    _validate_adapter_state(state, expected_lora, expected_rtd)
    result = set_peft_model_state_dict(model, lora_state)
    _validate_adapter_load_result(result)
    model.rtd_head.load_state_dict(rtd_state, strict=True)
    return fmt


def load_predictor(config: Any, adapter: Path | None = None) -> Any:
    import torch

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    checkpoint = root / "lada_band_lm1B_total3B.ckpt"
    if not checkpoint.is_file():
        raise ConfigError(f"LaDA-Band gated checkpoint is missing: {checkpoint}")
    if not verify_lada_band_checkpoint(checkpoint):
        raise ConfigError("LaDA-Band checkpoint does not match the pinned release size/SHA-256; refusing to deserialize it")
    try:
        package = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        package = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_predictor()
    missing, unexpected = model.load_state_dict(_state_dict(package), strict=False, assign=True)
    missing = [name for name in missing if name != "lm.embed_tokens.weight"]
    if missing or unexpected:
        raise ConfigError(f"LaDA-Band checkpoint mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")
    if adapter is not None:
        load_lada_band_adapter(model, adapter, config.trainer.model_variant)
    return model


def filter_logits(logits: Any, *, top_k: int, top_p: float) -> Any:
    import torch

    filtered = logits.clone()
    if top_p < 1.0:
        sorted_logits, indices = torch.sort(filtered, descending=True, dim=-1)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        filtered.scatter_(-1, indices, sorted_logits.masked_fill(remove, -torch.inf))
    if top_k > 0:
        threshold = torch.topk(filtered, min(top_k, filtered.shape[-1]), dim=-1).values[..., -1, None]
        filtered.masked_fill_(filtered < threshold, -torch.inf)
    return filtered


def _remask_scores(confidence: Any, *, progress: float, mask_temperature: float,
                   generator: Any | None = None) -> Any:
    import torch

    uniform = torch.rand(confidence.shape, device=confidence.device, generator=generator).clamp_min_(1e-20)
    gumbel = -torch.log(-torch.log(uniform))
    mask_ratio = cosine_mask_ratio(torch.as_tensor(progress, device=confidence.device))
    return confidence.detach() + (mask_temperature * mask_ratio) * gumbel


def remask_count(ratio: float, total: int, currently_masked: int) -> int:
    if currently_masked <= 1:
        return 0
    requested = math.floor(ratio * total)
    return max(1, min(currently_masked - 1, requested))


def sample_accompaniment(model: Any, vocal_ids: Any, valid: Any, prefixes: Any | None, prefix_mask: Any | None, *,
                         steps: int = 60, top_k: int = 100, top_p: float = 0.9, temperature: float = 1.0,
                         mask_temperature: float = 10.5, generator: Any | None = None) -> Any:
    import torch

    current = torch.full_like(vocal_ids, ACC_MASK)
    prefix_len = 0 if prefixes is None else prefixes.shape[1]
    count = int(valid.sum())
    for index in range(steps):
        progress = index / steps
        next_progress = (index + 1) / steps
        next_ratio = float(cosine_mask_ratio(torch.tensor(next_progress)))
        logits = model(vocal_ids, current, valid, prefixes, prefix_mask)[:, prefix_len:]
        probabilities = torch.softmax(filter_logits(logits, top_k=top_k, top_p=top_p) / temperature, dim=-1)
        sampled = torch.multinomial(probabilities.reshape(-1, VOCAB_SIZE), 1, generator=generator).reshape_as(current)
        if index + 1 == steps:
            current = torch.where(valid, sampled, torch.full_like(sampled, ACC_PAD))
            break
        confidence = probabilities.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        score = _remask_scores(
            confidence, progress=progress, mask_temperature=mask_temperature, generator=generator,
        )
        n_unmasked = int(count * (1.0 - next_ratio))
        next_ids = torch.full_like(sampled, ACC_MASK)
        if n_unmasked:
            candidates = score.masked_fill(~valid, -torch.inf).reshape(-1).topk(n_unmasked).indices
            next_ids.reshape(-1)[candidates] = sampled.reshape(-1)[candidates]
        current = torch.where(valid, next_ids, torch.full_like(next_ids, ACC_PAD))
    return current


__all__ = ["ADAPTER_FORMAT", "EXPECTED_PARAMETERS", "LORA_PARAMETERS", "LORA_PATTERN", "build_predictor", "cosine_mask_ratio",
           "filter_logits", "inject_lora", "load_predictor", "masked_ce_rtd_loss", "sample_accompaniment",
           "official_masked_ce_loss", "sample_official_training_mask", "sample_training_mask",
           "predictor_parameter_count", "remask_count"]
