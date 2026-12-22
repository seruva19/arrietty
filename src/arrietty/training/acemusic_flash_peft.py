"""ACE Music placement and calibration for the native adapter library."""

import json
from dataclasses import replace

from arrietty.config_base import ConfigError
from arrietty.training import peft_native as native
from arrietty.training.peft_native import (
    _factor as _factor,
    _shapes as _shapes,
    _cayley as _cayley,
    _delta as _delta,
    validate_shapes as validate_shapes,
    merged_weight as merged_weight,
    loop_layer as loop_layer,
    _BaseProjection as _BaseProjection,
    LoRALinear as LoRALinear,
    _WeightAdapter as _WeightAdapter,
    DoRARowsLinear as DoRARowsLinear,
    LoKrLinear as LoKrLinear,
    LoHALinear as LoHALinear,
    OFTLinear as OFTLinear,
    LoRAXSLinear as LoRAXSLinear,
    ADAPTERS as ADAPTERS,
    ADAPTER_TYPES as ADAPTER_TYPES,
    ADAPTER_KEYS as ADAPTER_KEYS,
    adapter_parts as adapter_parts,
    adapter_state_dict as adapter_state_dict,
    validate_effective_update as validate_effective_update,
    adapters_disabled as adapters_disabled,
    active_gate as active_gate,
    matches_scope as matches_scope,
    optimizer_groups as optimizer_groups,
    is_nf4_quantizable_linear as is_nf4_quantizable_linear,
    FP8ScaledLinear as FP8ScaledLinear,
    bitsandbytes as bitsandbytes,
    _NF4Linear as _NF4Linear,
    offload_encoders as offload_encoders,
    activation_context as activation_context,
    optimizer_step as optimizer_step,
    MuonOptimizer as MuonOptimizer,
    CAMEOptimizer as CAMEOptimizer,
    ProdigyOptimizer as ProdigyOptimizer,
)


def _policy(model, section):
    if (section.training_target != "dit" and not hasattr(model, "transformer")
            and not hasattr(model, "blocks") and section.b_lora_preset != "full"):
        return replace(section, b_lora_preset="full")
    return section


def selected_layers(model, section, targets):
    return native.selected_layers(model, _policy(model, section), targets)


def apply_adapters(model, lora, section, targets, rank_map=None):
    return native.apply_adapters(model, lora, _policy(model, section), targets, rank_map)


apply_peft_adapters = apply_adapters


def quantize_frozen(model, mode, device):
    return native.quantize_frozen(model, mode, device, bnb_loader=bitsandbytes, nf4_layer=_NF4Linear)


def swap_requested(config):
    return config.acemusic_flash.block_swap or native.swap_requested(config)


def place_model(model, tower, config, device, log_event):
    return native.place_model(model, tower, config, device, log_event, force_swap=config.acemusic_flash.block_swap)


def compute_fisher_rank_map(model, batches_iter, *, base_rank, min_rank, max_rank, target_modules,
                            loss_fn=None, fisher_sensitivity_batches=None, section=None, output_path=None):
    return native.compute_fisher_rank_map(
        model, batches_iter, base_rank=base_rank, min_rank=min_rank, max_rank=max_rank, target_modules=target_modules,
        loss_fn=loss_fn, fisher_sensitivity_batches=fisher_sensitivity_batches,
        section=_policy(model, section) if section else None, output_path=output_path,
    )


def training_ranks(model, config, targets, batches, loss_fn, run_dir, target):
    from arrietty.training import acemusic_flash as flash

    section = config.acemusic_flash
    saved = None
    if config.trainer.resume_from:
        saved = flash.load_acemusic_flash_adapter_metadata(config.trainer.resume_from).get("rank_map")
    if getattr(config.lora, "fisher_ppx_enabled", False) and config.lora.fisher_rank_map:
        if saved is not None and saved != config.lora.fisher_rank_map:
            raise ConfigError("Resume Fisher rank map mismatch")
        return config.lora.fisher_rank_map
    if section.fisher_rank_map:
        try:
            ranks = json.loads(section.fisher_rank_map.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError("Cannot load Fisher rank map") from exc
        if not isinstance(ranks, dict) or not ranks:
            raise ConfigError("Invalid Fisher rank map")
        ranks = ranks.get(target, ranks)
        if saved is not None and ranks != saved:
            raise ConfigError("Resume Fisher rank map mismatch")
        return ranks
    if saved is not None:
        return saved
    if section.fisher_sensitivity_batches:
        rank = config.lora.rank
        directory = run_dir / target if section.training_target == "both" else run_dir
        return compute_fisher_rank_map(
            model, batches, base_rank=rank, min_rank=max(1, rank // 2), max_rank=2 * rank,
            target_modules=targets, section=section, loss_fn=loss_fn,
            fisher_sensitivity_batches=section.fisher_sensitivity_batches, output_path=directory / "fisher_map.json",
        )
