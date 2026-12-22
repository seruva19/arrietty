"""LoRA+ parameter roles and optimizer diagnostics."""

import math
from collections.abc import Mapping
from typing import Literal

from arrietty.config_base import ConfigError

_ROLES = ("slow", "fast", "embedding", "gate")


def _classify_adapter_param(
    name: str, *, scope: str = "lora_ab", role_overrides: Mapping[str, str] | None = None,
) -> Literal["slow", "fast", "gate", "embedding"]:
    if scope not in ("lora_ab", "all_b_factors"):
        raise ConfigError("Invalid LoRA+ scope")
    if role_overrides and name in role_overrides:
        role = role_overrides[name]
        if role not in _ROLES:
            raise ConfigError(f"Invalid LoRA+ role for {name}")
        return role
    parts = name.split(".")
    if parts[-1] == "visit_gates":
        return "gate"
    b = "lora_B" in parts or "lora_b" in parts
    if "lora_embedding_B" in parts or (b and {"embed", "embedding", "embed_tokens", "wte", "tok_embeddings"}.intersection(parts)):
        return "embedding"
    if b or (scope == "all_b_factors" and parts[-1] in {"core", "magnitude", "kron_B", "hada_B1", "hada_B2"}):
        return "fast"
    return "slow"


def optimizer_groups(model, learning_rate, ratio, gate_ratio=1, *, scope="lora_ab", lr_embedding=None,
                     fail_if_unsupported=True, role_overrides=None):
    from arrietty.training.lora_utils import iter_trainable_parameters

    rates = [learning_rate, ratio, gate_ratio]
    if lr_embedding is not None:
        rates.append(lr_embedding)
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in rates):
        raise ConfigError("LoRA+ rates and ratios must be finite and positive")
    if not all(math.isfinite(lr) and lr > 0 for lr in (learning_rate * ratio, learning_rate * gate_ratio)):
        raise ConfigError("LoRA+ scaled learning rates must be finite and positive")
    if scope not in ("lora_ab", "all_b_factors") or type(fail_if_unsupported) is not bool:
        raise ConfigError("Invalid LoRA+ scope or fallback policy")
    if ratio == gate_ratio == 1 and lr_embedding is None:
        return list(iter_trainable_parameters(model))
    buckets = {role: [] for role in _ROLES}
    for name, param in model.named_parameters():
        if param.requires_grad:
            role = _classify_adapter_param(name, scope=scope, role_overrides=role_overrides)
            if role == "embedding" and lr_embedding is None:
                role = "fast"
            buckets[role].append(param)
    if fail_if_unsupported:
        if lr_embedding is not None and not buckets["embedding"]:
            raise ConfigError("loraplus_lr_embedding requested, but no matching embedding adapter parameters found")
        if ratio != 1 and not (buckets["fast"] or buckets["embedding"]):
            raise ConfigError("LoRA+ requires trainable fast adapter parameters")
    lrs = (learning_rate, learning_rate * ratio, lr_embedding, learning_rate * gate_ratio)
    return [dict(params=buckets[r], lr=lr, group_name=r) for r, lr in zip(_ROLES, lrs) if buckets[r]]


def summarize_optimizer_groups(groups_or_model, *, learning_rate=None, loraplus_ratio=1.0,
                               loraplus_scope="lora_ab", loraplus_lr_embedding=None):
    if hasattr(groups_or_model, "named_parameters"):
        groups = optimizer_groups(groups_or_model, learning_rate or 1, loraplus_ratio,
                                  scope=loraplus_scope, lr_embedding=loraplus_lr_embedding,
                                  fail_if_unsupported=False)
    else:
        groups = list(groups_or_model)
    if groups and not isinstance(groups[0], dict):
        groups = [dict(params=groups, lr=learning_rate)]
    info = dict(loraplus_ratio=loraplus_ratio, loraplus_scope=loraplus_scope,
                loraplus_lr_embedding=loraplus_lr_embedding, group_lrs={}, fallback_reason=None)
    for role in _ROLES:
        info[role + "_param_count"] = info[role + "_tensor_count"] = 0
    for group in groups:
        role = group.get("group_name", "slow")
        info[role + "_param_count"] += sum(p.numel() for p in group["params"])
        info[role + "_tensor_count"] += len(group["params"])
        info["group_lrs"][role] = group.get("lr", learning_rate)
    if loraplus_lr_embedding is not None and not info["embedding_tensor_count"]:
        info["fallback_reason"] = "No embedding adapters"
    elif loraplus_ratio != 1 and not (info["fast_tensor_count"] or info["embedding_tensor_count"]):
        info["fallback_reason"] = "No fast adapters"
    return info
