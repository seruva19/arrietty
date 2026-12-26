"""Shared reward families and policy validation without ML dependencies."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from arrietty.config_base import ConfigError


DEFAULT_REWARDS = ("dsp_loudness", "dsp_stereo", "dsp_structure")
NEURAL_REWARDS = ("audiobox", "clap", "whisper_wer", "tunejury")
AUDIOBOX_AXIS_REWARDS = ("audiobox_pq", "audiobox_pc", "audiobox_ce", "audiobox_cu", "audiobox_music")
AUDIOBOX_REWARDS = ("audiobox", *AUDIOBOX_AXIS_REWARDS)
VOCAL_REWARDS = ("dsp_f0", "dsp_clipping")
GRADED_MIR_REWARDS = ("graded_mir", "mir_deterministic", "mir_estimated")
VERIFIABLE_REWARDS = ("vocal_per", *GRADED_MIR_REWARDS)
NON_COMMERCIAL = ("songeval", "muq_mulan", "tunejury_full")

NON_COMMERCIAL_SCORER_IDS: frozenset[str] = frozenset(NON_COMMERCIAL) | {
    "openmuq",
    "muq",
    "muq_eval",
    "muq_a1",
    "musecritic",
    "songeval_full",
}
_NC_PREFIXES: tuple[str, ...] = ("songeval", "openmuq", "muq_", "musecritic")
_NC_LICENSE_TOKENS: tuple[str, ...] = (
    "cc-by-nc",
    "by-nc",
    "non-commercial",
    "noncommercial",
    "nc-sa",
    "nc-nd",
    "research-only",
    "unknown",
    "unverified",
)


def reward_family(name: str) -> str:
    if name in AUDIOBOX_REWARDS:
        return "audiobox"
    if name in GRADED_MIR_REWARDS:
        return "graded_mir"
    return "tunejury" if name == "tunejury_full" else name


def _normalize_scorer_names(scorers: Sequence[str] | Mapping[str, Any]) -> tuple[str, ...]:
    if isinstance(scorers, Mapping):
        raw = list(scorers.keys())
    elif isinstance(scorers, (list, tuple, set, frozenset)):
        raw = list(scorers)
    else:
        raise ConfigError("Scorer collection must be a sequence or mapping of scorer names")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError("Scorer names must be non-empty strings")
        cleaned.append(item.strip())
    if len(set(cleaned)) != len(cleaned):
        raise ConfigError("Scorer names must be distinct")
    return tuple(cleaned)


def is_non_commercial_scorer(
    name: str,
    *,
    callable_obj: Any = None,
    license_tag: str | None = None,
) -> bool:
    """Return True if a scorer identifier, callable attribute, or SPDX tag is non-commercial."""
    norm = str(name or "").strip().lower()
    if not norm:
        raise ConfigError("Scorer name must be non-empty")
    if norm in NON_COMMERCIAL_SCORER_IDS or any(norm.startswith(prefix) for prefix in _NC_PREFIXES):
        return True
    if callable_obj is not None:
        if bool(getattr(callable_obj, "is_non_commercial", False)):
            return True
        attr_license = getattr(callable_obj, "license_spdx", None) or getattr(callable_obj, "license", None)
        if isinstance(attr_license, str) and any(tok in attr_license.lower() for tok in _NC_LICENSE_TOKENS):
            return True
    if license_tag is not None:
        tag_norm = str(license_tag).strip().lower()
        if not tag_norm or any(tok in tag_norm for tok in _NC_LICENSE_TOKENS):
            return True
    return False


def validate_commercial_license_firewall(
    scorers: Sequence[str] | Mapping[str, Any],
    *,
    commercial_profile: bool = True,
    allow_non_commercial_rewards: bool = False,
    scorer_licenses: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Enforce commercial license hygiene on DPO reward scorers without importing torch."""
    if type(commercial_profile) is not bool:
        raise ConfigError("commercial_profile must be a boolean")
    if type(allow_non_commercial_rewards) is not bool:
        raise ConfigError("allow_non_commercial_rewards must be a boolean")
    names = _normalize_scorer_names(scorers)
    if not names:
        raise ConfigError("At least one training reward scorer is required for Iterative DPO")
    callable_map = (
        {str(k).strip(): v for k, v in scorers.items() if isinstance(k, str)}
        if isinstance(scorers, Mapping)
        else {}
    )
    license_map = (
        {str(k).strip(): v for k, v in scorer_licenses.items() if isinstance(k, str)}
        if scorer_licenses
        else {}
    )
    blocked = [
        name
        for name in names
        if is_non_commercial_scorer(
            name,
            callable_obj=callable_map.get(name),
            license_tag=license_map.get(name),
        )
    ]
    if blocked:
        joined = ", ".join(blocked)
        if commercial_profile:
            raise ConfigError(
                f"Commercial license firewall vetoed non-commercial scorer(s): {joined}. "
                "CC-BY-NC* / unverified-backbone models cannot generate preference pairs for commercial profiles."
            )
        if not allow_non_commercial_rewards:
            raise ConfigError(
                f"Non-commercial scorer(s) ({joined}) require commercial_profile=False and "
                "allow_non_commercial_rewards=True."
            )
    return names


def validate_anti_circularity(
    train_scorers: Sequence[str] | Mapping[str, Any],
    eval_scorers: Sequence[str] | Mapping[str, Any] = (),
    *,
    allow_circular_eval: bool = False,
    require_eval_scorers: bool = False,
) -> dict[str, Any]:
    """Refuse identical or family-overlapping scorer sets between training and held-out evaluation."""
    if type(allow_circular_eval) is not bool:
        raise ConfigError("allow_circular_eval must be a boolean")
    if type(require_eval_scorers) is not bool:
        raise ConfigError("require_eval_scorers must be a boolean")
    train_names = _normalize_scorer_names(train_scorers)
    if not train_names:
        raise ConfigError("train_scorers must not be empty")
    eval_names = _normalize_scorer_names(eval_scorers) if eval_scorers else ()
    if not eval_names and not isinstance(eval_scorers, (list, tuple, set, frozenset, Mapping)):
        raise ConfigError("eval_scorers must be a sequence or mapping of scorer names")
    if require_eval_scorers and not eval_names and not allow_circular_eval:
        raise ConfigError("Iterative DPO benchmark requires disjoint held-out eval_scorers")

    train_families = {reward_family(name) for name in train_names}
    eval_families = {reward_family(name) for name in eval_names}
    exact_overlap = sorted(set(train_names) & set(eval_names))
    family_overlap = sorted(train_families & eval_families)

    if (exact_overlap or family_overlap) and not allow_circular_eval:
        raise ConfigError(
            "Anti-circularity guard blocked overlapping train and held-out eval scorers "
            f"(families: {', '.join(family_overlap)}; exact: {', '.join(exact_overlap) or 'family-alias'}). "
            "Use disjoint eval_scorers or set allow_circular_eval=True explicitly."
        )
    return {
        "train_scorers": train_names,
        "eval_scorers": eval_names,
        "train_families": sorted(train_families),
        "eval_families": sorted(eval_families),
        "exact_overlap": exact_overlap,
        "family_overlap": family_overlap,
        "disjoint": not bool(family_overlap),
        "allowed_override": bool(family_overlap) and allow_circular_eval,
    }


def validate_iterative_dpo_policy_pair(
    preference_policy: Any,
    reward_policy: Any | None,
) -> dict[str, Any] | None:
    """Validate cross-policy license firewall and anti-circularity on RunConfig sections (torch-free)."""
    if preference_policy is None:
        return None
    enabled = bool(
        getattr(preference_policy, "preference_rl_enabled", False)
        or getattr(preference_policy, "iterative_dpo_enabled", False)
    )
    if not enabled or reward_policy is None:
        return None
    train_components = tuple(getattr(reward_policy, "reward_components", ()) or ())
    eval_components = tuple(getattr(reward_policy, "eval_reward_components", ()) or ())
    commercial = getattr(preference_policy, "commercial_profile", True)
    allow_nc = getattr(reward_policy, "allow_non_commercial_rewards", False)
    allow_circular = getattr(reward_policy, "allow_circular_eval", False)
    if train_components:
        validate_commercial_license_firewall(
            train_components,
            commercial_profile=commercial,
            allow_non_commercial_rewards=allow_nc,
        )
    if eval_components and commercial:
        validate_commercial_license_firewall(
            eval_components,
            commercial_profile=True,
            allow_non_commercial_rewards=allow_nc,
        )
    if getattr(preference_policy, "iterative_dpo_enabled", False) and train_components:
        return validate_anti_circularity(
            train_components,
            eval_components,
            allow_circular_eval=allow_circular,
        )
    return None


def _validate_components(section, names):
    allowed = (
        DEFAULT_REWARDS
        + NEURAL_REWARDS
        + AUDIOBOX_AXIS_REWARDS
        + VOCAL_REWARDS
        + VERIFIABLE_REWARDS
        + NON_COMMERCIAL
    )
    if not isinstance(names, (list, tuple)) or any(k not in allowed for k in names):
        raise ConfigError("Invalid reward_components")
    if set(names).intersection(NON_COMMERCIAL) and section.allow_non_commercial_rewards is not True:
        raise ConfigError("songeval, tunejury_full and muq_mulan require allow_non_commercial_rewards=True")
    if not names or len(set(names)) != len(names):
        raise ConfigError("Specify distinct active reward components")


def validate_rewards(section, active=None, *, diagnostic_mode=False):
    names = section.reward_components if active is None else active
    _validate_components(section, names)
    seconds = getattr(section, "audiobox_chunk_seconds", 30.0)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ConfigError("audiobox_chunk_seconds must be finite and non-negative")
    evaluation = getattr(section, "eval_reward_components", ())
    if evaluation or not isinstance(evaluation, (tuple, list)):
        _validate_components(section, evaluation)
    if type(getattr(section, "allow_circular_eval", False)) is not bool:
        raise ConfigError("allow_circular_eval must be a boolean")
    families = {reward_family(k) for k in names}
    if len(families) < 2 and section.unsafe_single_reward is not True and not diagnostic_mode:
        raise ConfigError("Single-reward / single-family RL blocked against reward hacking unless unsafe_single_reward=True")
