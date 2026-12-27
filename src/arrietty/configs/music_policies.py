"""Lightweight music policy contracts used by configuration and training."""

import math
import re
from dataclasses import dataclass, fields
from pathlib import Path

from arrietty.config_base import ConfigError, _coerce_path
from arrietty.configs.few_shot import FewShotPolicy
from arrietty.configs.reward_validation import (
    AUDIOBOX_AXIS_REWARDS as AUDIOBOX_AXIS_REWARDS,
    AUDIOBOX_REWARDS as AUDIOBOX_REWARDS,
    DEFAULT_REWARDS as DEFAULT_REWARDS,
    GRADED_MIR_REWARDS as GRADED_MIR_REWARDS,
    NEURAL_REWARDS as NEURAL_REWARDS,
    NON_COMMERCIAL as NON_COMMERCIAL,
    VERIFIABLE_REWARDS as VERIFIABLE_REWARDS,
    VOCAL_REWARDS as VOCAL_REWARDS,
    reward_family as reward_family,
    validate_rewards as validate_rewards,
)

SELF_FLOW_MIN_T = 1e-4
MAX_MULTILORA_SLOTS = 16
MULTILORA_MERGE_METHODS = ("linear", "slerp", "ties", "dare", "svd_orthogonal")


def _coerce_eq_pairs(raw) -> tuple[tuple[str, float], ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        import json as _json
        try:
            raw = _json.loads(raw)
        except ValueError as exc:
            raise ConfigError("block_eq_bands must be valid JSON") from exc
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ConfigError("Invalid block_eq_bands value")
    allowed = {
        "sub_structure", "structure", "harmony", "melody", "timbre", "air",
        "self_attn", "cross_attn", "mlp", "rhythm", "vocal", "high_air",
    }
    pairs: list[tuple[str, float]] = []
    for entry in items:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ConfigError("block_eq_bands entries must be (band, weight) pairs")
        key, val = entry
        if key not in allowed or type(val) not in (int, float) or not math.isfinite(val) or not 0.0 <= float(val) <= 2.0:
            raise ConfigError(f"Invalid block_eq_bands entry: {key}={val}")
        pairs.append((str(key), float(val)))
    return tuple(sorted(pairs))


@dataclass(frozen=True, slots=True)
class MultiLoraSlot:
    adapter_path: Path
    lm_scale: float = 1.0
    dit_scale: float = 1.0
    step_interval_start: float = 0.0
    step_interval_end: float = 1.0
    block_eq_bands: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if not self.adapter_path or not all(type(v) in (float, int) and math.isfinite(v) for v in (
            self.lm_scale, self.dit_scale, self.step_interval_start, self.step_interval_end
        )) or not 0 <= self.step_interval_start < self.step_interval_end <= 1:
            raise ConfigError("Invalid Multi-LoRA path, scales or interval")
        if not -2.0 <= float(self.lm_scale) <= 2.0 or not -2.0 <= float(self.dit_scale) <= 2.0:
            raise ConfigError("Multi-LoRA lm_scale and dit_scale must be within [-2.0, 2.0]")
        if self.block_eq_bands:
            normalized = _coerce_eq_pairs(self.block_eq_bands)
            object.__setattr__(self, "block_eq_bands", normalized)
        elif not isinstance(self.block_eq_bands, tuple):
            object.__setattr__(self, "block_eq_bands", ())


def chunk_geometry(section):
    rate = 48000
    width = round(section.chunk_duration_seconds * rate)
    overlap = round(section.chunk_overlap_seconds * rate)
    if width - overlap < rate:
        raise ConfigError("chunk_overlap_seconds must leave at least one second of stride")
    return width, overlap


def _is_instrumental_lyric(value: str) -> bool:
    text = str(value or "")
    if not text.strip():
        return True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


@dataclass(frozen=True, slots=True)
class MultiLoraStack:
    multilora_slots: tuple[MultiLoraSlot, ...] = ()
    multilora_merge_method: str = "linear"
    multilora_export_path: Path | None = None
    multilora_export_format: str = "arrietty"
    block_eq_bands: str = ""
    measured_eq_profile: Path | None = None

    def __post_init__(self):
        if len(self.multilora_slots) > MAX_MULTILORA_SLOTS or self.multilora_merge_method not in MULTILORA_MERGE_METHODS:
            raise ConfigError("Invalid Multi-LoRA count or merge method")
        if self.multilora_export_format not in ("arrietty", "comfyui_acestep", "kohya_lora"):
            raise ConfigError("Invalid multilora_export_format")
        if self.multilora_export_path and self.multilora_export_path.suffix.lower() != ".safetensors":
            raise ConfigError("Multi-LoRA export requires a .safetensors path")
        if self.measured_eq_profile is not None:
            prof_path = Path(self.measured_eq_profile)
            if prof_path.suffix.lower() != ".json":
                raise ConfigError("measured_eq_profile must be a .json path")
            object.__setattr__(self, "measured_eq_profile", prof_path)
        if self.block_eq_bands:
            _coerce_eq_pairs(self.block_eq_bands)

    def controller(self):
        from arrietty.training.multilora import MultiLoraController
        from arrietty.training.peft_native import MeasuredModelEqProfile

        profile = (
            MeasuredModelEqProfile.load_json(self.measured_eq_profile)
            if self.measured_eq_profile is not None
            else None
        )
        return MultiLoraController(
            self.multilora_slots,
            self.multilora_merge_method,
            block_eq_bands=self.block_eq_bands,
            measured_profile=profile,
        )


@dataclass(frozen=True, slots=True)
class RewardPolicy:
    reward_components: tuple[str, ...] = DEFAULT_REWARDS
    reward_auto_neural: bool = False
    reward_clip_value: float = 3.0
    allow_non_commercial_rewards: bool = False
    unsafe_single_reward: bool = False
    audiobox_chunk_seconds: float = 30.0
    eval_reward_components: tuple[str, ...] = ()
    allow_circular_eval: bool = False

    def __post_init__(self):
        validate_rewards(self)
        if not math.isfinite(self.reward_clip_value) or self.reward_clip_value <= 0:
            raise ConfigError("reward_clip_value must be finite and positive")

    def scorer(self, *, hooks=None):
        from arrietty.training.rewards import CompositeRewardScorer

        return CompositeRewardScorer(self, hooks=hooks)


@dataclass(frozen=True, slots=True)
class PreferencePolicy:
    preference_rl_enabled: bool = False
    preference_source: str = "hybrid"
    preference_dataset_path: Path | None = None
    reviews_dir: Path | None = None
    lm_preference_algo: str = "simpo"
    dit_preference_algo: str = "crpo"
    simpo_beta: float = 2.0
    simpo_gamma: float = 1.0
    orpo_lambda: float = 0.1
    kto_beta: float = 0.1
    crpo_beta: float = 500.0
    crpo_sft_weight: float = 0.25
    grpo_group_size: int = 4
    grpo_clip: float = 0.2
    grpo_kl_weight: float = 0.1
    iterative_dpo_enabled: bool = False
    iterative_dpo_rounds: int = 1
    iterative_dpo_candidates_per_prompt: int = 4
    iterative_dpo_min_margin: float = 0.05
    dpo_beta: float = 0.1
    kl_anchor_weight: float = 0.1
    commercial_profile: bool = True
    cache_reference_predictions: bool = True
    grpo_mode: str = "legacy_single_step"
    grpo_temporal_decay: float = 2.0
    grpo_min_temporal_weight: float = 0.1
    grpo_branch_steps: int = 4
    grpo_diversity_penalty_weight: float = 0.05
    grpo_ode_solver: str = "euler"

    def __post_init__(self):
        for flag_name in (
            "preference_rl_enabled",
            "iterative_dpo_enabled",
            "commercial_profile",
            "cache_reference_predictions",
        ):
            if type(getattr(self, flag_name)) is not bool:
                raise ConfigError(f"{flag_name} must be a boolean")
        if (self.preference_source not in ("hybrid", "reviews", "auto")
                or self.lm_preference_algo not in ("none", "dpo", "simpo", "orpo", "kto", "tkto")
                or self.dit_preference_algo not in ("none", "flow_dpo", "mr_flow_dpo", "crpo", "spo", "flow_grpo")):
            raise ConfigError("Invalid preference source or objective")
        if self.iterative_dpo_enabled and not self.preference_rl_enabled:
            raise ConfigError("iterative_dpo_enabled requires preference_rl_enabled=True")
        if self.preference_rl_enabled and self.lm_preference_algo == self.dit_preference_algo == "none":
            raise ConfigError("Select a preference objective")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (
            self.simpo_beta, self.kto_beta, self.crpo_beta, self.crpo_sft_weight, self.orpo_lambda, self.dpo_beta
        )) or type(self.simpo_gamma) not in (int, float) or not 0 <= self.simpo_gamma < math.inf:
            raise ConfigError("Invalid preference loss weights")
        if (type(self.kl_anchor_weight) not in (int, float) or not math.isfinite(self.kl_anchor_weight)
                or self.kl_anchor_weight < 0
                or type(self.iterative_dpo_min_margin) not in (int, float)
                or not math.isfinite(self.iterative_dpo_min_margin) or self.iterative_dpo_min_margin < 0):
            raise ConfigError("Invalid Iterative DPO margin or KL anchor weight")
        if (type(self.iterative_dpo_rounds) is not int or self.iterative_dpo_rounds < 1
                or type(self.iterative_dpo_candidates_per_prompt) is not int
                or self.iterative_dpo_candidates_per_prompt < 2):
            raise ConfigError("Invalid Iterative DPO round or candidate count")
        if (type(self.grpo_group_size) is not int or self.grpo_group_size < 2
                or type(self.grpo_clip) not in (int, float) or not math.isfinite(self.grpo_clip) or self.grpo_clip <= 0
                or type(self.grpo_kl_weight) not in (int, float) or not math.isfinite(self.grpo_kl_weight)
                or self.grpo_kl_weight < 0):
            raise ConfigError("Invalid Flow-GRPO hyperparameters")
        if self.grpo_mode not in ("legacy_single_step", "mix_grpo", "tempflow_grpo"):
            raise ConfigError("Invalid grpo_mode")
        if self.grpo_ode_solver not in ("euler", "midpoint"):
            raise ConfigError("Invalid grpo_ode_solver")
        if type(self.grpo_branch_steps) is not int or self.grpo_branch_steps < 1:
            raise ConfigError("grpo_branch_steps must be a positive integer")
        if (type(self.grpo_temporal_decay) not in (int, float) or not 0 < self.grpo_temporal_decay < math.inf
                or type(self.grpo_min_temporal_weight) not in (int, float) or not 0 <= self.grpo_min_temporal_weight < 1
                or type(self.grpo_diversity_penalty_weight) not in (int, float)
                or not 0 <= self.grpo_diversity_penalty_weight < math.inf):
            raise ConfigError("Invalid GRPO temporal or diversity weights")

    def dataset(self, *, scorer=None, project_root=None, require_prompt=True):
        from arrietty.training.preference_io import load_preference_dataset

        if not self.preference_rl_enabled:
            return []
        return load_preference_dataset(
            self.preference_dataset_path, reviews_dir=self.reviews_dir, project_root=project_root,
            preference_source=self.preference_source, scorer=scorer, require_prompt=require_prompt,
        )

    def objective(self, target):
        from functools import partial
        from arrietty.training import iterative_dpo, preference_losses as losses

        if not self.preference_rl_enabled:
            return None
        name = {"lm": self.lm_preference_algo, "dit": self.dit_preference_algo}[target]
        if name == "none":
            return None
        if name == "flow_grpo":
            from arrietty.training.flow_grpo import generalized_flow_grpo_step

            options = {}
            if self.grpo_mode != "legacy_single_step":
                options.update(ode_solver=self.grpo_ode_solver, diversity_penalty_weight=self.grpo_diversity_penalty_weight)
                if self.grpo_mode == "mix_grpo":
                    options.update(sde_window_size=self.grpo_branch_steps)
                else:
                    options.update(
                        branch_steps=self.grpo_branch_steps,
                        temporal_decay=self.grpo_temporal_decay,
                        min_temporal_weight=self.grpo_min_temporal_weight,
                    )
            return partial(
                generalized_flow_grpo_step,
                mode=self.grpo_mode,
                group_size=self.grpo_group_size,
                clip=self.grpo_clip,
                kl_weight=self.grpo_kl_weight,
                **options,
            )
        if name == "dpo":
            return partial(
                iterative_dpo.ar_preference_loss,
                algo="dpo",
                beta=self.dpo_beta,
                kl_anchor_weight=self.kl_anchor_weight,
            )
        if name == "simpo":
            return partial(losses.simpo_loss, beta=self.simpo_beta, gamma=self.simpo_gamma)
        if name == "orpo":
            return partial(losses.orpo_loss, lam=self.orpo_lambda)
        if name in ("kto", "tkto"):
            return partial(losses.kto_loss, beta=self.kto_beta)
        if name == "flow_dpo":
            return partial(
                iterative_dpo.flow_dpo_loss,
                beta=self.crpo_beta,
                sft_weight=self.crpo_sft_weight,
                kl_anchor_weight=self.kl_anchor_weight,
            )
        if name == "mr_flow_dpo":
            return partial(
                iterative_dpo.mr_flow_dpo_loss,
                beta=self.crpo_beta,
                sft_weight=self.crpo_sft_weight,
                kl_anchor_weight=self.kl_anchor_weight,
                min_reward_gap=self.iterative_dpo_min_margin,
                commercial_profile=self.commercial_profile,
            )
        function = losses.crpo_flow_dpo_loss if name == "crpo" else losses.spo_flow_loss
        return partial(function, beta=self.crpo_beta, sft_weight=self.crpo_sft_weight)


VOCAL_BACKENDS = {"seedvc", "yingmusic_singer", "yingmusic_singer_v1", "diffsinger", "prompt_singer"}


@dataclass(frozen=True, slots=True)
class VocalOptions:
    timestep_sampling: str = "uniform"
    timestep_mode: str = "continuous"
    num_timestep_buckets: int = 0
    min_snr_gamma: float = 0.0
    flow_shift: float = 1.0
    timestep_metrics: bool = False
    dispersive_weight: float = 0.0
    audio_loss_weight: float = 0.0
    trim_silence: bool = False
    silence_threshold_db: float = -50.0
    silence_margin_seconds: float = 0.05
    normalize_loudness: bool = False
    align_lrc: bool = False
    chunk_duration_seconds: float = 30.0
    chunk_overlap_seconds = 0
    beat_aligned_chunking = False

    def __post_init__(self):
        FlowOptions(timestep_sampling=self.timestep_sampling, timestep_mode=self.timestep_mode,
                    num_timestep_buckets=self.num_timestep_buckets, min_snr_gamma=self.min_snr_gamma,
                    flow_shift=self.flow_shift, timestep_metrics=self.timestep_metrics,
                    dispersive_weight=self.dispersive_weight)
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in (
            self.audio_loss_weight, self.silence_threshold_db, self.silence_margin_seconds, self.chunk_duration_seconds
        )) or self.audio_loss_weight < 0 or self.silence_threshold_db > 0 or self.silence_margin_seconds < 0:
            raise ConfigError("Invalid vocal loss weight or silence settings")
        chunk_geometry(self)


MUSIC_POLICIES = {"vocal_options": VocalOptions, "multilora_stack": MultiLoraStack, "reward_scorer": RewardPolicy,
                  "preference_rl": PreferencePolicy, "few_shot": FewShotPolicy}


def music_policies(payload, base_dir):
    result = {}
    for key, policy in MUSIC_POLICIES.items():
        if payload.get(key) is None:
            continue
        try:
            values = dict(payload[key])
            for spec in fields(policy):
                if spec.name not in values:
                    continue
                value = values[spec.name]
                if spec.default is None:
                    values[spec.name] = _coerce_path(value, base_dir=base_dir)
                elif isinstance(spec.default, bool) and type(value) is not bool:
                    raise ConfigError(f"{key}.{spec.name} must be a boolean")
                elif spec.name == "multilora_slots":
                    values[spec.name] = tuple(MultiLoraSlot(
                        **{**slot, "adapter_path": _coerce_path(slot["adapter_path"], base_dir=base_dir)}
                    ) for slot in value)
                elif spec.name in ("reward_components", "eval_reward_components"):
                    values[spec.name] = tuple(value)
            result[key] = policy(**values)
        except (TypeError, KeyError, AttributeError) as exc:
            raise ConfigError(f"Invalid {key} configuration") from exc
    return result

AR_BACKENDS = {"yue2", "yue", "heartlib", "mulacover", "songgeneration", "songbloom",
               "musicgen", "musicgen_style", "audiogen", "magnet"}
FLOW_BACKENDS = {"diffrhythm", "diffrhythm2", "tangoflux", "audiox", "ezaudio", "lumina_t2music"}
DIFFUSION_BACKENDS = {"audioldm", "audioldm2", "tango", "tango2", "auffusion"}
VENDOR_BRIDGES = {"acestep", "stable_audio_open", "stable_audio3"}


def preference_training(config):
    policy = getattr(config, "preference_rl", None)
    return bool(policy and policy.preference_rl_enabled and
                config.trainer.backend in FLOW_BACKENDS | DIFFUSION_BACKENDS | AR_BACKENDS)


def validate_repa_schedule_fields(mode, max_weight, stop_fraction, min_weight, grad_cos_every=0):
    if mode not in ("constant", "haste_stop", "cosine_decay"):
        raise ConfigError("Invalid REPA schedule mode")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
           for x in (max_weight, min_weight, stop_fraction)) or not 0 < stop_fraction <= 1:
        raise ConfigError("REPA requires nonnegative weights and a stop fraction in (0, 1]")
    if mode == "cosine_decay" and max_weight and min_weight > max_weight:
        raise ConfigError("REPA minimum exceeds maximum weight")
    if type(grad_cos_every) is not int or grad_cos_every < 0:
        raise ConfigError("REPA gradient interval must be a nonnegative integer")


@dataclass(slots=True, kw_only=True)
class FlowOptions:
    repa_weight: float = 0.0
    repa_schedule_mode: str = "constant"
    repa_stop_fraction: float = 0.5
    repa_min_weight: float = 0.0
    repa_grad_cos_every: int = 0
    timestep_sampling: str = "uniform"
    timestep_mode: str = "continuous"
    num_timestep_buckets: int = 0
    min_snr_gamma: float = 0.0
    flow_shift: float = 1.0
    timestep_metrics: bool = False
    dispersive_weight: float = 0.0
    contrastive_fm_weight: float = 0.0
    apg_enabled: bool = False
    midi_repa_weight: float = 0.0
    self_flow_weight: float = 0.0
    self_flow_t_gap: float = 0.15
    self_flow_loss_mode: str = "cosine"
    self_flow_allow_extra_forward: bool = False

    def __post_init__(self):
        if type(self.self_flow_t_gap) not in (int, float) or not 0 < self.self_flow_t_gap < 1 - 2 * SELF_FLOW_MIN_T:
            raise ConfigError(f"self_flow_t_gap must be in (0, {1 - 2 * SELF_FLOW_MIN_T})")
        if self.self_flow_loss_mode not in ("cosine", "mse"):
            raise ConfigError("self_flow_loss_mode must be cosine or mse")
        if type(self.self_flow_allow_extra_forward) is not bool:
            raise ConfigError("self_flow_allow_extra_forward must be boolean")
        validate_repa_schedule_fields(self.repa_schedule_mode, self.repa_weight, self.repa_stop_fraction,
                                      self.repa_min_weight, self.repa_grad_cos_every)
        if self.timestep_sampling not in ("uniform", "mode", "logit_normal"):
            raise ConfigError("Invalid timestep_sampling")
        if self.timestep_mode not in ("continuous", "discrete"):
            raise ConfigError("Invalid timestep_mode")
        if type(self.num_timestep_buckets) is not int or self.num_timestep_buckets == 1 or not 0 <= self.num_timestep_buckets <= 16:
            raise ConfigError("num_timestep_buckets must be 0 or 2 through 16")
        if type(self.timestep_metrics) is not bool or type(self.apg_enabled) is not bool:
            raise ConfigError("timestep_metrics and apg_enabled must be boolean")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in
               (self.flow_shift, self.min_snr_gamma, self.dispersive_weight, self.contrastive_fm_weight,
                self.midi_repa_weight, self.self_flow_weight)) or not self.flow_shift:
            raise ConfigError("Use a positive flow_shift and nonnegative flow loss weights")
        if self.self_flow_weight and not self.self_flow_allow_extra_forward:
            raise ConfigError("Self-Flow requires self_flow_allow_extra_forward=True")


def flow_options(data):
    return {f.name: data[f.name] for f in fields(FlowOptions) if f.name in data}


@dataclass(slots=True, kw_only=True)
class HostPreparation:
    dataset_prep_enabled: bool = False
    chunk_duration_seconds: float = 30.0
    min_chunk_seconds: float = 4.0
    target_lufs: float = -14.0
    peak_ceiling_db: float = -1.0

    # Host preprocessing uses only the dependency-free stereo pipeline.
    dataset_prep_output_dir = None
    chunk_overlap_seconds = 0.0
    beat_aligned_chunking = True
    auto_captioner = auto_lyrics = stem_cleaner = aesthetics_filter = "none"
    use_essentia_dsp = False
    phase_flip_prob = random_gain_db = 0.0
    max_silence_ratio = 0.65
    untimed_lyrics_policy = "error"

    def __post_init__(self):
        if (type(self.dataset_prep_enabled) is not bool
                or not 1 <= self.min_chunk_seconds <= self.chunk_duration_seconds <= 120
                or not -30 <= self.target_lufs <= -6 or not -6 <= self.peak_ceiling_db <= 0):
            raise ConfigError("Invalid host dataset preparation settings")


def host_options(data):
    return {f.name: data[f.name] for f in fields(HostPreparation) if f.name in data}
