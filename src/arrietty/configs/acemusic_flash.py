from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


from arrietty.configs.music_policies import (
    DEFAULT_REWARDS, NEURAL_REWARDS as NEURAL_REWARDS, NON_COMMERCIAL as NON_COMMERCIAL,
    MultiLoraSlot as MultiLoraSlot, chunk_geometry, validate_rewards,
)


ACEMUSIC_FLASH_TRAINING_TARGETS = ("dit", "lm", "both")
ACEMUSIC_FLASH_DIT_TIMESTEP_SAMPLINGS = ("logit_normal", "uniform")
ACEMUSIC_FLASH_VARIANTS = (
    "acemusic_flash_bf16",
    "acemusic_flash_fp8",
    "acemusic_flash_int8",
    "acemusic_flash_int4",
)
ACEMUSIC_FLASH_LM_BACKENDS = ("transformers", "nanovllm", "vllm")
# The released FP8 checkpoint needs vLLM's compressed-tensors kernels. The
# integer weight-only checkpoints also run in acemusic's dependency-light
# captured-graph runtime; stock Transformers is the BF16 baseline only.
ACEMUSIC_FLASH_DEFAULT_LM_BACKENDS = {
    "acemusic_flash_bf16": "transformers",
    "acemusic_flash_fp8": "vllm",
    "acemusic_flash_int8": "nanovllm",
    "acemusic_flash_int4": "nanovllm",
}


DEFAULT_EXCLUSIONS = (
    "timestep_embed", "time_embed", "t_embed", "norm", "final_proj", "embed_tokens", "lm_head",
)


def _option(default, section, label, *, choices=None, minimum=None, maximum=None, step=None, help=None):
    """Keep the Studio controls and YAML validation on the same schema."""
    info = {"section": section, "label": label, "options": choices, "min": minimum, "max": maximum,
            "step": step, "help": help}
    return field(default=default, metadata={k: v for k, v in info.items() if v is not None})


@dataclass(slots=True)
class AceMusicFlashConfig:
    lm_dir: Path | None = None
    dit_dir: Path | None = None
    decoder_dir: Path | None = None
    drafter_dir: Path | None = None
    lm_backend: str = "transformers"
    staged: bool = True
    whole_song: bool = False
    dit_steps: int = 15
    cfg_scale: float = 1.0
    abc_mode: bool = False
    score_path: Path | None = None
    caption_column: str = "caption"
    lyrics_column: str = "lyrics"
    max_seq_length: int = 512
    training_target: str = "lm"
    spec_encoder_path: Path | None = None
    use_closed_loop_encoder: bool = True
    audio_tokenizer_path: Path | None = None
    allow_non_commercial_tokenizer_download: bool = False
    music_tokens_column: str = "music_tokens_path"
    dit_timestep_sampling: str = "logit_normal"
    dit_continuation_prob: float = 0.0
    dit_max_audio_frames: int = 750
    dit_cache_dir: Path | None = None
    dit_adapter_path: Path | None = None
    lm_use_loop: bool = True
    lm_mask_prompt_loss: bool = True

    _targets_explicit: bool = field(default=True, repr=False, compare=False)
    _lm_backend_explicit: bool = field(default=True, repr=False, compare=False)
    _source_manifest: Path | None = field(default=None, repr=False, compare=False)
    _native_render: bool = field(default=False, repr=False, compare=False)
    _project_root: Path | None = field(default=None, repr=False, compare=False)
    _peft_explicit: bool = field(default=False, init=False, repr=False, compare=False)
    adapter_type: str = _option("lora", "Adapter", "Adapter type",
                                choices=["lora", "dora_rows", "lokr", "loha", "oft", "lora_xs"])
    use_rslora: bool = _option(False, "Adapter", "Rank-stabilized scaling")
    lora_plus_scope: str = _option("lora_ab", "Adapter", "LoRA+ scope", choices=["lora_ab", "all_b_factors"])
    lora_plus_lr_embedding: float = _option(0.0, "Adapter", "LoRA+ embedding learning rate", minimum=0)
    lora_plus_fail_if_unsupported: bool = _option(True, "Adapter", "Require LoRA+ support")
    lora_plus_lr_ratio: float = _option(1.0, "Adapter", "LoRA+ learning rate ratio", minimum=0, step=0.1,
                                       help="Positive multiplier for output factors, cores and magnitudes.")
    init_mode: str = _option("default", "Adapter", "Initialization", choices=["default", "pissa"])
    lokr_dora: bool = _option(False, "Adapter", "LoKr row magnitudes")
    attention_scope: str = _option("both", "Targeting", "Attention scope", choices=["both", "self", "cross"])
    exclude_patterns: tuple[str, ...] = _option(DEFAULT_EXCLUSIONS, "Targeting", "Excluded module names",
                                                help="Comma-separated substrings or glob patterns. Empty allows all.")
    quantize_base: str = _option("none", "Memory", "Frozen weights", choices=["none", "nf4_dynamic", "fp8_scaled"])
    two_pass_offload: bool = _option(False, "Memory", "Offload encoders before training")
    use_liger_flce: bool = _option(False, "Memory", "Liger fused LM cross entropy")
    optimizer_type: str = _option("inherit", "Memory", "Adapter optimizer", choices=["inherit", "adamw", "paged_adamw_8bit", "muon", "prodigy", "came"])
    block_swap: bool = _option(False, "Memory", "Swap transformer blocks to CPU")
    cpu_activation_offload: bool = _option(False, "Memory", "Offload saved activations")
    flow_shift: float = _option(1.0, "Flow matching", "Flow shift", minimum=1, maximum=6, step=0.1)
    timestep_mode: str = _option("continuous", "Flow matching", "Timestep mode", choices=["continuous", "discrete"])
    num_timestep_buckets: int = _option(0, "Flow matching", "Timestep buckets", minimum=0, maximum=16,
                                        help="Use 0 to disable or 2 to 16 strata.")
    input_perturbation: float = _option(0.0, "Flow matching", "Input perturbation", minimum=0, maximum=0.05, step=0.001)
    mask_trailing_silence: bool = _option(False, "Flow matching", "Ignore trailing digital silence")
    duration_bucketing: bool = _option(False, "Flow matching", "Group songs by duration")
    dispersive_weight: float = _option(0.0, "Flow matching", "Dispersive loss weight", minimum=0, step=0.01)
    dop_weight: float = _option(0.0, "Preservation", "Output preservation weight", minimum=0, step=0.01)
    anchor_alpha: float = _option(0.0, "Preservation", "Base target mixture", minimum=0, maximum=1, step=0.01)
    min_snr_gamma: float = _option(0.0, "Flow matching", "Min-SNR gamma", minimum=0, step=0.1,
                                   help="Positive values require uniform timestep sampling.")
    drop_desc_p: float = _option(0.0, "Condition dropout", "Description probability", minimum=0, maximum=1, step=0.01)
    drop_other_p: float = _option(0.0, "Condition dropout", "Lyrics probability", minimum=0, maximum=1, step=0.01)
    audio_prompt_dropout: float = _option(0.0, "Condition dropout", "Audio prompt probability", minimum=0,
                                          maximum=1, step=0.01)
    edm2_ema_sigma: float = _option(0.0, "Checkpoints", "Power EMA relative sigma", minimum=0, maximum=1 / math.sqrt(12), step=0.01)
    z_loss_weight: float = _option(0.0, "Language model", "Z-loss weight", minimum=0, step=0.0001)
    label_smoothing: float = _option(0.0, "Language model", "Label smoothing", minimum=0, maximum=0.2, step=0.01)
    padding_free: bool = _option(False, "Language model", "Pack unpadded sequences")
    sample_every_n_steps: int = _option(0, "Checkpoints", "Preview interval in steps", minimum=0)


    loop_pass_aware: bool = _option(False, "Language model", "Learn loop visit gates")
    loop_pass_lr_ratio: float = _option(1.0, "Language model", "Visit gate LR multiplier", minimum=0)
    loop_residual_scaling: bool = _option(False, "Language model", "Scale loop residuals")
    b_lora_preset: str = _option("full", "Targeting", "B-LoRA preset", choices=["full", "style", "timbre"])
    target_modules_preset: str = _option(
        "auto", "Targeting", "DiT target modules", choices=["auto", "explicit"],
        help="Auto expands the standard four attention projections to the full DiT set for legacy runs. "
             "Explicit uses the LoRA target list as written. Style and timbre respect supplied lists.",
    )
    fisher_rank_map: Path | None = _option(None, "Targeting", "Fisher rank map")
    fisher_sensitivity_batches: int = _option(0, "Targeting", "Fisher calibration batches", minimum=0)
    contrastive_fm_weight: float = _option(0.0, "Flow matching", "Contrastive flow weight", minimum=0)
    stereo_mrstft_weight: float = _option(
        0.0, "Flow matching", "Stereo MR-STFT weight", minimum=0,
        help="Requires decoder_dir or a custom decoder. The frozen decoder converts up to 48 valid frames "
             "to 48 kHz stereo for left/right and mid/side spectral loss.",
    )
    stereo_mrstft_t_max: float = _option(0.35, "Flow matching", "Spectral loss time limit", minimum=0, maximum=1)
    ag_repa_schedule: str = _option("constant", "Alignment", "AG-REPA schedule",
                                    choices=["constant", "haste_stop", "cosine_decay"])
    ag_repa_stop_fraction: float = _option(0.5, "Alignment", "AG-REPA stop fraction", minimum=0, maximum=1)
    ag_repa_min_weight: float = _option(0.0, "Alignment", "AG-REPA minimum weight", minimum=0)
    ag_repa_grad_cos_every: int = _option(0, "Alignment", "AG-REPA gradient cosine interval", minimum=0, step=1)
    ag_repa_weight: float = _option(0.0, "Alignment", "AG-REPA weight", minimum=0)
    ag_repa_teacher: str = _option("none", "Alignment", "Feature teacher", choices=["none", "mert", "whisper", "muq"])
    allow_non_commercial_teachers: bool = _option(False, "Alignment", "Allow non-commercial teachers")
    use_timing_context: bool = _option(False, "Flow matching", "Include timing metadata")
    temporal_perturbation_p: float = _option(0.0, "Flow matching", "Frame perturbation probability", minimum=0, maximum=1)
    sampler_solver: str = _option("ab3", "Sampler", "Flow solver", choices=["ab3", "euler", "midpoint", "heun", "dpmpp_2m", "sde"])
    sampler_flow_shift: float = _option(1.0, "Sampler", "Schedule shift", minimum=0)
    apg_enabled: bool = _option(False, "Sampler", "Adaptive projected guidance")
    apg_momentum: float = _option(-0.5, "Sampler", "APG momentum", minimum=-1, maximum=1)
    apg_norm_threshold: float = _option(2.5, "Sampler", "APG norm threshold", minimum=0)
    apg_eta: float = _option(0.0, "Sampler", "APG parallel scale", minimum=0, maximum=1)
    guidance_interval_start: float = _option(0.0, "Sampler", "Guidance start", minimum=0, maximum=1)
    guidance_interval_end: float = _option(1.0, "Sampler", "Guidance end", minimum=0, maximum=1)
    lora_skip_early_steps: int = _option(0, "Sampler", "Skip initial adapter steps", minimum=0)
    lm_temperature: float = _option(1.0, "Decoding", "Music temperature", minimum=0.05, maximum=2)
    lm_min_p: float = _option(0.0, "Decoding", "Minimum probability ratio", minimum=0, maximum=1)
    lm_typical_p: float = _option(1.0, "Decoding", "Typical probability mass", minimum=0, maximum=1)
    lm_repetition_penalty: float = _option(1.2, "Decoding", "Music repetition penalty", minimum=1, maximum=2,
                                            help="The music stage defaults to 1.2. Set 1.0 to disable the penalty.")
    use_drafter_dspark: bool = _option(True, "Decoding", "Enable DSpark where supported")
    runtime_backend: str = _option("auto", "Decoding", "Runtime", choices=["auto", "pytorch", "nanovllm", "vllm", "audio_cpp_gguf"])
    multilora_slots: tuple[MultiLoraSlot, ...] = ()
    multilora_merge_method: str = _option("linear", "Composition", "Merge method", choices=["linear", "slerp", "ties", "dare", "svd_orthogonal"])
    multilora_export_path: Path | None = _option(None, "Composition", "Export safetensors")

    edit_mode: str = _option("none", "Editing", "Edit mode", choices=["none", "retake_extend", "repaint", "cover"])
    source_audio_path: Path | None = _option(None, "Editing", "Source audio path",
                                             help="Editing requires a local AceSpecEncoderV2 checkpoint.")
    extend_at_seconds: float = _option(0.0, "Editing", "Extend at (seconds)", minimum=0)
    extend_duration_seconds: float = _option(15.0, "Editing", "Extension duration (seconds)", minimum=0, maximum=120)
    context_window_seconds: float = _option(30.72, "Editing", "Context window seconds", minimum=0, maximum=60)
    crossfade_seconds: float = _option(0.5, "Editing", "Crossfade seconds", minimum=0, maximum=5)
    repaint_start_seconds: float = _option(0.0, "Editing", "Repaint start seconds", minimum=0)
    repaint_end_seconds: float = _option(0.0, "Editing", "Repaint end seconds", minimum=0)
    cover_strength: float = _option(0.6, "Editing", "Cover strength", minimum=0, maximum=1)
    blueprint_yaml: str = _option("", "Editing", "Blueprint YAML or ABC",
                                  help="Enter an inline score or ordered sections, or select a blueprint file below.")
    blueprint_path: Path | None = _option(None, "Editing", "Blueprint path")
    dataset_prep_enabled: bool = _option(False, "Dataset preparation", "Prepare dataset")
    dataset_prep_input_dir: Path | None = _option(None, "Dataset preparation", "Raw audio directory")
    dataset_prep_output_dir: Path | None = _option(None, "Dataset preparation", "Prepared dataset directory")
    stem_cleaner: str = _option("none", "Dataset preparation", "Stem cleaner", choices=["none", "demucs", "bs_roformer"],
        help="Install a local Python adapter bs_roformer.clean(audio) with local weights. "
             "Input is a CPU float32 stereo tensor [2, samples] at 48 kHz. Return a matching stereo tensor. "
             "Set MODEL_ID on the module when changing weights.")
    auto_lyrics: str = _option("none", "Dataset preparation", "Auto lyrics", choices=["none", "faster_whisper", "laion_music_whisper"],
        help="Install a local Python adapter laion_music_whisper.transcribe(audio) with local weights. "
             "Input is a CPU float32 stereo tensor [2, samples] at 48 kHz. Return lyrics as text. "
             "Set MODEL_ID on the module when changing weights.")
    untimed_lyrics_policy: str = _option("error", "Dataset preparation", "Untimed lyrics policy",
        choices=["error", "omit", "duplicate"],
        help="For split vocal tracks without timestamps or auto lyrics, error stops preparation, "
             "omit conditions chunks as instrumental, and duplicate repeats the full lyrics on each chunk.")
    auto_captioner: str = _option("none", "Dataset preparation", "Auto captioner", choices=["none", "dsp", "qwen2_audio"],
        help="Install a local Python adapter qwen2_audio.caption(audio) with local weights. "
             "Input is a CPU float32 stereo tensor [2, samples] at 48 kHz. Return a caption as text. "
             "Set MODEL_ID on the module when changing weights.")
    target_lufs: float = _option(-14.0, "Dataset preparation", "Target LUFS", minimum=-30, maximum=-6)
    peak_ceiling_db: float = _option(-1.0, "Dataset preparation", "Peak ceiling dB", minimum=-6, maximum=0)
    max_silence_ratio: float = _option(0.65, "Dataset preparation", "Max silence ratio", minimum=0, maximum=1)
    min_chunk_seconds: float = _option(4.0, "Dataset preparation", "Min chunk seconds", minimum=1)
    chunk_duration_seconds: float = _option(30.72, "Dataset preparation", "Chunk duration seconds", minimum=4, maximum=120)
    chunk_overlap_seconds: float = _option(0.0, "Dataset preparation", "Chunk overlap seconds", minimum=0)
    beat_aligned_chunking: bool = _option(True, "Dataset preparation", "Beat aligned chunking")
    phase_flip_prob: float = _option(0.5, "Dataset preparation", "Polarity inversion probability", minimum=0, maximum=1)
    random_gain_db: float = _option(0.0, "Dataset preparation", "Random gain dB", minimum=0, maximum=6)
    aesthetics_filter: str = _option("dsp", "Dataset preparation", "Aesthetics filter", choices=["dsp", "none", "audiobox"])
    min_aesthetics_score: float = _option(0.0, "Dataset preparation", "Min aesthetics score", minimum=0, maximum=10)
    use_essentia_dsp: bool = _option(False, "Dataset preparation", "Use Essentia DSP")
    allow_agpl_plugins: bool = _option(False, "Dataset preparation", "Allow AGPL plugins",
                                       help="Enable only if you accept the AGPL terms for Essentia.")

    preference_rl_enabled: bool = _option(False, "Preferences", "Enable preference training")
    preference_source: str = _option("hybrid", "Preferences", "Preference source", choices=["auto", "reviews", "hybrid"])
    preference_dataset_path: Path | None = _option(None, "Preferences", "Preference JSONL path")
    reviews_dir: Path | None = _option(None, "Preferences", "Studio review directory")
    lm_preference_algo: str = _option("simpo", "Preferences", "LM preference loss", choices=["none", "dpo", "simpo", "orpo", "kto", "tkto"])
    dit_preference_algo: str = _option("crpo", "Preferences", "DiT preference loss", choices=["none", "flow_dpo", "mr_flow_dpo", "crpo", "spo", "flow_grpo"])
    simpo_beta: float = _option(2.0, "Preferences", "SimPO beta", minimum=1e-8)
    simpo_gamma: float = _option(1.0, "Preferences", "SimPO margin", minimum=0)
    orpo_lambda: float = _option(0.1, "Preferences", "ORPO weight", minimum=0)
    kto_beta: float = _option(0.1, "Preferences", "KTO beta", minimum=1e-8)
    crpo_beta: float = _option(500.0, "Preferences", "Flow preference beta", minimum=1e-8)
    crpo_sft_weight: float = _option(0.25, "Preferences", "Chosen flow matching weight", minimum=1e-8)
    dpo_beta: float = _option(0.1, "Preferences", "DPO beta", minimum=1e-8)
    kl_anchor_weight: float = _option(0.1, "Preferences", "KL anchor weight", minimum=0)
    iterative_dpo_enabled: bool = _option(False, "Preferences", "Enable Iterative DPO")
    iterative_dpo_rounds: int = _option(1, "Preferences", "Iterative DPO rounds", minimum=1)
    iterative_dpo_candidates_per_prompt: int = _option(4, "Preferences", "Iterative DPO candidates per prompt", minimum=2)
    iterative_dpo_min_margin: float = _option(0.05, "Preferences", "Iterative DPO minimum margin", minimum=0)
    commercial_profile: bool = _option(True, "Preferences", "Commercial license firewall")
    cache_reference_predictions: bool = _option(True, "Preferences", "Cache reference predictions")
    human_pair_weight: float = _option(2.0, "Preferences", "Human pair weight", minimum=1e-8)
    preference_min_margin: float = _option(0.05, "Preferences", "Minimum reward gap", minimum=0)
    auto_candidates_per_prompt: int = _option(4, "Preferences", "Candidates per prompt", minimum=2)
    flow_grpo_group_size: int = _option(4, "Preferences", "Flow GRPO group size", minimum=2)
    flow_grpo_max_seconds: float = _option(15.0, "Preferences", "Flow GRPO maximum seconds", minimum=0.08, maximum=15)
    reward_auto_neural: bool = _option(False, "Preferences", "Automatically load installed commercial scorers")
    reward_clip_value: float = _option(3.0, "Preferences", "Normalized reward clip", minimum=1e-8)
    allow_non_commercial_rewards: bool = _option(False, "Preferences", "Allow non-commercial rewards")
    unsafe_single_reward: bool = _option(False, "Preferences", "Allow single reward (risk of reward hacking)")
    audiobox_chunk_seconds: float = _option(30.0, "Preferences", "Audiobox chunk seconds (0 disables)", minimum=0)
    eval_reward_components: tuple[str, ...] = _option((), "Preferences", "Evaluation rewards (comma-separated)")
    allow_circular_eval: bool = _option(False, "Preferences", "Allow circular evaluation")
    reward_components: tuple[str, ...] = _option(DEFAULT_REWARDS, "Preferences", "Reward components",
        help="Comma-separated DSP, audiobox, clap or whisper_wer scores. songeval and muq_mulan require non-commercial opt-in.")

    grpo_mode: str = "legacy_single_step"

    @property
    def peft_enabled(self):
        return self._peft_explicit or self.has_peft_overrides

    @property
    def has_peft_overrides(self):
        return any(getattr(self, name) != spec.default for name, spec in PEFT_FIELDS.items())

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "AceMusicFlashConfig":
        data = payload or {}
        frames = data.get("dit_max_audio_frames", 750)
        if isinstance(frames, float) and frames.is_integer():
            frames = int(frames)
        if isinstance(frames, bool) or not isinstance(frames, int):
            raise ConfigError("acemusic_flash.dit_max_audio_frames must be an integer")
        try:
            probability = float(data.get("dit_continuation_prob", 0.0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConfigError("acemusic_flash.dit_continuation_prob must be numeric") from exc

        steps = data.get("dit_steps", 15)
        if isinstance(steps, float) and steps.is_integer():
            steps = int(steps)
        if type(steps) is not int:
            raise ConfigError("acemusic_flash.dit_steps must be an integer from 1 to 100")

        def flag(name: str, default: bool = True) -> bool:
            value = data.get(name, default)
            if not isinstance(value, bool):
                raise ConfigError(f"acemusic_flash.{name} must be a boolean")
            return value

        options = {key: data[key] for key in PEFT_FIELDS if key in data}
        if isinstance(options.get("exclude_patterns"), list):
            options["exclude_patterns"] = tuple(options["exclude_patterns"])
        inference = {key: data[key] for key in (INFERENCE_FIELDS | EDIT_FIELDS | PREP_FIELDS | PREFERENCE_FIELDS) if key in data}
        for key in ("reward_components", "eval_reward_components"):
            if isinstance(inference.get(key), list):
                inference[key] = tuple(inference[key])
        for opts in (options, inference):
            for name in opts:
                if OPTIONS[name].default is None:
                    opts[name] = _coerce_path(opts[name], base_dir=base_dir)
        try:
            slots = tuple(MultiLoraSlot(**{**item, "adapter_path": _coerce_path(item["adapter_path"], base_dir=base_dir)})
                          for item in data.get("multilora_slots", ()))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ConfigError("Invalid acemusic_flash.multilora_slots") from exc
        section = cls(
            _project_root=base_dir.resolve(),
            _lm_backend_explicit="lm_backend" in data,
            multilora_slots=slots, **inference,
            **options,
            training_target=data.get("training_target", "lm"),
            grpo_mode=data.get("grpo_mode", "legacy_single_step"),
            spec_encoder_path=_coerce_path(data.get("spec_encoder_path"), base_dir=base_dir),
            use_closed_loop_encoder=flag("use_closed_loop_encoder"),
            audio_tokenizer_path=_coerce_path(data.get("audio_tokenizer_path"), base_dir=base_dir),
            allow_non_commercial_tokenizer_download=flag("allow_non_commercial_tokenizer_download", False),
            music_tokens_column=data.get("music_tokens_column", "music_tokens_path"),
            dit_timestep_sampling=data.get("dit_timestep_sampling", "logit_normal"),
            dit_continuation_prob=probability,
            dit_max_audio_frames=frames,
            dit_cache_dir=_coerce_path(data.get("dit_cache_dir"), base_dir=base_dir),
            dit_adapter_path=_coerce_path(data.get("dit_adapter_path"), base_dir=base_dir),
            lm_use_loop=flag("lm_use_loop"),
            lm_mask_prompt_loss=flag("lm_mask_prompt_loss"),
            lm_dir=_coerce_path(data.get("lm_dir"), base_dir=base_dir),
            dit_dir=_coerce_path(data.get("dit_dir"), base_dir=base_dir),
            decoder_dir=_coerce_path(data.get("decoder_dir"), base_dir=base_dir),
            drafter_dir=_coerce_path(data.get("drafter_dir"), base_dir=base_dir),
            lm_backend=str(data.get("lm_backend", "transformers") or "transformers"),
            staged=flag("staged", True),
            whole_song=flag("whole_song", False),
            dit_steps=steps,
            cfg_scale=float(data.get("cfg_scale", 1.0)),
            abc_mode=flag("abc_mode", False),
            score_path=_coerce_path(data.get("score_path"), base_dir=base_dir),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            max_seq_length=int(data.get("max_seq_length", 512)),
        )

        section._peft_explicit = bool(options) and options != {"optimizer_type": "inherit"}
        _validate_options(section)
        return section


OPTIONS = {f.name: f for f in fields(AceMusicFlashConfig) if f.metadata}
INFERENCE_FIELDS = {k: f for k, f in OPTIONS.items() if f.metadata["section"] in ("Sampler", "Decoding", "Composition")}
EDIT_FIELDS = {k: f for k, f in OPTIONS.items() if f.metadata["section"] == "Editing"}
PREP_FIELDS = {k: f for k, f in OPTIONS.items() if f.metadata["section"] == "Dataset preparation"}
PREFERENCE_FIELDS = {k: f for k, f in OPTIONS.items() if f.metadata["section"] == "Preferences"}
PEFT_FIELDS = {k: f for k, f in OPTIONS.items() if k not in (INFERENCE_FIELDS | EDIT_FIELDS | PREP_FIELDS | PREFERENCE_FIELDS)}
OPTIONAL_FIELDS = list(OPTIONS)[list(OPTIONS).index("loop_pass_aware"):]


def _validate_options(section, preference_rl=None):
    from arrietty.configs.music_policies import validate_repa_schedule_fields

    if section.grpo_mode not in ("legacy_single_step", "mix_grpo", "tempflow_grpo"):
        raise ConfigError("Invalid acemusic_flash.grpo_mode")
    if (section.preference_rl_enabled and section.training_target in ("dit", "both")
            and section.dit_preference_algo == "flow_grpo"
            and "tempflow_grpo" in (section.grpo_mode, getattr(preference_rl, "grpo_mode", "legacy_single_step"))):
        raise ConfigError("ACEMusic Flash does not support tempflow_grpo")
    validate_repa_schedule_fields(section.ag_repa_schedule, section.ag_repa_weight, section.ag_repa_stop_fraction,
                                  section.ag_repa_min_weight, section.ag_repa_grad_cos_every)
    for name, spec in OPTIONS.items():
        value = getattr(section, name)
        info = spec.metadata
        if name in ("exclude_patterns", "reward_components", "eval_reward_components"):
            valid = isinstance(value, (tuple, list)) and all(isinstance(p, str) and p.strip() for p in value)
        elif name == "blueprint_yaml":
            valid = isinstance(value, str)
        elif spec.default is None:
            valid = value is None or isinstance(value, Path)
        elif "options" in info:
            valid = value in info["options"]
        elif isinstance(spec.default, bool):
            valid = type(value) is bool
        else:
            valid = type(value) in ((int,) if isinstance(spec.default, int) else (int, float))
            valid = valid and math.isfinite(value) and info["min"] <= value <= info.get("max", math.inf)
        if not valid:
            raise ConfigError(f"Invalid acemusic_flash.{name} value")
    for name in ("extend_duration_seconds", "context_window_seconds", "cover_strength"):
        if getattr(section, name) <= 0:
            raise ConfigError(f"acemusic_flash.{name} must be positive")
    validate_rewards(section)
    if section.iterative_dpo_enabled and not section.preference_rl_enabled:
        raise ConfigError("acemusic_flash.iterative_dpo_enabled requires preference_rl_enabled=True")
    if section.preference_rl_enabled:
        from arrietty.training.iterative_dpo import validate_iterative_dpo_policy_pair

        validate_iterative_dpo_policy_pair(section, section)
        if section.dataset_prep_enabled and (section.preference_dataset_path or section.reviews_dir):
            raise ConfigError(
                "dataset_prep_enabled cannot be combined with preference_dataset_path or reviews_dir. "
                "Prepare audio separately and reference the prepared clips in the preference records."
            )
        for name in (
            "stereo_mrstft_weight", "ag_repa_weight", "dispersive_weight", "contrastive_fm_weight",
            "label_smoothing", "z_loss_weight", "dop_weight", "dit_continuation_prob", "min_snr_gamma",
        ):
            if getattr(section, name) != 0:
                raise ConfigError(f"acemusic_flash.{name} must be zero for preference training")
        if section.training_target in ("dit", "both") and section.dit_preference_algo == "flow_grpo" and section.dit_steps < 2:
            raise ConfigError("Flow GRPO requires at least two DiT steps")
        if not any(section.training_target in (target, "both") and algo != "none"
                   for target, algo in (("lm", section.lm_preference_algo), ("dit", section.dit_preference_algo))):
            raise ConfigError("Enable a preference algorithm for the training target")
    chunk_geometry(section)
    if section.use_essentia_dsp and not section.allow_agpl_plugins:
        raise ConfigError("Essentia requires allow_agpl_plugins=True (AGPL)")
    if section.edit_mode != "none" and section.source_audio_path is None:
        raise ConfigError("Editing requires source_audio_path")
    if section.edit_mode == "retake_extend" and section.extend_at_seconds <= 0:
        raise ConfigError("extend_at_seconds must be positive for extension")
    if section.edit_mode == "repaint" and section.repaint_start_seconds >= section.repaint_end_seconds:
        raise ConfigError("repaint_start_seconds must precede repaint_end_seconds")
    if section.blueprint_path and section.blueprint_yaml.strip():
        raise ConfigError("Choose either blueprint_yaml or blueprint_path")
    if section.multilora_export_path and section.multilora_export_path.suffix.lower() != ".safetensors":
        raise ConfigError("multilora_export_path must end in .safetensors")
    if section.ag_repa_teacher == "muq" and not section.allow_non_commercial_teachers:
        raise ConfigError("MuQ requires allow_non_commercial_teachers=True")
    if section.fisher_sensitivity_batches and section.adapter_type not in ("lora", "dora_rows", "loha"):
        raise ConfigError("Fisher parameter allocation requires linear rank costs (lora, dora_rows or loha)")
    if section.ag_repa_weight and section.ag_repa_teacher == "none":
        raise ConfigError("Select an ag_repa_teacher for AG-REPA")
    for key in ("loop_pass_lr_ratio", "sampler_flow_shift", "lm_typical_p"):
        if getattr(section, key) <= 0:
            raise ConfigError(f"acemusic_flash.{key} must be positive")
    if section.guidance_interval_start >= section.guidance_interval_end:
        raise ConfigError("guidance_interval_start must precede guidance_interval_end")
    if len(section.multilora_slots) > 16 or any(not isinstance(slot, MultiLoraSlot) for slot in section.multilora_slots):
        raise ConfigError("multilora_slots must contain at most 16 Multi-LoRA slots")
    if (section.loop_pass_aware or section.loop_residual_scaling) and not section.lm_use_loop:
        raise ConfigError("Loop adaptation requires lm_use_loop")
    if section.lora_plus_lr_ratio <= 0:
        raise ConfigError("acemusic_flash.lora_plus_lr_ratio must be positive")
    if section.num_timestep_buckets == 1:
        raise ConfigError("acemusic_flash.num_timestep_buckets must be 0 or 2 through 16")
    if section.min_snr_gamma and section.dit_timestep_sampling != "uniform":
        raise ConfigError("acemusic_flash.min_snr_gamma requires uniform timestep sampling")
    if section.init_mode == "pissa" and section.adapter_type not in ("lora", "dora_rows"):
        raise ConfigError("acemusic_flash.init_mode=pissa requires lora or dora_rows")
    if section.lokr_dora and section.adapter_type != "lokr":
        raise ConfigError("acemusic_flash.lokr_dora requires lokr")
    if section.quantize_base == "fp8_scaled" and section.training_target == "lm":
        raise ConfigError("acemusic_flash.quantize_base=fp8_scaled is for the DiT only")


def validate_acemusic_flash_config(config: Any) -> None:
    """Validate and resolve the ACE Music Flash section of a run config."""
    if config.trainer.model_variant not in ACEMUSIC_FLASH_VARIANTS:
        raise ConfigError(
            "trainer.model_variant must be one of " + "/".join(ACEMUSIC_FLASH_VARIANTS)
        )
    section = config.acemusic_flash
    if getattr(config.lora, "lora_pro_enabled", False):
        raise ConfigError("ACEMusic Flash does not support lora_pro_enabled")
    if config.lora.ema_mode == "exp" and section.edm2_ema_sigma:
        raise ConfigError("lora.ema_mode=exp conflicts with acemusic_flash.edm2_ema_sigma")
    if (
        getattr(config.trainer, "quantization_mode", "none") == "fp8_scaled"
        and section.training_target == "lm"
        and getattr(config.trainer, "quantization_fail_if_unsupported", True)
    ):
        raise ConfigError(
            "trainer.quantization_mode=fp8_scaled is not supported for acemusic_flash.training_target=lm "
            "(use int8, convrot8, or nf4 for LM, or target DiT)"
        )
    _validate_options(section, getattr(config, "preference_rl", None))
    if section.training_target not in ACEMUSIC_FLASH_TRAINING_TARGETS:
        raise ConfigError("acemusic_flash.training_target must be dit, lm, or both")
    if section.dit_timestep_sampling not in ACEMUSIC_FLASH_DIT_TIMESTEP_SAMPLINGS:
        raise ConfigError("acemusic_flash.dit_timestep_sampling must be logit_normal or uniform")
    if not math.isfinite(section.dit_continuation_prob) or not 0 <= section.dit_continuation_prob <= 1:
        raise ConfigError("acemusic_flash.dit_continuation_prob must be finite and between 0 and 1")
    frames = section.dit_max_audio_frames
    if not isinstance(frames, int) or not 2 <= frames <= 15000 or frames % 2:
        raise ConfigError("acemusic_flash.dit_max_audio_frames must be an even integer from 2 to 15000")
    if not isinstance(section.music_tokens_column, str) or not section.music_tokens_column.strip():
        raise ConfigError("acemusic_flash.music_tokens_column must be non-empty")
    if section.lm_backend not in ACEMUSIC_FLASH_LM_BACKENDS:
        raise ConfigError("acemusic_flash.lm_backend must be transformers, nanovllm, or vllm")
    if type(section.dit_steps) is not int or not 1 <= section.dit_steps <= 100:
        raise ConfigError("acemusic_flash.dit_steps must be an integer from 1 to 100")
    if not 1 <= section.cfg_scale <= 15:
        raise ConfigError("ACE Music Flash PyTorch DiT requires acemusic_flash.cfg_scale=1.0 through 15.0")
    if not 2 <= section.max_seq_length <= 24576:
        raise ConfigError("acemusic_flash.max_seq_length must be between 2 and 24576")
    if not section.caption_column.strip() or not section.lyrics_column.strip():
        raise ConfigError("acemusic_flash caption_column and lyrics_column must be non-empty")
    if section.score_path is not None and not section.score_path.is_file():
        raise ConfigError(f"acemusic_flash.score_path does not exist: {section.score_path}")
    if config.run_mode == "train" and config.dataset.manifest_csv is None and not (
        (section.dataset_prep_enabled and section.dataset_prep_input_dir)
        or (section.preference_rl_enabled and (section.preference_dataset_path or section.reviews_dir))
    ):
        raise ConfigError("ACE Music Flash requires dataset.manifest_csv")
    if config.run_mode == "generate" and not (config.eval.style_prompt.strip() or section.blueprint_yaml or section.blueprint_path):
        raise ConfigError("ACE Music Flash generation requires eval.style_prompt as the caption")
    if config.run_mode == "generate" and not 0 < config.eval.duration_seconds <= 600:
        raise ConfigError("ACE Music Flash eval.duration_seconds must be in (0, 600]")
    if config.run_mode == "generate":
        variant = config.trainer.model_variant
        if section.runtime_backend in ("pytorch", "vllm", "nanovllm"):
            section.lm_backend = "transformers" if section.runtime_backend == "pytorch" else section.runtime_backend
        if section.lm_backend != "transformers" and (section.lm_min_p or section.lm_typical_p != 1):
            raise ConfigError("lm_min_p and lm_typical_p require the Transformers backend")
        if variant in {"acemusic_flash_int8", "acemusic_flash_int4"} and section.lm_backend == "transformers":
            raise ConfigError("ACE Music Flash INT8/INT4 language models require acemusic_flash.lm_backend=nanovllm or vllm")
        if variant == "acemusic_flash_fp8" and section.lm_backend != "vllm":
            raise ConfigError("ACE Music Flash FP8 language-model generation requires acemusic_flash.lm_backend=vllm")
        from arrietty.training.acemusic_flash import load_acemusic_flash_adapter_metadata

        adapter = config.eval.adapter_path
        if len(section.multilora_slots) + int(adapter is not None or section.dit_adapter_path is not None) > 16:
            raise ConfigError("At most 16 adapters including the selected checkpoint are supported")
        if adapter is not None:
            root = adapter.parent if adapter.is_file() else adapter
            target = load_acemusic_flash_adapter_metadata(adapter)["target"] if (root / "metadata.json").is_file() else "lm"
            if target != "dit":
                if variant != "acemusic_flash_bf16":
                    raise ConfigError("ACE Music Flash trained LM adapters can be merged only into the BF16 language model")
                if section.lm_backend != "transformers":
                    raise ConfigError("ACE Music Flash LM adapter generation requires acemusic_flash.lm_backend=transformers")
            if target in ("dit", "both") and section.dit_adapter_path is not None:
                raise ConfigError("Two DiT adapters specified. Supply only one DiT adapter")
        if section.dit_adapter_path is not None:
            if not section.dit_adapter_path.exists():
                raise ConfigError(f"acemusic_flash.dit_adapter_path does not exist: {section.dit_adapter_path}")
            if load_acemusic_flash_adapter_metadata(section.dit_adapter_path)["target"] != "dit":
                raise ConfigError("acemusic_flash.dit_adapter_path must point to a DiT adapter")

    from arrietty.assets.acemusic_flash import resolved_acemusic_flash_assets

    resolved_acemusic_flash_assets(config)
