from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arrietty.configs.music_policies import HostPreparation, host_options
from arrietty.config_base import ConfigError, _coerce_list, _coerce_path
from arrietty.optimization_defaults import gradient_checkpointing_default
from arrietty.training.resume_capabilities import validate_resume_mode


@dataclass(slots=True)
class DatasetConfig:
    manifest_csv: Path | None = None
    dataset_json: Path | None = None
    yue_jsonl: Path | None = None
    tensor_dir: Path | None = None
    audio_dir: Path | None = None
    caption_column: str = "caption"
    custom_tag: str = ""
    tag_position: str = "prepend"
    genre_ratio: int = 0
    max_duration: float = 240.0
    all_instrumental: bool = False
    preprocess_steps: list[dict[str, Any]] = field(default_factory=list)
    snapshot_cache_dir: Path | None = None
    snapshot_reuse: bool = True
    snapshot_rebuild: bool = False

    def __post_init__(self) -> None:
        if self.snapshot_cache_dir is not None and not isinstance(self.snapshot_cache_dir, Path):
            raise ConfigError("dataset.snapshot_cache_dir must be a path or null")
        if type(self.snapshot_reuse) is not bool or type(self.snapshot_rebuild) is not bool:
            raise ConfigError("dataset.snapshot_reuse and snapshot_rebuild must be booleans")

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DatasetConfig":
        data = payload or {}
        snapshot_dir = data.get("snapshot_cache_dir")
        if snapshot_dir is not None and (
            not isinstance(snapshot_dir, (str, Path))
            or (isinstance(snapshot_dir, str) and not snapshot_dir.strip())
        ):
            raise ConfigError("dataset.snapshot_cache_dir must be a nonempty path or null")
        reuse = data.get("snapshot_reuse", True)
        rebuild = data.get("snapshot_rebuild", False)
        if type(reuse) is not bool or type(rebuild) is not bool:
            raise ConfigError("dataset.snapshot_reuse and snapshot_rebuild must be booleans")
        return cls(
            manifest_csv=_coerce_path(data.get("manifest_csv"), base_dir=base_dir),
            dataset_json=_coerce_path(data.get("dataset_json"), base_dir=base_dir),
            yue_jsonl=_coerce_path(data.get("yue_jsonl"), base_dir=base_dir),
            tensor_dir=_coerce_path(data.get("tensor_dir"), base_dir=base_dir),
            audio_dir=_coerce_path(data.get("audio_dir"), base_dir=base_dir),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            custom_tag=str(data.get("custom_tag", "")),
            tag_position=str(data.get("tag_position", "prepend")),
            genre_ratio=int(data.get("genre_ratio", 0)),
            max_duration=float(data.get("max_duration", 240.0)),
            all_instrumental=bool(data.get("all_instrumental", False)),
            snapshot_cache_dir=_coerce_path(snapshot_dir, base_dir=base_dir),
            snapshot_reuse=reuse,
            snapshot_rebuild=rebuild,
            preprocess_steps=[
                {"type": str(step.get("type", "")), "params": dict(step.get("params") or {})}
                for step in (data.get("preprocess_steps") or [])
                if isinstance(step, dict)
            ],
        )


@dataclass(slots=True)
class LoraConfig:
    rank: int = 64
    alpha: int = 128
    dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    attention_type: str = "both"
    bias: str = "none"
    adapter_kind: str = "lora"
    use_rslora: bool = False
    init_mode: str = "default"
    loraplus_lr_ratio: float = 1.0
    loraplus_scope: str = "lora_ab"
    loraplus_lr_embedding: float = 0.0
    loraplus_fail_if_unsupported: bool = True
    block_scope: str = "all"
    fisher_ppx_enabled: bool = False
    ema_mode: str = "none"
    ema_power: float = 0.10
    dop_enabled: bool = False
    anchor_alpha: float = 0.0
    fisher_rank_map: dict[str, int] = field(default_factory=dict)
    lora_pro_enabled: bool = False
    lora_pro_eps: float = 1e-6
    lora_pro_allow_loraplus_compose: bool = False

    def __post_init__(self):
        if self.adapter_kind == "dora_rows":
            object.__setattr__(self, "adapter_kind", "dora")
        if self.adapter_kind not in ("lora", "dora", "lokr", "loha", "oft", "lora_xs"):
            raise ConfigError("Invalid lora.adapter_kind")
        if self.init_mode not in ("default", "pissa") or (
            self.init_mode == "pissa" and self.adapter_kind not in ("lora", "dora")
        ):
            raise ConfigError("Use default initialization or PiSSA with LoRA or DoRA")
        if self.block_scope not in ("all", "style", "timbre") or self.ema_mode not in ("none", "power", "exp"):
            raise ConfigError("Invalid lora.block_scope or ema_mode")
        if self.loraplus_scope not in ("lora_ab", "all_b_factors") or type(self.loraplus_fail_if_unsupported) is not bool:
            raise ConfigError("Invalid LoRA+ scope or fallback policy")
        if (type(self.loraplus_lr_embedding) not in (int, float)
                or not math.isfinite(self.loraplus_lr_embedding) or self.loraplus_lr_embedding < 0):
            raise ConfigError("loraplus_lr_embedding must be finite and nonnegative")
        if (type(self.loraplus_lr_ratio) not in (int, float)
                or not math.isfinite(self.loraplus_lr_ratio) or self.loraplus_lr_ratio <= 0):
            raise ConfigError("LoRA+ learning rate ratio must be finite and positive")
        if type(self.lora_pro_enabled) is not bool or type(self.lora_pro_allow_loraplus_compose) is not bool:
            raise ConfigError("LoRA-Pro switches must be booleans")
        if (type(self.lora_pro_eps) not in (int, float)
                or not math.isfinite(self.lora_pro_eps) or self.lora_pro_eps <= 0):
            raise ConfigError("lora_pro_eps must be finite and positive")
        if self.lora_pro_enabled:
            if self.adapter_kind != "lora" or self.init_mode == "pissa":
                raise ConfigError("LoRA-Pro requires LoRA without PiSSA")
            if self.loraplus_lr_ratio != 1 and not self.lora_pro_allow_loraplus_compose:
                raise ConfigError("Combining LoRA-Pro with LoRA+ requires lora_pro_allow_loraplus_compose")
        if self.ema_mode == "power" and not 0 < self.ema_power <= 1 / math.sqrt(12):
            raise ConfigError("Power EMA requires 0 < ema_power <= 1/sqrt(12)")
        if not 0 < self.ema_power <= 1 or not 0 <= self.anchor_alpha <= 1:
            raise ConfigError("Invalid lora.ema_power or anchor_alpha")
        if any(type(x) is not bool for x in (self.use_rslora, self.fisher_ppx_enabled, self.dop_enabled)):
            raise ConfigError("Adapter switches must be booleans")
        if not isinstance(self.fisher_rank_map, dict) or any(
            not isinstance(k, str) or type(v) is not int or v < 1 for k, v in self.fisher_rank_map.items()
        ):
            raise ConfigError("Invalid Fisher rank map")

    def validate_loraplus(self, backend, *, caption_engine=None):
        if not self.loraplus_fail_if_unsupported or (self.loraplus_lr_ratio == 1 and not self.loraplus_lr_embedding):
            return
        from arrietty.configs.music_captioning import MODELS
        from arrietty.configs.music_policies import AR_BACKENDS, DIFFUSION_BACKENDS, FLOW_BACKENDS, VOCAL_BACKENDS

        # Only trainers that pass named parameters through LoRA+ grouping can opt in.
        supported = AR_BACKENDS | DIFFUSION_BACKENDS | FLOW_BACKENDS | VOCAL_BACKENDS | set(MODELS) | {
            "acemusic_flash", "anticipatory", "aria", "chatmusician", "coconet", "composers_assistant",
            "dance_diffusion", "deepafx_st", "fluxmusic", "giantmusic", "jukebox", "lada_band", "llambada",
            "m2ugen", "melodyt5", "midi_llm", "midigpt", "ming_omni_tts", "minimax_music3", "mlp_singer", "moonbeam",
            "mupt", "musecoco", "musegran", "musemorphose", "musicldm", "musicon_gen", "mustango",
            "notagen", "notochord", "openmusic", "orpheus", "phraseldm", "pop2piano", "riffusion",
            "shao", "songcomposer", "songgen", "sonicmaster", "spectrogram_diffusion", "text2midi",
            "text2score", "textune", "themetransformer", "tria", "tunesformer", "ultimate_drums",
            "rule_guided_music", "vampnet", "versband", "vidmuse",
        }
        if backend not in supported or (backend in MODELS and caption_engine not in (None, "native")):
            raise ConfigError(f"LoRA+ is unsupported by the {backend} trainer")

    def adapter_options(self):
        """Pass only nondefault injection options to native trainers and checkpoint metadata."""
        defaults = LoraConfig()
        keys = ("adapter_kind", "use_rslora", "init_mode", "block_scope", "fisher_ppx_enabled")
        options = {k: getattr(self, k) for k in keys if getattr(self, k) != getattr(defaults, k)}
        if self.fisher_ppx_enabled and self.fisher_rank_map:
            options["rank_map"] = self.fisher_rank_map
        return options

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "LoraConfig":
        data = payload or {}
        return cls(
            rank=int(data.get("rank", 64)),
            alpha=int(data.get("alpha", 128)),
            dropout=float(data.get("dropout", 0.1)),
            target_modules=_coerce_list(data.get("target_modules")) or ["q_proj", "k_proj", "v_proj", "o_proj"],
            attention_type=str(data.get("attention_type", "both")),
            bias=str(data.get("bias", "none")),
            adapter_kind=data.get("adapter_kind", "lora"),
            use_rslora=data.get("use_rslora", False),
            init_mode=data.get("init_mode", "default"),
            loraplus_lr_ratio=data.get("loraplus_lr_ratio", 1.0),
            loraplus_scope=data.get("loraplus_scope", "lora_ab"),
            loraplus_lr_embedding=data.get("loraplus_lr_embedding", 0.0),
            loraplus_fail_if_unsupported=data.get("loraplus_fail_if_unsupported", True),
            block_scope=data.get("block_scope", "all"),
            fisher_ppx_enabled=data.get("fisher_ppx_enabled", False),
            ema_mode=data.get("ema_mode", "none"),
            ema_power=float(data.get("ema_power", 0.10)),
            dop_enabled=data.get("dop_enabled", False),
            anchor_alpha=float(data.get("anchor_alpha", 0.0)),
            fisher_rank_map=data.get("fisher_rank_map", {}),
            lora_pro_enabled=data.get("lora_pro_enabled", False),
            lora_pro_eps=data.get("lora_pro_eps", 1e-6),
            lora_pro_allow_loraplus_compose=data.get("lora_pro_allow_loraplus_compose", False),
        )


ACESTEP_TASK_TYPES = ("text2music", "repaint", "lego", "extract", "complete", "cover")
ACESTEP_REPAINT_MODES = ("conservative", "balanced", "aggressive")


@dataclass(slots=True)
class AcestepConfig(HostPreparation):
    shift: float = 3.0
    num_inference_steps: int = 8
    pin_memory: bool = True
    prefetch_factor: int = 2
    persistent_workers: bool = True
    task_type: str = "text2music"
    src_audio: Path | None = None
    repainting_start: float = 0.0
    repainting_end: float = -1.0
    instruction: str = ""
    repaint_mode: str = "balanced"
    repaint_strength: float = 0.5
    steering_slots_json: str = ""

    def __post_init__(self) -> None:
        HostPreparation.__post_init__(self)

        if self.task_type not in ACESTEP_TASK_TYPES:
            raise ConfigError(f"acestep.task_type must be one of {ACESTEP_TASK_TYPES}, got {self.task_type!r}")
        if self.repaint_mode not in ACESTEP_REPAINT_MODES:
            raise ConfigError(f"acestep.repaint_mode must be one of {ACESTEP_REPAINT_MODES}, got {self.repaint_mode!r}")
        if not math.isfinite(self.repainting_start) or self.repainting_start < 0.0:
            raise ConfigError(f"acestep.repainting_start must be finite and >= 0.0, got {self.repainting_start!r}")
        if not math.isfinite(self.repainting_end) or (self.repainting_end != -1.0 and self.repainting_end <= self.repainting_start):
            raise ConfigError(
                f"acestep.repainting_end must be -1.0 or > repainting_start ({self.repainting_start}), got {self.repainting_end!r}"
            )
        if not math.isfinite(self.repaint_strength) or not (0.0 <= self.repaint_strength <= 1.0):
            raise ConfigError(f"acestep.repaint_strength must be in [0.0, 1.0], got {self.repaint_strength!r}")
        if "\x00" in self.instruction or "\x00" in self.steering_slots_json:
            raise ConfigError("NUL byte rejected in ACE-Step string field.")
        if self.src_audio is not None and "\x00" in str(self.src_audio):
            raise ConfigError("NUL byte rejected in acestep.src_audio.")

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path | None = None) -> "AcestepConfig":
        data = payload or {}
        raw_src = data.get("src_audio")
        src_audio: Path | None = None
        if raw_src is not None and str(raw_src).strip():
            src_candidate = Path(str(raw_src))
            src_audio = (base_dir / src_candidate).resolve() if (base_dir is not None and not src_candidate.is_absolute()) else src_candidate
        return cls(
            **host_options(data),
            shift=float(data.get("shift", 3.0)),
            num_inference_steps=int(data.get("num_inference_steps", 8)),
            pin_memory=bool(data.get("pin_memory", True)),
            prefetch_factor=int(data.get("prefetch_factor", 2)),
            persistent_workers=bool(data.get("persistent_workers", True)),
            task_type=str(data.get("task_type", "text2music")),
            src_audio=src_audio,
            repainting_start=float(data.get("repainting_start", 0.0)),
            repainting_end=float(data.get("repainting_end", -1.0)),
            instruction=str(data.get("instruction", "")),
            repaint_mode=str(data.get("repaint_mode", "balanced")),
            repaint_strength=float(data.get("repaint_strength", 0.5)),
            steering_slots_json=str(data.get("steering_slots_json", "")),
        )


@dataclass(slots=True)
class TrainerConfig:
    checkpoints_dir: Path
    backend: str = "acestep"
    vendor_repo: Path | None = None
    model_variant: str = "xl_base"
    base_model: str | None = None
    device: str = "cuda"
    precision: str = "bf16"
    batch_size: int = 1
    gradient_accumulation: int = 4
    epochs: int = 100
    learning_rate: float = 1.0e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optimizer_type: str = "adamw"
    scheduler_type: str = "cosine"
    gradient_checkpointing: bool = True
    gradient_checkpointing_fail_if_unsupported: bool = True
    offload_encoder: bool = False
    cfg_ratio: float = 0.15
    save_every: int = 10
    log_every: int = 10
    log_heavy_every: int = 50
    log_level: str = "info"
    capture_system_stats: bool = True
    sample_every_n_epochs: int = 0
    sample_subdir: str = "samples"
    num_workers: int = 0
    resume_from: Path | None = None
    resume_mode: str = "native"
    auto_download_checkpoints: bool = False
    asset_offline_mode: bool = False
    quantization_mode: str = "none"
    quantize_frozen_only: bool = True
    quantization_fail_if_unsupported: bool = True
    phase_offload_mode: str = "none"
    phase_offload_fail_if_unsupported: bool = True
    block_swap_count: int = 0
    block_swap_resident_blocks: int = -1
    block_swap_resident_fraction: float = 1.0
    block_swap_pin_memory: bool = True
    block_swap_async_prefetch: bool = True
    block_swap_ring_size: int = 2
    block_swap_stream_encoder: bool = False
    block_swap_fail_if_unsupported: bool = True
    precompute_vae_latents: bool = False
    precompute_conditioning_embeddings: bool = False
    precompute_cache_dir: Path = Path("cache/precompute")
    precompute_reuse: bool = True
    precompute_multi_crop_k: int = 1
    precompute_allow_static_cache_with_aug: bool = False
    precompute_verify_vram_budget_gb: int = 0
    precompute_rebuild: bool = False
    offload_after_precompute: bool = True
    precompute_fail_if_unsupported: bool = True
    offload_encoder_fail_if_unsupported: bool = True
    iterative_dpo_cache_dir: Path | None = None
    iterative_dpo_phase_isolation: bool = True

    def __post_init__(self) -> None:
        if type(self.precompute_multi_crop_k) is not int or self.precompute_multi_crop_k < 1:
            raise ConfigError("precompute_multi_crop_k must be a positive integer")
        if type(self.precompute_allow_static_cache_with_aug) is not bool:
            raise ConfigError("precompute_allow_static_cache_with_aug must be boolean")
        budget = self.precompute_verify_vram_budget_gb
        if type(budget) is not int or budget not in (0, 16, 24):
            raise ConfigError("precompute_verify_vram_budget_gb must be 0, 16 or 24")
        if self.iterative_dpo_cache_dir is not None and not isinstance(self.iterative_dpo_cache_dir, Path):
            raise ConfigError("iterative_dpo_cache_dir must be a Path or None")
        if type(self.iterative_dpo_phase_isolation) is not bool:
            raise ConfigError("iterative_dpo_phase_isolation must be boolean")
        validate_resume_mode(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "TrainerConfig":
        data = payload or {}
        vendor_repo = _coerce_path(data.get("vendor_repo"), base_dir=base_dir)
        checkpoints_dir = _coerce_path(data.get("checkpoints_dir"), base_dir=base_dir)
        if checkpoints_dir is None:
            raise ConfigError("trainer.checkpoints_dir is required")
        resume_from = data.get("resume_from")
        if isinstance(resume_from, str) and not resume_from.strip():
            resume_from = None
        return cls(
            checkpoints_dir=checkpoints_dir,
            backend=str(data.get("backend", "acestep")),
            vendor_repo=vendor_repo,
            model_variant=str(data.get("model_variant", "xl_base")),
            base_model=(str(data["base_model"]) if data.get("base_model") else None),
            device=str(data.get("device", "cuda")),
            precision=str(data.get("precision", "bf16")),
            batch_size=int(data.get("batch_size", 1)),
            gradient_accumulation=int(data.get("gradient_accumulation", 4)),
            epochs=int(data.get("epochs", 100)),
            learning_rate=float(data.get("learning_rate", 1.0e-4)),
            warmup_steps=int(data.get("warmup_steps", 100)),
            weight_decay=float(data.get("weight_decay", 0.01)),
            max_grad_norm=float(data.get("max_grad_norm", 1.0)),
            optimizer_type=str(data.get("optimizer_type", "adamw")),
            scheduler_type=str(data.get("scheduler_type", "cosine")),
            gradient_checkpointing=bool(data.get(
                "gradient_checkpointing", gradient_checkpointing_default(str(data.get("backend", "acestep")))
            )),
            gradient_checkpointing_fail_if_unsupported=bool(data.get("gradient_checkpointing_fail_if_unsupported", True)),
            offload_encoder=bool(data.get("offload_encoder", False)),
            cfg_ratio=float(data.get("cfg_ratio", 0.15)),
            save_every=int(data.get("save_every", 10)),
            log_every=int(data.get("log_every", 10)),
            log_heavy_every=int(data.get("log_heavy_every", 50)),
            log_level=str(data.get("log_level", "info") or "info"),
            capture_system_stats=bool(data.get("capture_system_stats", True)),
            sample_every_n_epochs=int(data.get("sample_every_n_epochs", 0)),
            sample_subdir=str(data.get("sample_subdir", "samples") or "samples"),
            num_workers=int(data.get("num_workers", 0)),
            resume_from=_coerce_path(resume_from, base_dir=base_dir),
            resume_mode=data.get("resume_mode", "native"),
            auto_download_checkpoints=bool(data.get("auto_download_checkpoints", False)),
            asset_offline_mode=bool(data.get("asset_offline_mode", False)),
            quantization_mode=str(data.get("quantization_mode", "none") or "none"),
            quantize_frozen_only=bool(data.get("quantize_frozen_only", True)),
            quantization_fail_if_unsupported=bool(data.get("quantization_fail_if_unsupported", True)),
            phase_offload_mode=str(data.get("phase_offload_mode", "none") or "none"),
            phase_offload_fail_if_unsupported=bool(data.get("phase_offload_fail_if_unsupported", True)),
            block_swap_count=int(data.get("block_swap_count", 0)),
            block_swap_resident_blocks=int(data.get("block_swap_resident_blocks", -1)),
            block_swap_resident_fraction=float(data.get("block_swap_resident_fraction", 1.0)),
            block_swap_pin_memory=bool(data.get("block_swap_pin_memory", True)),
            block_swap_async_prefetch=bool(data.get("block_swap_async_prefetch", True)),
            block_swap_ring_size=int(data.get("block_swap_ring_size", 2)),
            block_swap_stream_encoder=bool(data.get("block_swap_stream_encoder", False)),
            block_swap_fail_if_unsupported=bool(data.get(
                "block_swap_fail_if_unsupported", data.get("phase_offload_fail_if_unsupported", True)
            )),
            precompute_vae_latents=bool(data.get("precompute_vae_latents", False)),
            precompute_conditioning_embeddings=bool(data.get("precompute_conditioning_embeddings", False)),
            precompute_cache_dir=_coerce_path(data.get("precompute_cache_dir", "cache/precompute"), base_dir=base_dir) or (base_dir / "cache/precompute"),
            precompute_reuse=bool(data.get("precompute_reuse", True)),
            precompute_multi_crop_k=data.get("precompute_multi_crop_k", 1),
            precompute_allow_static_cache_with_aug=data.get("precompute_allow_static_cache_with_aug", False),
            precompute_verify_vram_budget_gb=data.get("precompute_verify_vram_budget_gb", 0),
            precompute_rebuild=bool(data.get("precompute_rebuild", False)),
            offload_after_precompute=bool(data.get("offload_after_precompute", True)),
            precompute_fail_if_unsupported=bool(data.get("precompute_fail_if_unsupported", True)),
            offload_encoder_fail_if_unsupported=bool(data.get("offload_encoder_fail_if_unsupported", True)),
            iterative_dpo_cache_dir=_coerce_path(data.get("iterative_dpo_cache_dir"), base_dir=base_dir),
            iterative_dpo_phase_isolation=data.get("iterative_dpo_phase_isolation", True),
        )
