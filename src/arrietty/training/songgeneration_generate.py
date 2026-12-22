"""SongGeneration (LeVo) LoRA inference — in-process generation using trained adapters."""

from __future__ import annotations

import importlib.util

import sys
import json
from pathlib import Path
from typing import Any, Callable

import torch
from peft import PeftModel

from arrietty.training import music_ar
from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.transformers_compat import install_sequence_summary_compat, install_songgeneration_llama_compat


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]

_SAMPLE_RATE_DEFAULT = 48000


def _version_from_variant(variant: str) -> str:
    return "v2" if "v2" in variant else "v1"


def _build_descriptions(style_prompt: str, gen_type: str, version: str) -> str:
    """Mirror the vendor generate.py description-formatting logic."""
    base = style_prompt.lower().strip() if style_prompt.strip() else "."
    if version == "v2":
        if gen_type == "bgm":
            return "[Musicality-very-high], [Pure-Music], " + base
        return "[Musicality-very-high], " + base
    # v1: plain lowercase description
    return base


def generate_songgeneration(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    """Run generation inside an owned, verified source-and-assets workspace."""
    from arrietty.training.songgeneration_source import songgeneration_source_workspace

    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for SongGeneration generation.")
    with songgeneration_source_workspace(vendor_repo, config.trainer.checkpoints_dir) as workspace:
        _generate_songgeneration_impl(
            config, vendor_repo=workspace, run_dir=run_dir,
            log_event=log_event, update_metrics=update_metrics,
        )


def _generate_songgeneration_impl(
    config: RunConfig,
    *,
    vendor_repo: Path | None = None,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    """Run SongGeneration (LeVo) inference with trained LoRA adapters.

    Adapter layout expected (mirrors _save_adapters / final save in train):
        <adapter_path>/transformer/      – PEFT adapter for lm.transformer
        <adapter_path>/transformer2/     – PEFT adapter for lm.transformer2

    Output written to:
        <run_dir>/<audio_output or 'eval'>/generated.wav
    """
    vendor_repo = vendor_repo or config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for SongGeneration generation.")

    adapter_path = config.eval.adapter_path

    if adapter_path is not None and not music_ar.native_file(adapter_path):
        transformer_adapter_dir = adapter_path / "transformer"
        transformer2_adapter_dir = adapter_path / "transformer2"
        if not transformer_adapter_dir.is_dir():
            raise ConfigError(
                f"SongGeneration adapter missing: {transformer_adapter_dir}. "
                "Expected final_adapter/transformer from training run."
            )
        if not transformer2_adapter_dir.is_dir():
            raise ConfigError(
                f"SongGeneration adapter missing: {transformer2_adapter_dir}. "
                "Expected final_adapter/transformer2 from training run."
            )

    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="songgeneration")
    config_path = variant_dir / "config.yaml"
    model_path = variant_dir / "model.pt"
    if not config_path.is_file() or not model_path.is_file():
        raise ConfigError(f"SongGeneration base checkpoint incomplete: {variant_dir}")

    log_event(
        "info",
        "model",
        "Loading SongGeneration base model for generation.",
        {"variant": config.trainer.model_variant, "adapter_path": str(adapter_path) if adapter_path else None},
    )

    install_sequence_summary_compat()
    from omegaconf import OmegaConf
    from codeclm.models import builders
    from codeclm.models import CodecLM
    install_songgeneration_llama_compat()

    # Register OmegaConf resolvers that generate.py registers at __main__; safe to call multiple times.
    import os
    for name, fn in [
        ("eval", lambda x: eval(x)),
        ("concat", lambda *x: [xxx for xx in x for xxx in xx]),
        # Upstream reads sys.argv[1], the config path its own CLI takes first.
        # Arrietty passes the config differently, so argv[1] may not exist; argv[0]
        # always does. No shipped config resolves ${get_fname:}, so the value is
        # never consumed - this is registered only so a config that uses it parses.
        ("get_fname", lambda: os.path.splitext(os.path.basename(sys.argv[0]))[0]),
        ("load_yaml", lambda x: list(OmegaConf.load(x))),
    ]:
        try:
            OmegaConf.register_new_resolver(name, fn)
        except Exception:
            # Already registered — skip; resolvers are global and may be set by other code.
            pass

    cfg = OmegaConf.load(config_path)
    cfg.mode = "inference"
    flash_available = importlib.util.find_spec("flash_attn") is not None
    cfg.lm.use_flash_attn_2 = bool(config.songgeneration.use_flash_attn and flash_available)
    if config.songgeneration.use_flash_attn and not flash_available:
        log_event(
            "warning",
            "runtime",
            "Flash Attention was requested but is unavailable; using eager attention.",
            None,
        )
    version = _version_from_variant(config.trainer.model_variant)
    device = config.trainer.device
    sample_rate = int(getattr(cfg, "sample_rate", _SAMPLE_RATE_DEFAULT))

    # --- Audio tokenizer (only needed when seperate_tokenizer is absent) ---
    has_sep = "audio_tokenizer_checkpoint_sep" in cfg
    audio_tokenizer: Any = None
    if not has_sep:
        audio_tokenizer = builders.get_audio_tokenizer_model(cfg.audio_tokenizer_checkpoint, cfg)
        if audio_tokenizer is not None:
            audio_tokenizer = audio_tokenizer.eval().to(device)

    # Determine whether we should stage LM and separate audio decoder sequentially to fit <= 24 GiB GPUs.
    stage_offload = bool(config.songgeneration.low_mem)
    if not stage_offload and str(device).startswith("cuda") and torch.cuda.is_available():
        try:
            total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            if total_gib < 30.0:
                stage_offload = True
        except Exception:
            pass

    # --- Separate tokenizer for audio decoding ---
    # The vendor separates encode (audio_tokenizer) and decode (seperate_tokenizer).
    # CodecLM with seperate_tokenizer uses it for generate_audio().
    seperate_tokenizer: Any = None
    if has_sep:
        if stage_offload:
            # Keep separate decoder on CPU during LM generation, then swap to GPU for decode.
            seperate_tokenizer = builders.get_audio_tokenizer_model_cpu(cfg.audio_tokenizer_checkpoint_sep, cfg)
            seperate_tokenizer = seperate_tokenizer.eval()
        else:
            seperate_tokenizer = builders.get_audio_tokenizer_model(cfg.audio_tokenizer_checkpoint_sep, cfg)
            if seperate_tokenizer is not None:
                seperate_tokenizer = seperate_tokenizer.eval().to(device)

    # --- Base LM ---
    lm = builders.get_lm_model(cfg, version=version)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    lm_state = {k.replace("audiolm.", ""): v for k, v in checkpoint.items() if k.startswith("audiolm.")}
    lm.load_state_dict(lm_state, strict=False)

    if adapter_path is not None and not music_ar.load(lm, config, adapter_path):
        # --- PEFT-load trained adapters ---
        # Mirror the save_pretrained calls in _save_adapters / final save:
        #   lm.transformer.save_pretrained(str(final_dir / "transformer"))
        #   lm.transformer2.save_pretrained(str(final_dir / "transformer2"))
        lm.transformer = PeftModel.from_pretrained(lm.transformer, str(transformer_adapter_dir))
        lm.transformer2 = PeftModel.from_pretrained(lm.transformer2, str(transformer2_adapter_dir))
        log_event(
            "info",
            "model",
            "Loaded LoRA adapters for transformer and transformer2.",
            {
                "transformer": str(transformer_adapter_dir),
                "transformer2": str(transformer2_adapter_dir),
            },
        )

    lm = lm.eval().to(device)

    # Prefer bf16 on CUDA GPUs that support it (avoids fp16 logit/softmax overflow in v2-large);
    # fall back to fp16 on pre-Ampere GPUs and skip on CPU.
    infer_dtype = torch.float16
    if str(device).startswith("cuda"):
        if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            infer_dtype = torch.bfloat16
        lm = lm.to(infer_dtype)

    # --- Prompt audio tokens ---
    # No prompt audio from eval config — use padding tokens (all 16385 = "empty" sentinel).
    pmt_wav: torch.Tensor | None = None
    vocal_wav: torch.Tensor | None = None
    bgm_wav: torch.Tensor | None = None
    melody_is_wav = True  # no tokens; CodecLM will use audiotokenizer path (None -> padding)

    # --- Seed ---
    torch.manual_seed(config.eval.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.eval.seed)

    # --- CodecLM wrapper (matches vendor generate.py) ---
    max_duration = float(getattr(cfg, "max_dur", config.eval.duration_seconds))
    duration = min(float(config.eval.duration_seconds), max_duration)

    model = CodecLM(
        name="arrietty_lora_eval",
        lm=lm,
        audiotokenizer=None,  # vendor sets to None when seperate_tokenizer is used
        max_duration=max_duration,
        seperate_tokenizer=seperate_tokenizer,
    )

    gen_type = config.songgeneration.generate_type or "mixed"
    descriptions_str = _build_descriptions(config.eval.style_prompt, gen_type, version)
    lyrics_str = config.eval.lyrics.replace("  ", " ")

    cfg_strength = config.eval.cfg_strength
    # Vendor defaults: temp=0.8, top_k=5000, top_p=0.0
    model.set_generation_params(
        duration=duration,
        extend_stride=min(5.0, max_duration),
        temperature=0.8,
        cfg_coef=cfg_strength,
        top_k=5000,
        top_p=0.0,
        record_tokens=True,
        record_window=50,
    )

    generate_inp = {
        # CodecLM.generate requires one lyric string per request, including BGM.
        "lyrics": [lyrics_str] if gen_type != "bgm" else ["."],
        "descriptions": [descriptions_str],
        "melody_wavs": pmt_wav,
        "vocal_wavs": vocal_wav,
        "bgm_wavs": bgm_wav,
        "melody_is_wav": melody_is_wav,
    }

    log_event(
        "info",
        "generate",
        "Starting SongGeneration token generation.",
        {"duration": duration, "gen_type": gen_type, "cfg_coef": cfg_strength},
    )

    cast_device = "cuda" if str(device).startswith("cuda") else "cpu"
    # Ensure multinomial sampling always runs in fp32 with finite non-negative probabilities.
    try:
        from codeclm.utils import utils as _sg_utils
        from codeclm.models import lm_levo as _sg_lm_levo

        if not getattr(_sg_utils.multinomial, "_arrietty_safe_multinomial", False):
            def _safe_multinomial(inp: torch.Tensor, num_samples: int, replacement: bool = False, *, generator=None):
                probs = inp.reshape(-1, inp.shape[-1]).float()
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
                sums = probs.sum(dim=-1, keepdim=True)
                bad = sums <= 0
                if bad.any():
                    fallback = torch.zeros_like(probs)
                    fallback[:, 0] = 1.0
                    probs = torch.where(bad, fallback, probs)
                    sums = probs.sum(dim=-1, keepdim=True)
                probs = probs / sums
                out = torch.multinomial(probs, num_samples=num_samples, replacement=replacement, generator=generator)
                return out.reshape(*list(inp.shape[:-1]), -1)

            _safe_multinomial._arrietty_safe_multinomial = True
            _sg_utils.multinomial = _safe_multinomial
            if hasattr(_sg_lm_levo, "multinomial"):
                _sg_lm_levo.multinomial = _safe_multinomial
    except Exception:
        pass

    with optimize_loaded_model(lm, config, device=device, log_event=log_event, mode="generate"), music_ar.stack(lm, config), torch.autocast(
        device_type=cast_device, dtype=infer_dtype, enabled=str(device).startswith("cuda"),
    ):
        with torch.no_grad():
            # The upstream conditioning path moves audio_qt_seq to CUDA directly;
            # SongGeneration inference therefore requires a CUDA device.
            tokens = model.generate(**generate_inp, return_tokens=True)

    log_event("info", "generate", "Token generation complete. Decoding audio.", None)

    if stage_offload and seperate_tokenizer is not None and str(device).startswith("cuda"):
        lm.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        seperate_tokenizer.model.device = device
        seperate_tokenizer.model.vae = seperate_tokenizer.model.vae.to(device)
        seperate_tokenizer.model.model.device = torch.device(device)
        seperate_tokenizer.model.model = seperate_tokenizer.model.model.to(device)

    with torch.no_grad():
        if gen_type == "separate":
            wav_vocal = model.generate_audio(tokens, chunked=True, gen_type="vocal")
            wav_bgm = model.generate_audio(tokens, chunked=True, gen_type="bgm")
            wav_out = model.generate_audio(tokens, chunked=True, gen_type="mixed")
        else:
            wav_out = model.generate_audio(tokens, chunked=True, gen_type=gen_type)

    # --- Write output ---
    audio_subdir = str(config.eval.audio_output) if config.eval.audio_output else "eval"
    out_dir = run_dir / audio_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "generated.wav"

    def _pcm16(value: torch.Tensor) -> torch.Tensor:
        return value.cpu().float().clamp(-1.0, 1.0).mul(32767.0).round().to(torch.int16)

    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(out_path, _pcm16(wav_out[0]), int(sample_rate), subtype="PCM_16")

    if gen_type == "separate":
        save_audio_tensor(out_dir / "generated_vocal.wav", _pcm16(wav_vocal[0]), int(sample_rate), subtype="PCM_16")
        save_audio_tensor(out_dir / "generated_bgm.wav", _pcm16(wav_bgm[0]), int(sample_rate), subtype="PCM_16")

    result_meta = {
        "backend": "songgeneration",
        "variant": config.trainer.model_variant,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "gen_type": gen_type,
        "duration": duration,
        "sample_rate": sample_rate,
        "output": str(out_path),
    }
    (out_dir / "generation_meta.json").write_text(json.dumps(result_meta, indent=2), encoding="utf-8")

    log_event(
        "info",
        "done",
        f"SongGeneration output written to {out_path}",
        result_meta,
    )
    update_metrics(1, 1, {"backend": "songgeneration", "output": str(out_path)})
