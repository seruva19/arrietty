from __future__ import annotations

# HeartMuLa LoRA inference: loads base model + codec, injects LoRA adapters,
# runs the vendor token-generation loop, then decodes to waveform via codec.
#
# Reference-audio conditioning is unavailable in the upstream generation path,
# so the MuQ embedding is zeroed.
# Generation is text/tag conditioned only.

import sys
from pathlib import Path
from typing import Any, Callable

import torch

from arrietty.training import lora_utils as native_lora
from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.assets.heartlib import heartmula_model_directory
from arrietty.training.lora_utils import apply_lora_adapters, freeze_module, load_lora_metadata, load_lora_state
from arrietty.training.heartlib_codec import initialize_heartlib_rope_caches, load_heartcodec_compatible
from arrietty.training.model_optimization import optimize_loaded_model


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]

# 80 ms/frame (HeartMuLa codec tick); 48 kHz output (music_generation.py line 342);
# 512-dim MuQ embed; parallel_number = 8 codebooks + 1 text slot (pipeline constant).
_MS_PER_FRAME: int = 80
_CODEC_SAMPLE_RATE: int = 48_000
_MUQ_DIM: int = 512
_PARALLEL_NUMBER: int = 9
_MIN_CODEC_DURATION_SECONDS: float = 8.0


def _audio_output_path(configured: Path | None, run_dir: Path) -> Path:
    """Resolve the configured file or the default filename inside a directory."""
    if configured is None:
        return run_dir / "eval" / "generated.wav"
    if configured.suffix:
        return configured
    return configured / "generated.wav"


def _precision_dtype(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _resolve_adapter_path(config: RunConfig, run_dir: Path) -> Path:
    """Return the lora.pt path from eval config or the latest checkpoint in run_dir."""
    if config.eval.adapter_path is not None:
        p = config.eval.adapter_path
        # Accept either a directory containing lora.pt or a direct .pt file.
        return p if p.suffix == ".pt" else p / "lora.pt"
    final_adapter = run_dir / "final_adapter" / "lora.pt"
    if final_adapter.is_file():
        return final_adapter
    checkpoints_root = run_dir / "checkpoints"
    if not checkpoints_root.is_dir():
        raise ConfigError(
            f"eval.adapter_path not set and no checkpoints dir found at {checkpoints_root}"
        )
    step_dirs = sorted(checkpoints_root.glob("step-*"))
    if not step_dirs:
        raise ConfigError(
            f"eval.adapter_path not set and no step checkpoints found in {checkpoints_root}"
        )
    return step_dirs[-1] / "lora.pt"


def _build_generation_prompt(
    *,
    tokenizer: Any,
    gen_config: dict[str, Any],
    tags: str,
    lyrics: str,
    cfg_scale: float,
) -> dict[str, Any]:
    """Build token tensors for HeartMuLa.generate_frame.

    Mirrors HeartMuLaGenPipeline.preprocess() (music_generation.py).
    MuQ embed is zero-filled — no audio conditioning.
    """
    tags_text = tags.lower()
    if not tags_text.startswith("<tag>"):
        tags_text = f"<tag>{tags_text}"
    if not tags_text.endswith("</tag>"):
        tags_text = f"{tags_text}</tag>"
    tags_ids = tokenizer.encode(tags_text).ids
    if tags_ids[0] != gen_config["text_bos_id"]:
        tags_ids = [gen_config["text_bos_id"], *tags_ids]
    if tags_ids[-1] != gen_config["text_eos_id"]:
        tags_ids = [*tags_ids, gen_config["text_eos_id"]]

    lyrics_ids = tokenizer.encode(lyrics.lower()).ids
    if lyrics_ids[0] != gen_config["text_bos_id"]:
        lyrics_ids = [gen_config["text_bos_id"], *lyrics_ids]
    if lyrics_ids[-1] != gen_config["text_eos_id"]:
        lyrics_ids = [*lyrics_ids, gen_config["text_eos_id"]]

    prompt_len = len(tags_ids) + 1 + len(lyrics_ids)
    tokens = torch.zeros((prompt_len, _PARALLEL_NUMBER), dtype=torch.long)
    tokens[: len(tags_ids), -1] = torch.tensor(tags_ids, dtype=torch.long)
    tokens[len(tags_ids) + 1 :, -1] = torch.tensor(lyrics_ids, dtype=torch.long)
    tokens_mask = torch.zeros_like(tokens, dtype=torch.bool)
    tokens_mask[:, -1] = True

    muq_idx = len(tags_ids)
    muq_embed = torch.zeros((_MUQ_DIM,), dtype=torch.float32)  # zero MuQ; no audio conditioning
    bs_size = 2 if cfg_scale != 1.0 else 1

    def _cfg_cat(t: torch.Tensor) -> torch.Tensor:
        t = t.unsqueeze(0)
        if cfg_scale != 1.0:
            t = torch.cat([t, t], dim=0)
        return t

    return {
        "tokens": _cfg_cat(tokens),
        "tokens_mask": _cfg_cat(tokens_mask),
        "muq_embed": _cfg_cat(muq_embed),
        "muq_idx": [muq_idx] * bs_size,
        "pos": _cfg_cat(torch.arange(prompt_len, dtype=torch.long)),
    }


def _run_generation_loop(
    model: Any,
    model_inputs: dict[str, Any],
    *,
    device: str,
    dtype: torch.dtype | None,
    max_audio_length_ms: int,
    temperature: float,
    topk: int,
    cfg_scale: float,
    audio_eos_id: int,
    empty_id: int,
) -> torch.Tensor:
    """HeartMuLa token generation loop.

    Mirrors HeartMuLaGenPipeline._forward() (music_generation.py lines 267-336).
    Returns (num_quantizers, num_frames).
    """
    torch_device = torch.device(device)
    prompt_tokens = model_inputs["tokens"].to(torch_device)
    prompt_tokens_mask = model_inputs["tokens_mask"].to(torch_device)
    continuous_segment = model_inputs["muq_embed"].to(torch_device)
    starts = model_inputs["muq_idx"]
    prompt_pos = model_inputs["pos"].to(torch_device)

    bs_size = 2 if cfg_scale != 1.0 else 1
    frames: list[torch.Tensor] = []
    model.setup_caches(bs_size)  # KV caches required before generate_frame

    autocast_kwargs: dict[str, Any] = {
        "device_type": torch_device.type,
        "enabled": dtype is not None,
    }
    if dtype is not None:
        autocast_kwargs["dtype"] = dtype

    with torch.autocast(**autocast_kwargs):
        curr_token = model.generate_frame(
            tokens=prompt_tokens,
            tokens_mask=prompt_tokens_mask,
            input_pos=prompt_pos,
            temperature=temperature,
            topk=topk,
            cfg_scale=cfg_scale,
            continuous_segments=continuous_segment,
            starts=starts,
        )
    frames.append(curr_token[0:1])

    max_audio_frames = max_audio_length_ms // _MS_PER_FRAME

    for i in range(max_audio_frames):
        padded = (
            torch.ones(
                (curr_token.shape[0], _PARALLEL_NUMBER),
                device=torch_device,
                dtype=torch.long,
            )
            * empty_id
        )
        padded[:, :-1] = curr_token
        padded = padded.unsqueeze(1)
        padded_mask = torch.ones_like(padded, dtype=torch.bool)
        padded_mask[..., -1] = False

        with torch.autocast(**autocast_kwargs):
            curr_token = model.generate_frame(
                tokens=padded,
                tokens_mask=padded_mask,
                input_pos=prompt_pos[..., -1:] + i + 1,
                temperature=temperature,
                topk=topk,
                cfg_scale=cfg_scale,
                continuous_segments=None,
                starts=None,
            )

        if torch.any(curr_token[0:1] >= audio_eos_id):
            break
        frames.append(curr_token[0:1])

    return torch.stack(frames).permute(1, 2, 0).squeeze(0)  # -> (num_quantizers, num_frames)


def generate_heartlib(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    """Generate audio with HeartMuLa and an optional LoRA checkpoint.

    Same (config, run_dir, log_event, update_metrics) contract as train_heartlib_lora
    (required by runtime_execute._NATIVE_GENERATORS). Loads base model + codec, injects
    LoRA weights, runs the vendor generation loop, decodes to WAV.
    """
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for HeartMuLa generation.")
    source_dir = vendor_repo / "src"
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

    from heartlib.heartcodec.modeling_heartcodec import HeartCodec  # same import pattern as heartlib.py:229-230
    from heartlib.heartmula.modeling_heartmula import HeartMuLa
    from tokenizers import Tokenizer

    variant_dir = expected_variant_dir(
        config.trainer.checkpoints_dir, config.trainer.model_variant, backend="heartlib"
    )
    import json
    tokenizer = Tokenizer.from_file(str(variant_dir / "tokenizer.json"))
    gen_config: dict[str, Any] = json.loads(
        (variant_dir / "gen_config.json").read_text(encoding="utf-8")
    )

    try:
        heartmula_dir = heartmula_model_directory(variant_dir, config.trainer.model_variant)
    except ValueError as error:
        raise ConfigError(str(error)) from error

    dtype = _precision_dtype(config.trainer.precision)
    device = config.trainer.device

    log_event("info", "model", "Loading HeartMuLa base model for generation.", None)
    model = HeartMuLa.from_pretrained(  # mirrors the trainer's loads (torch_dtype: tf 4.47)
        heartmula_dir, device_map=device, torch_dtype=dtype
    )
    # No device_map for the codec: accelerate's strict tensor-set trips on its scalar VQ
    # buffers ("initted"); plain load + .to() matches the trainer.
    codec = load_heartcodec_compatible(HeartCodec, variant_dir / "HeartCodec-oss").to(device)
    freeze_module(model)
    freeze_module(codec)

    if config.eval.adapter_path is not None:
        adapter_path = _resolve_adapter_path(config, run_dir)
        adapter_metadata = load_lora_metadata(adapter_path)
        target_modules = adapter_metadata.get("target_modules") or config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
        rank = int(adapter_metadata.get("rank", config.lora.rank))
        alpha = int(adapter_metadata.get("alpha", config.lora.alpha))
        dropout = float(adapter_metadata.get("dropout", config.lora.dropout))
        bias = str(adapter_metadata.get("bias", config.lora.bias))

        # Rebuild the exact shell recorded by training before loading its tensors.
        matched = apply_lora_adapters(
            model,
            target_modules=list(target_modules),
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            bias_mode=bias,
            **native_lora.adapter_options(config, adapter_metadata),
        )
        if not matched:
            raise ConfigError(
                "No HeartMuLa linear modules matched the requested LoRA target_modules. "
                "Check config.lora.target_modules matches what was used during training."
            )

        log_event("info", "model", f"Loading LoRA adapter from {adapter_path}.",
                  {"adapter_path": str(adapter_path), "matched_modules": matched})
        loaded = load_lora_state(model, adapter_path)  # copies tensors in-place into LoRALinear modules
        log_event(
            "info",
            "model",
            f"LoRA adapter loaded. Modules covered: {len(loaded)}.",
            {"loaded_modules": loaded},
        )
    # LoRALinear allocates its A/B on CPU and load_lora_state keeps them there; move the
    # model after adapter injection (same order as the trainer).
    model.to(device)
    rope_modules = initialize_heartlib_rope_caches(model)
    if not rope_modules:
        raise ConfigError("HeartMuLa transformer exposes no RoPE modules to initialize.")
    model.to(device)

    model.eval()

    torch.manual_seed(config.eval.seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(config.eval.seed)

    tags = config.eval.style_prompt or "pop"  # style_prompt maps to the tags field
    lyrics = config.eval.lyrics or ""
    cfg_scale = config.eval.cfg_strength
    max_audio_length_ms = (
        int(config.eval.duration_seconds * 1000)
        if config.eval.duration_seconds > 0
        else config.heartlib.max_audio_length_ms
    )
    temperature = config.heartlib.temperature
    topk = config.heartlib.topk

    log_event(
        "info",
        "generate",
        "Starting HeartMuLa generation.",
        {
            "tags": tags,
            "lyrics_chars": len(lyrics),
            "max_audio_length_ms": max_audio_length_ms,
            "cfg_scale": cfg_scale,
            "temperature": temperature,
            "topk": topk,
            "muq_embed": "zero (no audio conditioning source)",
        },
    )

    model_inputs = _build_generation_prompt(
        tokenizer=tokenizer,
        gen_config=gen_config,
        tags=tags,
        lyrics=lyrics,
        cfg_scale=cfg_scale,
    )

    with (optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"),
          native_lora.inference_stack(model, config, "lm"), torch.no_grad()):
        frames = _run_generation_loop(
            model,
            model_inputs,
            device=device,
            dtype=dtype,
            max_audio_length_ms=max_audio_length_ms,
            temperature=temperature,
            topk=topk,
            cfg_scale=cfg_scale,
            audio_eos_id=int(gen_config.get("audio_eos_id", 8193)),
            empty_id=int(gen_config.get("empty_id", 0)),
        )

    log_event(
        "info",
        "generate",
        f"Token generation complete. Frame count: {frames.shape[-1]}.",
        {"frames": int(frames.shape[-1])},
    )

    # Decode: codec.detokenize(codes, duration_secs, num_steps, ...) — flow-matching decode.
    # The decoder upsamples token conditioning x2 to the 25 Hz latent rate; an odd frame
    # count desyncs those lengths by one (tensor a (2T//2+1) vs b (2T//2)) — trim to even.
    if frames.shape[-1] % 2:
        frames = frames[..., :-1]
    torch_device = torch.device(device)
    duration_secs = frames.shape[-1] / (1000.0 / _MS_PER_FRAME)
    decode_duration = max(duration_secs, _MIN_CODEC_DURATION_SECONDS)
    with torch.no_grad():
        audio = codec.detokenize(
            frames.to(torch_device),
            duration=decode_duration,
            num_steps=config.eval.steps if config.eval.steps > 0 else 10,
            disable_progress=True,
        )

    if audio.dim() == 1:  # detokenize may return 1-D; torchaudio.save needs 2-D
        audio = audio.unsqueeze(0)
    audio = audio.to(torch.float32).cpu()
    sample_rate = int(getattr(codec, "sample_rate", _CODEC_SAMPLE_RATE))
    audio = audio[..., : int(duration_secs * sample_rate)]

    out_path = _audio_output_path(config.eval.audio_output, run_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from arrietty.training.runtime_io import save_audio_tensor

    # 48 kHz: sourced from HeartMuLaGenPipeline.postprocess (music_generation.py line 342)
    # and corroborated by HeartCodec.sample_rate attribute.
    save_audio_tensor(out_path, audio, int(sample_rate))

    log_event(
        "info",
        "generate",
        f"Generated audio saved to {out_path}.",
        {"path": str(out_path), "sample_rate": sample_rate, "shape": list(audio.shape)},
    )
    update_metrics(1, 1, {"frames": int(frames.shape[-1]), "duration_s": round(duration_secs, 2)})
