from __future__ import annotations

from arrietty.training.music_guidance import projected_sampler

import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch

from arrietty.training import lora_utils as native_lora
from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.diffrhythm2_inputs import resolve_style, validate_lyrics
from arrietty.training.diffrhythm2_helpers import CNENTokenizer, _parse_lyrics, _style_embedding
from arrietty.training.lora_utils import apply_lora_adapters, freeze_module, load_lora_metadata, load_lora_state
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.diffrhythm_runtime import _load_local_muq


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


def _audio_output_path(audio_output: Path | None, run_dir: Path) -> Path:
    if audio_output is None:
        return run_dir / "eval" / "generated.wav"
    if audio_output.suffix:
        return audio_output
    return audio_output / "generated.wav"


def _precision_dtype(precision: str) -> "torch.dtype | None":
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _decoder_sample_rate(decoder: Any) -> int:
    sample_rate = int(decoder.h.sampling_rate)
    if sample_rate <= 0:
        raise ConfigError("DiffRhythm2 decoder sampling_rate must be positive.")
    return sample_rate


def run_diffrhythm2_with_steering(model: Any, fn: Callable[[], Any], slots: Any = None, *, orthogonalize: bool = True) -> Any:
    """Run a DiffRhythm2 DiT callable inside an optional MusicRFM SteeringHookSession."""
    from arrietty.training.activation_steering import steering_session_or_noop

    with steering_session_or_noop(model, slots, backend_id="diffrhythm2", orthogonalize=orthogonalize):
        return fn()


def generate_diffrhythm2(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
    steering_slots: Any = None,
) -> None:
    validate_lyrics(config.eval.lyrics)
    style_value = resolve_style(config.eval.reference_audio or config.eval.style_prompt)
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for DiffRhythm2.")
    if str(vendor_repo) not in sys.path:
        sys.path.insert(0, str(vendor_repo))

    from muq import MuQMuLan
    from safetensors.torch import load_file
    from diffrhythm2.cfm import CFM
    from diffrhythm2.backbones.dit import DiT
    from bigvgan.model import Generator

    adapter_path = config.eval.adapter_path

    # If adapter_path is a dir and checkpoint_step given, descend into the step subdir.
    # load_lora_state handles a dir containing lora.pt directly, so this only resolves
    # the explicit step-XXXXXX sub-directory case.
    if adapter_path and adapter_path.is_dir() and config.eval.checkpoint_step is not None:
        candidate = adapter_path / f"step-{config.eval.checkpoint_step:06d}" / "lora.pt"
        if candidate.exists():
            adapter_path = candidate

    log_event(
        "info",
        "generate",
        "Starting DiffRhythm2 LoRA generation.",
        {"adapter_path": str(adapter_path) if adapter_path else None, "duration_seconds": config.eval.duration_seconds},
    )

    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="diffrhythm2")
    model_config = json.loads((variant_dir / "config.json").read_text(encoding="utf-8"))
    model_config["use_flex_attn"] = False

    device = torch.device(config.trainer.device)
    model = CFM(
        transformer=DiT(**model_config),
        num_channels=model_config["mel_dim"],
        block_size=model_config["block_size"],
    ).to(device)
    model.load_state_dict(load_file(variant_dir / "model.safetensors"))

    freeze_module(model)
    if adapter_path is not None:
        lora_meta = load_lora_metadata(adapter_path)
        meta_targets = lora_meta.get("target_modules")
        target_modules = (
            list(meta_targets)
            if isinstance(meta_targets, (list, tuple)) and meta_targets
            else (config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"])
        )
        rank = int(lora_meta.get("lora_rank", lora_meta.get("rank", config.lora.rank)))
        alpha = int(lora_meta.get("lora_alpha", lora_meta.get("alpha", config.lora.alpha)))
        matched = apply_lora_adapters(
            model.transformer,
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
            dropout=config.lora.dropout,
            bias_mode=config.lora.bias,
            **native_lora.adapter_options(config, lora_meta),
        )
        if not matched:
            raise ConfigError("No DiffRhythm2 linear modules matched the requested LoRA target_modules.")

        # save_lora_checkpoint keys are scoped to the full CFM model (transformer.* prefix),
        # so load into the full model even though adapters live under model.transformer.
        load_lora_state(model, adapter_path)
    # LoRA params (and loaded weights) are created on CPU; move the whole model to device.
    model.to(device)
    model.eval()

    decoder = Generator(str(variant_dir / "decoder.json"), str(variant_dir / "decoder.bin")).to(device)
    mulan = _load_local_muq(MuQMuLan, config.trainer.checkpoints_dir / "muq").to(device)

    tokenizer = CNENTokenizer(
        vendor_repo, config.trainer.checkpoints_dir / "g2p" / "poly_bert_model.onnx"
    )
    text_tokens = _parse_lyrics(tokenizer, config.eval.lyrics).unsqueeze(0).to(device)
    style = _style_embedding(mulan, style_value, device)

    torch.manual_seed(config.eval.seed)

    duration_frames = max(1, int(config.eval.duration_seconds * 5))
    dtype = _precision_dtype(config.trainer.precision)
    use_amp = dtype is not None and str(config.trainer.device).startswith("cuda")
    from arrietty.training.activation_steering import steering_session_or_noop

    active_steering = steering_slots if steering_slots is not None else getattr(config.diffrhythm2, "steering_slots", None)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer",
                               blocks=model.transformer.transformer_blocks), \
            projected_sampler(model.transformer, config.diffrhythm2, "diffrhythm2"), \
            steering_session_or_noop(model, active_steering, backend_id="diffrhythm2"), \
            native_lora.inference_stack(model, config, "dit"), torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp, dtype=dtype):
        latent = model.sample_block_cache(
            text=text_tokens,
            duration=duration_frames,
            style_prompt=style.unsqueeze(0),
            steps=config.eval.steps,
            cfg_strength=config.eval.cfg_strength,
            process_bar=False,
        ).transpose(1, 2)
        audio = decoder.decode_audio(latent.float(), overlap=5, chunk_size=20).squeeze(0).float().cpu()

    out_path = _audio_output_path(config.eval.audio_output, run_dir)
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(
        out_path,
        audio,
        int(_decoder_sample_rate(decoder)),
        subtype="PCM_16",
    )

    log_event(
        "info",
        "generate",
        "DiffRhythm2 generation complete.",
        {"output_path": str(out_path), "duration_seconds": config.eval.duration_seconds},
    )
    update_metrics(1, 1, {"generated": 1, "output_path": str(out_path)})
