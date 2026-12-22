"""Trainer and rendering for Spectrogram Diffusion.

A neural synthesiser: MIDI in, audio out. The decoder denoises one 256-frame mel
segment at a time, conditioned on that segment's note tokens and on the mel of the
segment before it. A MelGAN vocoder turns the result into a waveform.

The objective is the stock DDPM one and the scheduler declares `epsilon`; the target
calculation is exposed directly for validation against the released weights.

LoRA touches the decoder only. The two encoders are the score's representation and the
previous segment's, and adapting them would change what the conditioning means without
changing what the model can render.
"""

from __future__ import annotations

import json
import hashlib
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model, tensor_bytes_for_audit
from arrietty.assets.spectrogram_diffusion import validate_spectrogram_diffusion_checkpoint
from arrietty.training.spectrogram_diffusion_data import (
    SpectrogramDiffusionDataset,
    collate_spectrogram_diffusion,
    generation_midi_path,
)
from arrietty.training.spectrogram_diffusion_loader import (
    build_pipeline,
    load_components,
    midi_tokens,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _tensor_sha256(tensor: Any) -> str:

    raw = tensor_bytes_for_audit(tensor)
    return hashlib.sha256(raw).hexdigest()


def _training_state_audit(decoder: Any, components: dict[str, Any]) -> dict[str, Any]:
    """Stream decoder and encoder state to keep peak memory low."""
    trainable_names = {name for name, value in decoder.named_parameters() if value.requires_grad}
    trainable: dict[str, dict[str, Any]] = {}
    trainable_digest = hashlib.sha256()
    frozen_digest = hashlib.sha256()
    frozen_tensors = 0
    modules = (
        ("decoder", decoder),
        ("notes_encoder", components["notes_encoder"]),
        ("continuous_encoder", components["continuous_encoder"]),
    )
    for module_name, module in modules:
        for name, value in module.state_dict().items():
            digest = _tensor_sha256(value)
            encoded = (
                f"{module_name}.{name}\0{value.dtype}\0{tuple(value.shape)}\0{digest}\n"
            ).encode()
            if module_name == "decoder" and name in trainable_names:
                trainable[name] = {
                    "dtype": str(value.dtype), "shape": list(value.shape), "sha256": digest,
                }
                trainable_digest.update(encoded)
            else:
                frozen_digest.update(encoded)
                frozen_tensors += 1
    if set(trainable) != trainable_names:
        missing = sorted(trainable_names - set(trainable))
        raise ConfigError(
            f"Spectrogram Diffusion state_dict omits trainable tensors: {missing[:8]}"
        )
    return {
        "trainable": trainable, "trainable_sha256": trainable_digest.hexdigest(),
        "frozen_sha256": frozen_digest.hexdigest(), "frozen_tensors": frozen_tensors,
    }


def _optimizer_step(optimizer: Any, trainable: list[Any], max_grad_norm: float) -> tuple[float, float]:
    import torch

    norm = torch.nn.utils.clip_grad_norm_(
        trainable, max_grad_norm, error_if_nonfinite=True,
    )
    grad_norm = float(norm)
    learning_rate = float(optimizer.param_groups[0]["lr"])
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise ConfigError(
            f"Spectrogram Diffusion gradient norm must be finite and positive; got {grad_norm}"
        )
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError(
            f"Spectrogram Diffusion learning rate must be finite and positive; got {learning_rate}"
        )
    optimizer.step()
    return grad_norm, learning_rate


def _validate_saved_adapter(path: Path, recorded: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from safetensors.torch import load_file

    weights_path = path / "adapter_model.safetensors"
    weights = load_file(str(weights_path), device="cpu")

    def canonical(name: str) -> str:
        return name.replace(".default.", ".")

    def unique(values: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, value in values.items():
            key = canonical(name)
            if key in result:
                raise ConfigError(f"Spectrogram Diffusion adapter name collision: {key}")
            result[key] = value
        return result

    saved = unique(weights)
    expected = unique(recorded)
    if set(saved) != set(expected):
        raise ConfigError("Spectrogram Diffusion saved adapter inventory differs from trained state")
    for name, value in saved.items():
        identity = {
            "dtype": str(value.dtype), "shape": list(value.shape),
            "sha256": _tensor_sha256(value),
        }
        if identity != expected[name]:
            raise ConfigError(f"Spectrogram Diffusion saved adapter tensor changed: {name}")
    return {
        "adapter_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "saved_tensors": len(saved),
    }


def _base_dir(config: RunConfig) -> Path:
    try:
        return validate_spectrogram_diffusion_checkpoint(
            config.trainer.checkpoints_dir, config.trainer.model_variant,
        )
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Spectrogram Diffusion PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def encode_conditioning(components: dict[str, Any], batch: dict[str, Any]) -> list:
    """Run both encoders, as the pipeline's own `encode` does."""
    tokens = batch["input_tokens"]
    tokens_encoded, tokens_mask = components["notes_encoder"](
        encoder_input_tokens=tokens, encoder_inputs_mask=tokens > 0
    )
    context_encoded, context_mask = components["continuous_encoder"](
        encoder_inputs=batch["context"], encoder_inputs_mask=batch["context_mask"]
    )
    return [(tokens_encoded, tokens_mask), (context_encoded, context_mask)]


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    from arrietty.training.spectrogram_diffusion_mel import (
        F_MAX, F_MIN, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, WIN_LENGTH,
    )

    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "spectrogram_diffusion",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "symbolic in, audio out",
                "objective": "DDPM epsilon over log-mel segments",
                "mel": {
                    "sample_rate": SAMPLE_RATE, "hop_length": HOP_LENGTH,
                    "win_length": WIN_LENGTH, "n_fft": N_FFT, "n_mels": N_MELS,
                    "frequency_range_hz": [F_MIN, F_MAX],
                },
                "note": (
                    "The mel front-end is upstream's Audio2Mel, not a fitted "
                    "approximation. An adapter is only valid for these settings."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_spectrogram_diffusion_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    base = _base_dir(config)
    components = load_components(base)
    scheduler = components["scheduler"]

    for name in ("notes_encoder", "continuous_encoder"):
        module = components[name].to(device)
        module.requires_grad_(False)
        module.eval()
    decoder = get_peft_model(
        components["decoder"],
        LoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            bias="none",
        ),
    ).to(device)
    components["decoder"] = decoder
    with optimize_loaded_model(decoder, config, device=device, log_event=log_event, blocks=lambda: tuple(decoder.decoders)):
        trainable = [parameter for parameter in decoder.parameters() if parameter.requires_grad]
        if not trainable:
            raise ConfigError(
                "Spectrogram Diffusion LoRA matched nothing. The decoder's attention "
                "projections are named to_q / to_k / to_v; the encoders use q / k / v / o, "
                "which is a different stack and not the one adapted here."
            )
        state_before = _training_state_audit(decoder, components)

        dataset = SpectrogramDiffusionDataset(config, device="cpu")
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=collate_spectrogram_diffusion,
        )
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(decoder, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info", "launch", "Launching arrietty-native Spectrogram Diffusion.",
            {
                "segments": len(dataset), "pieces": len(dataset.rows),
                "trainable_parameters": sum(p.numel() for p in trainable),
                "objective": "DDPM epsilon over log-mel",
            },
        )

        step = 0
        decoder.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, batch in enumerate(loader):
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.no_grad():
                    encodings = encode_conditioning(components, batch)

                target = batch["target"].to(torch.float32)
                noise = torch.randn_like(target)
                timesteps = torch.randint(
                    0, scheduler.config.num_train_timesteps, (target.shape[0],), device=device
                ).long()
                noisy = scheduler.add_noise(target, noise, timesteps)
                # The decoder takes time in [0, 1), as the sampler rescales it.
                predicted = decoder(
                    encodings_and_masks=encodings,
                    decoder_input_tokens=noisy,
                    decoder_noise_time=timesteps.float() / scheduler.config.num_train_timesteps,
                )
                loss = torch.nn.functional.mse_loss(predicted.float(), noise)
                if not torch.isfinite(loss):
                    raise ConfigError(
                        f"Spectrogram Diffusion loss is non-finite before optimizer step {step + 1}"
                    )
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    grad_norm, learning_rate = _optimizer_step(
                        optimizer, trainable, config.trainer.max_grad_norm,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {
                        "loss": float(loss.detach()), "grad_norm": grad_norm,
                        "learning_rate": learning_rate, "optimizer_steps": float(step),
                        "epoch": epoch + 1.0,
                    })

    state_after = _training_state_audit(decoder, components)
    changed_trainable = sorted(
        name for name, digest in state_after["trainable"].items()
        if state_before["trainable"].get(name) != digest
    )
    if state_before["frozen_sha256"] != state_after["frozen_sha256"]:
        raise ConfigError("Spectrogram Diffusion training changed frozen model state")
    if not any("lora_B" in name for name in changed_trainable):
        raise ConfigError("Spectrogram Diffusion training did not update any lora_B tensor")

    adapter = run_dir / "final_adapter"
    decoder.save_pretrained(str(adapter))
    _adapter_metadata(adapter, base, config)
    saved_adapter = _validate_saved_adapter(adapter, state_after["trainable"])
    audit_path = adapter / "training_audit.json"
    audit_path.write_text(json.dumps({
        "format_version": 1, "optimizer_steps": step,
        "frozen_before_sha256": state_before["frozen_sha256"],
        "frozen_after_sha256": state_after["frozen_sha256"],
        "frozen_tensors": state_after["frozen_tensors"],
        "trainable_before": state_before["trainable"],
        "trainable_after": state_after["trainable"],
        "trainable_before_sha256": state_before["trainable_sha256"],
        "trainable_after_sha256": state_after["trainable_sha256"],
        "changed_trainable": changed_trainable,
        **saved_adapter,
    }, indent=2), encoding="utf-8")
    log_event(
        "info", "complete", "Spectrogram Diffusion LoRA training completed.",
        {
            "adapter": str(adapter), "base": str(base), "optimizer_steps": step,
            "training_audit": str(audit_path), "changed_trainable": len(changed_trainable),
            "frozen_equal": True,
        },
    )


def generate_spectrogram_diffusion(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Render a score to audio."""
    import numpy as np
    import soundfile as sf
    import torch
    from peft import PeftModel

    section = config.spectrogram_diffusion
    score = section.midi_source
    if score is None:
        score = generation_midi_path(config)
    if not score.is_file():
        raise ConfigError(f"Spectrogram Diffusion generation MIDI file is missing: {score}")
    # Parse and segment the score before model loading so malformed MIDI fails early.
    tokens = midi_tokens(score)
    if section.max_generated_segments:
        tokens = tokens[: section.max_generated_segments]
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    base = _base_dir(config)
    components = load_components(base)
    adapter = _adapter_dir(config.eval.adapter_path).resolve() if config.eval.adapter_path else None
    components["decoder"] = (PeftModel.from_pretrained(
        components["decoder"], str(adapter)
    ).merge_and_unload() if adapter else components["decoder"])
    pipeline = build_pipeline(components).to(device)
    pipeline.set_progress_bar_config(disable=True)
    decoder = pipeline.decoder
    freeze_loaded_model(decoder)

    with optimize_loaded_model(decoder, config, device=device, log_event=log_event, blocks=lambda: tuple(decoder.decoders), mode="generate"), torch.no_grad():
        result = pipeline(
            tokens,
            generator=torch.Generator(device=device).manual_seed(config.eval.seed),
            num_inference_steps=section.num_inference_steps,
        )
    audio = np.asarray(result.audios).reshape(-1)

    from arrietty.training.spectrogram_diffusion_mel import SAMPLE_RATE

    configured = config.eval.audio_output or (run_dir / "spectrogram_diffusion.wav")
    wav = configured if configured.suffix else configured / "spectrogram_diffusion.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), audio, SAMPLE_RATE, subtype="PCM_16")

    seconds = audio.shape[-1] / SAMPLE_RATE
    log_event(
        "info", "sample", "Spectrogram Diffusion rendered the score.",
        {
            "path": str(wav), "source": str(score), "segments": len(tokens),
            "seconds": round(seconds, 3), "sample_rate": SAMPLE_RATE,
            "steps": section.num_inference_steps, "adapter": str(adapter) if adapter else None,
        },
    )
    update_metrics(1, 1, {"output": str(wav), "seconds": float(seconds),
                          "segments": float(len(tokens))})
