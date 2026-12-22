"""Trainer and generation for SonicMaster.

The objective is flow matching between a degraded latent and its clean counterpart. What
this module carries is the inference path, which has one property that every other
flow-matching backend here contradicts.

**The flow starts at the degraded audio.** `inference_flow` is handed the *encoded
input* as its initial latent and integrates forward from there; there is no noise
anywhere in the loop. Start from `randn_like` instead - which is what every other
flow-matching model in this catalogue does, and what the function signature invites -
and the output is a well-mastered track with no relationship to the recording that was
submitted. It sounds fine. It is the wrong piece of music.

**The chunk overlap does two jobs.** Audio is cut into 30-second chunks with a 10-second
overlap. The tail of each *decoded* chunk is re-encoded and handed to the next chunk as
`audiocond_latents`, so the next chunk continues the same mastering decisions; and the
same region is crossfaded when the chunks are stitched. One setting, two effects.

**Guidance is off at upstream's default.** `classifier_free_guidance = guidance_scale >
1.0`, and the default is exactly 1.0 - so the unconditional branch is never computed and
the knob does nothing until it is raised. Worth knowing before concluding that guidance
has no effect on this model.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.sonicmaster import CHANNELS, SAMPLE_RATE
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.sonicmaster_data import (
    SonicMasterManifestDataset,
    collate_sonicmaster,
)
from arrietty.training.sonicmaster_runtime import (
    build_model,
    load_vae,
    load_weights,
    upstream_context,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No SonicMaster PEFT adapter found under {path}")
    return candidates[-1].parent


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "sonicmaster",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "degraded audio in, mastered audio out",
                "objective": "flow matching from the degraded latent to the clean one",
                "conditioning": (
                    "a plain-language instruction through flan-t5-large, plus a pooled "
                    "embedding of the degraded latent itself"
                ),
                "sample_rate": SAMPLE_RATE,
                "channels": CHANNELS,
                "terms": (
                    "SonicMaster and flan-t5-large are Apache-2.0. The Oobleck VAE "
                    "weights remain governed by the Stability AI Community License."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def prepare_audio(waveform: Any, sample_rate: int) -> Any:
    """Two channels at 44.1 kHz, which is what the VAE was trained on.

    Mono is duplicated rather than rejected - upstream does the same - and anything
    wider than stereo is truncated to the first two channels. Both are lossy in a way
    worth being explicit about: a mono file comes back as dual mono, and a 5.1 mix comes
    back as its front pair.
    """
    import torchaudio

    if waveform.ndim != 2 or waveform.shape[0] == 0 or waveform.shape[1] == 0:
        raise ConfigError("SonicMaster source audio must contain at least one channel and one sample")
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > CHANNELS:
        waveform = waveform[:CHANNELS, :]
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
    return waveform


def chunk_audio(waveform: Any, chunk: int, overlap: int) -> list[Any]:
    """Fixed-length chunks with a constant stride, zero-padded at the end."""
    import torch

    stride = chunk - overlap
    chunks = []
    start = 0
    total = waveform.shape[1]
    while start < total:
        piece = waveform[:, start : start + chunk]
        if piece.shape[1] < chunk:
            piece = torch.nn.functional.pad(piece, (0, chunk - piece.shape[1]))
        chunks.append(piece)
        start += stride
    return chunks


def crossfade(chunks: list[Any], overlap: int) -> Any:
    """Stitch decoded chunks with a linear crossfade over the overlap."""
    import torch

    final = chunks[0]
    for piece in chunks[1:]:
        previous = final[:, :, -overlap:]
        current = piece[:, :, :overlap]
        alpha = torch.linspace(1.0, 0.0, steps=overlap).view(1, 1, -1).to(final.device)
        blended = previous * alpha + current * (1.0 - alpha)
        final = torch.cat([final[:, :, :-overlap], blended, piece[:, :, overlap:]], dim=2)
    return final


def master_audio(
    model: Any, vae: Any, waveform: Any, section: Any, *, seed: int, device: Any
) -> tuple[Any, dict[str, float]]:
    """Upstream's chunked inference, with the carried conditioning."""
    import torch

    chunk = section.chunk_seconds * SAMPLE_RATE
    overlap = section.overlap_seconds * SAMPLE_RATE
    pieces = chunk_audio(waveform.to(device), chunk, overlap)

    latents = []
    for piece in pieces:
        with torch.no_grad():
            latents.append(vae.encode(piece.unsqueeze(0)).latent_dist.mode())
    degraded = torch.cat(latents, dim=0)

    decoded = []
    carried = None
    for index in range(degraded.shape[0]):
        # The starting latent IS the degraded audio. See the module docstring.
        start = degraded[index].unsqueeze(0).transpose(1, 2)
        with torch.no_grad():
            result = model.inference_flow(
                start,
                section.prompt,
                audiocond_latents=carried,
                num_inference_steps=section.num_inference_steps,
                timesteps=None,
                guidance_scale=section.guidance_scale,
                duration=section.chunk_seconds,
                seed=seed,
                disable_progress=True,
                num_samples_per_prompt=1,
                callback_on_step_end=None,
                solver=section.solver,
            )
            wave = torch.clamp(vae.decode(result.transpose(2, 1)).sample, -1.0, 1.0)
            decoded.append(wave.cpu())
            # The tail becomes the next chunk's conditioning - the same region the
            # crossfade will later blend.
            carried = vae.encode(wave[:, :, -overlap:]).latent_dist.mode().transpose(1, 2)

    final = crossfade([piece.to(device) for piece in decoded], overlap)

    # Trim back to the input length. The last chunk is zero-padded to a full 30 seconds,
    # so without this a 30-second recording comes back as 50 - two chunks stitched, the
    # tail of the second being the model's rendering of silence. Upstream does not trim.
    original = waveform.shape[-1]
    trimmed = final[..., :original]
    statistics = {
        "chunks": float(len(pieces)),
        "seconds": float(trimmed.shape[-1] / SAMPLE_RATE),
        "padded_seconds": float((final.shape[-1] - original) / SAMPLE_RATE),
        "guidance_active": float(section.guidance_is_active()),
    }
    return trimmed.squeeze(0).cpu(), statistics


def train_sonicmaster_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        model = build_model(upstream, config)
        base = load_weights(model, config)
        vae = load_vae(config, device)
        model = model.to(device)
        # Frozen upstream, and the instruction encoder is not what a small corpus should
        # move.
        for parameter in model.text_encoder.parameters():
            parameter.requires_grad = False
        model.text_encoder.eval()

        wrapped = get_peft_model(
            model,
            LoraConfig(
                r=config.lora.rank,
                lora_alpha=config.lora.alpha,
                lora_dropout=config.lora.dropout,
                target_modules=list(config.lora.target_modules),
                bias="none",
            ),
        ).to(device)
        trainable = [p for p in wrapped.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError(
                "SonicMaster LoRA matched nothing. The backbone is a "
                "`FluxTransformer2DModel`, whose projections are to_q / to_k / to_v / "
                "to_out.0 - the diffusers naming, not GPT-2's c_attn."
            )
        reached = [
            name for name, parameter in wrapped.named_parameters()
            if parameter.requires_grad and "text_encoder" in name
        ]
        if reached:
            raise ConfigError(
                f"the LoRA configuration reached the frozen text encoder: {reached[:3]}"
            )

        dataset = SonicMasterManifestDataset(config, vae, device)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=0,  # the VAE encode happens in __getitem__, on the GPU
            collate_fn=collate_sonicmaster,
        )
        with optimize_loaded_model(model.transformer, config, device=device, log_event=log_event):
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
            accumulation = max(1, config.trainer.gradient_accumulation)
            total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)

            log_event(
                "info", "launch", "Launching arrietty-native SonicMaster.",
                {
                    **dataset.report(),
                    "trainable_parameters": sum(p.numel() for p in trainable),
                    "sample_rate": SAMPLE_RATE,
                    "channels": CHANNELS,
                },
            )

            step = 0
            wrapped.train()
            for epoch in range(config.trainer.epochs):
                optimizer.zero_grad(set_to_none=True)
                for position, batch in enumerate(loader):
                    clean, degraded, prompts = batch
                    # `forward` returns (loss, raw_model_loss, raw_ref_loss, implicit_acc);
                    # the last three are DPO diagnostics and are 0 for this objective.
                    #
                    # Place duration on the model device before upstream `encode_duration` uses it.
                    loss = wrapped(
                        clean.to(device), degraded.to(device), list(prompts),
                        duration=torch.tensor(
                            [config.sonicmaster.chunk_seconds], device=device
                        ),
                    )[0]
                    (loss / accumulation).backward()

                    if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        update_metrics(
                            step, total_steps,
                            {"loss": float(loss.detach()), "epoch": epoch + 1.0},
                        )

            adapter = run_dir / "final_adapter"
            wrapped.save_pretrained(str(adapter))
            _adapter_metadata(adapter, base, config)
            log_event(
                "info", "complete", "SonicMaster LoRA training completed.",
                {"adapter": str(adapter), "base": str(base)},
            )


def generate_sonicmaster(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Master one recording according to the instruction."""
    import soundfile as sf
    import torch
    import torchaudio

    section = config.sonicmaster
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    # User media is cheaper to validate than the backbone, text encoder, VAE and
    # adapter. An existing but damaged file must fail before those are loaded.
    try:
        waveform, sample_rate = torchaudio.load(str(section.source_audio))
    except (OSError, RuntimeError) as exc:
        raise ConfigError(f"SonicMaster cannot decode source audio {section.source_audio}: {exc}") from exc
    original_channels, original_rate = waveform.shape[0], sample_rate
    waveform = prepare_audio(waveform, sample_rate)

    from peft import PeftModel

    with upstream_context(config) as upstream:
        model = build_model(upstream, config)
        load_weights(model, config)
        vae = load_vae(config, device)
        if config.eval.adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
        merged = model.to(device).eval()

        # `inference_flow` seeds torch globally from whatever it is handed, so the
        # run's seed is passed in rather than read off the section - the config section
        # has `slots=True` and no seed field, and adding one would duplicate eval.seed.
        if getattr(config.trainer, "quantization_mode", "none") != "none":
            merged.transformer.requires_grad_(False)
        with optimize_loaded_model(merged.transformer, config, device=device, log_event=log_event, mode="infer"):
            mastered, statistics = master_audio(
                merged, vae, waveform, section, seed=config.eval.seed, device=device
            )

        configured = config.eval.audio_output or (run_dir / "sonicmaster.wav")
        wav = configured if configured.suffix else configured / "sonicmaster.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav), mastered.numpy().T, SAMPLE_RATE, subtype="PCM_16")

        log_event(
            "info", "sample", "SonicMaster mastered the recording.",
            {
                "path": str(wav),
                "source": str(section.source_audio),
                "prompt": section.prompt,
                "input_channels": original_channels,
                "input_sample_rate": original_rate,
                "chunks": int(statistics["chunks"]),
                "seconds": round(statistics["seconds"], 2),
                "padding_trimmed_seconds": round(statistics["padded_seconds"], 2),
                # Upstream's default of 1.0 disables the unconditional branch entirely.
                "guidance_active": bool(statistics["guidance_active"]),
            },
        )
        update_metrics(1, 1, {"output": str(wav), "seconds": statistics["seconds"]})
