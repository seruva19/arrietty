"""Trainer and generation for SongEcho.

The step is upstream's: `t = sigmoid(randn)`, `alpha, sigma = cos, sin (t pi / 2)`, v-target
`alpha * noise - sigma * latents`, MSE; the T5 text and duration embeddings computed without gradient; the
melody features resampled to the 1024 latent frames, dropped per example by upstream's recipe, and fed to
every cross-attention as `encoder_hidden_states_con`. Only the FiLM projections and the melody encoder
train. VAE latents and melody curves are computed once per clip before the loop, as upstream precomputes
them, and the VAE is moved off the GPU for the loop.

Training starts from the released adapters by default (`songecho.init: release`), or from upstream's
zero-initialised FiLM (`zero`), whose scale and shift start at zero so the frozen model is unchanged at
step 0.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.songecho import SAMPLE_RATE, WINDOW_SECONDS
from arrietty.assets.songecho import RELEASE, base_dir, release_dir, verify_base
from arrietty.training import encoder_cache
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.songecho_data import drop_conditions, melody_indices, prepare_clip, read_rows
from arrietty.training.songecho_runtime import (
    adapter_dir,
    alphas_sigmas,
    build_melody_encoder,
    encode_melody,
    install_processors,
    load_adapter,
    load_pipeline,
    load_vendor,
    save_adapter,
    vendor_root,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _dtype(precision: str) -> Any:
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def diffusion_loss(pipe: Any, latents: Any, features: Any, captions: list[str], device: Any, dtype: Any,
                   *, t: Any = None, noise: Any = None) -> Any:
    """One upstream training-step loss, with optional fixed `t` and `noise`."""
    import torch
    import torch.nn.functional as F
    from diffusers.models.embeddings import get_1d_rotary_pos_embed

    batch = latents.shape[0]
    if t is None:
        t = torch.sigmoid(torch.randn(batch)).to(device)
    alphas, sigmas = alphas_sigmas(t)
    alphas, sigmas = alphas[:, None, None], sigmas[:, None, None]
    if noise is None:
        noise = torch.randn_like(latents)
    noisy = latents * alphas + noise * sigmas
    targets = alphas * noise - sigmas * latents
    with torch.no_grad():
        prompt_embeds = pipe.encode_prompt(prompt=captions, device=device, do_classifier_free_guidance=False)
        start, end = pipe.encode_duration([0] * batch, [WINDOW_SECONDS] * batch, device=device,
                                          do_classifier_free_guidance=False, batch_size=batch)
    duration_embeds = torch.cat([start, end], dim=2).float()
    text_embeds = torch.cat([prompt_embeds, start, end], dim=1)
    rotary = get_1d_rotary_pos_embed(pipe.transformer.config.attention_head_dim // 2,
                                     latents.shape[2] + duration_embeds.shape[1], use_real=True, repeat_interleave_real=False)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
        prediction = pipe.transformer(noisy, t, encoder_hidden_states=text_embeds, encoder_hidden_states_con=features.transpose(1, 2),
                                      global_hidden_states=duration_embeds, rotary_embedding=rotary, return_dict=False)[0]
    return F.mse_loss(prediction.float(), targets.float(), reduction="mean")


def prepare_corpus(upstream: Any, pipe: Any, rows: list[dict[str, Any]], work: Path, device: Any, rng: random.Random) -> list[dict[str, Any]]:
    import torch

    corpus = []
    for index, row in enumerate(rows):
        clip_path = work / f"{index:06d}.wav"
        audio = prepare_clip(row["audio"], clip_path, rng=rng)
        with torch.no_grad():
            latents = pipe.vae.encode(audio.unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)).latent_dist.sample()
        corpus.append({
            "latents": latents[0].float().cpu(),
            "melody": torch.from_numpy(melody_indices(upstream, clip_path)),
            "caption": row["caption"],
        })
    return corpus


def build_model(config: RunConfig, device: Any, *, for_training: bool) -> tuple[Any, Any, dict[str, Any], Any]:
    import torch

    section, variant = config.songecho, config.trainer.model_variant
    root = Path(config.trainer.checkpoints_dir)
    verify_base(root)
    base = base_dir(root)
    upstream = load_vendor(vendor_root(config))
    pipe = load_pipeline(upstream, base, _dtype(config.trainer.precision), device)
    for module in (pipe.vae, pipe.text_encoder, pipe.projection_model, pipe.transformer):
        module.requires_grad_(False)
    zero = for_training and section.init == "zero"
    film = install_processors(upstream, pipe.transformer, variant, zero=zero)
    encoder = build_melody_encoder(upstream, variant).to(device=device, dtype=torch.float32)
    return upstream, pipe, film, encoder


def train_songecho(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    section, variant = config.songecho, config.trainer.model_variant
    device = torch.device(config.trainer.device)
    dtype = _dtype(config.trainer.precision)
    rng = _seed(config.eval.seed)
    rows = read_rows(config)
    upstream, pipe, film, encoder = build_model(config, device, for_training=True)
    root = Path(config.trainer.checkpoints_dir)
    if section.init == "release":
        loaded = load_adapter(release_dir(root, variant), film, encoder)
    else:
        loaded = 0

    cache = None
    if encoder_cache.enabled(config):
        def _songecho_key(row: dict[str, Any]) -> Any:
            return encoder_cache.identity((row["audio"], row["caption"]))

        def _songecho_encode(row: dict[str, Any], *, crop_index: int, seed: int) -> dict[str, Any]:
            clip_rng = random.Random(seed) if crop_index else rng
            if crop_index:
                torch.manual_seed(seed)
            clip_path = run_dir / "songecho_clips" / f"cache_{crop_index}_{seed}.wav"
            audio = prepare_clip(row["audio"], clip_path, rng=clip_rng)
            with torch.no_grad():
                latents = pipe.vae.encode(audio.unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)).latent_dist.sample()
            return {
                "latents": latents[0].float().cpu(),
                "melody": torch.from_numpy(melody_indices(upstream, clip_path)),
                "caption": row["caption"],
            }

        def _songecho_release() -> None:
            pipe.vae.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        with torch.random.fork_rng(devices=encoder_cache.rng_devices(device)):
            cache = encoder_cache.EncoderCache(
                config, rows, _songecho_encode, _songecho_release, log_event,
                device=device, section=(section.init, variant), rate=SAMPLE_RATE,
                duration=WINDOW_SECONDS, key=_songecho_key,
            )
        corpus = [cache.get(i, 0) for i in range(len(rows))]
    else:
        corpus = prepare_corpus(upstream, pipe, rows, run_dir / "songecho_clips", device, rng)
        pipe.vae.to("cpu")
        torch.cuda.empty_cache() if device.type == "cuda" else None
    trainable = [p for processor in film.values() for p in processor.parameters()] + list(encoder.parameters())
    for parameter in trainable:
        parameter.requires_grad_(True)
    with optimize_loaded_model(pipe.transformer, config, device=device, log_event=log_event):
        optimizer = torch.optim.AdamW(trainable, lr=config.trainer.learning_rate, betas=(0.9, 0.999), eps=1e-8,
                                      weight_decay=config.trainer.weight_decay)
        warmup = max(0, config.trainer.warmup_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup) if warmup else 1.0)
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        batches_per_epoch = math.ceil(len(corpus) / batch_size)
        total = max(1, math.ceil(batches_per_epoch / accumulation) * config.trainer.epochs)
        log_event("info", "launch", "Launching arrietty-native SongEcho.", {
            "variant": variant, "init": section.init, "released_tensors_loaded": loaded, "clips": len(corpus),
            "latent_shape": list(corpus[0]["latents"].shape), "melody_frames": int(corpus[0]["melody"].shape[1]),
            "trainable_parameters": sum(p.numel() for p in trainable), "condition_dropout": section.condition_dropout,
        })
        metadata = {
            "backend": "songecho", "variant": variant, "init": section.init,
            "release": f"{RELEASE[0]}@{RELEASE[1]}",
            "terms": "SongEcho release: MIT. The Stable Audio Open 1.0 base remains under the Stability AI Community License.",
        }

        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(corpus)))
            rng.shuffle(order)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for position in range(batches_per_epoch):
                chosen = [
                    (cache.get(i, epoch - 1, position) if cache is not None else corpus[i])
                    for i in order[position * batch_size:(position + 1) * batch_size]
                ]
                latents = torch.stack([item["latents"] for item in chosen]).to(device)
                features = encode_melody(encoder, torch.stack([item["melody"] for item in chosen]).to(device))
                captions = [item["caption"] for item in chosen]
                if section.condition_dropout:
                    captions = drop_conditions(captions, features, rng)
                loss = diffusion_loss(pipe, latents, features, captions, device, dtype)
                if not torch.isfinite(loss):
                    raise ConfigError(f"SongEcho loss is not finite at epoch {epoch}")
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                if (position + 1) % accumulation == 0 or position + 1 == batches_per_epoch:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total, {"loss": losses[-1], "epoch": float(epoch)})
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"SongEcho epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                save_adapter(run_dir / "checkpoints" / f"epoch-{epoch:04d}", film, encoder, metadata)

        if cache is not None:
            cache.finish()
        final = run_dir / "final_adapter"
        save_adapter(final, film, encoder, metadata)
        log_event("info", "complete", "SongEcho adapters trained.", {"adapter": str(final)})


def melody_condition(upstream: Any, encoder: Any, reference: Path, work: Path, device: Any) -> Any:
    """Upstream's three-way guidance condition: blank, blank, melody - (3, 1024, width)."""
    import torch

    clip_path = work / "songecho_melody.wav"
    prepare_clip(reference, clip_path, rng=None)
    indices = torch.from_numpy(melody_indices(upstream, clip_path)).unsqueeze(0).to(device)
    with torch.no_grad():
        features = encode_melody(encoder, indices)
    blank = torch.zeros_like(features)
    return torch.cat([blank, blank, features], dim=0).transpose(1, 2)


def generate_songecho(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch

    section, variant = config.songecho, config.trainer.model_variant
    if section.melody_path is None:
        raise ConfigError("songecho.melody_path is required: SongEcho follows the melody of a reference recording")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    root = Path(config.trainer.checkpoints_dir)
    source = adapter_dir(config.eval.adapter_path) if config.eval.adapter_path is not None else release_dir(root, variant)
    upstream, pipe, film, encoder = build_model(config, device, for_training=False)
    loaded = load_adapter(source, film, encoder)
    encoder.eval()
    work = run_dir / "songecho_inference"
    condition = melody_condition(upstream, encoder, Path(section.melody_path), work, device)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        pipe.transformer.requires_grad_(False)
    with torch.no_grad(), optimize_loaded_model(pipe.transformer, config, device=device, log_event=log_event, mode="infer"):
        audio = pipe(
            extracted_condition=condition, prompt=config.eval.style_prompt or section.prompt, negative_prompt=section.negative_prompt,
            num_inference_steps=section.denoise_steps, guidance_scale_text=section.guidance_text,
            guidance_scale_con=section.guidance_control, num_waveforms_per_prompt=1,
            audio_end_in_s=WINDOW_SECONDS, generator=torch.Generator().manual_seed(config.eval.seed),
        ).audios
    wave = audio[0].T.float().cpu().numpy()[: int(round(section.seconds * SAMPLE_RATE))]
    if not math.isfinite(float(abs(wave).max())):
        raise ConfigError("SongEcho produced non-finite audio")
    configured = config.eval.audio_output or (run_dir / "songecho.wav")
    output = configured if configured.suffix else configured / "songecho.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "adapter": str(source), "processor_tensors": loaded,
               "rms": float((wave**2).mean() ** 0.5)}
    log_event("info", "sample", "SongEcho wrote a cover.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
