"""Trainer and generation for TangoFlux.

By default the loss is upstream's own `TangoFlux.forward(latents, captions, duration, sft=True)`: logit-normal timesteps
from the flow-match schedule, `(1 - sigma) * latents + sigma * noise`, target `noise - latents`, per-sample MSE.
The default path samples once per clip. The cache keeps posterior parameters to resample on each visit.

What trains is LoRA on the Flux attention projections. Upstream fine-tunes the whole transformer and the
caption projection; the duration embedder is never in its optimiser, and it stays frozen here too.
Generation is upstream's `inference_flow` followed by the VAE decode and the cut to the requested length.
"""

from __future__ import annotations

from arrietty.training import encoder_cache, music_flow
from arrietty.training.music_guidance import projected_sampler

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.tangoflux import SAMPLE_RATE
from arrietty.assets.tangoflux import REPOS
from arrietty.training.tangoflux_data import read_clip, read_rows
from arrietty.training.tangoflux_runtime import build_model, load_vae, load_weights

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def encode_corpus(vae: Any, rows: list[dict[str, Any]], device: Any) -> list[dict[str, Any]]:
    import torch

    corpus = []
    for row in rows:
        waveform, duration = read_clip(row["audio"])
        with torch.no_grad():
            latents = vae.encode(waveform.unsqueeze(0).to(device)).latent_dist.sample().transpose(1, 2)
        corpus.append({"latents": latents[0].float().cpu(), "duration": duration, "caption": row["caption"]})
    return corpus


def _flow_loss(model, latents, captions, duration, flow, weights, cached=None):
    """Use the pinned Flux conditioning and noise-to-data schedule for paired and shifted draws."""
    import torch

    if cached is None:
        states, mask = model.encode_text(captions)
    else:
        def pad(key):
            return torch.nn.utils.rnn.pad_sequence([item[key] for item in cached], batch_first=True)
        states, mask = pad("states"), pad("mask")
    if model.uncondition and weights is None:
        drop = torch.rand(len(states), device=states.device) < 0.1
        if drop.any():
            if cached is None:
                null, null_mask = model.encode_text([""] * len(states))
            else:
                null, null_mask = pad("null"), pad("null_mask")
            width = max(states.size(1), null.size(1))

            def select(text, empty):
                def padded(x):
                    return torch.nn.functional.pad(x, (0, 0, 0, width - x.size(1)))
                return torch.where(drop[:, None, None], padded(empty), padded(text))

            states = select(states, null)
            mask = select(mask.unsqueeze(-1), null_mask.unsqueeze(-1)).squeeze(-1)
    pooled = model.fc(states.masked_fill(~mask.bool().unsqueeze(-1), float("nan")).nanmean(1))
    states = torch.cat((states, model.encode_duration(duration)), dim=1)
    batch, frames, _ = latents.shape
    if flow.custom_loss:
        time, noise = flow.draw(latents)
        sigma = time[:, None, None].to(latents)
    else:
        schedule = model.noise_scheduler_copy
        indices = (torch.randn(batch).sigmoid() * schedule.config.num_train_timesteps).long()
        sigma = schedule.sigmas[indices].to(latents)[:, None, None]
        time = schedule.timesteps[indices].to(latents.device) / 1000
        noise = torch.randn_like(latents)
    noisy = (1 - sigma) * latents + sigma * noise
    audio_ids = torch.arange(frames, device=latents.device)[None, :, None].expand(batch, -1, 3)
    text_ids = states.new_zeros(batch, states.shape[1], 3)

    def predict():
        return model.transformer(hidden_states=noisy, encoder_hidden_states=states, pooled_projections=pooled,
                                 img_ids=audio_ids, txt_ids=text_ids, guidance=None, timestep=time,
                                 return_dict=False)[0]

    if not flow.custom_loss:
        return torch.nn.functional.mse_loss(predict().float(), (noise - latents).float())
    return flow.loss(predict, noise - latents, time, weights=weights)


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No TangoFlux adapter found under {path}")
    return candidates[-1].parent


def train_tangoflux_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    section = config.tangoflux
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    pairs = music_flow.pairs_for(config)
    rows = (music_flow.pair_items(pairs, lambda path, p: {"audio": path, "caption": p.prompt})
            if pairs else read_rows(config))

    cache = None
    if encoder_cache.enabled(config):
        model = build_model(config)
        loaded = load_weights(model, config)
        vae = load_vae(config, device)
        model.text_encoder.eval().to(device)

        def encode(row, *, crop_index, seed):
            wave, duration = read_clip(row["audio"], seed=seed) if crop_index else read_clip(row["audio"])
            dist = vae.encode(wave.unsqueeze(0).to(device)).latent_dist
            states, mask = model.encode_text([row["caption"]])
            null, null_mask = model.encode_text([""])
            return dict(mean=dist.mean[0].T, std=dist.std[0].T, duration=duration,
                        caption=row["caption"], states=states[0], mask=mask[0], null=null[0],
                        null_mask=null_mask[0])

        def release():
            nonlocal vae
            del vae
            del model.text_encoder

        cache = encoder_cache.EncoderCache(config, rows, encode, release, log_event, device=device,
                                           section=(section, "null-mask-v2"), rate=SAMPLE_RATE, duration=30)
        corpus = list(range(len(rows)))
    else:
        vae = load_vae(config, device)
        corpus = encode_corpus(vae, rows, device)
        del vae
        torch.cuda.empty_cache() if device.type == "cuda" else None
        model = build_model(config)
        loaded = load_weights(model, config)
    if pairs:
        corpus = list(zip(corpus[:len(pairs)], corpus[len(pairs):], pairs, strict=True))
    model.uncondition = section.caption_dropout
    model.requires_grad_(False)
    native = None
    if music_flow.native_requested(config):
        native = music_flow.inject_native(config, model.transformer)
    else:
        from peft import LoraConfig, get_peft_model

        model.transformer = get_peft_model(model.transformer, LoraConfig(
            r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
        ))
    model.to(device)
    with optimize_loaded_model(model.transformer, config, device=device, log_event=log_event):
        trainable = [p for p in model.transformer.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError("TangoFlux LoRA matched nothing; the Flux attention projections are to_q / to_k / to_v / to_out.0")

        optimizer = music_flow.optimizer(model.transformer, config)
        flow = music_flow.FlowTraining(config, model.transformer, section)
        warmup = max(0, config.trainer.warmup_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup) if warmup else 1.0)
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        batches = math.ceil(len(corpus) / batch_size)
        total = max(1, math.ceil(batches / accumulation) * config.trainer.epochs)
        autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.trainer.precision == "bf16")
        log_event("info", "launch", "Launching arrietty-native TangoFlux.", {
            "variant": config.trainer.model_variant, "clips": len(corpus), "checkpoint_tensors": loaded["tensors"],
            "trainable_parameters": sum(p.numel() for p in trainable), "caption_dropout": section.caption_dropout,
        })

        step = 0
        model.transformer.train()
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(corpus)))
            rng.shuffle(order)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for position in range(batches):
                chosen = [corpus[i] for i in order[position * batch_size:(position + 1) * batch_size]]
                weights = None
                if pairs:
                    weights = [entry[2].weight for entry in chosen]
                    chosen = [entry[i] for i in (0, 1) for entry in chosen]
                if cache:
                    chosen = [cache.get(i, epoch - 1, position) for i in chosen]
                    latents = torch.stack([x["mean"] + x["std"] * torch.randn_like(x["mean"]) for x in chosen])
                else:
                    latents = torch.stack([item["latents"] for item in chosen]).to(device)
                duration = torch.tensor([item["duration"] for item in chosen], device=device)
                with autocast:
                    captions = [item["caption"] for item in chosen]
                    if flow.custom_loss or cache:
                        loss = _flow_loss(model, latents, captions, duration, flow, weights, chosen if cache else None)
                    else:
                        loss, _, _, _ = model(latents, captions, duration=duration, sft=True)
                if not torch.isfinite(loss):
                    raise ConfigError(f"TangoFlux loss is not finite at epoch {epoch}")
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                if (position + 1) % accumulation == 0 or position + 1 == batches:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total, {**flow.step(), "loss": losses[-1], "epoch": float(epoch)})
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"TangoFlux epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

        if cache:
            cache.finish()
        final = run_dir / "final_adapter"
        flow.finalize()
        if native:
            native.save(model.transformer, final)
        else:
            model.transformer.save_pretrained(str(final))
        repo_id, revision = REPOS[config.trainer.model_variant]
        metadata = json.loads((final / "adapter_config.json").read_text(encoding="utf-8"))
        metadata["arrietty"] = {
            "backend": "tangoflux", "variant": config.trainer.model_variant, "base": f"{repo_id}@{revision}",
            "terms": "Non-commercial research use under the Stability AI Community License. Powered by Stability AI.",
        }
        (final / "adapter_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        log_event("info", "complete", "TangoFlux LoRA training completed.", {"adapter": str(final)})


def generate_tangoflux(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch

    section = config.tangoflux
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model = build_model(config)
    load_weights(model, config)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        if not music_flow.load_native(model.transformer, adapter, "tangoflux", config.trainer.model_variant):
            from peft import PeftModel

            model.transformer = PeftModel.from_pretrained(model.transformer, str(adapter))
    model.to(device).eval()
    vae = load_vae(config, device)
    prompt = config.eval.style_prompt or section.prompt
    model.transformer.requires_grad_(False)
    base = model.transformer.get_base_model() if hasattr(model.transformer, "get_base_model") else model.transformer
    with (optimize_loaded_model(model.transformer, config, device=device, log_event=log_event, mode="generate"),
          music_flow.stack(base, config), projected_sampler(model.transformer, section, "tangoflux"), torch.no_grad()):
        latents = model.inference_flow(prompt, num_inference_steps=section.steps, guidance_scale=section.guidance_scale,
                                       duration=section.seconds, seed=config.eval.seed, disable_progress=True)
        wave = vae.decode(latents.transpose(2, 1)).sample.float().cpu()[0]
    wave = wave[:, : int(section.seconds * SAMPLE_RATE)].numpy().T
    if not math.isfinite(float(abs(wave).max())):
        raise ConfigError("TangoFlux produced non-finite audio")
    configured = config.eval.audio_output or (run_dir / "tangoflux.wav")
    output = configured if configured.suffix else configured / "tangoflux.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "adapter": str(adapter) if adapter else None,
               "rms": float((wave**2).mean() ** 0.5)}
    log_event("info", "sample", "TangoFlux wrote audio.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
