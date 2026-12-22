"""Trainer and conversion for Fish Diffusion.

The objective is `DiffSingerLightning._step` in train mode, restated on the vendored modules: `forward_features` (content
projection + speaker embedding + log2-pitch projection + key-shift projection), then `GaussianDiffusion.train_step`: the
mel normalised from [-5, 0] to [-1, 1], a timestep drawn uniformly from 1,000 per item, `q_sample` with fresh noise, the
WaveNet's noise prediction with padded frames zeroed, smoothed L1 against the noise. Everything in the model trains
(upstream builds the optimiser over `self.parameters()`; only the vocoder is frozen, and it is not part of the model
here). AdamW (0.9, 0.98), eps 1e-9, weight decay 0.01 at base lr 1.0 with `LambdaWarmUpCosineScheduler` stepped every
step (1e-5 rising to `learning_rate` over `warmup_steps`, cosine down to `min_learning_rate` at `decay_steps`);
gradient-norm clipping at `max_grad_norm` (upstream 0.5); float32 (upstream trains with 16-bit mixed precision).

The release has no speaker table; `train.py --pretrained` loads it with `strict=False`, so the fine-tune's speaker
embeddings start from `NaiveProjectionEncoder`'s normal initialisation, as here.

Conversion follows `tools/diffusion/inference.py` without vocal separation (it needs Demucs): the source at 44.1 kHz,
loudness-normalised (peak -1 dB, then -23 LUFS, `fish_audio_preprocess.loudness_norm` on pyloudnorm), sliced at silences
(60 dB, 30 s at most); per slice the harvest pitch times 2^(key/12), ContentVec units stretched to `samples // 512 + 1`
frames, the key-shift input 0, PLMS sampling every `sampler_interval` steps and the release's NSF-HiFiGAN; slices are
written back at their offsets into a buffer of the source's length, which is loudness-normalised again.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.fish_diffusion import BETAS, EPS, HOP_LENGTH, LOUDNESS_LUFS, LR_START, PEAK_DB, SAMPLE_RATE, TIMESTEPS
from arrietty.assets.fish_diffusion import CODE, RELEASE_URL
from arrietty.training.fish_diffusion_data import augmentation_plan, clip_items, collate, load_audio, long_enough, read_clips, speaker_ids
from arrietty.training.fish_diffusion_runtime import build_runtime, forward_features, mask_from_lengths

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def batch_features(runtime: Any, model: Any, batch: dict[str, Any], **overrides: Any) -> Any:
    """`forward_features` on a collated batch; `contents`, `pitches`, `key_shift`, `speakers` (None: no speaker term) and
    `pitch_preprocessing` may be replaced, for the conditioning probes."""
    speakers = overrides.get("speakers", batch["speaker"])
    return forward_features(runtime.upstream, model, overrides.get("contents", batch["contents"]), overrides.get("pitches", batch["pitches"]),
                            overrides.get("key_shift", batch["key_shift"]), speakers, pitch_preprocessing=overrides.get("pitch_preprocessing", "log"))


def train_loss(runtime: Any, model: Any, batch: dict[str, Any]) -> Any:
    """`DiffSinger.forward` -> `GaussianDiffusion.train_step`: smoothed L1 of the noise prediction at random timesteps."""
    features = batch_features(runtime, model, batch)
    mask = mask_from_lengths(batch["lengths"], batch["mel"].shape[1])
    return model.diffusion.train_step(features, batch["mel"], mask)["loss"]


def seeded_losses(runtime: Any, model: Any, batch: dict[str, Any], seeds: range = range(4), **overrides: Any) -> dict[str, float]:
    """The same loss in eval mode with fixed timesteps and noise per seed (`p_losses` given both), averaged over the seeds;
    also the mean over timesteps below 250 and from 250, where the condition carries more of the prediction."""
    import torch

    was = model.training
    model.eval()
    diffusion = model.diffusion
    totals = {"diffusion": 0.0, "diffusion_t_lt_250": 0.0, "diffusion_t_ge_250": 0.0}
    with torch.no_grad():
        features = batch_features(runtime, model, batch, **overrides)
        x = diffusion.norm_spec(batch["mel"]).transpose(1, 2)
        cond = features.transpose(1, 2)
        mask = mask_from_lengths(batch["lengths"], batch["mel"].shape[1])
        for seed in seeds:
            generator = torch.Generator(device=x.device).manual_seed(1000 + seed)
            t = torch.randint(0, TIMESTEPS, (x.shape[0],), device=x.device, generator=generator)
            noise = torch.randn(x.shape, device=x.device, generator=generator)
            totals["diffusion"] += float(diffusion.p_losses(x, t, cond, noise=noise, mask=mask)[2]) / len(seeds)
            low = torch.arange(x.shape[0], device=x.device) % 2 == 0
            t_split = torch.where(low, t % 250, 250 + t % 750)  # half of the crops early in the chain, half late, same noise
            predicted = diffusion.p_losses(x, t_split, cond, noise=noise, mask=mask)[1].transpose(1, 2)
            for name, pick in (("diffusion_t_lt_250", low), ("diffusion_t_ge_250", ~low)):
                totals[name] += float(torch.nn.functional.smooth_l1_loss(noise[pick], predicted[pick])) / len(seeds)
    model.train(was)
    return totals


def prepare_items(runtime: Any, config: RunConfig, clips: list[tuple[Path, str]], ids: dict[str, int], rng: random.Random) -> tuple[list[dict[str, Any]], int]:
    """Every usable clip as upstream's preprocessing writes it (with its shifted copy); returns (items, clips skipped)."""
    section = config.fish_diffusion
    probability = section.augmentation_probability if section.pitch_augmentation else 0.0
    plan = augmentation_plan(len(clips), probability, section.key_shift_range, rng)
    items, skipped = [], 0
    for index, ((path, speaker), key_shift) in enumerate(zip(clips, plan)):
        audio = load_audio(path)
        if not long_enough(len(audio)):
            skipped += 1
            continue
        items.extend(clip_items(runtime, audio, ids[speaker], key_shift, f"{index:05d}_{path.stem}"))
    return items, skipped


def _diffusion_blocks(model: Any) -> tuple[Any, ...]:
    denoiser = getattr(getattr(model, "diffusion", None), "denoise_fn", None)
    blocks = getattr(denoiser, "residual_layers", None)
    if blocks is None:
        raise ConfigError("Fish Diffusion WaveNet residual layout changed")
    return tuple(blocks)


def _contentvec_blocks(contentvec: Any) -> tuple[Any, ...]:
    layers = getattr(getattr(contentvec.model, "encoder", None), "layers", None)
    if layers is None:
        raise ConfigError("Fish Diffusion ContentVec encoder layout changed")
    return tuple(layers)


def train_fish_diffusion(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    clips = read_clips(config)
    ids = speaker_ids(clips)
    runtime = build_runtime(config, device, n_speakers=len(ids), contentvec=True, vocoder=False)
    with optimize_loaded_model(runtime.contentvec.model, config, device=device, log_event=log_event, blocks=lambda: _contentvec_blocks(runtime.contentvec), mode="generate"):
        items, skipped = prepare_items(runtime, config, clips, ids, rng)
    if not items:
        raise ConfigError("No Fish Diffusion clip is long enough (at least 0.03 s and two mel frames)")
    runtime.contentvec = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = runtime.model
    section, trainer = config.fish_diffusion, config.trainer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0, betas=BETAS, eps=EPS, weight_decay=trainer.weight_decay)
    schedule = runtime.upstream.LambdaWarmUpCosineScheduler(warm_up_steps=trainer.warmup_steps, lr_min=section.min_learning_rate,
                                                             lr_max=trainer.learning_rate, lr_start=LR_START, max_decay_steps=section.decay_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)
    batch_size = max(1, trainer.batch_size)
    per_epoch = math.ceil(len(items) / batch_size)  # DataLoader(shuffle=True) without drop_last
    total = per_epoch * trainer.epochs
    log_event("info", "launch", "Launching arrietty-native Fish Diffusion.", {
        "clips": len(clips), "skipped_clips": skipped, "items": len(items), "shifted_items": sum(1 for i in items if i["key_shift"] != 0.0),
        "seconds": round(sum(i["seconds"] for i in items if i["key_shift"] == 0.0), 1), "speakers": ids,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "steps": total, "batches_per_epoch": per_epoch,
    })
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _diffusion_blocks(model)):
        shuffler = torch.Generator().manual_seed(config.eval.seed)
        model.train()
        step = 0
        started = time.time()
        for epoch in range(1, trainer.epochs + 1):
            sums: dict[str, float] = {}
            order = torch.randperm(len(items), generator=shuffler).tolist()
            for start in range(0, len(order), batch_size):
                batch = collate([items[i] for i in order[start:start + batch_size]], device)
                loss = train_loss(runtime, model, batch)
                if not torch.isfinite(loss):
                    raise ConfigError("Fish Diffusion loss is not finite")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if trainer.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), trainer.max_grad_norm)
                optimizer.step()
                scheduler.step()
                step += 1
                values = {"loss": float(loss.detach()), "lr": float(scheduler.get_last_lr()[0])}
                for key, value in values.items():
                    sums[key] = sums.get(key, 0.0) + value / per_epoch
                update_metrics(step, total, {**values, "epoch": float(epoch)})
            log_event("info", "epoch", f"Fish Diffusion epoch {epoch}/{trainer.epochs}: loss={sums.get('loss', math.nan):.6f} lr={sums.get('lr', 0.0):.2e}", sums)
    train_seconds = time.time() - started

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE), metadata={"format": "fish-diffusion-diffsvc"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "fish_diffusion", "variant": trainer.model_variant, "speakers": ids, "base": RELEASE_URL, "code": f"{CODE[0]}@{CODE[1]} ({CODE[2]})",
        "kind": "full fine-tune of the DiffSVC model (content, pitch and key-shift projections, WaveNet denoiser, fresh speaker table)",
        "terms": "CC BY-NC-SA 4.0 (release weights and their NSF-HiFiGAN); non-commercial use only, derivatives share alike",
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "Fish Diffusion fine-tuned.", {"adapter": str(final), "steps": step, "train_seconds": round(train_seconds, 1),
                                                                 "peak_vram_gb": round(peak, 2)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Fish Diffusion fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def adapter_settings(config: RunConfig) -> tuple[dict[str, Any], Path | None]:
    if config.eval.adapter_path is None:
        return {}, None
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The Fish Diffusion adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    return settings, adapter


def load_adapter(model: Any, adapter: Path) -> None:
    from safetensors.torch import load_file

    model.load_state_dict(load_file(str(adapter / ADAPTER_FILE)), strict=True)


def choose_speaker(section: Any, speakers: dict[str, int]) -> tuple[int | None, str]:
    """(speaker id or None, its name): the adapter's named voice, its only voice, or no speaker term without an adapter."""
    if not speakers:
        if section.speaker:
            raise ConfigError("fish_diffusion.speaker needs an adapter: the release has no speaker table")
        return None, ""
    if section.speaker:
        if section.speaker not in speakers:
            raise ConfigError(f"fish_diffusion.speaker {section.speaker!r} is not one of the adapter's voices {sorted(speakers)}")
        return speakers[section.speaker], section.speaker
    if len(speakers) == 1:
        name = next(iter(speakers))
        return speakers[name], name
    raise ConfigError(f"fish_diffusion.speaker is required: the adapter has voices {sorted(speakers)}")


def convert(runtime: Any, audio: Any, speaker: int | None, key_shift: float, sampler_interval: int) -> Any:
    """`SVCInference.forward` on one slice of 44.1 kHz float samples: `(samples // 512 + 1) * 512` samples back."""
    import torch

    device = runtime.device
    model = runtime.model.eval()
    wave = torch.from_numpy(audio).float()[None]
    frames = wave.shape[-1] // HOP_LENGTH + 1  # get_mel_from_audio: torchaudio MelSpectrogram, center=True
    pitch = runtime.pitch(wave, SAMPLE_RATE, pad_to=frames).float().cpu() * 2 ** (key_shift / 12)
    units = runtime.upstream.repeat_expand(runtime.contentvec(wave).cpu(), frames).T
    with torch.no_grad():
        features = forward_features(runtime.upstream, model, units[None].to(device), pitch[None, :, None].to(device),
                                    torch.zeros((1, 1), device=device), None if speaker is None else torch.tensor([speaker], device=device))
        mel = model.diffusion(features, sampler_interval=sampler_interval)
        return runtime.vocoder(mel[0], pitch).float().cpu().numpy()


def loudness_norm(audio: Any, rate: int = SAMPLE_RATE) -> Any:
    """`fish_audio_preprocess.utils.loudness_norm.loudness_norm`: peak to -1 dB, then integrated loudness to -23 LUFS.
    Audio shorter than one 400 ms block, or silent, is returned as it is (pyloudnorm cannot measure it)."""
    import numpy as np
    import pyloudnorm as pyln

    if len(audio) < int(0.4 * rate) or not np.abs(audio).max() > 0:
        return audio
    audio = pyln.normalize.peak(audio, PEAK_DB)
    measured = pyln.Meter(rate, block_size=0.4).integrated_loudness(audio)
    return pyln.normalize.loudness(audio, measured, LOUDNESS_LUFS).astype(np.float32) if np.isfinite(measured) else audio


def slices(audio: Any, rate: int, max_duration: float, top_db: int) -> list[tuple[int, int]]:
    """`fish_diffusion.utils.audio.slice_audio`: non-silent intervals, those of 0.1 s or less dropped, long ones chunked."""
    import librosa

    out = []
    for start, end in librosa.effects.split(audio.T, top_db=top_db, frame_length=2048, hop_length=512):
        if end - start <= rate * max_duration:
            if end - start > rate * 0.1:
                out.append((int(start), int(end)))
            continue
        chunks = math.ceil((end - start) / (max_duration * rate))
        size = math.ceil((end - start) / chunks)
        out.extend((int(i), int(i + size)) for i in range(start, end, size))
    return out


def generate_fish_diffusion(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    section = config.fish_diffusion
    if section.source_path is None:
        raise ConfigError("fish_diffusion.source_path is required: Fish Diffusion converts a recording into the trained voice")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    settings, adapter = adapter_settings(config)
    speakers = {str(k): int(v) for k, v in settings.get("speakers", {}).items()}
    runtime = build_runtime(config, device, n_speakers=len(speakers) or 1, contentvec=True, vocoder=True)
    if adapter is not None:
        load_adapter(runtime.model, adapter)
    speaker, name = choose_speaker(section, speakers)
    audio, _ = librosa.load(str(section.source_path), sr=SAMPLE_RATE, mono=True)
    if section.loudness_norm:
        audio = loudness_norm(audio)
    parts = slices(audio, SAMPLE_RATE, section.max_slice_seconds, section.silence_top_db)
    generated = np.zeros_like(audio)
    freeze_loaded_model(runtime.model.eval())
    freeze_loaded_model(runtime.contentvec.model)
    with optimize_loaded_model(runtime.contentvec.model, config, device=device, log_event=log_event, blocks=lambda: _contentvec_blocks(runtime.contentvec), mode="generate"), optimize_loaded_model(runtime.model, config, device=device, log_event=log_event, blocks=lambda: _diffusion_blocks(runtime.model), mode="generate"):
        for start, end in parts:
            wave = convert(runtime, audio[start:end], speaker, section.key_shift, section.sampler_interval)
            generated[start:start + len(wave)] = wave[: len(generated) - start]
    if section.loudness_norm:
        generated = loudness_norm(generated)
    configured = config.eval.audio_output or (run_dir / "fish_diffusion.wav")
    output = configured if configured.suffix else configured / "fish_diffusion.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), generated, SAMPLE_RATE)
    payload = {"path": str(output), "seconds": len(generated) / SAMPLE_RATE, "slices": len(parts), "adapter": str(adapter) if adapter else None,
               "voice": name or "none (the release has no speaker table)", "key_shift": section.key_shift, "sampler_interval": section.sampler_interval,
               "rms": float(np.sqrt(np.mean(np.square(generated)))) if len(generated) else 0.0}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "Fish Diffusion converted the voice.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})


__all__ = ["adapter_settings", "batch_features", "choose_speaker", "convert", "generate_fish_diffusion", "load_adapter", "loudness_norm", "prepare_items",
           "seeded_losses", "slices", "train_fish_diffusion", "train_loss"]
