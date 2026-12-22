"""Trainer and generation for RIFT-SVC v3.

Training is upstream's objective, `RF.forward`: a log-normal time t (stratified), x_t = (1 - t) noise + t mel with the
mel normalised from [-12, 2] to [-1, 1], and the mean squared error between the DiT's prediction and the flow
mel - noise over unpadded frames; a fraction `drop_speaker_prob` of each batch gets the null speaker. The DiT is
fine-tuned whole from the pre-trained checkpoint, with adaLN and the time embedding optionally frozen for a single voice,
as described in the upstream README. The parameter groups are upstream's
`get_optimizer`: output and projection matrices at the learning rate times fan-out / fan-in, other matrices with weight
decay, vectors without. Upstream's default optimiser is schedule-free AdamW, which is not a dependency here; its other
supported choice, AdamW (betas 0.9, 0.95) with linear warm-up and linear decay, is used. Upstream trains in bf16 mixed
precision. ContentVec, the pitch extractor and the vocoder stay frozen and run once per clip.

Generation follows `infer.py`: the source is sliced at silences (upstream's slicer and settings), each slice is
loudness-normalised, its features extracted with the key shift applied to pitch, the flow integrated with Euler steps
under the content and speaker guidances, rendered by NSF-HiFiGAN, returned to its original loudness, and the slices
joined with upstream's 20 ms fades.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.rift_svc import SAMPLE_RATE
from arrietty.assets.rift_svc import CODE, PRETRAINED
from arrietty.training.rift_svc_data import collate, features, normalize_loudness, prepare_clip, read_clips, sample_crop, speaker_index
from arrietty.training.rift_svc_runtime import activated, build_model, build_runtime, use_null_speaker

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
BETAS = (0.9, 0.95)
WARMUP_RATIO = 0.05  # config/finetune.yaml
# infer.py's slicer and fade settings
SLICER = {"threshold": -30.0, "min_length": 3000, "min_interval": 100, "hop_size": 10, "max_sil_kept": 200}
FADE_MS = 20.0
BF16 = {"bf16", "bf16-mixed", "bfloat16"}


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def optimizer_groups(model: Any, lr: float, weight_decay: float) -> list[dict[str, Any]]:
    """`rift_svc/optim.py:get_optimizer` without LoRA, over trainable parameters."""
    decay, no_decay, spectral, spectral_lr = [], [], {}, {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dim() >= 2:
            if name.endswith("out.weight") or name.endswith("proj.weight"):
                fan_out, fan_in = parameter.shape[-2:]
                key = f"{fan_out / fan_in:.2f}"
                spectral.setdefault(key, []).append(parameter)
                spectral_lr[key] = lr * fan_out / fan_in
            else:
                decay.append(parameter)
        else:
            no_decay.append(parameter)
    groups = [{"params": decay, "weight_decay": weight_decay, "lr": lr}, {"params": no_decay, "weight_decay": 0.0, "lr": lr}]
    groups += [{"params": params, "weight_decay": weight_decay, "lr": spectral_lr[key]} for key, params in spectral.items()]
    return [group for group in groups if group["params"]]


def warmup_decay(warmup: int, total: int) -> Callable[[int], float]:
    """`LinearWarmupDecayLR` with `min_lr` 0, as a multiplier of each group's learning rate."""
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if total <= warmup:
            return 1.0
        return max(0.0, 1.0 - (step - warmup) / (total - warmup))
    return factor


def flow_loss(model: Any, batch: dict[str, Any], drop_speaker: Any = False) -> Any:
    loss, _ = model(batch["mel"], spk_id=batch["spk_id"], f0=batch["f0"], rms=batch["rms"], cvec=batch["cvec"],
                    frame_len=batch["frame_len"], drop_speaker=drop_speaker)
    return loss


def seeded_flow_loss(model: Any, batch: dict[str, Any], seeds: range = range(6)) -> float:
    """The loss averaged over fixed noise and time draws, for comparing models or conditions on the same crops."""
    import torch

    values = []
    for seed in seeds:
        torch.manual_seed(1000 + seed)
        with torch.no_grad():
            values.append(float(flow_loss(model, batch)))
    return sum(values) / len(values)


def _drop_mask(batch_size: int, probability: float, device: Any) -> Any:
    import torch

    if probability <= 0:
        return False
    mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    mask[: int(batch_size * probability)] = True
    return mask[torch.randperm(batch_size, device=device)]


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No RIFT-SVC fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def _save_full_state(
    model: Any,
    path: Path,
    config: RunConfig,
    spk2idx: dict[str, int],
    save_file: Callable[..., None],
    *,
    epoch: int,
    step: int,
) -> None:
    staging_root = path.parent.with_name(f".{path.parent.name}-staging")
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = staging_root / f"{path.name}-{uuid.uuid4().hex}"
    staging.mkdir()
    previous: Path | None = None
    try:
        state = {key: value.detach().float().cpu().contiguous() for key, value in model.state_dict().items()}
        save_file(state, str(staging / ADAPTER_FILE), metadata={"format": "rift-svc-v3-rf"})
        (staging / ADAPTER_CONFIG).write_text(json.dumps({
            "backend": "rift_svc", "variant": config.trainer.model_variant, "spk2idx": spk2idx,
            "base": f"{PRETRAINED[0]}@{PRETRAINED[1]}", "code": f"{CODE[0]}@{CODE[1]}",
            "kind": "full fine-tune of the rectified-flow DiT" + (
                " (adaLN and time embedding frozen)" if config.rift_svc.freeze_adaln_and_tembed else ""
            ),
            "f0_extractor": config.rift_svc.f0_extractor,
            "terms": "CC BY-NC-SA 4.0 code, weights and vocoder: non-commercial",
            "epoch": epoch, "step": step,
        }, indent=2), encoding="utf-8")
        if path.exists():
            previous = staging_root / f"{path.name}-previous-{uuid.uuid4().hex}"
            os.replace(path, previous)
        try:
            os.replace(staging, path)
        except BaseException:
            if previous is not None and previous.exists():
                os.replace(previous, path)
            raise
        if previous is not None:
            shutil.rmtree(previous)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        try:
            staging_root.rmdir()
        except OSError:
            pass


def train_rift_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    section = config.rift_svc
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device, vocoder=False)
    listed = read_clips(config)
    spk2idx = speaker_index(listed)
    clips = [prepare_clip(runtime, path, speaker) for path, speaker in listed]
    model = build_model(runtime.upstream, runtime.root, config.trainer.model_variant, len(spk2idx), device)
    if section.freeze_adaln_and_tembed:
        model.transformer.freeze_adaln_and_tembed()
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optimizer_groups(model, config.trainer.learning_rate, config.trainer.weight_decay), betas=BETAS)
    batch_size = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    steps_per_epoch = math.ceil(max(len(clips), batch_size * accumulation) / (batch_size * accumulation))
    total = max(1, steps_per_epoch * config.trainer.epochs)
    warmup = config.trainer.warmup_steps if config.trainer.warmup_steps > 0 else int(total * WARMUP_RATIO)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_decay(warmup, total))
    autocast = str(config.trainer.precision).lower() in BF16 and device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native RIFT-SVC.", {
        "clips": len(clips), "seconds": round(sum(c["seconds"] for c in clips), 1), "speakers": spk2idx,
        "trainable_parameters": sum(p.numel() for p in parameters), "total_parameters": sum(p.numel() for p in model.parameters()),
        "f0_extractor": section.f0_extractor, "max_frames": section.max_frames, "steps": total, "warmup_steps": warmup,
        "bf16_autocast": autocast,
    })

    order: list[int] = []
    step = 0
    started = time.time()
    for epoch in range(1, config.trainer.epochs + 1):
        losses: list[float] = []
        for _ in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accumulation):
                crops = []
                while len(crops) < batch_size:
                    if not order:
                        order = list(range(len(clips)))
                        rng.shuffle(order)
                    crops.append(sample_crop(clips[order.pop()], section.max_frames, rng))
                batch = collate(crops, spk2idx, device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast):
                    loss = flow_loss(model, batch, _drop_mask(batch_size, section.drop_speaker_prob, device))
                if not torch.isfinite(loss):
                    raise ConfigError(f"RIFT-SVC loss is not finite at epoch {epoch}")
                (loss / accumulation).backward()
                step_loss += float(loss.detach()) / accumulation
            if config.trainer.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
            optimizer.step()
            scheduler.step()
            step += 1
            losses.append(step_loss)
            update_metrics(step, total, {"loss": step_loss, "lr": float(scheduler.get_last_lr()[0]), "epoch": float(epoch)})
        mean = sum(losses) / len(losses)
        log_event("info", "epoch", f"RIFT-SVC epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

        if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
            checkpoint = run_dir / f"checkpoint-epoch-{epoch:04d}"
            _save_full_state(model, checkpoint, config, spk2idx, save_file, epoch=epoch, step=step)
            log_event("info", "checkpoint", f"Saved RIFT-SVC epoch {epoch} full-state snapshot.", {
                "adapter": str(checkpoint), "epoch": epoch, "step": step,
            })

    final = run_dir / "final_adapter"
    _save_full_state(model, final, config, spk2idx, save_file, epoch=config.trainer.epochs, step=step)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "RIFT-SVC DiT fine-tuned.", {"adapter": str(final), "steps": step,
                                                               "train_seconds": round(time.time() - started, 1), "peak_vram_gb": round(peak, 2)})


def load_model_for_generation(config: RunConfig, runtime: Any) -> tuple[Any, dict[str, int], Path | None]:
    from safetensors.torch import load_file

    if config.eval.adapter_path is None:
        model = build_model(runtime.upstream, runtime.root, config.trainer.model_variant, 1, runtime.device)
        use_null_speaker(model)
        return model.eval(), {}, None
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The RIFT-SVC adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    spk2idx = {str(k): int(v) for k, v in settings["spk2idx"].items()}
    model = build_model(runtime.upstream, None, config.trainer.model_variant, len(spk2idx), runtime.device)
    model.load_state_dict(load_file(str(adapter / ADAPTER_FILE)), strict=True)
    return model.eval(), spk2idx, adapter


def speaker_id(spk2idx: dict[str, int], name: str) -> int:
    if not spk2idx:
        return 0
    if not name:
        if len(spk2idx) == 1:
            return next(iter(spk2idx.values()))
        raise ConfigError(f"rift_svc.speaker is required: the model has speakers {sorted(spk2idx)}")
    if name not in spk2idx:
        raise ConfigError(f"rift_svc.speaker {name!r} is not one of the model's speakers {sorted(spk2idx)}")
    return spk2idx[name]


def _apply_fade(audio: Any, samples: int, fade_in: bool) -> Any:
    import numpy as np

    window = np.hanning(samples * 2)
    audio[:samples] *= window[:samples] if fade_in else window[samples:]
    return audio


def assemble(pieces: list[tuple[int, Any]], length: int, fade_samples: int) -> Any:
    """`infer.py`'s join: each slice at its start, a Hann fade-in and linear fade-out across neighbours, silence elsewhere."""
    import numpy as np

    result = np.zeros(length + fade_samples)
    for index, (start, piece) in enumerate(pieces):
        piece = np.array(piece, dtype=np.float64)
        fade = min(fade_samples, len(piece))
        if index > 0 and fade:
            piece = _apply_fade(piece, fade, fade_in=True)
            result[start:start + fade] *= np.linspace(1, 0, len(result[start:start + fade]))
        if index < len(pieces) - 1 and fade:
            piece[-fade:] *= np.linspace(1, 0, fade)
        result[start:start + len(piece)] += piece[: len(result) - start]
    return result[:length]


def convert_segment(runtime: Any, model: Any, chunk: Any, spk: int, section: Any) -> Any:
    """`infer.py`'s `process_segment` for one slice: float32 samples in, float64 samples of the same length out."""
    import numpy as np
    import pyloudnorm
    import torch

    up, device = runtime.upstream, runtime.device
    normalized, loudness = normalize_loudness(chunk, block_size=0.1)
    feats = features(runtime, normalized, content="infer")
    frames = feats["frames"]
    mel, rms, cvec = feats["mel"][None].to(device), feats["rms"][None].to(device), feats["cvec"][None].to(device)
    f0 = (feats["f0"] * 2 ** (section.key_shift / 12))[None].to(device)
    bad_cvec = None
    if section.ds_cfg_strength > 0:
        half = cvec[0, ::2, :]
        bad_cvec = up.linear_interpolate_tensor(up.linear_interpolate_tensor(half, max(1, half.shape[0] // section.cvec_downsample_rate)), frames)[None]
    with torch.no_grad(), activated(up):
        # Upstream counts endpoint grid points; Arrietty's setting counts Euler update intervals.
        mel_out, _ = model.sample(src_mel=mel, spk_id=torch.tensor([spk], device=device), f0=f0, rms=rms, cvec=cvec, steps=section.steps + 1,
                                  bad_cvec=bad_cvec, ds_cfg_strength=section.ds_cfg_strength, spk_cfg_strength=section.spk_cfg_strength,
                                  skip_cfg_strength=section.skip_cfg_strength, cfg_skip_layers=section.cfg_skip_layers,
                                  cfg_rescale=section.cfg_rescale, frame_len=torch.tensor([frames], device=device))
        wave = runtime.vocoder(mel_out.float(), f0)[0].float().cpu().numpy().astype(np.float64)
    wave = wave[: len(chunk)] if len(wave) >= len(chunk) else np.pad(wave, (0, len(chunk) - len(wave)))
    if loudness is not None:
        out_loudness = pyloudnorm.Meter(SAMPLE_RATE, block_size=0.1).integrated_loudness(wave)
        if np.isfinite(out_loudness):
            wave = pyloudnorm.normalize.loudness(wave, out_loudness, loudness)
            peak = float(np.max(np.abs(wave)))
            if peak > 1.0:
                wave = wave * (0.99 / peak)
    return wave


def convert(runtime: Any, model: Any, audio: Any, spk: int, section: Any) -> tuple[Any, int]:
    slicer = runtime.upstream.Slicer(sr=SAMPLE_RATE, **SLICER)
    segments = slicer.slice(audio)
    pieces = [(start, convert_segment(runtime, model, chunk, spk, section)) for start, chunk in segments]
    return assemble(pieces, len(audio), int(FADE_MS * SAMPLE_RATE / 1000)), len(segments)


def load_source(path: Path) -> Any:
    """`infer.py`'s `load_audio`: torchaudio, resampled to 44.1 kHz, channels averaged."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = torch.from_numpy(data.T.copy())
    if rate != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, rate, SAMPLE_RATE)
    return audio.mean(dim=0).numpy().astype(np.float32)


def generate_rift_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch

    section = config.rift_svc
    if section.source_path is None:
        raise ConfigError("rift_svc.source_path is required: RIFT-SVC converts a sung recording into the trained voice")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    model, spk2idx, adapter = load_model_for_generation(config, runtime)
    freeze_loaded_model(model)
    spk = speaker_id(spk2idx, section.speaker)
    audio = load_source(Path(section.source_path))
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        wave, segments = convert(runtime, model, audio, spk, section)
    configured = config.eval.audio_output or (run_dir / "rift_svc.wav")
    output = configured if configured.suffix else configured / "rift_svc.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "segments": segments, "adapter": str(adapter) if adapter else None,
               "speaker": section.speaker or None, "key_shift": section.key_shift, "steps": section.steps,
               "rms": float((wave**2).mean() ** 0.5)}
    log_event("info", "sample", "RIFT-SVC converted the voice.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
