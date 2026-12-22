"""Trainer and generation for DDSP-SVC 5.0.

Training is release 5.0's objective for the fast cascade: `Unit2WavFast.forward(..., infer=False)` returns the DDSP
model's mel MSE against the recording and the diffusion model's noise MSE over its last `k_step_max` steps, and upstream
sums them (`lambda_ddsp` 1). The whole cascade is fine-tuned, as upstream fine-tunes its pre-trained model.
The encoders and the vocoder stay frozen and run once per file.

Generation follows `main_diff.py`: harvest or CREPE pitch with unvoiced frames interpolated and shifted by the key, the
volume envelope and its -60 dB gate, ContentVec units, then the cascade's shallow diffusion over `k_step` steps and
NSF-HiFiGAN. Upstream slices long inputs at silences; here they are converted in overlapping fixed windows and joined with
upstream's linear crossfade.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.ddsp_svc import BLOCK_SIZE, K_STEP_MAX, SAMPLE_RATE
from arrietty.assets.ddsp_svc import RELEASE
from arrietty.training.ddsp_svc_data import load_audio, prepare_clip, read_clips, sample_crop
from arrietty.training.ddsp_svc_runtime import ContentVec, Vocoder, activated, assets_root, build_cascade, f0_extractor, load_vendor, vendor_root

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
MASK_DB = -60.0
SEGMENT_SECONDS = 20.0
OVERLAP_SECONDS = 1.0


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def build_runtime(config: RunConfig, device: Any) -> SimpleNamespace:
    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    return SimpleNamespace(
        upstream=upstream, root=root, device=device,
        vocoder=Vocoder(upstream, root, device), contentvec=ContentVec(root, device),
        f0=f0_extractor(upstream, config.ddsp_svc.f0_extractor), volume=upstream.Volume_Extractor(BLOCK_SIZE),
        cascade=build_cascade(upstream, root, device),
    )


def cascade_losses(runtime: SimpleNamespace, crops: list[dict[str, Any]]) -> tuple[Any, Any]:
    import torch

    device = runtime.device
    units = torch.stack([c["units"] for c in crops]).to(device)
    f0 = torch.stack([c["f0"] for c in crops]).to(device).unsqueeze(-1)
    volume = torch.stack([c["volume"] for c in crops]).to(device).unsqueeze(-1)
    mel = torch.stack([c["mel"] for c in crops]).to(device)
    aug_shift = torch.stack([c["aug_shift"] for c in crops]).to(device)
    return runtime.cascade(units, f0, volume, spk_id=None, aug_shift=aug_shift, vocoder=runtime.vocoder, gt_spec=mel,
                           infer=False, k_step=K_STEP_MAX)


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No DDSP-SVC fine-tuned cascade ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def _diffusion_blocks(model: Any) -> tuple[Any, ...]:
    denoiser = getattr(getattr(model, "diff_model", None), "denoise_fn", None)
    blocks = getattr(denoiser, "residual_layers", None)
    if blocks is None:
        raise ConfigError("DDSP-SVC diffusion residual layout changed")
    return tuple(blocks)


def _contentvec_blocks(contentvec: Any) -> tuple[Any, ...]:
    layers = getattr(getattr(contentvec.model, "encoder", None), "layers", None)
    if layers is None:
        raise ConfigError("DDSP-SVC ContentVec encoder layout changed")
    return tuple(layers)


def train_ddsp_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    section = config.ddsp_svc
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    with optimize_loaded_model(runtime.contentvec.model, config, device=device, log_event=log_event, blocks=lambda: _contentvec_blocks(runtime.contentvec), mode="generate"):
        clips = [prepare_clip(runtime, path, rng) for path in read_clips(config)]
    usable = [clip for clip in clips if clip["seconds"] >= section.clip_seconds + 0.1]
    if not usable:
        raise ConfigError(f"No DDSP-SVC clip is longer than {section.clip_seconds + 0.1:.1f} s, the training crop")

    model = runtime.cascade
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)
    batch_size = max(1, config.trainer.batch_size)
    crops_per_epoch = max(len(usable), batch_size)
    batches = math.ceil(crops_per_epoch / batch_size)
    total = max(1, batches * config.trainer.epochs)
    log_event("info", "launch", "Launching arrietty-native DDSP-SVC.", {
        "clips": len(clips), "usable_clips": len(usable), "f0_extractor": section.f0_extractor,
        "trainable_parameters": sum(p.numel() for p in parameters), "crop_seconds": section.clip_seconds,
    })

    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _diffusion_blocks(model)):
        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            losses: list[float] = []
            for _ in range(batches):
                crops = []
                while len(crops) < batch_size:
                    crop = sample_crop(rng.choice(usable), section.clip_seconds, rng)
                    if crop is not None:
                        crops.append(crop)
                ddsp_loss, diff_loss = cascade_losses(runtime, crops)
                loss = ddsp_loss + diff_loss
                if not torch.isfinite(loss):
                    raise ConfigError(f"DDSP-SVC loss is not finite at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step()
                step += 1
                losses.append(float(loss.detach()))
                update_metrics(step, total, {"loss": losses[-1], "ddsp_loss": float(ddsp_loss), "diff_loss": float(diff_loss), "epoch": float(epoch)})
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"DDSP-SVC epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().float().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, str(final / ADAPTER_FILE), metadata={"format": "ddsp-svc-5.0-cascade"})
    (final / "adapter_config.json").write_text(json.dumps({
        "backend": "ddsp_svc", "variant": config.trainer.model_variant, "base": f"{RELEASE[0]} {RELEASE[2]} ({RELEASE[1]})",
        "kind": "full fine-tune of the DDSP + diffusion cascade", "f0_extractor": section.f0_extractor,
        "terms": "MIT code; NSF-HiFiGAN weights CC BY-NC-SA 4.0, so non-commercial",
    }, indent=2), encoding="utf-8")
    log_event("info", "complete", "DDSP-SVC cascade fine-tuned.", {"adapter": str(final)})


def _cross_fade(a: Any, b: Any, idx: int) -> Any:
    import numpy as np

    result = np.zeros(idx + b.shape[0])
    fade = a.shape[0] - idx
    result[:idx] = a[:idx]
    k = np.linspace(0, 1.0, num=fade, endpoint=True)
    result[idx:a.shape[0]] = (1 - k) * a[idx:] + k * b[:fade]
    result[a.shape[0]:] = b[fade:]
    return result


def convert(runtime: SimpleNamespace, audio: Any, key_shift: float, k_step: int, speedup: int, method: str) -> Any:
    import numpy as np
    import torch

    device = runtime.device
    upsample = runtime.upstream.upsample
    f0_all = runtime.f0.extract(audio, uv_interp=True, device=device) * 2 ** (key_shift / 12)
    volume_all = runtime.volume.extract(audio)
    mask = (volume_all > 10 ** (MASK_DB / 20)).astype("float")
    mask = np.pad(mask, (4, 4), constant_values=(mask[0], mask[-1]))
    mask = np.array([np.max(mask[n:n + 9]) for n in range(len(mask) - 8)])
    mask_t = upsample(torch.from_numpy(mask).float().to(device)[None, :, None], BLOCK_SIZE).squeeze(-1)

    segment = int(SEGMENT_SECONDS * SAMPLE_RATE) // BLOCK_SIZE * BLOCK_SIZE
    hop = segment - int(OVERLAP_SECONDS * SAMPLE_RATE) // BLOCK_SIZE * BLOCK_SIZE
    result = np.zeros(0)
    start = 0
    while start < len(audio):
        piece = audio[start:start + segment]
        start_frame = start // BLOCK_SIZE
        with torch.no_grad():
            units = runtime.contentvec.encode(torch.from_numpy(piece).float().unsqueeze(0).to(device))
            frames = units.size(1)
            f0 = torch.from_numpy(f0_all[start_frame:start_frame + frames]).float().to(device)[None, :, None]
            volume = torch.from_numpy(volume_all[start_frame:start_frame + frames]).float().to(device)[None, :, None]
            frames = min(frames, f0.size(1), volume.size(1))
            mel = runtime.cascade(units[:, :frames], f0[:, :frames], volume[:, :frames], spk_id=None,
                                  aug_shift=torch.zeros(1, 1, 1, device=device), vocoder=runtime.vocoder, gt_spec=None,
                                  infer=True, infer_speedup=speedup, method=method, k_step=k_step, use_tqdm=False)
            wave = runtime.vocoder.infer(mel, f0[:, :frames])
            wave = wave * mask_t[:, start_frame * BLOCK_SIZE:(start_frame + frames) * BLOCK_SIZE][:, : wave.size(-1)]
        piece_out = wave.squeeze().float().cpu().numpy()
        result = piece_out if start == 0 else _cross_fade(result, piece_out, start)
        if start + segment >= len(audio):
            break
        start += hop
    return result[: len(audio)]


def generate_ddsp_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    section = config.ddsp_svc
    if section.source_path is None:
        raise ConfigError("ddsp_svc.source_path is required: DDSP-SVC converts a sung recording into the trained voice")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        runtime.cascade.load_state_dict(load_file(str(adapter / ADAPTER_FILE)), strict=True)
    freeze_loaded_model(runtime.cascade.eval())
    freeze_loaded_model(runtime.contentvec.model)
    audio = load_audio(Path(section.source_path))
    with activated(runtime.upstream), optimize_loaded_model(runtime.contentvec.model, config, device=device, log_event=log_event, blocks=lambda: _contentvec_blocks(runtime.contentvec), mode="generate"), optimize_loaded_model(runtime.cascade, config, device=device, log_event=log_event, blocks=lambda: _diffusion_blocks(runtime.cascade), mode="generate"):
        wave = convert(runtime, audio, section.key_shift, section.k_step, section.speedup, section.method)
    configured = config.eval.audio_output or (run_dir / "ddsp_svc.wav")
    output = configured if configured.suffix else configured / "ddsp_svc.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "adapter": str(adapter) if adapter else None,
               "k_step": section.k_step, "rms": float((wave**2).mean() ** 0.5)}
    log_event("info", "sample", "DDSP-SVC converted the voice.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
