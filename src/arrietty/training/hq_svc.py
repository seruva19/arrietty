"""Trainer and generation for HQ-SVC.

Upstream has published no training code, only the model, whose `forward(infer=False)` computes the paper's losses. The
objective here is the paper's Eq. 9, L_ddsp + L_diff + L_spk + L_f0, unweighted:

* L_ddsp and L_diff are the model's own: the MSE between the mel of the DDSP synthesiser's audio and the recording's mel,
  and the noise-prediction MSE of the WaveNet over diffusion steps drawn from the last `k_step` (100) - `forward` returns
  both exactly as it computes them.
* L_spk is upstream's `infonce_loss` (temperature 0.1, supervised by speaker id) on the speaker embeddings `e_spk`. As
  released, `forward` hands it embeddings shaped (batch, 1, 256), where its `F.normalize(dim=1)` and `.T` do not implement
  the intended batchwise contrastive loss; it is called on the same embeddings shaped (batch, 256).
* L_f0 is the Speaker-F0 Predictor's L1 to the mean and variance of log(1 + f0 / 700) over each crop (the paper's Eq. 6).
  The released `get_f0_loss` compares a (batch, 1, 1) prediction with a (batch, 1) target, which broadcasts to every
  pair in the batch; it is computed per example, as the paper writes it.

The model is trained whole; FACodec and the vocoder stay frozen and run once per clip. The
optimiser is the paper's: AdamW with betas (0.9, 0.999), float32.

Generation follows `gradio_app.py`'s `predict`: the target voice is the mean FACodec speaker embedding of up to 20
reference recordings (or, after a fine-tune, of the voice's training clips), the source's pitch is shifted by the key -
or, with `auto_key`, by the rounded semitone ratio of the target's to the source's mean voiced pitch - and the whole source
is converted at once: DDSP mel, shallow diffusion over `k_step` steps with DPM-Solver++ at `speedup`, NSF-HiFiGAN.
"""

from __future__ import annotations

import json
import math
import random
import time
import warnings
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.hq_svc import HOP_SIZE, K_STEP_MAX, REFERENCE_LIMIT, SAMPLE_RATE
from arrietty.assets.hq_svc import CODE, MODEL_REPO
from arrietty.training.hq_svc_data import collate, crop_frames, prepare_clip, read_clips, reference_files, sample_crop, speaker_index
from arrietty.training.hq_svc_runtime import activated, build_model, build_runtime, features

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
VOICES_FILE = "voices.safetensors"
BETAS = (0.9, 0.999)
TEMPERATURE = 0.1


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def log_f0_stats(f0: Any) -> tuple[Any, Any]:
    """`get_f0_loss`'s target: mean and variance over frames of log(1 + f0 / 700), shaped (batch, 1)."""
    import torch

    x = torch.log(1 + f0 / 700)
    return x.mean(dim=1, keepdim=True), x.var(dim=1, keepdim=True)


def model_losses(runtime: Any, model: Any, batch: dict[str, Any], *, speaker_loss: bool = True, f0_loss: bool = True) -> dict[str, Any]:
    """The four terms of the paper's Eq. 9 on one batch (see the module docstring for the two restated ones)."""
    import torch.nn.functional as F

    with warnings.catch_warnings(), activated(runtime.upstream):
        warnings.filterwarnings("ignore", message="Using a target size")  # the released get_f0_loss broadcasts; unused
        ddsp, diff, _, _, _, _ = model(batch["content"], batch["f0"], batch["volume"], batch["spk"], spk_id=None,
                                       gt_spec=batch["mel"].transpose(1, 2), infer=False, k_step=K_STEP_MAX, vocoder=runtime.vocoder)
    losses = {"ddsp": ddsp, "diff": diff}
    timbre = model.ddsp_model.unit2ctrl.timbre_extractor(batch["spk"]).reshape(batch["spk"].shape[0], -1)
    if speaker_loss:
        losses["speaker"] = runtime.upstream.infonce_loss(timbre, batch["spk_id"], TEMPERATURE)
    if f0_loss:
        mean, var = model.f0_predictor(timbre)
        target_mean, target_var = log_f0_stats(batch["f0"])
        losses["f0"] = F.l1_loss(mean, target_mean) + F.l1_loss(var, target_var)
    return losses


def seeded_losses(runtime: Any, model: Any, batch: dict[str, Any], seeds: range = range(6)) -> dict[str, float]:
    """Each term averaged over fixed seeds (diffusion step, noise and the DDSP noise exciter), for comparisons on fixed crops."""
    import torch

    totals: dict[str, float] = {}
    for seed in seeds:
        torch.manual_seed(1000 + seed)
        with torch.no_grad():
            for key, value in model_losses(runtime, model, batch).items():
                totals[key] = totals.get(key, 0.0) + float(value) / len(seeds)
    return totals


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No HQ-SVC fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def voice_table(clips: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per speaker: the mean FACodec speaker embedding of its clips and its mean voiced pitch, as gradio_app.py averages targets."""
    import numpy as np
    import torch

    table: dict[str, dict[str, Any]] = {}
    for speaker in sorted({clip["speaker"] for clip in clips}):
        own = [clip for clip in clips if clip["speaker"] == speaker]
        voiced = np.concatenate([clip["f0_origin"] for clip in own])
        voiced = voiced[voiced > 0]
        table[speaker] = {"spk": torch.stack([clip["spk"] for clip in own]).mean(dim=0),
                          "mean_f0": float(voiced.mean()) if len(voiced) else 0.0}
    return table


def train_hq_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    section = config.hq_svc
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    listed = read_clips(config)
    spk2idx = speaker_index(listed)
    frames = crop_frames(section.clip_seconds)
    prepared = [prepare_clip(runtime, path, speaker) for path, speaker in listed]
    clips = [clip for clip in prepared if clip is not None]
    usable = [clip for clip in clips if clip["frames"] >= frames]
    if not usable:
        raise ConfigError(f"No HQ-SVC clip with voiced frames is longer than the {section.clip_seconds:.1f} s training window")

    model = runtime.model
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, betas=BETAS, weight_decay=config.trainer.weight_decay)
    batch_size = max(1, config.trainer.batch_size)
    batches = math.ceil(max(len(usable), batch_size) / batch_size)
    total = max(1, batches * config.trainer.epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native HQ-SVC.", {
        "clips": len(listed), "usable_clips": len(usable), "seconds": round(sum(c["seconds"] for c in usable), 1), "speakers": spk2idx,
        "trainable_parameters": sum(p.numel() for p in parameters), "total_parameters": sum(p.numel() for p in model.parameters()),
        "f0_extractor": section.f0_extractor, "window_frames": frames, "steps": total,
        "terms": ["ddsp", "diff"] + (["speaker"] if section.speaker_loss else []) + (["f0"] if section.f0_loss else []),
    })

    order: list[int] = []
    step = 0
    started = time.time()
    for epoch in range(1, config.trainer.epochs + 1):
        sums: dict[str, float] = {}
        for _ in range(batches):
            crops = []
            while len(crops) < batch_size:
                if not order:
                    order = list(range(len(usable)))
                    rng.shuffle(order)
                crops.append(sample_crop(usable[order.pop()], frames, rng))
            losses = model_losses(runtime, model, collate(crops, spk2idx, device), speaker_loss=section.speaker_loss, f0_loss=section.f0_loss)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise ConfigError(f"HQ-SVC loss is not finite at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.trainer.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
            optimizer.step()
            step += 1
            values = {key: float(value.detach()) for key, value in losses.items()}
            for key, value in {"loss": float(loss.detach()), **values}.items():
                sums[key] = sums.get(key, 0.0) + value / batches
            update_metrics(step, total, {"loss": float(loss.detach()), **{f"{k}_loss": v for k, v in values.items()}, "epoch": float(epoch)})
        terms = " ".join(f"{k}={v:.4f}" for k, v in sums.items() if k != "loss")
        log_event("info", "epoch", f"HQ-SVC epoch {epoch}/{config.trainer.epochs}: loss={sums['loss']:.6f} {terms}", sums)

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().float().cpu().contiguous() if value.is_floating_point() else value.detach().cpu().contiguous()
             for key, value in model.state_dict().items()}
    save_file(state, str(final / ADAPTER_FILE), metadata={"format": "hq-svc-250k"})
    voices = voice_table(clips)
    save_file({name: entry["spk"].contiguous() for name, entry in voices.items()}, str(final / VOICES_FILE), metadata={"format": "facodec-speaker-mean"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "hq_svc", "variant": config.trainer.model_variant, "spk2idx": spk2idx,
        "mean_f0": {name: entry["mean_f0"] for name, entry in voices.items()},
        "base": f"{MODEL_REPO[0]}@{MODEL_REPO[1]}", "code": f"{CODE[0]}@{CODE[1]}", "kind": "full fine-tune of HQ-SVC (FACodec and vocoder frozen)",
        "f0_extractor": section.f0_extractor, "terms": "Apache-2.0 model and FACodec; OpenVPI NSF-HiFiGAN CC BY-NC-SA 4.0: non-commercial",
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "HQ-SVC fine-tuned.", {"adapter": str(final), "steps": step, "train_seconds": round(time.time() - started, 1),
                                                         "peak_vram_gb": round(peak, 2)})


def load_model_for_generation(config: RunConfig, runtime: Any) -> tuple[Any, dict[str, Any], Path | None]:
    import torch
    from safetensors.torch import load_file

    if config.eval.adapter_path is None:
        return runtime.model.eval(), {}, None
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The HQ-SVC adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    model = runtime.model if runtime.model is not None else build_model(runtime.upstream, None, runtime.device)
    model.load_state_dict(load_file(str(adapter / ADAPTER_FILE)), strict=True)
    voices = {name: {"spk": tensor, "mean_f0": float(settings.get("mean_f0", {}).get(name, 0.0))}
              for name, tensor in load_file(str(adapter / VOICES_FILE)).items()}
    del torch
    return model.eval(), voices, adapter


def target_voice(runtime: Any, section: Any, voices: dict[str, Any]) -> tuple[Any, float, str]:
    """(speaker embedding, mean voiced pitch, where it came from); None when the source should keep its own voice."""
    import numpy as np
    import torch

    if section.reference_path is not None:
        spks, f0s = [], []
        for path in reference_files(Path(section.reference_path), REFERENCE_LIMIT):
            data = features(runtime, path)
            if data is not None:
                spks.append(data["spk"])
                f0s.append(data["f0_origin"])
        if not spks:
            raise ConfigError(f"No usable reference audio under {section.reference_path}")
        voiced = np.concatenate(f0s)
        voiced = voiced[voiced > 0]
        return torch.stack(spks).mean(dim=0), float(voiced.mean()) if len(voiced) else 0.0, "reference"
    if voices:
        if section.speaker:
            if section.speaker not in voices:
                raise ConfigError(f"hq_svc.speaker {section.speaker!r} is not one of the adapter's voices {sorted(voices)}")
            name = section.speaker
        elif len(voices) == 1:
            name = next(iter(voices))
        else:
            raise ConfigError(f"hq_svc.speaker is required: the adapter has voices {sorted(voices)}")
        return voices[name]["spk"], voices[name]["mean_f0"], f"adapter voice {name}"
    return None, 0.0, "source (super-resolution)"


def source_length(path: Path) -> int:
    import librosa

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE)
    return len(audio)


def convert(runtime: Any, model: Any, source: dict[str, Any], spk: Any, target_f0: float, section: Any) -> tuple[Any, float]:
    """`predict` for one source: (float samples, applied semitone shift). Output length is the mel frames times the hop."""
    import numpy as np
    import torch

    device = runtime.device
    shift = float(section.key_shift)
    if section.auto_key and spk is not None and target_f0 > 0:
        voiced = source["f0_origin"][source["f0_origin"] > 0]
        if len(voiced):
            shift = float(round(12 * np.log2(target_f0 / voiced.mean())))
    f0 = source["f0"][None].to(device) * 2 ** (shift / 12)
    speaker = (source["spk"] if spk is None else spk).to(device)
    with torch.no_grad(), activated(runtime.upstream):
        mel = model(source["content"][None].to(device), f0, source["volume"][None].to(device), speaker, gt_spec=None, infer=True,
                    infer_speedup=section.speedup, method=section.method, k_step=section.k_step, use_tqdm=False, vocoder=runtime.vocoder)
        wave = runtime.vocoder.infer(mel, f0)
    return wave.reshape(-1).float().cpu().numpy(), shift


def generate_hq_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    section = config.hq_svc
    if section.source_path is None:
        raise ConfigError("hq_svc.source_path is required: HQ-SVC converts a recording into the target voice")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device, model=config.eval.adapter_path is None)
    model, voices, adapter = load_model_for_generation(config, runtime)
    freeze_loaded_model(model)
    spk, target_f0, origin = target_voice(runtime, section, voices)
    source = features(runtime, Path(section.source_path))
    if source is None:
        raise ConfigError(f"hq_svc.source_path has no voiced frame: {section.source_path}")
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        wave, shift = convert(runtime, model, source, spk, target_f0, section)
    length = source_length(Path(section.source_path))
    wave = np.pad(wave, (0, max(0, length - len(wave))))[:length]  # the mel covers len // 512 frames; the tail is padded
    configured = config.eval.audio_output or (run_dir / "hq_svc.wav")
    output = configured if configured.suffix else configured / "hq_svc.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "adapter": str(adapter) if adapter else None, "voice": origin,
               "key_shift": shift, "k_step": section.k_step, "speedup": section.speedup, "method": section.method,
               "rms": float(np.sqrt(np.mean(np.square(wave)))), "hop": HOP_SIZE}
    log_event("info", "sample", "HQ-SVC converted the voice.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
