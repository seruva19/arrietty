"""Trainer and conversion for RVC.

The objective is upstream's `train/train.py`, restated term for term on the vendored modules, float32:

* discriminator first: `sum_k mean((1 - D_k(real))^2) + mean(D_k(G.detach())^2)` over the 9 sub-discriminators of
  `MultiPeriodDiscriminatorV2`, on the 12,800-sample slice of the real wav matching the generator's random slice;
* then generator: `sum_k mean((1 - D_k(G))^2)` + feature matching `2 x sum |f_real.detach() - f_fake|` +
  45 x L1 between the mel of the generated slice and the same slice of the full clip's mel (`spec_to_mel_torch`) +
  KL(z_p, logs_q, m_p, logs_p) x 1;
* AdamW for both, lr 1e-4, betas (0.8, 0.99), eps 1e-9, AdamW's default weight decay 0.01 (upstream leaves it), no
  clipping (`clip_grad_value_(..., None)` only measures), `ExponentialLR` 0.999875 stepped per epoch.

Everything in both models trains, from `f0G40k` / `f0D40k` as upstream loads them. ContentVec and the pitch extractor are
frozen and run once per piece. After training, one faiss index per speaker is built from that speaker's ContentVec
frames as `train_index.py` builds it: shuffled, `IVF{min(16 sqrt(n), n // 39)},Flat`, nprobe 1 (above 200,000
frames upstream first reduces them to 10,000 k-means centres with scikit-learn; faiss's k-means stands in).

Conversion follows `infer/vc/pipeline.py` with float32's window (pad 1 s, cut search 6 s around every 38 s, no cut under
41 s): 48 Hz high-pass (`filtfilt`), the pitch of the padded source times 2^(key/12), ContentVec pulled towards the
voice's index (8 neighbours weighted 1/d^2, `index_rate`), repeated onto 10 ms, unvoiced frames protected
(`protect`), `net_g.infer` (prior noise x 0.66666), the padding cut, optional RMS mixing, peak-limited 16-bit output.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.rvc import BETAS, C_KL, C_MEL, CONTENT_SAMPLE_RATE, EPS, HOP_LENGTH, LR_DECAY, SAMPLE_RATE, SEGMENT_SIZE, WINDOW
from arrietty.assets.rvc import CODE, WEIGHTS_REPO
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.rvc_data import bucket_batches, collate, prepare_items, read_clips, speaker_index
from arrietty.training.rvc_runtime import activated, build_generator, build_runtime, coarse_f0

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
DISCRIMINATOR_FILE = "discriminator.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
X_PAD, X_QUERY, X_CENTER, X_MAX = 1, 6, 38, 41  # configs/config.py for float32
KMEANS_ABOVE, KMEANS_CENTRES = 200_000, 10_000


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def forward(runtime: Any, model_g: Any, batch: dict[str, Any]) -> tuple[Any, Any, Any, tuple]:
    """`net_g(...)`, then the real mel and wav slices matching the generator's random slice: (y_hat, y_mel, wave, latents)."""
    hp, up = runtime.hp, runtime.upstream
    data = hp["data"]
    with activated(up):
        y_hat, ids_slice, _, z_mask, (_, z_p, m_p, logs_p, m_q, logs_q) = model_g(
            batch["phone"], batch["phone_l"], batch["pitch"], batch["pitchf"], batch["spec"], batch["spec_l"], batch["sid"])
        mel = up.spec_to_mel_torch(batch["spec"], data["filter_length"], data["n_mel_channels"], data["sampling_rate"], data["mel_fmin"], data["mel_fmax"])
        y_mel = up.commons.slice_segments(mel, ids_slice, SEGMENT_SIZE // HOP_LENGTH)
        wave = up.commons.slice_segments(batch["wav"], ids_slice * HOP_LENGTH, SEGMENT_SIZE)
    return y_hat, y_mel, wave, (z_p, logs_q, m_p, logs_p, z_mask)


def generated_mel(runtime: Any, audio: Any) -> Any:
    data = runtime.hp["data"]
    return runtime.upstream.mel_spectrogram_torch(audio.float().squeeze(1), data["filter_length"], data["n_mel_channels"], data["sampling_rate"],
                                                  data["hop_length"], data["win_length"], data["mel_fmin"], data["mel_fmax"])


def generator_terms(runtime: Any, model_d: Any, y_hat: Any, y_mel: Any, wave: Any, latents: tuple) -> dict[str, Any]:
    import torch.nn.functional as F

    up = runtime.upstream
    _, y_d_hat_g, fmap_r, fmap_g = model_d(wave, y_hat)
    return {"gen": up.generator_loss(y_d_hat_g)[0], "fm": up.feature_loss(fmap_r, fmap_g),
            "mel": F.l1_loss(y_mel, generated_mel(runtime, y_hat)) * C_MEL, "kl": up.kl_loss(*latents) * C_KL}


def discriminator_step_loss(runtime: Any, model_d: Any, y_hat: Any, wave: Any) -> Any:
    y_d_hat_r, y_d_hat_g, _, _ = model_d(wave, y_hat.detach())
    return runtime.upstream.discriminator_loss(y_d_hat_r, y_d_hat_g)[0]


def validation_mel(runtime: Any, model_g: Any, batch: dict[str, Any]) -> Any:
    """Mel L1 of the prior path (`infer`, noise x 0.66666) against each item's full real mel."""
    import torch
    import torch.nn.functional as F

    data = runtime.hp["data"]
    with torch.no_grad(), activated(runtime.upstream):
        audio = model_g.infer(batch["phone"], batch["phone_l"], batch["pitch"], batch["pitchf"], batch["sid"])[0]
        real = runtime.upstream.spec_to_mel_torch(batch["spec"], data["filter_length"], data["n_mel_channels"], SAMPLE_RATE, data["mel_fmin"], data["mel_fmax"])
        frames = int(batch["spec_l"].min())
        return F.l1_loss(generated_mel(runtime, audio)[:, :, :frames], real[:, :, :frames])


def seeded_losses(runtime: Any, model_g: Any, model_d: Any, batch: dict[str, Any], seeds: range = range(4)) -> dict[str, float]:
    """Every generator term, the discriminator loss and the validation mel L1, in eval mode, averaged over fixed seeds."""
    import torch

    was = model_g.training
    model_g.eval()
    model_d.eval()
    totals: dict[str, float] = {}
    for seed in seeds:
        torch.manual_seed(1000 + seed)
        with torch.no_grad():
            y_hat, y_mel, wave, latents = forward(runtime, model_g, batch)
            terms = generator_terms(runtime, model_d, y_hat, y_mel, wave, latents)
            values = {**{k: float(v) for k, v in terms.items()}, "loss_g": float(sum(terms.values())),
                      "loss_d": float(discriminator_step_loss(runtime, model_d, y_hat, wave))}
        torch.manual_seed(2000 + seed)
        values["validation_mel"] = float(validation_mel(runtime, model_g, batch))
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + value / len(seeds)
    model_g.train(was)
    model_d.train(was)
    return totals


def build_index(features: Any, seed: int = 0) -> Any:
    """`train_index.py` for one speaker: a shuffled `IVF{n},Flat` index with nprobe 1 holding every frame."""
    import faiss
    import numpy as np

    big = np.ascontiguousarray(features[np.random.RandomState(seed).permutation(features.shape[0])], dtype=np.float32)
    if big.shape[0] > KMEANS_ABOVE:
        kmeans = faiss.Kmeans(big.shape[1], KMEANS_CENTRES, niter=20, seed=seed)
        kmeans.train(big)
        big = np.ascontiguousarray(kmeans.centroids, dtype=np.float32)
    n_ivf = max(1, min(int(16 * np.sqrt(big.shape[0])), big.shape[0] // 39))
    index = faiss.index_factory(big.shape[1], f"IVF{n_ivf},Flat")
    faiss.extract_index_ivf(index).nprobe = 1
    index.train(big)
    for start in range(0, big.shape[0], 8192):
        index.add(big[start:start + 8192])
    return index


def train_rvc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import faiss
    import numpy as np
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device, generator=True, discriminator=True)
    clips = read_clips(config)
    speakers = speaker_index(clips)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        runtime.contentvec.model.requires_grad_(False)
    with optimize_loaded_model(runtime.contentvec.model, config, device=device, log_event=log_event, mode="infer"):
        items, stats = prepare_items(runtime, clips, speakers, run_dir / "features", config.rvc.slice_seconds)
    batch_size = max(1, config.trainer.batch_size)
    lengths = [item["bucket"] for item in items]
    per_epoch = len(bucket_batches(lengths, batch_size, 1))
    if not any(item.get("features") is not None for item in items) or per_epoch == 0:
        raise ConfigError("No RVC piece survived slicing: clips need voiced singing of at least about 1 s")
    model_g, model_d = runtime.generator, runtime.discriminator
    optim_g = torch.optim.AdamW(model_g.parameters(), lr=config.trainer.learning_rate, betas=BETAS, eps=EPS, weight_decay=config.trainer.weight_decay)
    optim_d = torch.optim.AdamW(model_d.parameters(), lr=config.trainer.learning_rate, betas=BETAS, eps=EPS, weight_decay=config.trainer.weight_decay)
    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=LR_DECAY)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=LR_DECAY)
    total = max(1, per_epoch * config.trainer.epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native RVC.", {
        "clips": len(clips), "items": len(items), "speakers": speakers, **stats, "steps": total, "batches_per_epoch": per_epoch,
        "trainable_parameters": sum(p.numel() for p in model_g.parameters() if p.requires_grad),
        "discriminator_parameters": sum(p.numel() for p in model_d.parameters()),
    })

    model_g.train()
    model_d.train()
    step = 0
    started = time.time()
    for epoch in range(1, config.trainer.epochs + 1):
        sums: dict[str, float] = {}
        for batch_ids in bucket_batches(lengths, batch_size, epoch):
            batch = collate([items[i] for i in batch_ids], device)
            y_hat, y_mel, wave, latents = forward(runtime, model_g, batch)
            loss_d = discriminator_step_loss(runtime, model_d, y_hat, wave)
            optim_d.zero_grad()
            loss_d.backward()
            if config.trainer.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model_d.parameters(), config.trainer.max_grad_norm)
            optim_d.step()
            terms = generator_terms(runtime, model_d, y_hat, y_mel, wave, latents)
            loss_g = sum(terms.values())
            if not torch.isfinite(loss_g):
                raise ConfigError(f"RVC generator loss is not finite at epoch {epoch}")
            optim_g.zero_grad()
            loss_g.backward()
            if config.trainer.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model_g.parameters(), config.trainer.max_grad_norm)
            optim_g.step()
            step += 1
            values = {"loss": float(loss_g.detach()), "loss_d": float(loss_d.detach()), **{k: float(v.detach()) for k, v in terms.items()}}
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + value / per_epoch
            update_metrics(step, total, {**values, "epoch": float(epoch)})
        scheduler_g.step()
        scheduler_d.step()
        text = " ".join(f"{k}={v:.4f}" for k, v in sums.items() if k != "loss")
        log_event("info", "epoch", f"RVC epoch {epoch}/{config.trainer.epochs}: loss={sums.get('loss', math.nan):.6f} {text}", sums)
    train_seconds = time.time() - started

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model_g.state_dict().items()}, str(final / ADAPTER_FILE), metadata={"format": "rvc-generator"})
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model_d.state_dict().items()}, str(final / DISCRIMINATOR_FILE), metadata={"format": "rvc-discriminator"})
    indexes = {}
    for speaker, speaker_id in speakers.items():
        frames = [item["features"] for item in items if item["sid"] == speaker_id and item.get("features") is not None]
        if not frames:
            continue
        index = build_index(np.concatenate(frames, 0), seed=config.eval.seed)
        name = f"index_{speaker_id}.faiss"
        faiss.write_index(index, str(final / name))
        indexes[speaker] = {"file": name, "vectors": int(index.ntotal), "n_ivf": int(faiss.extract_index_ivf(index).nlist)}
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "rvc", "variant": config.trainer.model_variant, "speakers": speakers, "indexes": indexes, "f0_method": config.rvc.f0_method,
        "sample_rate": SAMPLE_RATE, "base": f"{WEIGHTS_REPO[0]}@{WEIGHTS_REPO[1]} pretrained_v2/f0G40k.pth, f0D40k.pth", "code": f"{CODE[0]}@{CODE[1]}",
        "kind": "full fine-tune of the RVC v2 40 kHz generator and discriminator, one faiss index per voice; ContentVec and pitch frozen",
        "terms": "weights: MIT tag with a research-use-only sentence (lj1995/VoiceConversionWebUI); code MIT; ContentVec MIT",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "RVC fine-tuned.", {"adapter": str(final), "steps": step, "train_seconds": round(train_seconds, 1),
                                                      "peak_vram_gb": round(peak, 2), "indexes": indexes})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No RVC fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def choose_voice(settings: dict[str, Any], speaker: str) -> tuple[int, str | None]:
    """(speaker id, index file or None) for `rvc.speaker` among the adapter's voices."""
    speakers = settings.get("speakers") or {}
    if speaker:
        if speaker not in speakers:
            raise ConfigError(f"rvc.speaker {speaker!r} is not one of the adapter's voices {sorted(speakers)}")
        name = speaker
    elif len(speakers) == 1:
        name = next(iter(speakers))
    else:
        raise ConfigError(f"rvc.speaker is required: the adapter has voices {sorted(speakers)}")
    entry = (settings.get("indexes") or {}).get(name)
    return int(speakers[name]), (entry or {}).get("file")


def load_for_generation(config: RunConfig, runtime: Any) -> tuple[Any, int, Any, Path | None, str]:
    """(generator, speaker id, faiss index or None, adapter dir, description of the voice)."""
    from safetensors.torch import load_file

    from arrietty.assets.rvc import GENERATOR_SAFETENSORS

    if config.eval.adapter_path is None:
        if config.rvc.speaker and not config.rvc.speaker.isdigit():
            raise ConfigError("Without an adapter, rvc.speaker is a row of the release's speaker embedding (0-108)")
        sid = int(config.rvc.speaker or 0)
        model = build_generator(runtime.upstream, runtime.hp, load_file(str(runtime.root / GENERATOR_SAFETENSORS)), runtime.device)
        return model.eval(), sid, None, None, f"release speaker row {sid}"
    import faiss

    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The RVC adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    sid, index_file = choose_voice(settings, config.rvc.speaker)
    model = build_generator(runtime.upstream, runtime.hp, load_file(str(adapter / ADAPTER_FILE)), runtime.device)
    index = faiss.read_index(str(adapter / index_file)) if index_file and config.rvc.index_rate > 0 else None
    return model.eval(), sid, index, adapter, f"adapter voice id {sid}"


def cut_points(audio: Any, window: int = WINDOW, rate: int = CONTENT_SAMPLE_RATE) -> list[int]:
    """`Pipeline.pipeline`'s cuts: none under `x_max` s, else the quietest sample within `x_query` s of every `x_center` s."""
    import numpy as np

    t_query, t_center, t_max = rate * X_QUERY, rate * X_CENTER, rate * X_MAX
    padded = np.pad(audio, (window // 2, window // 2), mode="reflect")
    points = []
    if padded.shape[0] > t_max:
        audio_sum = np.zeros_like(audio)
        for i in range(window):
            audio_sum += np.abs(padded[i:i - window])
        for t in range(t_center, audio.shape[0], t_center):
            span = audio_sum[t - t_query:t + t_query]
            points.append(t - t_query + int(np.where(span == span.min())[0][0]))
    return points


def change_rms(source: Any, source_rate: int, output: Any, output_rate: int, rate: float) -> Any:
    """`change_rms`: the output's half-second RMS envelope moved towards the source's by `1 - rate`."""
    import librosa
    import numpy as np
    import torch
    import torch.nn.functional as F

    rms1 = torch.from_numpy(librosa.feature.rms(y=source, frame_length=source_rate // 2 * 2, hop_length=source_rate // 2))
    rms2 = torch.from_numpy(librosa.feature.rms(y=output, frame_length=output_rate // 2 * 2, hop_length=output_rate // 2))
    rms1 = F.interpolate(rms1.unsqueeze(0), size=output.shape[0], mode="linear").squeeze()
    rms2 = F.interpolate(rms2.unsqueeze(0), size=output.shape[0], mode="linear").squeeze()
    rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-6)
    return output * (torch.pow(rms1, torch.tensor(1 - rate)) * torch.pow(rms2, torch.tensor(rate - 1))).numpy().astype(np.float32)


def convert_piece(runtime: Any, model: Any, sid: int, audio: Any, pitch: Any, pitchf: Any, index: Any, vectors: Any, index_rate: float, protect: float) -> Any:
    """`Pipeline.vc`: ContentVec, retrieval, repetition onto 10 ms, protection of unvoiced frames, `net_g.infer`."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    device = runtime.device
    feats = torch.from_numpy(runtime.contentvec(np.asarray(audio, dtype=np.float32))).unsqueeze(0).to(device)
    feats0 = feats.clone()
    if index is not None and index_rate != 0:
        npy = feats[0].cpu().numpy()
        score, ix = index.search(npy, k=8)
        weight = np.square(1 / score)
        weight /= weight.sum(axis=1, keepdims=True)
        npy = np.sum(vectors[ix] * np.expand_dims(weight, axis=2), axis=1)
        feats = torch.from_numpy(npy).unsqueeze(0).to(device) * index_rate + (1 - index_rate) * feats
    feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
    feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
    p_len = min(audio.shape[0] // WINDOW, feats.shape[1])
    pitch, pitchf, feats, feats0 = pitch[:, :p_len], pitchf[:, :p_len], feats[:, :p_len], feats0[:, :p_len]
    if protect < 0.5:
        mask = pitchf.clone()
        mask[pitchf > 0] = 1
        mask[pitchf < 1] = protect
        mask = mask.unsqueeze(-1)
        feats = feats * mask + feats0 * (1 - mask)
    with torch.no_grad(), activated(runtime.upstream):
        audio1 = model.infer(feats, torch.tensor([p_len], device=device).long(), pitch, pitchf, torch.tensor([sid], device=device).long())[0]
    return audio1[0, 0].float().cpu().numpy()


def convert(runtime: Any, model: Any, sid: int, audio16: Any, key_shift: float, index: Any = None, index_rate: float = 0.75,
            protect: float = 0.33, rms_mix_rate: float = 1.0) -> Any:
    """`Pipeline.pipeline` on 16 kHz float samples: float samples at 40 kHz (before the 16-bit conversion)."""
    import numpy as np
    import torch
    from scipy import signal

    vectors = index.reconstruct_n(0, index.ntotal) if index is not None and index_rate != 0 else None
    b, a = signal.butter(N=5, Wn=48, btype="high", fs=CONTENT_SAMPLE_RATE)
    audio = signal.filtfilt(b, a, audio16)
    points = cut_points(audio)
    t_pad, t_pad_tgt = CONTENT_SAMPLE_RATE * X_PAD, SAMPLE_RATE * X_PAD
    padded = np.pad(audio, (t_pad, t_pad), mode="reflect")
    p_len = padded.shape[0] // WINDOW
    f0 = runtime.pitch.track(padded)
    if f0 is None:
        raise ConfigError("RVC found no voiced frame in the source recording")
    f0 = f0[:p_len] * pow(2, key_shift / 12)
    pitch = torch.tensor(coarse_f0(f0), device=runtime.device).unsqueeze(0).long()
    pitchf = torch.tensor(f0.astype(np.float32), device=runtime.device).unsqueeze(0).float()
    pieces, s, t = [], 0, None
    for t in points:
        t = t // WINDOW * WINDOW
        pieces.append(convert_piece(runtime, model, sid, padded[s:t + 2 * t_pad + WINDOW], pitch[:, s // WINDOW:(t + 2 * t_pad) // WINDOW],
                                    pitchf[:, s // WINDOW:(t + 2 * t_pad) // WINDOW], index, vectors, index_rate, protect)[t_pad_tgt:-t_pad_tgt])
        s = t
    start = 0 if t is None else t
    pieces.append(convert_piece(runtime, model, sid, padded[start:], pitch[:, start // WINDOW:], pitchf[:, start // WINDOW:], index, vectors, index_rate,
                                protect)[t_pad_tgt:-t_pad_tgt])
    output = np.concatenate(pieces)
    if rms_mix_rate != 1:
        output = change_rms(audio.astype(np.float32), CONTENT_SAMPLE_RATE, output, SAMPLE_RATE, rms_mix_rate)
    return output


def to_int16(output: Any) -> Any:
    """The end of `Pipeline.pipeline`: scaled so the peak is at most 0.99 of full scale, then 16-bit."""
    import numpy as np

    peak = np.abs(output).max() / 0.99
    scale = 32768 / peak if peak > 1 else 32768
    return (output * scale).astype(np.int16)


def generate_rvc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    section = config.rvc
    if section.source_path is None:
        raise ConfigError("rvc.source_path is required: RVC converts a recording into the target voice")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device, generator=False)
    model, sid, index, adapter, voice = load_for_generation(config, runtime)
    audio16, _ = librosa.load(str(section.source_path), sr=CONTENT_SAMPLE_RATE, mono=True)
    peak = np.abs(audio16).max() / 0.95  # vc_single
    if peak > 1:
        audio16 = audio16 / peak
    torch.manual_seed(config.eval.seed)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        runtime.contentvec.model.requires_grad_(False)
    with optimize_loaded_model(runtime.contentvec.model, config, device=device, log_event=log_event, mode="infer"):
        wave = to_int16(convert(runtime, model, sid, audio16, section.key_shift, index, section.index_rate, section.protect, section.rms_mix_rate))
    length = int(round(len(audio16) * SAMPLE_RATE / CONTENT_SAMPLE_RATE))
    raw = len(wave)
    wave = np.pad(wave, (0, max(0, length - raw)))[:length]
    configured = config.eval.audio_output or (run_dir / "rvc.wav")
    output = configured if configured.suffix else configured / "rvc.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    as_float = wave.astype(np.float32) / 32768
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "generated_samples": raw, "adapter": str(adapter) if adapter else None,
               "voice": voice, "index": index is not None, "key_shift": section.key_shift, "rms": float(np.sqrt(np.mean(np.square(as_float))))}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "RVC converted the voice.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
