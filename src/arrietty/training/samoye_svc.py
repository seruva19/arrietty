"""Trainer and conversion for SaMoye-SVC.

The objective is upstream's `vits_extend/train.py`, restated term for term on the vendored modules:

* generator: LSGAN score `mean((D(G) - 1)^2)` and feature matching `2 x mean |f(G) - f(real)|` (each averaged over the 14
  sub-discriminators), mel L1 x `c_mel` (1), multi-resolution STFT (spectral convergence + log magnitude) x `c_stft` (9),
  KL of the flow forward x `c_kl` (0.2) and of the flow reverse x `c_kl` x 0.5, and the speaker term x 2: cosine
  embedding loss between the speaker embedding and the gradient-reversed classifier's prediction from the prior encoder.
  The terms reported are the weighted ones; they sum to upstream's `loss_g`.
* discriminator: `mean((D(real) - 1)^2) + mean(D(G)^2)`, averaged over sub-discriminators, on the detached output.
* AdamW for both with betas (0.8, 0.99), eps 1e-9 and the configured learning rate (upstream 5e-5) and weight decay
  (AdamW's default 0.01, which upstream leaves in place); `ExponentialLR` 0.999875 per epoch; float32;
  generator gradient clipping is configurable.

Everything in `model_g` trains, as upstream's `optim_g` over `model_g.parameters()` trains it: the prior and posterior
encoders, flow, decoder, speaker projection, the speaker classifier and the LSTM speaker encoder. Whisper, HuBERT and CREPE
are frozen and run once per clip.

Conversion follows `svc_inference.py`: the target voice is the speaker encoder's embedding of a recording (several are
averaged, an Arrietty extension), the source's CREPE pitch is multiplied by 2^(key/12), and the prior path
(`enc_p` -> reverse flow -> `dec.inference` with the NSF source built from the whole pitch track) runs over 25 s chunks
with 10 frames of overlap, feature retrieval off.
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
from arrietty.configs.samoye_svc import BETAS, CONTENT_SAMPLE_RATE, EPS, HOP_LENGTH, LR_DECAY, REFERENCE_LIMIT, SAMPLE_RATE
from arrietty.assets.samoye_svc import CODE, MODEL_REPO
from arrietty.training.samoye_svc_data import bucket_batches, collate, prepare_clip, read_clips, reference_files, sample_item, speaker_index
from arrietty.training.samoye_svc_runtime import activated, build_generator, build_runtime

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
DISCRIMINATOR_FILE = "discriminator.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
VOICES_FILE = "voices.safetensors"
OUT_CHUNK, HOP_FRAME = 2500, 10


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def generator_losses(runtime: Any, model_g: Any, model_d: Any, batch: dict[str, Any]) -> tuple[dict[str, Any], Any, Any]:
    """`train.py`'s generator step: the weighted terms of `loss_g`, the generated slice and the matching real slice."""
    import torch
    import torch.nn.functional as F

    hp, up = runtime.hp, runtime.upstream
    with activated(up):
        fake, ids_slice, z_mask, (z_f, z_r, z_p, m_p, logs_p, z_q, m_q, logs_q, logdet_f, logdet_r), spk, spk_preds = model_g(
            batch["ppg"], batch["vec"], batch["pit"], batch["spec"], batch["mels"], batch["ppg_l"], batch["spec_l"])
    audio = up.commons.slice_segments(batch["audio"], ids_slice * hp.data.hop_length, hp.data.segment_size)
    spk_loss = runtime.speaker_criterion(spk, spk_preds, torch.Tensor(spk_preds.size(0)).to(spk.device).fill_(1.0))
    mel_loss = F.l1_loss(runtime.stft.mel_spectrogram(fake.squeeze(1)), runtime.stft.mel_spectrogram(audio.squeeze(1))) * hp.train.c_mel
    sc_loss, mag_loss = runtime.stft_criterion(fake.squeeze(1), audio.squeeze(1))
    disc_fake = model_d(fake)
    score_loss = sum(torch.mean(torch.pow(score - 1.0, 2)) for _, score in disc_fake) / len(disc_fake)
    disc_real = model_d(audio)
    feat_loss = 0.0
    for (feat_fake, _), (feat_real, _) in zip(disc_fake, disc_real):
        for f, r in zip(feat_fake, feat_real):
            feat_loss = feat_loss + torch.mean(torch.abs(f - r))
    terms = {
        "score": score_loss,
        "feature": feat_loss / len(disc_fake) * 2,
        "mel": mel_loss,
        "stft": (sc_loss + mag_loss) * hp.train.c_stft,
        "kl_f": up.kl_loss(z_f, logs_q, m_p, logs_p, logdet_f, z_mask) * hp.train.c_kl,
        "kl_r": up.kl_loss(z_r, logs_p, m_q, logs_q, logdet_r, z_mask) * hp.train.c_kl * 0.5,
        "speaker": spk_loss * 2,
    }
    return terms, fake, audio


def discriminator_loss(model_d: Any, fake: Any, audio: Any) -> Any:
    import torch

    disc_fake, disc_real = model_d(fake.detach()), model_d(audio)
    loss = 0.0
    for (_, score_fake), (_, score_real) in zip(disc_fake, disc_real):
        loss = loss + torch.mean(torch.pow(score_real - 1.0, 2)) + torch.mean(torch.pow(score_fake, 2))
    return loss / len(disc_fake)


def validation_mel(runtime: Any, model_g: Any, batch: dict[str, Any]) -> Any:
    """`vits_extend/validation.py`'s metric: mel L1 of the prior path (`infer`) against the real crop."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad(), activated(runtime.upstream):
        fake = model_g.infer(batch["ppg"], batch["vec"], batch["pit"], batch["mels"], batch["ppg_l"])[:, :, : batch["audio"].size(2)]
        return F.l1_loss(runtime.stft.mel_spectrogram(fake.squeeze(1)), runtime.stft.mel_spectrogram(batch["audio"].squeeze(1)))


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
            terms, fake, audio = generator_losses(runtime, model_g, model_d, batch)
            values = {**{k: float(v) for k, v in terms.items()}, "loss_g": float(sum(terms.values())),
                      "loss_d": float(discriminator_loss(model_d, fake, audio))}
        torch.manual_seed(2000 + seed)
        values["validation_mel"] = float(validation_mel(runtime, model_g, batch))
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + value / len(seeds)
    model_g.train(was)
    model_d.train(was)
    return totals


def prepare_clips(runtime: Any, config: RunConfig, cache: Path) -> tuple[list[tuple[Path, str]], list[dict[str, Any]]]:
    listed = read_clips(config)
    clips = []
    for index, (path, speaker) in enumerate(listed):
        clip = prepare_clip(runtime, path, speaker, cache, index, config.samoye_svc.max_frames)
        if clip is not None:
            clips.append(clip)
    return listed, clips


def voice_table(runtime: Any, model_g: Any, clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Per speaker, the arithmetic mean of the trained encoder's embeddings of its clips (`preprocess_speaker_ave.py`)."""
    import torch

    model_g.eval()
    with torch.no_grad():
        return {speaker: torch.stack([model_g.spk_encoder_helper([clip["mel"]], infer=True)[0] for clip in clips if clip["speaker"] == speaker]).mean(dim=0)
                for speaker in sorted({clip["speaker"] for clip in clips})}


def train_samoye_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device, generator=True, discriminator=True)
    listed, clips = prepare_clips(runtime, config, run_dir / "features")
    batch_size = max(1, config.trainer.batch_size)
    if not bucket_batches([clip["use"] for clip in clips], batch_size, 0):
        raise ConfigError("No SaMoye-SVC clip is longer than 1.5 s once trimmed (upstream's bucket sampler drops shorter ones)")
    model_g, model_d = runtime.generator, runtime.discriminator
    optim_g = torch.optim.AdamW(model_g.parameters(), lr=config.trainer.learning_rate, betas=BETAS, eps=EPS, weight_decay=config.trainer.weight_decay)
    optim_d = torch.optim.AdamW(model_d.parameters(), lr=config.trainer.learning_rate, betas=BETAS, eps=EPS, weight_decay=config.trainer.weight_decay)
    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=LR_DECAY)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=LR_DECAY)
    per_epoch = len(bucket_batches([clip["use"] for clip in clips], batch_size, 0))
    total = max(1, per_epoch * config.trainer.epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native SaMoye-SVC.", {
        "clips": len(listed), "usable_clips": len(clips), "seconds": round(sum(c["seconds"] for c in clips), 1), "speakers": speaker_index(listed),
        "trainable_parameters": sum(p.numel() for p in model_g.parameters() if p.requires_grad),
        "discriminator_parameters": sum(p.numel() for p in model_d.parameters()), "steps": total, "batches_per_epoch": per_epoch,
    })

    model_g.train()
    model_d.train()
    step = 0
    started = time.time()
    for epoch in range(1, config.trainer.epochs + 1):
        sums: dict[str, float] = {}
        for batch_ids in bucket_batches([clip["use"] for clip in clips], batch_size, epoch):
            batch = collate([sample_item(clips[i], rng) for i in batch_ids], device)
            terms, fake, audio = generator_losses(runtime, model_g, model_d, batch)
            loss_g = sum(terms.values())
            if not torch.isfinite(loss_g):
                raise ConfigError(f"SaMoye-SVC generator loss is not finite at epoch {epoch}")
            loss_g.backward()
            if config.trainer.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model_g.parameters(), config.trainer.max_grad_norm)
            optim_g.step()
            optim_g.zero_grad()
            optim_d.zero_grad()
            loss_d = discriminator_loss(model_d, fake, audio)
            loss_d.backward()
            optim_d.step()
            step += 1
            values = {"loss": float(loss_g.detach()), "loss_d": float(loss_d.detach()), **{k: float(v.detach()) for k, v in terms.items()}}
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + value / per_epoch
            update_metrics(step, total, {**values, "epoch": float(epoch)})
        scheduler_g.step()
        scheduler_d.step()
        text = " ".join(f"{k}={v:.4f}" for k, v in sums.items() if k != "loss")
        log_event("info", "epoch", f"SaMoye-SVC epoch {epoch}/{config.trainer.epochs}: loss={sums.get('loss', math.nan):.6f} {text}", sums)

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model_g.state_dict().items()}, str(final / ADAPTER_FILE), metadata={"format": "samoye-generator"})
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model_d.state_dict().items()}, str(final / DISCRIMINATOR_FILE), metadata={"format": "samoye-discriminator"})
    voices = voice_table(runtime, model_g, clips)
    save_file({name: tensor.contiguous() for name, tensor in voices.items()}, str(final / VOICES_FILE), metadata={"format": "speaker-encoder-mean"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "samoye_svc", "variant": config.trainer.model_variant, "speakers": sorted(voices),
        "base": f"{MODEL_REPO[0]}@{MODEL_REPO[1]}", "code": f"{CODE[0]}@{CODE[1]}",
        "kind": "full fine-tune of the SaMoye generator (speaker encoder included) and discriminator; Whisper, HuBERT, CREPE frozen",
        "terms": "MIT per the SaMoye model card tag and SaMoye-Model/LICENSE; Whisper, HuBERT-Soft, torchcrepe MIT",
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "SaMoye-SVC fine-tuned.", {"adapter": str(final), "steps": step, "train_seconds": round(time.time() - started, 1),
                                                             "peak_vram_gb": round(peak, 2)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No SaMoye-SVC fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_generator_for_generation(config: RunConfig, runtime: Any) -> tuple[Any, dict[str, Any], Path | None]:
    from safetensors.torch import load_file

    from arrietty.assets.samoye_svc import GENERATOR_SAFETENSORS

    voices: dict[str, Any] = {}
    adapter = None
    if config.eval.adapter_path is None:
        state = load_file(str(runtime.root / GENERATOR_SAFETENSORS))
    else:
        adapter = _adapter_dir(Path(config.eval.adapter_path))
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if settings.get("variant") != config.trainer.model_variant:
            raise ConfigError(f"The SaMoye-SVC adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
        state = load_file(str(adapter / ADAPTER_FILE))
        voices = load_file(str(adapter / VOICES_FILE))
    model = build_generator(runtime.upstream, runtime.hp, state, runtime.device, infer=True)
    return model.eval(), voices, adapter


def target_voice(runtime: Any, model: Any, section: Any, voices: dict[str, Any]) -> tuple[Any, str]:
    """(speaker embedding of shape (256,), where it came from): reference recordings, else an adapter voice, else the source."""
    import torch

    if section.reference_path is not None:
        mels = [runtime.speaker_mel(path) for path in reference_files(Path(section.reference_path), REFERENCE_LIMIT)]
        with torch.no_grad():
            return model.spk_encoder_helper(mels, infer=True).mean(dim=0), "reference"
    if voices:
        if section.speaker:
            if section.speaker not in voices:
                raise ConfigError(f"samoye_svc.speaker {section.speaker!r} is not one of the adapter's voices {sorted(voices)}")
            name = section.speaker
        elif len(voices) == 1:
            name = next(iter(voices))
        else:
            raise ConfigError(f"samoye_svc.speaker is required: the adapter has voices {sorted(voices)}")
        return voices[name], f"adapter voice {name}"
    with torch.no_grad():
        return model.spk_encoder_helper([runtime.speaker_mel(Path(section.source_path))], infer=True)[0], "source"


def source_features(runtime: Any, path: Path) -> dict[str, Any]:
    """`svc_inference.py`'s auto-run extractors on the raw source (no `preprocess_a` normalisation)."""
    import librosa

    audio, _ = librosa.load(str(path), sr=CONTENT_SAMPLE_RATE)
    return {"ppg": runtime.whisper.infer_features(audio), "vec": runtime.hubert.infer_features(audio), "pit": runtime.pitch.infer_track(audio)}


def chunk_plan(frames: int, out_chunk: int = OUT_CHUNK, hop_frame: int = HOP_FRAME, hop: int = HOP_LENGTH) -> list[tuple[int, int, int, int | None]]:
    """`svc_infer`'s chunks: (first frame, end frame, first sample kept, end sample kept) - its end cut of -1 included."""
    plan, index = [], 0
    while index < frames:
        cut_s, cut_s_out = (0, 0) if index == 0 else (index - hop_frame, hop_frame * hop)
        if index + out_chunk + hop_frame > frames:
            cut_e, cut_e_out = frames, -1
        else:
            cut_e, cut_e_out = index + out_chunk + hop_frame, -1 * hop_frame * hop
        plan.append((cut_s, cut_e, cut_s_out, cut_e_out))
        index += out_chunk
    return plan


def convert(runtime: Any, model: Any, features: dict[str, Any], spk: Any, key_shift: float) -> Any:
    """`svc_infer` with `DummyRetrieval`: float samples at 32 kHz."""
    import numpy as np
    import torch

    device, up = runtime.device, runtime.upstream
    ppg = torch.FloatTensor(np.repeat(features["ppg"], 2, 0))
    vec = torch.FloatTensor(np.repeat(features["vec"], 2, 0))
    pit = np.asarray(features["pit"], dtype=np.float64)
    if key_shift != 0:
        pit = pit * 2 ** (key_shift / 12)
    pit = torch.FloatTensor(pit)
    length = min(pit.size(0), vec.size(0), ppg.size(0))
    pit, vec, ppg = pit[:length], vec[:length], ppg[:length]
    speaker = spk.reshape(1, -1).to(device)
    out = []
    with torch.no_grad(), activated(up):
        source = model.pitch2source(pit.unsqueeze(0).to(device))
        for cut_s, cut_e, cut_s_out, cut_e_out in chunk_plan(length):
            sub_pit = pit[cut_s:cut_e].unsqueeze(0).to(device)
            sub_len = torch.LongTensor([cut_e - cut_s]).to(device)
            z_p, _, _, ppg_mask, _ = model.enc_p(ppg[cut_s:cut_e].unsqueeze(0).to(device), sub_len, vec[cut_s:cut_e].unsqueeze(0).to(device),
                                                f0=up.f0_to_coarse(sub_pit))
            z, _ = model.flow(z_p, ppg_mask, g=speaker, reverse=True)
            wave = model.dec.inference(speaker, z * ppg_mask, source[:, :, cut_s * HOP_LENGTH: cut_e * HOP_LENGTH])
            out.extend(wave[0, 0].data.cpu().numpy()[cut_s_out:cut_e_out])
    return np.asarray(out, dtype=np.float32)


def generate_samoye_svc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    section = config.samoye_svc
    if section.source_path is None:
        raise ConfigError("samoye_svc.source_path is required: SaMoye-SVC converts a recording into the target voice")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device, generator=False)
    model, voices, adapter = load_generator_for_generation(config, runtime)
    freeze_loaded_model(model)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        spk, origin = target_voice(runtime, model, section, voices)
        wave = convert(runtime, model, source_features(runtime, Path(section.source_path)), spk, section.key_shift)
    length = len(librosa.load(str(section.source_path), sr=SAMPLE_RATE)[0])
    raw = len(wave)
    wave = np.pad(wave, (0, max(0, length - raw)))[:length]
    configured = config.eval.audio_output or (run_dir / "samoye_svc.wav")
    output = configured if configured.suffix else configured / "samoye_svc.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "generated_samples": raw, "adapter": str(adapter) if adapter else None,
               "voice": origin, "key_shift": section.key_shift, "rms": float(np.sqrt(np.mean(np.square(wave))))}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "SaMoye-SVC converted the voice.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
