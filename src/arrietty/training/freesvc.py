"""Trainer and conversion for FreeSVC.

The objective is upstream's `train.py` `_train_step`, restated term for term on the vendored modules:

* discriminator first: `discriminator_loss` (LSGAN, `(1 - D(real))^2 + D(G)^2` summed over the six sub-discriminators)
  on the detached output, then its AdamW step;
* generator: `generator_loss` (LSGAN score) + `feature_loss` (L1 of every feature map, x2) + 45 x mel L1 (the
  decoder's 28-frame slice against the same slice of the input mel) + 1 x KL (`kl_loss` of the flow-mapped posterior
  against the prior); the reported terms are the weighted ones and sum to upstream's `loss_gen_all`;
* AdamW for both over all parameters with betas (0.8, 0.99), eps 1e-9, the configured learning rate (upstream 2e-4)
  and weight decay (AdamW's default 0.01, which upstream leaves in place); `ExponentialLR` 0.98 per epoch; float32; no
  clipping (`clip_grad_value_(..., None)` only measures the norm).

`net_g.train()` keeps the synthesiser and SPIN in train mode, with SPIN dropout active. ECAPA2 stays in eval mode
to preserve its pretrained speaker statistics and support singleton batches; its parameters remain frozen. This
differs from upstream's ECAPA2 batch-statistics updates. The discriminator starts fresh (the release has none),
as upstream starts when given none.

Conversion follows `scripts/inference.py` without VAD: the source at 24 kHz, its pitch clipped to 800 Hz, multiplied by
`pitch_factor` and by 2^(key/12), stretched to `round(samples / 320)` frames; SPIN content from the source;
`voice_conversion` samples the prior (noise scale 1), reverses the flow and decodes with the target embedding.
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
from arrietty.configs.freesvc import BETAS, C_KL, C_MEL, EPS, F0_CLIP, HOP_LENGTH, LR_DECAY, REFERENCE_LIMIT, SAMPLE_RATE, SEGMENT_SIZE
from arrietty.assets.freesvc import CODE, MODEL_REPO
from arrietty.training.freesvc_data import collate, downsampled_int16, prepare_clip, read_clips, reference_files, sampling_weights
from arrietty.training.freesvc_runtime import activated, build_runtime, harvest_f0, mel_of, spec_to_mel

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
DISCRIMINATOR_FILE = "discriminator.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
VOICES_FILE = "voices.safetensors"
FROZEN_PREFIX = "c_model."  # SPIN: no trainable parameters and no running statistics, so the adapter omits it


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def forward(runtime: Any, model_g: Any, batch: dict[str, Any], *, c: Any = None, g: Any = None) -> dict[str, Any]:
    """`net_g(spec, y, c, g, mel, pitch, lang_id)` and the slices the losses compare. `c` / `g` replace SPIN / ECAPA2."""
    hp, up = runtime.hp, runtime.upstream
    mel = spec_to_mel(runtime, batch["spec"])
    with activated(up):
        y_hat, ids_slice, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = model_g(
            spec=batch["spec"], y=batch["y"], c=c, g=g, mel=mel, pitch=batch["pitch"], lang_id=batch["lang_id"])
        y_mel = up.commons.slice_segments(mel, ids_slice, hp.train.segment_size // hp.data.hop_length)
        y = up.commons.slice_segments(batch["y"], ids_slice * hp.data.hop_length, hp.train.segment_size)
    return {"y_hat": y_hat, "y": y, "y_mel": y_mel, "y_hat_mel": mel_of(runtime, y_hat.squeeze(1)), "mel": mel, "z_mask": z_mask,
            "z_p": z_p, "m_p": m_p, "logs_p": logs_p, "logs_q": logs_q}


def reconstruction_terms(runtime: Any, out: dict[str, Any]) -> dict[str, Any]:
    import torch.nn.functional as F

    return {"mel": F.l1_loss(out["y_mel"], out["y_hat_mel"]) * C_MEL,
            "kl": runtime.upstream.kl_loss(out["z_p"], out["logs_q"], out["m_p"], out["logs_p"], out["z_mask"]) * C_KL}


def train_step(runtime: Any, model_g: Any, model_d: Any, optim_g: Any, optim_d: Any, batch: dict[str, Any], max_grad_norm: float = 0.0) -> dict[str, float]:
    import torch

    up = runtime.upstream
    out = forward(runtime, model_g, batch)
    y_d_hat_r, y_d_hat_g, _, _ = model_d(out["y"], out["y_hat"].detach())
    loss_disc, _, _ = up.discriminator_loss(y_d_hat_r, y_d_hat_g)
    optim_d.zero_grad()
    loss_disc.backward()
    optim_d.step()

    y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = model_d(out["y"], out["y_hat"])
    terms = reconstruction_terms(runtime, out)
    terms["fm"] = up.feature_loss(fmap_r, fmap_g)
    terms["gen"] = up.generator_loss(y_d_hat_g)[0]
    loss = terms["gen"] + terms["fm"] + terms["mel"] + terms["kl"]
    if not torch.isfinite(loss):
        raise ConfigError("FreeSVC generator loss is not finite")
    optim_g.zero_grad()
    loss.backward()
    if max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(model_g.parameters(), max_grad_norm)
    optim_g.step()
    return {"loss": float(loss.detach()), "loss_d": float(loss_disc.detach()), **{k: float(v.detach()) for k, v in terms.items()}}


def seeded_losses(runtime: Any, model_g: Any, batch: dict[str, Any], *, c: Any = None, g: Any = None, seeds: range = range(4)) -> dict[str, float]:
    """Mel x45 and KL of the training forward, and upstream's validation mel L1 of `infer` against the input mel, in eval
    mode (as conversion runs), averaged over fixed seeds."""
    import torch
    import torch.nn.functional as F

    was = model_g.training
    model_g.eval()
    totals: dict[str, float] = {}
    for seed in seeds:
        torch.manual_seed(1000 + seed)
        with torch.no_grad():
            out = forward(runtime, model_g, batch, c=c, g=g)
            values = {k: float(v) for k, v in reconstruction_terms(runtime, out).items()}
            torch.manual_seed(2000 + seed)
            with activated(runtime.upstream):
                y_hat = model_g.infer(c=c, y=batch["y"], g=g, mel=out["mel"], pitch=batch["pitch"], lang_id=batch["lang_id"])
            y_hat_mel = mel_of(runtime, y_hat.squeeze(1))
            frames = min(y_hat_mel.size(2), out["mel"].size(2))
            values["validation_mel"] = float(F.l1_loss(y_hat_mel[..., :frames], out["mel"][..., :frames]))
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + value / len(seeds)
    model_g.train(was)
    return totals


def speaker_embedding(model_g: Any, audio: Any) -> Any:
    """The synthesiser's ECAPA2 (release statistics, eval mode) on 24 kHz samples, shape (192,)."""
    import torch

    was = model_g.training
    model_g.eval()
    with torch.no_grad():
        wave = torch.as_tensor(audio, dtype=torch.float32, device=next(model_g.parameters()).device)
        embedding = model_g.get_spk_emb(wave[None, None])[0, :, 0].float().cpu()
    model_g.train(was)
    return embedding


def prepare_clips(runtime: Any, config: RunConfig) -> tuple[list[tuple[Path, str, str]], list[dict[str, Any]]]:
    listed = read_clips(config)
    clips = []
    for index, (path, speaker, language) in enumerate(listed):
        clip = prepare_clip(runtime, path, speaker, language, index, harvest_f0)
        if clip is not None:
            clips.append(clip)
    return listed, clips


def voice_table(model_g: Any, clips: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, str]]:
    """Per speaker, the mean embedding of its clips and its most common language."""
    import collections

    import torch

    voices, languages = {}, {}
    for speaker in sorted({clip["speaker"] for clip in clips}):
        own = [clip for clip in clips if clip["speaker"] == speaker]
        voices[speaker] = torch.stack([speaker_embedding(model_g, clip["wav"][0]) for clip in own]).mean(dim=0)
        languages[speaker] = collections.Counter(clip["language"] for clip in own).most_common(1)[0][0]
    return voices, languages


def train_freesvc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device, generator=True, discriminator=True)
    listed, clips = prepare_clips(runtime, config)
    if not clips:
        raise ConfigError("No FreeSVC clip is long enough to hold a decoder slice (0.4 s once trimmed)")
    batch_size = max(1, config.trainer.batch_size)
    weights = sampling_weights(clips)
    model_g, model_d = runtime.generator, runtime.discriminator
    optim_g = torch.optim.AdamW(model_g.parameters(), lr=config.trainer.learning_rate, betas=BETAS, eps=EPS, weight_decay=config.trainer.weight_decay)
    optim_d = torch.optim.AdamW(model_d.parameters(), lr=config.trainer.learning_rate, betas=BETAS, eps=EPS, weight_decay=config.trainer.weight_decay)
    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=LR_DECAY)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=LR_DECAY)
    # BucketBatchSampler with drop_last yields len(dataset) // batch batches; at least one here, so a handful of clips trains
    per_epoch = max(1, len(clips) // batch_size)
    total = per_epoch * config.trainer.epochs
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native FreeSVC.", {
        "clips": len(listed), "usable_clips": len(clips), "seconds": round(sum(c["seconds"] for c in clips), 1),
        "speakers": sorted({c["speaker"] for c in clips}), "languages": sorted({c["language"] for c in clips}),
        "trainable_parameters": sum(p.numel() for p in model_g.parameters() if p.requires_grad),
        "discriminator_parameters": sum(p.numel() for p in model_d.parameters()), "steps": total, "batches_per_epoch": per_epoch,
    })
    sampler = torch.Generator().manual_seed(config.eval.seed)
    model_g.train()
    model_d.train()
    step = 0
    started = time.time()
    for epoch in range(1, config.trainer.epochs + 1):
        sums: dict[str, float] = {}
        for _ in range(per_epoch):
            picks = torch.multinomial(weights, batch_size, replacement=True, generator=sampler).tolist()
            batch = collate(runtime.upstream, [clips[i] for i in picks], config.freesvc.max_frames, device)
            values = train_step(runtime, model_g, model_d, optim_g, optim_d, batch, config.trainer.max_grad_norm)
            step += 1
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + value / per_epoch
            update_metrics(step, total, {**values, "epoch": float(epoch)})
        scheduler_g.step()
        scheduler_d.step()
        text = " ".join(f"{k}={v:.4f}" for k, v in sums.items() if k != "loss")
        log_event("info", "epoch", f"FreeSVC epoch {epoch}/{config.trainer.epochs}: loss={sums.get('loss', math.nan):.6f} {text}", sums)
    train_seconds = time.time() - started

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model_g.state_dict().items() if not k.startswith(FROZEN_PREFIX)},
              str(final / ADAPTER_FILE), metadata={"format": "freesvc-synthesizer"})
    save_file({k: v.detach().cpu().contiguous() for k, v in model_d.state_dict().items()}, str(final / DISCRIMINATOR_FILE), metadata={"format": "freesvc-mpd"})
    voices, languages = voice_table(model_g, clips)
    save_file({name: tensor.contiguous() for name, tensor in voices.items()}, str(final / VOICES_FILE), metadata={"format": "ecapa2-mean"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "freesvc", "variant": config.trainer.model_variant, "speakers": sorted(voices), "languages": languages,
        "base": f"{MODEL_REPO[0]}@{MODEL_REPO[1]}", "code": f"{CODE[0]}@{CODE[1]}",
        "kind": "full fine-tune of the FreeSVC synthesiser with a fresh discriminator; SPIN frozen and ECAPA2 frozen in eval mode",
        "terms": "CC BY-NC-SA 4.0 (FreeSVC weights); ECAPA2 CC BY-NC 4.0; non-commercial use only",
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "FreeSVC fine-tuned.", {"adapter": str(final), "steps": step, "train_seconds": round(train_seconds, 1),
                                                          "peak_vram_gb": round(peak, 2)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No FreeSVC fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_adapter(config: RunConfig, model_g: Any) -> tuple[dict[str, Any], dict[str, str], Path | None]:
    """Loads the adapter over the release (every non-SPIN tensor, strictly); returns (voices, voice languages, adapter dir)."""
    from safetensors.torch import load_file

    if config.eval.adapter_path is None:
        return {}, {}, None
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The FreeSVC adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    state = load_file(str(adapter / ADAPTER_FILE))
    expected = {k for k in model_g.state_dict() if not k.startswith(FROZEN_PREFIX)}
    if set(state) != expected:
        raise ConfigError(f"The FreeSVC adapter's tensors do not match the synthesiser: {sorted(set(state) ^ expected)[:4]}")
    model_g.load_state_dict(state, strict=False)
    return load_file(str(adapter / VOICES_FILE)), dict(settings.get("languages", {})), adapter


def target_voice(model_g: Any, section: Any, voices: dict[str, Any], source: Any) -> tuple[Any, str, str]:
    """(embedding (192,), its origin, the voice's name or ""): reference recordings, else an adapter voice, else the source."""
    import torch

    if section.reference_path is not None:
        files = reference_files(Path(section.reference_path), REFERENCE_LIMIT)
        embeddings = [speaker_embedding(model_g, downsampled_int16(path).astype("float32") / 32768.0) for path in files]
        return torch.stack(embeddings).mean(dim=0), "reference", ""
    if voices:
        if section.speaker:
            if section.speaker not in voices:
                raise ConfigError(f"freesvc.speaker {section.speaker!r} is not one of the adapter's voices {sorted(voices)}")
            name = section.speaker
        elif len(voices) == 1:
            name = next(iter(voices))
        else:
            raise ConfigError(f"freesvc.speaker is required: the adapter has voices {sorted(voices)}")
        return voices[name], f"adapter voice {name}", name
    return speaker_embedding(model_g, source), "source", ""


def source_pitch(audio: Any, key_shift: float, pitch_factor: float) -> Any:
    """`inference.py`: the harvest track clipped to [0, 800] Hz and multiplied, stretched to `round(samples / hop)` frames."""
    import numpy as np
    import torch

    pitch = np.clip(harvest_f0(audio), 0, F0_CLIP) * pitch_factor * 2 ** (key_shift / 12)
    frames = round(len(audio) / HOP_LENGTH)
    return torch.nn.functional.interpolate(torch.tensor(pitch, dtype=torch.float32)[None, None], size=frames, mode="nearest")


def convert(runtime: Any, model_g: Any, audio: Any, embedding: Any, lang_id: int, key_shift: float, pitch_factor: float) -> Any:
    """`voice_conversion` on 24 kHz float samples: float samples, `round(len / 320) * 320` of them."""
    import torch

    device = runtime.device
    model_g.eval()
    wave = torch.as_tensor(audio, dtype=torch.float32, device=device)[None, None]  # SPIN's collate expects (B, 1, T)
    pitch = source_pitch(audio, key_shift, pitch_factor).to(device)
    with torch.no_grad(), activated(runtime.upstream):
        out = model_g.voice_conversion(c_src=None, y_src=wave, y_tgt=None, g_tgt=embedding.reshape(1, -1, 1).to(device), mel_tgt=None,
                                       c_lengths=None, pitch_tgt=pitch, lang_id_src=torch.tensor([lang_id], device=device))
    return out[0, 0].float().cpu().numpy()


def generate_freesvc(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    section = config.freesvc
    if section.source_path is None:
        raise ConfigError("freesvc.source_path is required: FreeSVC converts a recording into the target voice")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device, generator=True)
    model_g = runtime.generator
    voices, voice_languages, adapter = load_adapter(config, model_g)
    freeze_loaded_model(model_g)
    source, _ = librosa.load(str(section.source_path), sr=SAMPLE_RATE)
    embedding, origin, name = target_voice(model_g, section, voices, source)
    language = section.source_language or voice_languages.get(name) or section.language
    with optimize_loaded_model(model_g, config, device=device, log_event=log_event, mode="generate"):
        wave = convert(runtime, model_g, source, embedding, runtime.lang2id[language], section.key_shift, section.pitch_factor)
    raw = len(wave)
    wave = np.pad(wave, (0, max(0, len(source) - raw)))[: len(source)]
    configured = config.eval.audio_output or (run_dir / "freesvc.wav")
    output = configured if configured.suffix else configured / "freesvc.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "generated_samples": raw, "adapter": str(adapter) if adapter else None,
               "voice": origin, "language": language, "key_shift": section.key_shift, "pitch_factor": section.pitch_factor,
               "rms": float(np.sqrt(np.mean(np.square(wave))))}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "FreeSVC converted the voice.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})


__all__ = ["SEGMENT_SIZE", "convert", "forward", "generate_freesvc", "load_adapter", "prepare_clips", "reconstruction_terms", "seeded_losses",
           "source_pitch", "speaker_embedding", "target_voice", "train_freesvc", "train_step", "voice_table"]
