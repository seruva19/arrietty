"""Group-normalized rewards for 48 kHz stereo music. Higher scores win."""

from __future__ import annotations

import gc
import importlib
import io
import math
import os
import threading
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from arrietty.configs.music_policies import DEFAULT_REWARDS, NEURAL_REWARDS, VOCAL_REWARDS, validate_rewards, _is_instrumental_lyric
from arrietty.config_base import ConfigError
from arrietty.training import music_dataset_prep as dsp

PACKAGES = {
    "audiobox": ("audiobox_aesthetics",),
    "clap": ("laion_clap", "msclap"),
    "whisper_wer": ("faster_whisper",),
    "songeval": ("songeval",),
    "muq_mulan": ("muq",),
    "tunejury": ("tunejury",),
    "tunejury_full": ("tunejury",),
}


@dataclass(frozen=True)
class RewardConfig:
    reward_components: tuple[str, ...] = DEFAULT_REWARDS
    reward_auto_neural: bool = False
    reward_clip_value: float = 3.0
    allow_non_commercial_rewards: bool = False
    unsafe_single_reward: bool = False
    weights: dict[str, float] = field(default_factory=dict)
    device: str = "cpu"

    def __post_init__(self):
        validate_rewards(self)
        if not math.isfinite(self.reward_clip_value) or self.reward_clip_value <= 0:
            raise ConfigError("reward_clip_value must be finite and positive")
        if any(not math.isfinite(w) or w <= 0 for w in self.weights.values()):
            raise ConfigError("Reward weights must be positive and finite")


@dataclass(frozen=True)
class RewardResult:
    score: float
    breakdown: dict[str, float]
    normalized: dict[str, float]
    diagnostics: dict[str, float]


def vocal_reward_config(*, device="cpu"):
    """Request transcription only for lyric-bearing clips."""
    return RewardConfig(DEFAULT_REWARDS + VOCAL_REWARDS + ("whisper_wer",), device=device)


def _audio(value):
    if isinstance(value, (str, Path)):
        x, rate = sf.read(value, always_2d=True, dtype="float32")
        x = torch.from_numpy(x.T)
        if rate != dsp.RATE:
            x = F.interpolate(
                x[None], size=max(1, round(x.size(-1) * dsp.RATE / rate)), mode="linear", align_corners=False
            )[0]
    else:
        x = torch.as_tensor(value).detach().cpu().float()
        if x.ndim == 1:
            x = x[None]
        if x.ndim == 2 and x.size(0) > 2 and x.size(1) <= 2:
            x = x.T
    if x.ndim != 2 or x.size(0) not in (1, 2) or not x.numel() or not x.isfinite().all():
        raise ConfigError("Expected finite non-empty mono or stereo audio")
    return x.expand(2, -1).contiguous()


def dsp_scores(audio):
    wave = audio.numpy()
    level = dsp.integrated_lufs(wave)
    peak = 20 * math.log10(max(dsp.true_peak(wave), 1e-8))
    left, right = wave - wave.mean(1, keepdims=True)
    correlation = float(np.clip(left @ right / max(1e-12, np.linalg.norm(left) * np.linalg.norm(right)), -1, 1))
    rms, flux = dsp.analyze_frames(wave)
    silence = float(np.mean(rms < 1e-3))
    parts = min(8, max(1, len(flux) // 400))
    tempos = [dsp.estimate_bpm(x) for x in np.array_split(flux, parts)]
    keys = [dsp.estimate_key(x) for x in np.array_split(wave, parts, axis=1)]
    tempo = float(np.exp(-np.std(tempos) / 20)) if min(tempos) else 0.0
    key = max((keys.count(k) for k in keys if k != "unknown"), default=0) / parts
    safe = math.exp(-max(0.0, peak + 1))
    stereo = max(0.0, 1 - max(0.15 - correlation, correlation - 0.95, 0.0) * 4)
    scores = {
        "dsp_loudness": math.exp(-abs(level + 14) / 6) * safe,
        "dsp_stereo": stereo * (1 - silence),
        "dsp_structure": (1 - silence) * (0.5 + 0.25 * (tempo + key)),
    }
    return scores, dict(
        lufs=max(-160.0, level),
        true_peak_db=peak,
        peak_safety=safe,
        correlation=correlation,
        silence_ratio=silence,
        bpm_stability=tempo,
        key_stability=key,
    )


def _pitch_contour(wave):
    """Normalized autocorrelation at 12 kHz, 60 ms windows and 20 ms hops."""
    mono = wave.mean(0).numpy()
    mono = mono[:len(mono) // 4 * 4].reshape(-1, 4).mean(1)
    pitches = []
    for pos in range(0, len(mono) - 719, 240):
        frame = mono[pos:pos + 720].astype(np.float64)
        frame -= frame.mean()
        pitch = 0.0
        if frame @ frame > 720e-6:
            corr = np.correlate(frame, frame, "full")[719:906]
            energy = np.r_[0, np.cumsum(frame ** 2)]
            lag = np.arange(len(corr))
            corr /= np.sqrt(np.maximum(energy[720-lag] * (energy[-1] - energy[lag]), 1e-18))
            peaks = np.flatnonzero((corr[1:-1] >= corr[:-2]) & (corr[1:-1] > corr[2:])) + 1
            peaks = peaks[peaks >= 10]
            if len(peaks) and corr[peaks].max() > 0.65:
                period = peaks[corr[peaks] >= 0.95 * corr[peaks].max()][0]
                left, center, right = corr[period - 1:period + 2]
                shift = 0.5 * (left - right) / (left - 2 * center + right)
                pitch = 12000 / (period + shift)
        pitches.append(pitch)
    contour = np.asarray(pitches)
    voiced = contour > 0
    if not voiced.any():
        return 0.0, 0.0, 0.0
    adjacent = voiced[1:] & voiced[:-1]
    jumps = np.abs(np.diff(np.log2(contour.clip(min=1))))[adjacent] * 12
    consistency = np.exp(-np.maximum(jumps - 0.5, 0) / 3).mean() if len(jumps) else 0
    return float(np.median(contour[voiced])), float(voiced.mean()), float(consistency)


def _wer(reference, prediction):
    import re

    def tokens(text):
        return re.findall(r"\w+", re.sub(r"\[[^\]]*\]", " ", text.casefold()))

    words = tokens(reference)
    row = list(range(len(words) + 1))
    for i, word in enumerate(tokens(prediction), 1):
        next_row = [i]
        for j, target in enumerate(words):
            next_row.append(min(next_row[-1] + 1, row[j + 1] + 1, row[j] + (word != target)))
        row = next_row
    return row[-1] / max(1, len(words))


def _cosine(a, b):
    return float(F.cosine_similarity(torch.as_tensor(a).float(), torch.as_tensor(b).float(), dim=-1).mean())


def _safe_clap_globals() -> list[object]:
    """Return safe numpy serialization primitives needed to load laion-clap under weights_only=True."""
    allowed: list[object] = []
    for mod_name in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr in ("scalar", "_reconstruct"):
            obj = getattr(mod, attr, None)
            if obj is not None:
                allowed.append(obj)
    allowed.extend((np.dtype, np.ndarray))
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        for attr in dir(dtypes_mod):
            obj = getattr(dtypes_mod, attr, None)
            if isinstance(obj, type):
                allowed.append(obj)
    return list(dict.fromkeys(allowed))


_CLAP_LOAD_LOCK = threading.RLock()


def _load_laion_clap_ckpt(model) -> None:
    """Load a laion-clap checkpoint with PyTorch 2.6+ safe_globals and transformers>=4.31 compat."""
    import contextlib

    # PyTorch's torch.serialization.safe_globals mutates a process-global allowlist set
    # (_marked_safe_globals_set) and removes entries on __exit__; serialize concurrent
    # CLAP loads (including capturing and restoring inner.load_state_dict) so neither
    # thread can strip numpy globals or capture another thread's temporary wrapper.
    with _CLAP_LOAD_LOCK:
        inner = getattr(model, "model", None)
        orig_load_sd = getattr(inner, "load_state_dict", None)

        def _compat_load_sd(state_dict, *args, **kwargs):
            if isinstance(state_dict, dict) and "text_branch.embeddings.position_ids" in state_dict:
                expected = set(inner.state_dict().keys()) if hasattr(inner, "state_dict") else set()
                if expected and "text_branch.embeddings.position_ids" not in expected:
                    state_dict = {
                        k: v for k, v in state_dict.items() if k != "text_branch.embeddings.position_ids"
                    }
            return orig_load_sd(state_dict, *args, **kwargs)

        safe_globals_fn = getattr(getattr(torch, "serialization", None), "safe_globals", None)
        get_safe_globals_fn = getattr(getattr(torch, "serialization", None), "get_safe_globals", None)
        if callable(safe_globals_fn):
            existing = set(get_safe_globals_fn()) if callable(get_safe_globals_fn) else set()
            to_add = [g for g in _safe_clap_globals() if g not in existing]
            safe_ctx = safe_globals_fn(to_add) if to_add else contextlib.nullcontext()
        else:
            safe_ctx = contextlib.nullcontext()
        if inner is not None and callable(orig_load_sd):
            inner.load_state_dict = _compat_load_sd
        try:
            with safe_ctx:
                model.load_ckpt()
        finally:
            if inner is not None and callable(orig_load_sd):
                inner.load_state_dict = orig_load_sd


def _load(name, device, *, allow_non_commercial=False):
    package = next((p for p in PACKAGES[name] if find_spec(p)), None)
    if not package:
        raise ConfigError(f"{name} requires {' or '.join(PACKAGES[name])} or a scoring hook")
    module = importlib.import_module(package)
    if name in ("tunejury", "tunejury_full"):
        if name == "tunejury_full" and not allow_non_commercial:
            raise ConfigError("tunejury_full (CC-BY-NC-4.0) requires allow_non_commercial_rewards=True")
        default_ckpt = "tunejury.pt" if (name == "tunejury_full" and allow_non_commercial) else "A1_clap_audio_only.pt"
        env_ckpt = os.environ.get("TUNEJURY_CHECKPOINT", "")
        checkpoint = Path(env_ckpt) if env_ckpt else Path(default_ckpt)
        # Strict allowlist: only A1_clap_audio_only.pt is Apache-2.0; all other TuneJury checkpoints require NC consent.
        if name == "tunejury" and checkpoint.name != "A1_clap_audio_only.pt" and not allow_non_commercial:
            raise ConfigError(
                f"{checkpoint.name} is not allowlisted as Apache-2.0; set allow_non_commercial_rewards=True "
                "or use A1_clap_audio_only.pt"
            )
        if callable(getattr(module, "score", None)):
            return lambda x: module.score(x, checkpoint=str(checkpoint), device=device)
        if not checkpoint.is_file():
            raise ConfigError(
                f"Set TUNEJURY_CHECKPOINT to local TuneJury weights (default Apache-2.0 {default_ckpt})"
            )
        if callable(getattr(module, "Scorer", None)):
            scorer_cls = module.Scorer
            if callable(getattr(scorer_cls, "from_pretrained", None)):
                scorer = scorer_cls.from_pretrained(str(checkpoint), device=device)
            else:
                scorer = scorer_cls(str(checkpoint), device=device)
            if callable(getattr(scorer, "score_waveform", None)):
                return lambda x: scorer.score_waveform(x, dsp.RATE)
            if callable(getattr(scorer, "score", None)):
                return lambda x: scorer.score(x)
            return lambda x: scorer(x)
        if callable(getattr(module, "load_scorer", None)):
            scorer = module.load_scorer(str(checkpoint), device=device)
            return lambda x: scorer(x)
        raise ConfigError("Installed tunejury package lacks Scorer, score(), or load_scorer()")
    if name == "audiobox":
        predictor = importlib.import_module(package + ".infer").initialize_predictor()
        if hasattr(predictor, "model"):
            predictor.device = torch.device(device)
            predictor.model.to(predictor.device)
        return lambda x: predictor.forward([{"path": x, "sample_rate": dsp.RATE}])[0]
    if name == "whisper_wer":
        model = module.WhisperModel("small", device=device, compute_type="int8")

        def transcribe(x, lyrics):
            mono = F.avg_pool1d(x.mean(0)[None, None], 3).flatten().numpy()
            segments, _ = model.transcribe(mono)
            return _wer(lyrics, " ".join(s.text for s in segments))

        return transcribe
    if name == "muq_mulan":
        model = module.MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large").float().eval().to(device)

        def mulan(x, prompt):
            mono = F.avg_pool1d(x.mean(0)[None, None], 2)[0].to(device)
            with torch.autocast(device_type=torch.device(device).type, enabled=False):
                return _cosine(model(wavs=mono.float()), model(texts=[prompt]))

        return mulan
    if name == "songeval":
        if callable(getattr(module, "score", None)):
            return module.score
        checkpoint = Path(os.environ.get("SONGEVAL_CHECKPOINT", ""))
        if not checkpoint.is_file():
            raise ConfigError("Set SONGEVAL_CHECKPOINT to the local SongEval checkpoint")
        engine = importlib.import_module("songeval.eval").Synthesizer(
            str(checkpoint), "", str(checkpoint.parent), use_cpu=device == "cpu"
        )
        engine.setup()

        def song(x):
            mono = F.avg_pool1d(x.mean(0)[None, None], 2)[0].to(engine.device)
            features = engine.muq(mono, output_hidden_states=True)["hidden_states"][6]
            return engine.model(features).float().mean().item()

        return song
    if package == "laion_clap":
        model = module.CLAP_Module(enable_fusion=False, device=device)
        _load_laion_clap_ckpt(model)
        return lambda x, prompt: _cosine(
            model.get_audio_embedding_from_data(x.mean(0, keepdim=True).numpy()),
            # laion-clap==1.1.4 squeezes single-item text batches to 1D, breaking RobertaModel.
            model.get_text_embedding([prompt, ""])[:1],
        )
    model = module.CLAP(version="2023", use_cuda=device.startswith("cuda"))

    def microsoft(x, prompt):
        stream = io.BytesIO()
        sf.write(stream, x.mean(0).numpy(), dsp.RATE, format="WAV")
        stream.seek(0)
        return _cosine(model.get_audio_embeddings([stream]), model.get_text_embeddings([prompt]))

    return microsoft


class CompositeRewardScorer:
    """Hooks receive CPU stereo tensors and, for alignment or WER, prompt or lyrics respectively."""

    def __init__(self, config=None, *, hooks=None):
        config = config or RewardConfig()
        validate_rewards(config)
        self.config = RewardConfig(
            **{k: getattr(config, k) for k in RewardConfig.__annotations__ if hasattr(config, k)}
        )
        self.hooks = hooks or {}

    @torch.no_grad()
    def score(self, candidates, *, prompt="", lyrics=""):
        cfg = self.config
        names = list(cfg.reward_components)
        if cfg.reward_auto_neural:
            names.extend(
                k
                for k in NEURAL_REWARDS
                if k not in names and (k in self.hooks or any(find_spec(p) for p in PACKAGES[k]))
            )
        if _is_instrumental_lyric(lyrics) and "whisper_wer" in names:
            names.remove("whisper_wer")
        validate_rewards(cfg, names)
        waves = [_audio(x) for x in candidates]
        if not waves:
            raise ConfigError("No audio candidates")
        raw, details = [], []
        for wave in waves:
            scores, metrics = dsp_scores(wave) if set(names).intersection(DEFAULT_REWARDS) else ({}, {})
            if "dsp_f0" in names:
                pitch, fraction, stability = _pitch_contour(wave)
                metrics.update(f0_hz=pitch, voiced_fraction=fraction, f0_stability=stability)
                scores["dsp_f0"] = fraction * stability
            if "dsp_clipping" in names:
                metrics["clipped_fraction"] = float((wave.abs() >= 0.999).float().mean())
                if "peak_safety" not in metrics:
                    peak = 20 * math.log10(max(dsp.true_peak(wave.numpy()), 1e-8))
                    metrics["peak_safety"] = math.exp(-max(0, peak + 1))
                crest = float(wave.abs().max() / wave.square().mean().sqrt().clamp_min(1e-8))
                metrics["crest_factor"] = crest
                scores["dsp_clipping"] = metrics["peak_safety"] * (1 - metrics["clipped_fraction"]) * min(1, crest / 1.4)
            raw.append({k: scores[k] for k in names if k in scores})
            details.append(metrics)
        for name in names:
            if name in DEFAULT_REWARDS + VOCAL_REWARDS:
                continue
            callback = None
            try:
                callback = self.hooks.get(name) or _load(
                    name, cfg.device, allow_non_commercial=cfg.allow_non_commercial_rewards
                )
                args = (prompt,) if name in ("clap", "muq_mulan") else (lyrics,) if name == "whisper_wer" else ()
                for row, wave in zip(raw, waves):
                    value = callback(wave, *args)
                    if isinstance(value, dict):
                        axes = ("PQ", "PC", "CE", "CU") if name == "audiobox" else value.keys()
                        value = np.mean([value[k] for k in axes])
                    row[name] = (-1 if name == "whisper_wer" else 1) * float(value)
            except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError, KeyError) as exc:
                raise ConfigError(
                    f"Cannot score {name}. Install {' or '.join(PACKAGES[name])} with weights or supply a hook. {exc}"
                ) from exc
            finally:
                del callback
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
        matrix = np.array([[r[k] for k in names] for r in raw], dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ConfigError("Non-finite reward")
        centered = matrix - np.median(matrix, axis=0)
        mad = 1.4826 * np.median(np.abs(centered), axis=0)
        scale = np.where(mad > 1e-9, mad, np.maximum(matrix.std(0), 1e-9))
        z = np.clip(centered / scale, -cfg.reward_clip_value, cfg.reward_clip_value)
        totals = np.average(z, axis=1, weights=[cfg.weights.get(k, 1.0) for k in names])
        return [
            RewardResult(float(total), row, dict(zip(names, map(float, values))), info)
            for total, row, values, info in zip(totals, raw, z, details)
        ]


def score_audio_candidates(candidates, config=None, *, prompt="", lyrics="", hooks=None):
    return CompositeRewardScorer(config, hooks=hooks).score(candidates, prompt=prompt, lyrics=lyrics)


def reward_prompt(config):
    backend = config.trainer.backend
    section = getattr(config, "audio_midi" if backend == "auffusion" else backend, None)
    prompt = getattr(section, "prompt", "")
    if backend in {"audiox", "ezaudio", "lumina_t2music", "auffusion", "prompt_singer"} and prompt:
        return prompt
    if backend == "stable_audio3":
        return (config.eval.style_prompt or "").strip() or "generated audio"
    if config.eval.style_prompt or prompt:
        return config.eval.style_prompt or prompt
    if backend in {"musicgen", "musicgen_style", "audiogen", "magnet", "stable_audio_open", "yue2", "diffrhythm"}:
        return "instrumental music"
    if backend in {"audioldm", "audioldm2", "tango", "tango2"}:
        return "instrumental electronic music"
    return "pop" if backend == "heartlib" else ""


def reward_lyrics(config):
    backend = config.trainer.backend
    if backend in ("yingmusic_singer", "yingmusic_singer_v1"):
        return getattr(getattr(config, backend, None), "target_text", "") or config.eval.lyrics
    return config.eval.lyrics


def score_generated_audio(config, outputs):
    """Record comparable scores for run-owned candidates from one generation prompt."""
    from dataclasses import asdict
    from arrietty.training.artifact_index import _AUDIO_SUFFIXES

    audio = [entry for entry in outputs if entry["status"] == "generated"
             and Path(entry["path"]).suffix.lower() in _AUDIO_SUFFIXES]
    if not audio:
        raise ConfigError("Reward Scorer needs generated audio candidates")
    scores = config.reward_scorer.scorer().score(
        [entry["path"] for entry in audio], prompt=reward_prompt(config), lyrics=reward_lyrics(config),
    )
    for entry, result in zip(audio, scores, strict=True):
        entry["reward"] = asdict(result)


@dataclass(frozen=True, slots=True)
class LyricPitchPoint:
    step: int
    whisper_wer: float | None
    f0_pitch_stability: float
    f0_hz: float
    voiced_fraction: float


def evaluate_lyric_pitch_pair(
    audio,
    *,
    lyrics: str = "",
    whisper_hook=None,
    device: str = "cpu",
) -> dict[str, float | None]:
    """Evaluate paired vocal intelligibility (Whisper WER) and pitch stability (F0)."""
    wave = _audio(audio)
    f0_hz, voiced_fraction, f0_stability = _pitch_contour(wave)
    wer_value: float | None = None
    if not _is_instrumental_lyric(lyrics):
        callback = whisper_hook
        if callback is None:
            try:
                callback = _load("whisper_wer", device)
            except ConfigError:
                callback = None
        if callback is not None:
            raw_wer = float(callback(wave, lyrics))
            if not math.isfinite(raw_wer) or raw_wer < 0.0:
                raise ConfigError("whisper_wer callback must return a finite non-negative float")
            wer_value = raw_wer
    return {
        "whisper_wer": wer_value,
        "f0_pitch_stability": float(f0_stability),
        "f0_hz": float(f0_hz),
        "voiced_fraction": float(voiced_fraction),
    }


class LyricPitchTelemetryTracker:
    """Track paired Whisper WER vs F0 pitch stability across training checkpoints."""

    def __init__(self, *, whisper_hook=None, device: str = "cpu"):
        self.whisper_hook = whisper_hook
        self.device = device
        self.history: list[LyricPitchPoint] = []

    def record(self, step: int, audio, *, lyrics: str = "") -> LyricPitchPoint:
        metrics = evaluate_lyric_pitch_pair(
            audio,
            lyrics=lyrics,
            whisper_hook=self.whisper_hook,
            device=self.device,
        )
        point = LyricPitchPoint(
            step=int(step),
            whisper_wer=metrics["whisper_wer"],
            f0_pitch_stability=float(metrics["f0_pitch_stability"] or 0.0),
            f0_hz=float(metrics["f0_hz"] or 0.0),
            voiced_fraction=float(metrics["voiced_fraction"] or 0.0),
        )
        self.history.append(point)
        return point

    def to_dict(self) -> dict[str, object]:
        wers = [pt.whisper_wer for pt in self.history if pt.whisper_wer is not None]
        f0s = [pt.f0_pitch_stability for pt in self.history]
        return {
            "points": [
                {
                    "step": pt.step,
                    "whisper_wer": pt.whisper_wer,
                    "f0_pitch_stability": pt.f0_pitch_stability,
                    "f0_hz": pt.f0_hz,
                    "voiced_fraction": pt.voiced_fraction,
                }
                for pt in self.history
            ],
            "latest_whisper_wer": wers[-1] if wers else None,
            "best_whisper_wer": min(wers) if wers else None,
            "latest_f0_pitch_stability": f0s[-1] if f0s else None,
            "best_f0_pitch_stability": max(f0s) if f0s else None,
        }
