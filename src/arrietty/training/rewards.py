"""Group-normalized rewards for 48 kHz stereo music. Higher scores win."""

from __future__ import annotations

import gc
import math
from dataclasses import InitVar, dataclass, field, fields
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from arrietty.configs.music_policies import (
    AUDIOBOX_AXIS_REWARDS, AUDIOBOX_REWARDS, DEFAULT_REWARDS, GRADED_MIR_REWARDS,
    NEURAL_REWARDS, VERIFIABLE_REWARDS as VERIFIABLE_REWARDS, VOCAL_REWARDS,
    _is_instrumental_lyric, reward_family as reward_family, validate_rewards,
)
from arrietty.training.verifiable_rewards import (
    PROVENANCE_ASR_TRANSCRIPT,
    VocalPerResult,
    compute_vocal_per,
    parse_mir_constraints_from_prompt,
    score_graded_mir_batch,
)
from arrietty.training.reward_dsp import _pitch_contour, dsp_scores
from arrietty.training.reward_predictors import (
    _load_laion_clap_ckpt as _load_laion_clap_ckpt, _wer as _wer, load_predictor,
)
from arrietty.training.reward_evaluation import (
    _score_audiobox_chunked, audiobox_components, validate_eval_reward_independence,
)
from arrietty.config_base import ConfigError
from arrietty.training import music_dataset_prep as dsp

PACKAGES = {
    **dict.fromkeys(AUDIOBOX_REWARDS, ("audiobox_aesthetics",)),
    "clap": ("laion_clap", "msclap"),
    "whisper_wer": ("faster_whisper",),
    "vocal_per": ("faster_whisper",),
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
    audiobox_chunk_seconds: float = 30.0
    eval_reward_components: tuple[str, ...] = ()
    allow_circular_eval: bool = False
    diagnostic_mode: InitVar[bool] = False

    def __post_init__(self, diagnostic_mode):
        validate_rewards(self, diagnostic_mode=diagnostic_mode)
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


def _load(name, device, *, allow_non_commercial=False):
    package = next((p for p in PACKAGES[name] if find_spec(p)), None)
    if not package:
        raise ConfigError(f"{name} requires {' or '.join(PACKAGES[name])} or a scoring hook")
    return load_predictor(name, package, device, allow_non_commercial=allow_non_commercial)


def _active_rewards(cfg, hooks, lyrics):
    names = list(cfg.reward_components)
    if cfg.reward_auto_neural:
        for key in NEURAL_REWARDS:
            if key in names or (key == "audiobox" and set(names).intersection(AUDIOBOX_REWARDS)):
                continue
            if key in hooks or any(find_spec(p) for p in PACKAGES[key]):
                names.append(key)
    if _is_instrumental_lyric(lyrics):
        for vocal_key in ("whisper_wer", "vocal_per"):
            if vocal_key in names:
                names.remove(vocal_key)
    return names


def _config_fields(config):
    return {f.name: getattr(config, f.name) for f in fields(RewardConfig) if hasattr(config, f.name)}


class CompositeRewardScorer:
    """Hooks receive CPU stereo tensors and, for alignment or WER, prompt or lyrics respectively."""

    def __init__(self, config=None, *, hooks=None, diagnostic_mode=False):
        self.diagnostic_mode = diagnostic_mode
        self.config = RewardConfig(diagnostic_mode=diagnostic_mode, **_config_fields(config))
        self.hooks = hooks or {}

    @torch.no_grad()
    def score(self, candidates, *, prompt="", lyrics=""):
        cfg = self.config
        names = _active_rewards(cfg, self.hooks, lyrics)
        validate_rewards(cfg, names, diagnostic_mode=self.diagnostic_mode)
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
        if set(names).intersection(GRADED_MIR_REWARDS):
            mir_hook = self.hooks.get("mir_constraints")
            mir_constraints = (
                mir_hook(prompt)
                if callable(mir_hook)
                else (mir_hook if mir_hook is not None else parse_mir_constraints_from_prompt(prompt))
            )
            mir_batch = score_graded_mir_batch(
                [w.numpy() for w in waves], sample_rate=dsp.RATE, constraints=mir_constraints
            )
            for row, metrics, mir_res in zip(raw, details, mir_batch, strict=True):
                metrics.update(
                    mir_integrated_lufs=float(mir_res.deterministic_metrics["integrated_lufs"]),
                    mir_true_peak_dbtp=float(mir_res.deterministic_metrics["true_peak_dbtp"]),
                    mir_stereo_phase_corr=float(mir_res.deterministic_metrics["stereo_phase_corr"]),
                    mir_clip_ratio=float(mir_res.deterministic_metrics["clip_ratio"]),
                    mir_bpm_deviation=float(mir_res.estimated_metrics["bpm_deviation"]),
                    mir_key_match=float(mir_res.estimated_metrics["key_match"]),
                    mir_chord_adherence=float(mir_res.estimated_metrics["chord_adherence"]),
                    mir_deterministic_score=float(mir_res.deterministic_score),
                    mir_estimated_score=float(mir_res.estimated_score),
                    mir_diversity_penalty=float(mir_res.diversity_penalty),
                )
                if "graded_mir" in names:
                    row["graded_mir"] = float(mir_res.total_score)
                if "mir_deterministic" in names:
                    row["mir_deterministic"] = float(mir_res.deterministic_score)
                if "mir_estimated" in names:
                    row["mir_estimated"] = float(mir_res.estimated_score)
        axes = [key for key in names if key in AUDIOBOX_REWARDS]
        predictors = dict.fromkeys("audiobox" if key in axes else key for key in names)
        for name in predictors:
            if name in DEFAULT_REWARDS + VOCAL_REWARDS + GRADED_MIR_REWARDS:
                continue
            callback = None
            try:
                callback = self.hooks.get(name)
                if name == "audiobox" and callback is None:
                    callback = next((self.hooks[k] for k in axes if k in self.hooks), None)
                callback = callback or _load(
                    name, cfg.device, allow_non_commercial=cfg.allow_non_commercial_rewards
                )
                args = (
                    (prompt,)
                    if name in ("clap", "muq_mulan")
                    else (lyrics,)
                    if name in ("whisper_wer", "vocal_per")
                    else ()
                )
                for row, metrics, wave in zip(raw, details, waves, strict=True):
                    if name == "audiobox":
                        value = _score_audiobox_chunked(callback, wave, chunk_seconds=cfg.audiobox_chunk_seconds)
                        if not isinstance(value, dict) and set(axes).intersection(AUDIOBOX_AXIS_REWARDS):
                            raise ConfigError("Audiobox axis rewards require a predictor returning PQ, PC, CE and CU")
                        row.update(audiobox_components(value, axes, metrics))
                        continue
                    value = callback(wave, *args)
                    if name == "vocal_per":
                        if isinstance(value, VocalPerResult):
                            per_res = value
                        elif isinstance(value, tuple) and len(value) == 2:
                            per_res = compute_vocal_per(lyrics, value[0], provenance=str(value[1]))
                        else:
                            per_res = compute_vocal_per(lyrics, value, provenance=PROVENANCE_ASR_TRANSCRIPT)
                        metrics.update(
                            vocal_per=float(per_res.per),
                            vocal_per_is_asr=1.0 if per_res.is_independent_transcript else 0.0,
                        )
                        row["vocal_per"] = float(per_res.reward)
                        continue
                    if isinstance(value, dict):
                        value = np.mean(list(value.values()))
                    row[name] = (-1 if name == "whisper_wer" else 1) * float(value)
            except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError, KeyError) as exc:
                label = ", ".join(axes) if name == "audiobox" and axes else name
                raise ConfigError(
                    f"Cannot score {label}. Install {' or '.join(PACKAGES[name])} with weights or supply a hook. {exc}"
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


def _active_eval(config, lyrics):
    instrumental = _is_instrumental_lyric(lyrics)
    return tuple(k for k in config.eval_reward_components if not (instrumental and k in ("whisper_wer", "vocal_per")))


def eval_independence(config, *, lyrics="", hooks=None):
    evaluation = _active_eval(config, lyrics)
    return validate_eval_reward_independence(
        _active_rewards(config, hooks or {}, lyrics), evaluation,
        allow_circular_eval=config.allow_circular_eval,
    )


def score_eval_audio_candidates(candidates, config, *, prompt="", lyrics="", hooks=None):
    report = eval_independence(config, lyrics=lyrics, hooks=hooks)
    active_eval = _active_eval(config, lyrics)
    if not active_eval:
        return [], report
    options = _config_fields(config)
    options.update(reward_components=active_eval, reward_auto_neural=False,
                   eval_reward_components=(), unsafe_single_reward=False)
    held_out = RewardConfig(**options, diagnostic_mode=True)
    scorer = CompositeRewardScorer(held_out, hooks=hooks, diagnostic_mode=True)
    results = scorer.score(candidates, prompt=prompt, lyrics=lyrics)
    return results, report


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
    if config.reward_scorer.eval_reward_components:
        evaluation, report = score_eval_audio_candidates(
            [entry["path"] for entry in audio], config.reward_scorer,
            prompt=reward_prompt(config), lyrics=reward_lyrics(config),
        )
        for entry in audio:
            entry["eval_independence"] = report
        if evaluation:
            for entry, result in zip(audio, evaluation, strict=True):
                entry["eval_reward"] = asdict(result)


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
