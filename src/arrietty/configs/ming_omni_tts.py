"""Configuration for Ming-omni-tts (inclusionAI, 2026): text-to-music and text-to-audio from one audio language model.

Ming-omni-tts-0.5B is Qwen2.5-0.5B writing continuous audio latents: a 12.5 Hz VAE (44.1 kHz mono, 64-dim latents) is
grouped into patches of four, the LLM emits one hidden state per patch (3.125 Hz), and an 8-layer DiT flow-matching head
turns each hidden state plus the previous 32 latents into the next patch; a stop head ends the piece. The same model does
speech (TTS, voice design, dialects), which this backend leaves out; it keeps the two tasks that belong to a music engine:

* `music` - upstream's text-to-BGM: instrumental music from a structured description, " Genre: x. Mood: x. Instrument: x.
  Theme: x. Duration: 30s.", written in Chinese in upstream's own examples (the categories are listed in
  `cookbooks/instructions.md`: e.g. 架子鼓 drum kit, 电吉他 electric guitar, 合成拨弦 synth pluck, 流行摇滚 pop rock).
* `sound` - text-to-audio: environmental sound from a free-text caption.

Implementation details (see vendor/MingOmniTTS/UPSTREAM_NOTICE.md):

* Upstream releases no training code. The objective is the released `fm/CFM.py` loss (uniform t, linear path, velocity
  MSE, the DiT's own 10% condition dropout) on every patch, teacher-forced through the LLM, plus cross-entropy on the
  stop head at the patch where `sample` reads it (an inference-derived term; `stop_loss_weight` scales it).
* Generation is `sample`: KV-cached steps, a 10-step stochastic Euler solve with guidance per patch. Upstream's defaults
  are cfg 2.0, sigma 0.25, temperature 0 for music and cfg 4.5, sigma 0.3, temperature 2.5 for sound. `cfg` exactly 1 or 0
  crashes upstream's sampler (a chunk of an unduplicated batch; wrong keyword names), so both are rejected here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("ming-omni-tts-0.5b",)
TASKS = ("music", "sound")
TASK_DEFAULTS = {"music": {"cfg": 2.0, "sigma": 0.25, "temperature": 0.0}, "sound": {"cfg": 4.5, "sigma": 0.3, "temperature": 2.5}}
SAMPLE_RATE = 44_100
STEP_SECONDS = 0.32  # one LLM step: 4 latents at 12.5 Hz
MAX_SECONDS = 60.0
_COLUMNS = ("audio_column", "caption_column", "genre_column", "mood_column", "instrument_column", "theme_column", "task_column")


@dataclass(slots=True)
class MingOmniTTSConfig:
    audio_column: str = "audio_path"
    caption_column: str = "caption"
    genre_column: str = "genre"
    mood_column: str = "mood"
    instrument_column: str = "instrument"
    theme_column: str = "theme"
    task_column: str = "task"
    default_task: str = "music"
    max_seconds: float = 30.0
    stop_loss_weight: float = 1.0

    # --- generation ---
    task: str = "music"
    caption: str = ""  # free text; for music, leave empty and fill the four fields to use upstream's structured form
    genre: str = ""
    mood: str = ""
    instrument: str = ""
    theme: str = ""
    seconds: float = 30.0  # written into the description as "Duration: Ns."; the stop head decides the real length
    max_steps: int = 400
    cfg: float | None = None
    sigma: float | None = None
    temperature: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "MingOmniTTSConfig":
        data = payload or {}
        defaults = cls()
        values: dict[str, Any] = {name: str(data.get(name) or getattr(defaults, name)) for name in _COLUMNS}
        optional = {}
        for name in ("cfg", "sigma", "temperature"):
            raw = data.get(name)
            optional[name] = None if raw is None or str(raw).strip() == "" else float(raw)
        return cls(
            **values,
            default_task=str(data.get("default_task") or "music").strip(),
            max_seconds=float(data.get("max_seconds", 30.0)),
            stop_loss_weight=float(data.get("stop_loss_weight", 1.0)),
            task=str(data.get("task") or "music").strip(),
            caption=str(data.get("caption") or "").strip(),
            genre=str(data.get("genre") or "").strip(),
            mood=str(data.get("mood") or "").strip(),
            instrument=str(data.get("instrument") or "").strip(),
            theme=str(data.get("theme") or "").strip(),
            seconds=float(data.get("seconds", 30.0)),
            max_steps=int(data.get("max_steps", 400)),
            **optional,
        )

    def sampling(self) -> dict[str, float]:
        chosen = dict(TASK_DEFAULTS[self.task])
        for name in ("cfg", "sigma", "temperature"):
            if getattr(self, name) is not None:
                chosen[name] = float(getattr(self, name))
        return chosen


def validate_ming_omni_tts_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Ming-omni-tts variant; expected one of {', '.join(VARIANTS)}")
    section = config.ming_omni_tts
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Ming-omni-tts training requires dataset.manifest_csv (recordings with a caption or genre/mood/instrument/theme)")
    for name, value in (("task", section.task), ("default_task", section.default_task)):
        if value not in TASKS:
            raise ConfigError(f"ming_omni_tts.{name} must be one of {', '.join(TASKS)}")
    if not 1.28 <= section.max_seconds <= MAX_SECONDS:
        raise ConfigError(f"ming_omni_tts.max_seconds must be within [1.28, {MAX_SECONDS:.0f}]: at least two LLM steps")
    if not 0.0 <= section.stop_loss_weight <= 10.0:
        raise ConfigError("ming_omni_tts.stop_loss_weight must be within [0, 10]")
    if not 1.0 <= section.seconds <= MAX_SECONDS:
        raise ConfigError(f"ming_omni_tts.seconds must be within [1, {MAX_SECONDS:.0f}]")
    if not 5 <= section.max_steps <= 1000:
        raise ConfigError("ming_omni_tts.max_steps must be within [5, 1000] LLM steps (0.32 s each)")
    sampling = section.sampling()
    if sampling["cfg"] <= 0.0 or abs(sampling["cfg"] - 1.0) < 1e-6:
        raise ConfigError("ming_omni_tts.cfg must be positive and not exactly 1: upstream's sampler fails at 0 and at 1")
    if not 0.0 <= sampling["sigma"] <= 2.0 or not 0.0 <= sampling["temperature"] <= 10.0:
        raise ConfigError("ming_omni_tts.sigma must be within [0, 2] and temperature within [0, 10]")
    if config.run_mode == "generate" and not section.caption and not any((section.genre, section.mood, section.instrument, section.theme)):
        raise ConfigError("Ming-omni-tts generation needs ming_omni_tts.caption, or genre/mood/instrument/theme for music")
    if section.task == "sound" and not section.caption and config.run_mode == "generate":
        raise ConfigError("Ming-omni-tts sound generation needs ming_omni_tts.caption")
