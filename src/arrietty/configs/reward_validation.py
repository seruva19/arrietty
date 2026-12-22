"""Shared reward families and policy validation without ML dependencies."""

import math

from arrietty.config_base import ConfigError


DEFAULT_REWARDS = ("dsp_loudness", "dsp_stereo", "dsp_structure")
NEURAL_REWARDS = ("audiobox", "clap", "whisper_wer", "tunejury")
AUDIOBOX_AXIS_REWARDS = ("audiobox_pq", "audiobox_pc", "audiobox_ce", "audiobox_cu", "audiobox_music")
AUDIOBOX_REWARDS = ("audiobox", *AUDIOBOX_AXIS_REWARDS)
VOCAL_REWARDS = ("dsp_f0", "dsp_clipping")
NON_COMMERCIAL = ("songeval", "muq_mulan", "tunejury_full")


def reward_family(name: str) -> str:
    if name in AUDIOBOX_REWARDS:
        return "audiobox"
    return "tunejury" if name == "tunejury_full" else name


def _validate_components(section, names):
    allowed = DEFAULT_REWARDS + NEURAL_REWARDS + AUDIOBOX_AXIS_REWARDS + VOCAL_REWARDS + NON_COMMERCIAL
    if not isinstance(names, (list, tuple)) or any(k not in allowed for k in names):
        raise ConfigError("Invalid reward_components")
    if set(names).intersection(NON_COMMERCIAL) and section.allow_non_commercial_rewards is not True:
        raise ConfigError("songeval, tunejury_full and muq_mulan require allow_non_commercial_rewards=True")
    if not names or len(set(names)) != len(names):
        raise ConfigError("Specify distinct active reward components")


def validate_rewards(section, active=None, *, diagnostic_mode=False):
    names = section.reward_components if active is None else active
    _validate_components(section, names)
    seconds = getattr(section, "audiobox_chunk_seconds", 30.0)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ConfigError("audiobox_chunk_seconds must be finite and non-negative")
    evaluation = getattr(section, "eval_reward_components", ())
    if evaluation or not isinstance(evaluation, (tuple, list)):
        _validate_components(section, evaluation)
    if type(getattr(section, "allow_circular_eval", False)) is not bool:
        raise ConfigError("allow_circular_eval must be a boolean")
    families = {reward_family(k) for k in names}
    if len(families) < 2 and section.unsafe_single_reward is not True and not diagnostic_mode:
        raise ConfigError("Single-reward / single-family RL blocked against reward hacking unless unsafe_single_reward=True")
