"""Audiobox window reduction and family-level evaluation independence."""

import gc
import math
from typing import Any

import torch

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import reward_family
from arrietty.training import music_dataset_prep as dsp

_AXES = ("PQ", "PC", "CE", "CU")


def _checked_scores(value):
    try:
        scores = ({key: float(value[key]) for key in _AXES} if isinstance(value, dict)
                  else {"scalar": float(value)})
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ConfigError("Expected Audiobox PQ, PC, CE and CU or a scalar") from exc
    if not all(math.isfinite(x) for x in scores.values()):
        raise ConfigError("Non-finite Audiobox score")
    return scores


def _score_audiobox_chunked(callback, wave, *, chunk_seconds: float, sample_rate: int = dsp.RATE):
    total = wave.shape[-1]
    if not total:
        raise ConfigError("Expected non-empty Audiobox audio")
    if chunk_seconds <= 0 or chunk_seconds >= total / sample_rate:
        size = total
    else:
        size = max(1, round(chunk_seconds * sample_rate))
    # Absorb only the incomplete sub-second window into the preceding window.
    tail = total % size
    last = total - tail if tail < sample_rate else total
    sums = {}
    for start in range(0, last, size):
        stop = total if start + size >= last else start + size
        chunk = wave[..., start:stop] if size < total else wave
        try:
            scores = _checked_scores(callback(chunk))
            if sums and sums.keys() != scores.keys():
                raise ConfigError("Audiobox predictor changed its output format between windows")
            for key, value in scores.items():
                sums[key] = sums.get(key, 0.0) + value * ((stop - start) / total)
        finally:
            del chunk
            if torch.cuda.is_initialized():
                gc.collect()
                torch.cuda.empty_cache()
    return sums.get("scalar", sums)


def audiobox_components(value, names, diagnostics):
    if not isinstance(value, dict):
        return {"audiobox": value}
    scores = {"audiobox_" + key.lower(): value[key] for key in _AXES}
    diagnostics.update(scores)
    scores["audiobox"] = sum(value.values()) / 4
    scores["audiobox_music"] = (value["PQ"] + value["CE"] + value["CU"]) / 3
    return {key: scores[key] for key in names}


def validate_eval_reward_independence(
    train_rewards, eval_rewards, *, blind_ab_planned=False, allow_circular_eval=False, strict_benchmark=False,
) -> dict[str, Any]:
    train = {reward_family(key) for key in train_rewards}
    evaluation = {reward_family(key) for key in eval_rewards}
    if not train:
        status = "not_applicable"
    elif evaluation - train:
        status = "independent"
    elif blind_ab_planned:
        status = "blind_ab_planned"
    else:
        status = "circular_proxy_warning" if evaluation else "not_evaluated"
    if strict_benchmark and status != "independent" and allow_circular_eval is not True:
        raise ConfigError(f"Strict benchmark requires an independent evaluation ({status})")
    return {
        "status": status,
        "train_families": sorted(train),
        "eval_families": sorted(evaluation),
        "circular_automated_eval": bool(evaluation) and evaluation <= train,
        "allowed_override": allow_circular_eval is True and status != "independent",
    }
