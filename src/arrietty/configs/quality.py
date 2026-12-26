from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from arrietty.config_base import ConfigError


VALID_VOCAL_PER_PROVENANCES = ("asr_transcript", "forced_alignment")


@dataclass(slots=True)
class QualityConfig:
    audio_minimum_seconds: float = 0.25
    audio_minimum_rms: float = 1e-5
    audio_maximum_peak: float = 1.0
    audio_fail_run: bool = True
    adapter_minimum_bytes: int = 1024
    adapter_require_tensors: bool = True
    adapter_require_nonzero: bool = True
    adapter_require_finite: bool = True
    adapter_fail_run: bool = True
    audio_verifiable_mir_enabled: bool = False
    audio_target_lufs: float = -14.0
    audio_max_true_peak_dbtp: float = -1.0
    audio_min_phase_corr: float = 0.0
    audio_max_vocal_per: float = 1.0
    audio_vocal_per_provenance: str = "asr_transcript"

    def __post_init__(self) -> None:
        if type(self.audio_verifiable_mir_enabled) is not bool:
            raise ConfigError("quality.audio_verifiable_mir_enabled must be a boolean")
        for key in ("audio_target_lufs", "audio_max_true_peak_dbtp", "audio_min_phase_corr", "audio_max_vocal_per"):
            val = getattr(self, key)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ConfigError(f"quality.{key} must be a finite number")
            object.__setattr__(self, key, float(val))
        if not (-1.0 <= float(self.audio_min_phase_corr) <= 1.0):
            raise ConfigError("quality.audio_min_phase_corr must be within [-1.0, 1.0]")
        if float(self.audio_max_vocal_per) < 0.0:
            raise ConfigError("quality.audio_max_vocal_per must be non-negative")
        if not isinstance(self.audio_vocal_per_provenance, str) or self.audio_vocal_per_provenance not in VALID_VOCAL_PER_PROVENANCES:
            raise ConfigError(
                f"quality.audio_vocal_per_provenance must be one of {VALID_VOCAL_PER_PROVENANCES}"
            )

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any] | None,
        *,
        legacy_eval: dict[str, Any] | None = None,
    ) -> "QualityConfig":
        data = dict(legacy_eval or {})
        data.update(payload or {})
        mir_enabled = data.get("audio_verifiable_mir_enabled", False)
        if type(mir_enabled) is not bool:
            raise ConfigError("quality.audio_verifiable_mir_enabled must be a boolean")
        return cls(
            audio_minimum_seconds=float(data.get("audio_minimum_seconds", 0.25)),
            audio_minimum_rms=float(data.get("audio_minimum_rms", 1e-5)),
            audio_maximum_peak=float(data.get("audio_maximum_peak", 1.0)),
            audio_fail_run=bool(data.get("audio_fail_run", data.get("audio_quality_fail_run", True))),
            adapter_minimum_bytes=int(data.get("adapter_minimum_bytes", 1024)),
            adapter_require_tensors=bool(data.get("adapter_require_tensors", True)),
            adapter_require_nonzero=bool(data.get("adapter_require_nonzero", True)),
            adapter_require_finite=bool(data.get("adapter_require_finite", True)),
            adapter_fail_run=bool(data.get("adapter_fail_run", True)),
            audio_verifiable_mir_enabled=mir_enabled,
            audio_target_lufs=data.get("audio_target_lufs", -14.0),
            audio_max_true_peak_dbtp=data.get("audio_max_true_peak_dbtp", -1.0),
            audio_min_phase_corr=data.get("audio_min_phase_corr", 0.0),
            audio_max_vocal_per=data.get("audio_max_vocal_per", 1.0),
            audio_vocal_per_provenance=data.get("audio_vocal_per_provenance", "asr_transcript"),
        )
