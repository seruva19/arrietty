from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any] | None,
        *,
        legacy_eval: dict[str, Any] | None = None,
    ) -> "QualityConfig":
        data = dict(legacy_eval or {})
        data.update(payload or {})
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
        )
