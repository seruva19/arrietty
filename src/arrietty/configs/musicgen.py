from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class MusicGenConfig:
    caption_column: str = "caption"
    melody_audio_column: str = "melody_audio_path"
    duration_seconds: float = 10.0
    temperature: float = 1.0
    top_k: int = 250
    guidance_scale: float = 3.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "MusicGenConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            melody_audio_column=str(data.get("melody_audio_column", "melody_audio_path") or "melody_audio_path"),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            temperature=float(data.get("temperature", 1.0)),
            top_k=int(data.get("top_k", 250)),
            guidance_scale=float(data.get("guidance_scale", 3.0)),
        )
