from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SongGenConfig:
    caption_column: str = "caption"
    lyrics_column: str = "lyrics"
    vocal_audio_column: str = "vocal_audio_path"
    accompaniment_audio_column: str = "accompaniment_audio_path"
    duration_seconds: float = 30.0
    max_new_tokens: int = 1500
    do_sample: bool = True
    guidance_scale: float = 1.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "SongGenConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            vocal_audio_column=str(data.get("vocal_audio_column", "vocal_audio_path") or "vocal_audio_path"),
            accompaniment_audio_column=str(data.get("accompaniment_audio_column", "accompaniment_audio_path") or "accompaniment_audio_path"),
            duration_seconds=float(data.get("duration_seconds", 30.0)),
            max_new_tokens=int(data.get("max_new_tokens", 1500)),
            do_sample=bool(data.get("do_sample", True)),
            guidance_scale=float(data.get("guidance_scale", 1.0)),
        )
