from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import _coerce_path


def _coerce_model_reference(value: Any, *, base_dir: Path) -> str:
    raw = str(value or "MiniMaxAI/MiniMax-Music3").strip()
    expanded = Path(raw).expanduser()
    explicit = expanded.is_absolute() or raw.startswith(("./", "../", ".\\", "..\\", "~"))
    candidate = expanded if expanded.is_absolute() else base_dir / expanded
    if explicit or candidate.is_dir():
        return str(candidate.resolve())
    return raw


@dataclass(slots=True)
class MiniMaxMusic3Config:
    dit_path: Path | None = None
    dav_decoder_path: Path | None = None
    dav_encoder_path: Path | None = None
    rvq_encoder_path: Path | None = None
    ar_adapter_path: Path | None = None
    ar_model: str = "MiniMaxAI/MiniMax-Music3"
    training_components: str = "renderer"
    rvq_tokens_column: str = "rvq_tokens_path"
    ar_target_modules: list[str] | None = None
    train_depth_decoder: bool = True
    ar_learning_rate: float = 2.0e-5
    caption_column: str = "caption"
    lyrics_column: str = "lyrics"
    duration_seconds: float = 10.0
    inference_steps: int = 30
    guidance_scale: float = 1.7

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MiniMaxMusic3Config":
        data = payload or {}
        raw_targets = data.get("ar_target_modules") or []
        targets = (
            [item.strip() for item in raw_targets.replace("\n", ",").split(",") if item.strip()]
            if isinstance(raw_targets, str)
            else [str(item).strip() for item in raw_targets if str(item).strip()]
        )
        return cls(
            dit_path=_coerce_path(data.get("dit_path"), base_dir=base_dir),
            dav_decoder_path=_coerce_path(data.get("dav_decoder_path"), base_dir=base_dir),
            dav_encoder_path=_coerce_path(data.get("dav_encoder_path"), base_dir=base_dir),
            rvq_encoder_path=_coerce_path(data.get("rvq_encoder_path"), base_dir=base_dir),
            ar_adapter_path=_coerce_path(data.get("ar_adapter_path"), base_dir=base_dir),
            ar_model=_coerce_model_reference(data.get("ar_model"), base_dir=base_dir),
            training_components=str(data.get("training_components", "renderer") or "renderer"),
            rvq_tokens_column=str(data.get("rvq_tokens_column", "rvq_tokens_path") or "rvq_tokens_path"),
            ar_target_modules=targets or None,
            train_depth_decoder=bool(data.get("train_depth_decoder", True)),
            ar_learning_rate=float(data.get("ar_learning_rate", 2.0e-5)),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            inference_steps=int(data.get("inference_steps", 30)),
            guidance_scale=float(data.get("guidance_scale", 1.7)),
        )
