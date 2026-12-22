"""Local folk-rnn v2 checkpoint, ABC corpus, and symbolic continuation controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


@dataclass(slots=True)
class FolkRNNConfig:
    checkpoint_path: Path | None = None
    abc_corpus_path: Path | None = None
    adapter_path: Path | None = None
    prompt_abc: str = ""
    output_path: Path | None = None
    max_steps: int = 100
    max_tokens: int = 256
    temperature: float = 1.0
    top_k: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "FolkRNNConfig":
        data = payload or {}
        return cls(
            checkpoint_path=_coerce_path(data.get("checkpoint_path"), base_dir=base_dir),
            abc_corpus_path=_coerce_path(data.get("abc_corpus_path"), base_dir=base_dir),
            adapter_path=_coerce_path(data.get("adapter_path"), base_dir=base_dir),
            prompt_abc=str(data.get("prompt_abc", "") or ""),
            output_path=_coerce_path(data.get("output_path"), base_dir=base_dir),
            max_steps=int(data.get("max_steps", 100)),
            max_tokens=int(data.get("max_tokens", 256)),
            temperature=float(data.get("temperature", 1.0)),
            top_k=int(data.get("top_k", 0)),
        )


def validate_folkrnn_config(config: Any) -> None:
    if config.trainer.model_variant != "folk-rnn-v2":
        raise ConfigError("folk-rnn supports only trainer.model_variant=folk-rnn-v2")
    section = config.folkrnn
    if section.checkpoint_path is None:
        raise ConfigError("folkrnn.checkpoint_path must point to a local folk-rnn v2 checkpoint")
    if config.run_mode == "train" and section.abc_corpus_path is None:
        raise ConfigError("folkrnn.abc_corpus_path is required for training")
    if section.max_steps <= 0:
        raise ConfigError("folkrnn.max_steps must be positive")
    if section.max_tokens <= 0 or section.top_k < 0 or not 0 < section.temperature <= 10:
        raise ConfigError("folkrnn sampling requires max_tokens > 0, top_k >= 0, temperature in (0, 10]")
