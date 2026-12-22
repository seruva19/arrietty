"""Configuration for SongComposer: lyrics <-> melody as text, on an InternLM2 7B.

Every note is a tuple written as text - `对,<A3>,<143>,<81>`: a syllable, its pitch token(s), its
duration token(s) and the rest after it, with durations and rests on a 512-bin log scale. Lines are
wrapped as `The first line:...` inside `<bop> ... <eop>`, and the conversation uses InternLM2's
`[UNUSED_TOKEN_146]user\\n...[UNUSED_TOKEN_145]\\n[UNUSED_TOKEN_146]assistant\\n` markers.

The role markers and literal "<bos>" prefix are part of upstream's training serialization and are
retained exactly.

For Transformers 5, the runtime rebuilds rotary buffers after meta-device loading,
handles the tokenizer's NUL piece, supplies `config.max_length`, and generates
with a cache-free loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("songcomposer-sft", "songcomposer-pretrain")
MAX_LENGTH = 2048

USER_OPEN = "[UNUSED_TOKEN_146]user\n"
TURN_CLOSE = "[UNUSED_TOKEN_145]\n"
ASSISTANT_OPEN = "[UNUSED_TOKEN_146]assistant\n"
# Upstream's conv2text prepends this literal string, so the training format retains it.
TRAINING_PREFIX = "<bos>"

DEFAULT_QUESTION = "Compose a song about the sea at night."


@dataclass(slots=True)
class SongComposerConfig:
    question_column: str = "question"
    answer_column: str = "answer"
    max_length: int = MAX_LENGTH

    # --- generation (upstream's text_gen defaults) ---
    question: str = DEFAULT_QUESTION
    max_new_tokens: int = 1000
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.8
    repetition_penalty: float = 1.005

    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "SongComposerConfig":
        data = payload or {}
        return cls(
            question_column=str(data.get("question_column", "question") or "question"),
            answer_column=str(data.get("answer_column", "answer") or "answer"),
            max_length=int(data.get("max_length", MAX_LENGTH)),
            question=str(data.get("question", DEFAULT_QUESTION) or ""),
            max_new_tokens=int(data.get("max_new_tokens", 1000)),
            temperature=float(data.get("temperature", 1.0)),
            top_k=int(data.get("top_k", 50)),
            top_p=float(data.get("top_p", 0.8)),
            repetition_penalty=float(data.get("repetition_penalty", 1.005)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_songcomposer_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("SongComposer training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported SongComposer variant; expected one of {', '.join(VARIANTS)}")
    section = config.songcomposer
    if not 64 <= section.max_length <= MAX_LENGTH:
        raise ConfigError(f"songcomposer.max_length must be in [64, {MAX_LENGTH}]")
    if section.max_new_tokens <= 0:
        raise ConfigError("songcomposer.max_new_tokens must be positive")
    if section.temperature <= 0 or not 0 < section.top_p <= 1 or section.top_k < 0:
        raise ConfigError("SongComposer sampling controls are invalid")
    if section.repetition_penalty <= 0:
        raise ConfigError("songcomposer.repetition_penalty must be positive")
    if not section.question.strip():
        raise ConfigError("songcomposer.question must not be empty")
    if config.run_mode == "generate" and config.trainer.model_variant == "songcomposer-pretrain":
        question = section.question.strip()
        if not question.startswith("<bop>") or "<eop>" in question:
            raise ConfigError(
                "songcomposer-pretrain generation requires an open <bop> paired lyric/melody prefix; "
                "natural-language instructions are supported by songcomposer-sft"
            )
        if "The first line:" not in question or not all(token in question for token in (",<", ">,<", "|")):
            raise ConfigError("songcomposer-pretrain's <bop> prefix needs at least one complete paired melody tuple")
    if section.soundfont_path is not None and not Path(section.soundfont_path).is_file():
        raise ConfigError(f"Soundfont does not exist: {section.soundfont_path}")
