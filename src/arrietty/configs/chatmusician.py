"""Configuration for ChatMusician.

A LLaMA-2 7B continually pre-trained on ABC notation and then instruction-tuned. There is
no music tokenizer: scores are text under the stock LLaMA SentencePiece model. What has to
be matched is the *text form*, and the two released checkpoints use different ones:

* **`chatmusician`** (instruction-tuned) saw `Human: <instruction>\\n<input> </s> ` as
  context and `Assistant: <ABC> </s>` as target, with the loss on the target only. Those
  role words are not a chat template - they are literally inside the MusicPile-sft text.
* **`chatmusician-base`** saw plain ABC, with the loss on every token.

Two details of the tokenizer fail silently and are fixed here rather than left to it:
upstream tokenises with `add_special_tokens=False` (the config would otherwise add `<s>`),
and `<pad>` is id 32000 in a 32000-row embedding, so batches pad with id 0 instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("chatmusician", "chatmusician-base")
INSTRUCTION_TUNED = {"chatmusician": True, "chatmusician-base": False}

# Upstream's SFT limits (model/train/data_preprocess.py).
MAX_LENGTH = 2048
MAX_SOURCE_TOKENS = 1536

DEFAULT_INSTRUCTION = "Develop a tune influenced by Bach's compositions."
DEFAULT_BASE_ABC_PRIMER = "X:1\nL:1/8\nM:4/4\nK:C\n"


def base_abc_primer(value: str) -> str:
    """Validate and return the plain-ABC model's continuation prefix."""
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if not lines or not lines[0].startswith("X:") or not any(line.startswith("K:") for line in lines):
        raise ConfigError("chatmusician.base_abc_primer must start with X: and contain a K: header")
    return value if value.endswith("\n") else value + "\n"


@dataclass(slots=True)
class ChatMusicianConfig:
    instruction_column: str = "instruction"
    input_column: str = "input"
    abc_column: str = "abc_path"
    context_length: int = MAX_LENGTH
    max_source_tokens: int = MAX_SOURCE_TOKENS

    # --- generation (upstream's README GenerationConfig) ---
    instruction: str = DEFAULT_INSTRUCTION
    instruction_input: str = ""
    base_abc_primer: str = DEFAULT_BASE_ABC_PRIMER
    max_new_tokens: int = 1536
    temperature: float = 0.2
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1

    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "ChatMusicianConfig":
        data = payload or {}
        return cls(
            instruction_column=str(data.get("instruction_column", "instruction") or "instruction"),
            input_column=str(data.get("input_column", "input") or "input"),
            abc_column=str(data.get("abc_column", "abc_path") or "abc_path"),
            context_length=int(data.get("context_length", MAX_LENGTH)),
            max_source_tokens=int(data.get("max_source_tokens", MAX_SOURCE_TOKENS)),
            instruction=str(data.get("instruction", DEFAULT_INSTRUCTION) or ""),
            instruction_input=str(data.get("instruction_input", "") or ""),
            base_abc_primer=str(data.get("base_abc_primer", DEFAULT_BASE_ABC_PRIMER) or ""),
            max_new_tokens=int(data.get("max_new_tokens", 1536)),
            temperature=float(data.get("temperature", 0.2)),
            top_k=int(data.get("top_k", 40)),
            top_p=float(data.get("top_p", 0.9)),
            repetition_penalty=float(data.get("repetition_penalty", 1.1)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_chatmusician_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("ChatMusician training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported ChatMusician variant; expected one of {', '.join(VARIANTS)}")
    section = config.chatmusician
    if not 64 <= section.context_length <= MAX_LENGTH:
        raise ConfigError(f"chatmusician.context_length must be in [64, {MAX_LENGTH}]")
    if not 0 < section.max_source_tokens < section.context_length:
        raise ConfigError("chatmusician.max_source_tokens must leave room for the score")
    if section.max_new_tokens <= 0:
        raise ConfigError("chatmusician.max_new_tokens must be positive")
    if section.temperature <= 0 or not 0 < section.top_p <= 1 or section.top_k < 0:
        raise ConfigError("ChatMusician sampling controls are invalid")
    if section.repetition_penalty <= 0:
        raise ConfigError("chatmusician.repetition_penalty must be positive")
    if INSTRUCTION_TUNED[config.trainer.model_variant] and not section.instruction.strip():
        raise ConfigError("the instruction-tuned ChatMusician needs an instruction to generate from")
    if not INSTRUCTION_TUNED[config.trainer.model_variant]:
        base_abc_primer(section.base_abc_primer)
    if section.soundfont_path is not None and not Path(section.soundfont_path).is_file():
        raise ConfigError(f"Soundfont does not exist: {section.soundfont_path}")
