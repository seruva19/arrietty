"""The ChatMusician corpus, in the text form each checkpoint was trained on.

For the instruction-tuned model every row is an instruction, an optional input, and an ABC
score, laid out as MusicPile-sft lays them out and cut as upstream's
`tokenize_function_sft` cuts them: the source is tokenised on its own and truncated to
`max_source_tokens`, the target on its own and truncated to what is left, `</s>` is
appended, and the loss covers the target only. The two halves are tokenised separately
rather than as one string because that is what the weights saw - SentencePiece gives the
target a leading word boundary it would not get mid-string.

For the base model every row is a score, and the loss covers all of it.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.chatmusician import INSTRUCTION_TUNED

# `<pad>` is id 32000 and the embedding has 32000 rows. Upstream's collator never pads
# with it (labels -100, and the config's own pad_token_id is 0); neither does this one.
PAD_ID = 0
IGNORE = -100


def source_text(instruction: str, instruction_input: str = "") -> str:
    """`Human: <instruction>\\n<input> </s> ` - the MusicPile-sft source fields, joined."""
    return f"Human: {instruction.strip()}\n{instruction_input.strip()} </s> "


def target_text(abc: str) -> str:
    return f"Assistant: {abc.strip()}"


def prompt_text(instruction: str, instruction_input: str = "") -> str:
    """What generation is primed with: the source, then the role word the target opens with."""
    return source_text(instruction, instruction_input) + "Assistant: "


def encode_pair(tokenizer: Any, source: str, target: str, *, max_length: int, max_source: int) -> tuple[list[int], list[int]]:
    src = tokenizer.tokenize(source)[:max_source]
    tgt = tokenizer.tokenize(target)[: max(0, max_length - 3 - len(src))]
    tokens = src + tgt + [tokenizer.eos_token]
    ids = tokenizer.convert_tokens_to_ids(tokens)
    labels = [IGNORE] * len(src) + ids[len(src):]
    return ids[-max_length:], labels[-max_length:]


def encode_plain(tokenizer: Any, text: str, *, max_length: int) -> tuple[list[int], list[int]]:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_length]
    return ids, list(ids)


class ChatMusicianManifestDataset:
    def __init__(self, config: Any, tokenizer: Any) -> None:
        manifest = config.dataset.manifest_csv
        self.section = config.chatmusician
        self.tokenizer = tokenizer
        self.instruction_tuned = INSTRUCTION_TUNED[config.trainer.model_variant]
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"ChatMusician manifest is empty: {manifest}")
        required = [self.section.abc_column] + ([self.section.instruction_column] if self.instruction_tuned else [])
        absent = [column for column in required if column not in rows[0]]
        if absent:
            raise ConfigError(f"ChatMusician manifest lacks {', '.join(absent)}; found {', '.join(sorted(rows[0]))}")
        self.items = [self._encode(Path(manifest), index, row) for index, row in enumerate(rows, 1)]

    def _encode(self, manifest: Path, index: int, row: dict[str, str]) -> tuple[list[int], list[int]]:
        raw = (row.get(self.section.abc_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"ChatMusician row {index}: ABC file is missing: {path}")
        abc = path.read_text(encoding="utf-8")
        if not abc.strip():
            raise ConfigError(f"ChatMusician row {index}: ABC file is empty: {path}")
        if not self.instruction_tuned:
            return encode_plain(self.tokenizer, abc, max_length=self.section.context_length)
        instruction = (row.get(self.section.instruction_column) or "").strip()
        if not instruction:
            raise ConfigError(f"ChatMusician row {index} has no instruction")
        source = source_text(instruction, row.get(self.section.input_column) or "")
        return encode_pair(self.tokenizer, source, target_text(abc),
                           max_length=self.section.context_length, max_source=self.section.max_source_tokens)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        return self.items[index]

    def report(self) -> dict[str, Any]:
        lengths = [len(ids) for ids, _ in self.items]
        supervised = [sum(1 for label in labels if label != IGNORE) for _, labels in self.items]
        return {"rows": len(lengths), "median_tokens": sorted(lengths)[len(lengths) // 2],
                "supervised_tokens": sum(supervised), "instruction_tuned": self.instruction_tuned}


def collate(items: list[tuple[list[int], list[int]]]) -> tuple[Any, Any, Any]:
    import torch

    width = max(len(ids) for ids, _ in items)
    inputs = torch.full((len(items), width), PAD_ID, dtype=torch.long)
    labels = torch.full((len(items), width), IGNORE, dtype=torch.long)
    attention = torch.zeros((len(items), width), dtype=torch.long)
    for row, (ids, target) in enumerate(items):
        inputs[row, : len(ids)] = torch.tensor(ids)
        labels[row, : len(target)] = torch.tensor(target)
        attention[row, : len(ids)] = 1
    return inputs, labels, attention
