"""The SongComposer corpus: question / answer pairs in upstream's conversation text.

Upstream's `conv2text` lays each pair out as

    <bos>[UNUSED_TOKEN_146]user\\n{question}[UNUSED_TOKEN_145]\\n[UNUSED_TOKEN_146]assistant\\n{answer}[UNUSED_TOKEN_145]\\n

and tokenizes it with the tokenizer's BOS added - so a real `<s>` precedes the literal characters
"<bos>". Its loss covers the whole sequence: the masking of the question (`mask_human_targets`) is
commented out, and only padding is set to -100. That is reproduced here, with one correction: upstream
masks padding by comparing ids with the pad id, and the pad token is `</s>`, so every genuine `</s>`
would be masked too. Padding is masked by position instead.

Answers are long (a melody tuple per syllable), so a row can give the answer inline or as a path to
a UTF-8 text file.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.songcomposer import ASSISTANT_OPEN, TRAINING_PREFIX, TURN_CLOSE, USER_OPEN

IGNORE = -100


def conversation(question: str, answer: str) -> str:
    return f"{TRAINING_PREFIX}{USER_OPEN}{question}{TURN_CLOSE}{ASSISTANT_OPEN}{answer}{TURN_CLOSE}"


def prompt(question: str) -> str:
    return f"{TRAINING_PREFIX}{USER_OPEN}{question}{TURN_CLOSE}{ASSISTANT_OPEN}"


def generation_prompt(question: str, variant: str) -> str:
    """Serialize the two released checkpoints using their distinct upstream inference contracts."""
    if variant == "songcomposer-pretrain":
        return f"{USER_OPEN}{question}"
    return prompt(question)


def encode(tokenizer: Any, question: str, answer: str, max_length: int) -> list[int]:
    return list(tokenizer(conversation(question, answer), add_special_tokens=True, truncation=True,
                          max_length=max_length)["input_ids"])


class SongComposerManifestDataset:
    def __init__(self, config: Any, tokenizer: Any) -> None:
        section = config.songcomposer
        manifest = Path(config.dataset.manifest_csv)
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"SongComposer manifest is empty: {manifest}")
        if section.question_column not in rows[0]:
            raise ConfigError(f"SongComposer manifest lacks {section.question_column!r}")
        has_inline = section.answer_column in rows[0]
        has_path = f"{section.answer_column}_path" in rows[0]
        if not (has_inline or has_path):
            raise ConfigError(f"SongComposer manifest needs {section.answer_column!r} or {section.answer_column + '_path'!r}")

        self.items: list[list[int]] = []
        for index, row in enumerate(rows, start=1):
            question = (row.get(section.question_column) or "").strip()
            answer = (row.get(section.answer_column) or "").strip() if has_inline else ""
            raw_path = (row.get(f"{section.answer_column}_path") or "").strip() if has_path else ""
            if not answer and raw_path:
                path = Path(raw_path) if Path(raw_path).is_absolute() else (manifest.parent / raw_path).resolve()
                if not path.is_file():
                    raise ConfigError(f"SongComposer row {index}: answer file is missing: {path}")
                answer = path.read_text(encoding="utf-8").strip()
            if not question or not answer:
                raise ConfigError(f"SongComposer row {index} needs both a question and an answer")
            self.items.append(encode(tokenizer, question, answer, section.max_length))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> list[int]:
        return self.items[index]

    def report(self) -> dict[str, Any]:
        lengths = sorted(len(ids) for ids in self.items)
        return {"rows": len(lengths), "median_tokens": lengths[len(lengths) // 2], "longest": lengths[-1]}


def collate(items: list[list[int]], pad_id: int) -> tuple[Any, Any, Any]:
    """Right-pad; labels are the ids everywhere except padded positions (by position, not by id)."""
    import torch

    width = max(len(ids) for ids in items)
    inputs = torch.full((len(items), width), pad_id, dtype=torch.long)
    labels = torch.full((len(items), width), IGNORE, dtype=torch.long)
    attention = torch.zeros((len(items), width), dtype=torch.long)
    for row, ids in enumerate(items):
        inputs[row, : len(ids)] = torch.tensor(ids)
        labels[row, : len(ids)] = torch.tensor(ids)
        attention[row, : len(ids)] = 1
    return inputs, labels, attention
