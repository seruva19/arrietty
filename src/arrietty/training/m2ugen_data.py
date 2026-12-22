"""The M2UGen corpus: an instruction, a reply and, optionally, a caption of the music the reply introduces.

A row becomes one of upstream's instruction examples (`data/instruction_datasets.py`): the Alpaca prompt around the
instruction, then the reply; a row with a music caption appends ` [AUD0]..[AUD7]` to the reply (as
`AnyToMusicInstructionDataset` does) and carries the caption for the projector's MSE term. Captions are optional per row;
a corpus of plain question-and-answer text trains the reply alone.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.training.m2ugen_runtime import Tokenizer, encode_example


def read_rows(config: Any) -> list[dict[str, str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None:
        raise ConfigError("M2UGen training requires dataset.manifest_csv")
    section = config.m2ugen
    with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError(f"M2UGen manifest is empty: {manifest}")
    absent = [c for c in (section.instruction_column, section.response_column) if c not in rows[0]]
    if absent:
        raise ConfigError(f"M2UGen manifest lacks {', '.join(absent)}; found {', '.join(sorted(rows[0]))}")
    out = []
    for index, row in enumerate(rows, 1):
        instruction = (row.get(section.instruction_column) or "").strip()
        response = (row.get(section.response_column) or "").strip()
        if not instruction or not response:
            raise ConfigError(f"M2UGen row {index} has an empty instruction or response")
        caption = (row.get(section.caption_column) or "").strip() if section.caption_column else ""
        out.append({"instruction": instruction, "response": response, "caption": caption})
    return out


def build_examples(tokenizer: Tokenizer, rows: list[dict[str, str]], max_words: int) -> list[dict[str, Any]]:
    examples = []
    for index, row in enumerate(rows, 1):
        try:
            examples.append(encode_example(tokenizer, row["instruction"], row["response"], row["caption"], max_words))
        except ValueError as error:
            raise ConfigError(f"M2UGen row {index}: {error}") from error
    return examples


def report(examples: list[dict[str, Any]]) -> dict[str, Any]:
    return {"rows": len(examples), "with_music_caption": sum(bool(e["caption"]) for e in examples),
            "reply_tokens": sum(sum(1 for t in e["labels"] if t) for e in examples),
            "longest": max(len(e["tokens"]) for e in examples)}
