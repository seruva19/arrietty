"""MIDI songs for Composer's Assistant 2, and upstream's own infill examples drawn from them.

Each file is cleaned once by `preprocess_midi_to_save_dict`. Every epoch, `_build_finetune_train_data_infill` draws that
song's examples again, as upstream's data builder does per epoch: its transposition depends on the epoch index, and its
mask patterns, slice lengths and instructions are sampled anew. The builder already tokenizes, appends the end token and
drops examples longer than 1,650 tokens.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.composers_assistant import MAX_LEN
from arrietty.training.composers_assistant_runtime import activated


def read_midis(config: RunConfig) -> list[Path]:
    section = config.composers_assistant
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.midi_column not in rows[0]:
        raise ConfigError(f"Composer's Assistant manifest needs a {section.midi_column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.midi_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"Composer's Assistant row {index}: {section.midi_column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


def epoch_examples(upstream: Any, tok: Any, songs: list[tuple[str, dict]], epoch: int, scale: float) -> list[dict[str, list[int]]]:
    """Upstream's per-epoch infill examples for every song, tokenized, over-long ones dropped."""
    examples: list[dict[str, list[int]]] = []
    with activated(upstream):
        builder = upstream.nn_training_functions._build_finetune_train_data_infill
        for index, (key, data) in enumerate(songs):
            repeats = max(1, round(scale))
            for repeat in range(repeats):
                for _, example in builder((index + repeat, key, data, tok, epoch, False)):
                    if len(example["input_ids"]) <= MAX_LEN and len(example["labels"]) <= MAX_LEN:
                        examples.append({"input_ids": list(example["input_ids"]), "labels": list(example["labels"])})
    return examples


def collate(batch: list[dict[str, list[int]]], pad_id: int, device: Any) -> dict[str, Any]:
    """`batch_padder`: pad inputs with the pad id and labels with -100, and mask the padding."""
    import torch

    width_in = max(len(b["input_ids"]) for b in batch)
    width_out = max(len(b["labels"]) for b in batch)
    input_ids = [b["input_ids"] + [pad_id] * (width_in - len(b["input_ids"])) for b in batch]
    labels = [b["labels"] + [-100] * (width_out - len(b["labels"])) for b in batch]
    attention = [[1] * len(b["input_ids"]) + [0] * (width_in - len(b["input_ids"])) for b in batch]
    tensor = lambda rows: torch.tensor(rows, dtype=torch.long, device=device)  # noqa: E731
    return {"input_ids": tensor(input_ids), "labels": tensor(labels), "attention_mask": tensor(attention)}
