"""The Orpheus corpus: MIDI files, tokenised once, cut the way upstream batches them.

Upstream's batcher takes the first `SEQ_LEN + 1` tokens of each piece and pads the rest
with 18819 - there is no random crop. That is reproduced by default, and `random_crop`
exists because a LoRA corpus of a few long pieces would otherwise only ever see their
openings. It is off unless asked for, and the launch log records which was used.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.orpheus import END_TOKEN, PAD_TOKEN, SEQ_LEN, START_TOKEN
from arrietty.training.orpheus_tokens import encode_midi


class OrpheusManifestDataset:
    def __init__(self, config: Any, TMIDIX: Any, *, window: int = SEQ_LEN, random_crop: bool = False) -> None:
        self.config = config
        self.section = config.orpheus
        self.window = window
        self.random_crop = random_crop
        self.sequences = [
            self._encode(TMIDIX, path) for path in self._paths(config.dataset.manifest_csv)
        ]

    def _paths(self, manifest: Path) -> list[Path]:
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"Orpheus manifest is empty: {manifest}")
        column = self.section.midi_column
        if column not in rows[0]:
            raise ConfigError(
                f"Orpheus needs a column of MIDI paths: expected {column!r} in {manifest}, "
                f"found {', '.join(sorted(rows[0]))}"
            )
        paths = []
        for row in rows:
            value = (row.get(column) or "").strip()
            if not value:
                continue
            path = Path(value)
            if not path.is_absolute():
                path = (Path(manifest).parent / path).resolve()
            if not path.is_file():
                raise ConfigError(f"Orpheus corpus file is missing: {path}")
            paths.append(path)
        if not paths:
            raise ConfigError(f"No MIDI paths in {manifest}")
        return paths

    def _encode(self, TMIDIX: Any, path: Path) -> list[int]:
        tokens = encode_midi(TMIDIX, path)
        if len(tokens) <= 2:
            raise ConfigError(
                f"{path.name} encoded to no notes. TMIDIX reads note events from every "
                f"track; a file of only controllers or metadata has nothing to train on."
            )
        return tokens

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> Any:
        import torch

        tokens = self.sequences[index]
        span = self.window + 1
        if len(tokens) > span:
            start = random.randint(0, len(tokens) - span) if self.random_crop else 0
            tokens = tokens[start : start + span]
        else:
            tokens = tokens + [PAD_TOKEN] * (span - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

    def report(self) -> dict[str, Any]:
        lengths = [len(sequence) for sequence in self.sequences]
        return {
            "pieces": len(lengths),
            "median_tokens": sorted(lengths)[len(lengths) // 2],
            "longest_tokens": max(lengths),
            "truncated_pieces": sum(1 for length in lengths if length > self.window + 1),
            "all_start_with_start_token": all(seq[0] == START_TOKEN for seq in self.sequences),
            "all_end_with_end_token": all(seq[-1] == END_TOKEN for seq in self.sequences),
            "window": self.window,
            "random_crop": self.random_crop,
        }
