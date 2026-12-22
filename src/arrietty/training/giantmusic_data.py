"""The Giant Music Transformer corpus: MIDI files, tokenised whole, cut into windows.

Upstream's fine-tuning script cuts every piece into overlapping windows with a stride of
`SEQ_LEN - 512`, pads a short final window only if it holds more than 512 tokens, and adds a
middle window for long pieces. The same scheme is used here, scaled to the configured
window: stride `window - overlap` and a minimum of `window // 16` tokens.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.giantmusic import INTRO_TOKEN, PAD_TOKEN
from arrietty.training.giantmusic_tokens import encode_midi


class GiantMusicManifestDataset:
    def __init__(self, config: Any, TMIDIX: Any, *, swapped: bool) -> None:
        self.section = config.giantmusic
        self.window = self.section.train_window
        overlap = min(512, self.window // 2)
        self.stride = max(1, self.window - overlap)
        self.minimum = max(4, self.window // 16)
        self.pieces = [encode_midi(TMIDIX, path, swapped=swapped) for path in self._paths(config.dataset.manifest_csv)]
        self.windows = [chunk for piece in self.pieces for chunk in self._chunks(piece)]
        if not self.windows:
            raise ConfigError("the Giant Music Transformer corpus produced no training windows")

    def _paths(self, manifest: Path) -> list[Path]:
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"Giant Music Transformer manifest is empty: {manifest}")
        column = self.section.midi_column
        if column not in rows[0]:
            raise ConfigError(
                f"Giant Music Transformer needs a column of MIDI paths: expected {column!r} "
                f"in {manifest}, found {', '.join(sorted(rows[0]))}"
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
                raise ConfigError(f"Giant Music Transformer corpus file is missing: {path}")
            paths.append(path)
        return paths

    def _chunks(self, tokens: list[int]) -> list[list[int]]:
        span = self.window + 1
        chunks = []
        for start in range(0, len(tokens), self.stride):
            piece = tokens[start : start + span]
            if len(piece) == span:
                chunks.append(piece)
            elif len(piece) > self.minimum:
                chunks.append(piece + [PAD_TOKEN] * (span - len(piece)))
        if len(tokens) >= span + 8:
            middle = len(tokens) // 2 - self.window // 2
            chunks.append(tokens[middle : middle + span])
        return chunks

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> Any:
        import torch

        return torch.tensor(self.windows[index], dtype=torch.long)

    def report(self) -> dict[str, Any]:
        lengths = [len(piece) for piece in self.pieces]
        return {
            "pieces": len(lengths),
            "windows": len(self.windows),
            "median_tokens": sorted(lengths)[len(lengths) // 2],
            "all_open_with_intro": all(piece[0] == INTRO_TOKEN for piece in self.pieces),
            "window": self.window,
            "stride": self.stride,
        }
