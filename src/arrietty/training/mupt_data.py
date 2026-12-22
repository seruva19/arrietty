"""Dataset for MuPT: multitrack ABC scores in the vocabulary's own text form."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.mupt_tokenizer import MuptTokenizer


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


class MuptManifestDataset:
    """One ABC score per row, encoded into a single causal-LM sequence."""

    def __init__(self, config: RunConfig, tokenizer: MuptTokenizer):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = config.mupt
        self.tokenizer = tokenizer
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("MuPT manifest is empty")
        if self.section.abc_column not in self.rows[0]:
            raise ConfigError(f"MuPT manifest lacks the ABC column {self.section.abc_column!r}")

    def __len__(self) -> int:
        return len(self.rows)

    def score_text(self, index: int) -> tuple[str, Path]:
        row = self.rows[index]
        raw = str(row.get(self.section.abc_column) or "").strip()
        if not raw:
            raise ConfigError(f"MuPT row {index} has no ABC path")
        path = _resolve(self.manifest, raw)
        if not path.is_file():
            raise ConfigError(f"MuPT ABC score is missing: {path}")
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ConfigError(f"MuPT ABC score is empty: {path}")
        return text, path

    def __getitem__(self, index: int):
        import torch

        text, path = self.score_text(index)
        ids = self.tokenizer.encode(text)
        if not ids:
            raise ConfigError(f"MuPT score produced no tokens: {path}")

        # A corpus outside the released vocabulary trains on noise, so refuse it here
        # rather than let the loss quietly plateau.
        unknown = self.tokenizer.unknown_count(ids)
        if unknown / len(ids) > self.section.max_unknown_ratio:
            raise ConfigError(
                f"MuPT score is {unknown / len(ids):.1%} unknown tokens, above "
                f"mupt.max_unknown_ratio={self.section.max_unknown_ratio:.1%}: {path}. "
                "The released vocabulary covers multitrack ABC; check the score's characters."
            )

        ids = ids[: self.section.context_length]
        tensor = torch.tensor(ids, dtype=torch.long)
        return tensor, tensor.clone()


def collate_mupt(items: list[Any], *, pad_token_id: int):
    """Right-pad; padded positions leave both the loss and the attention mask."""
    import torch

    inputs, labels = zip(*items)
    width = max(int(item.shape[0]) for item in inputs)
    input_batch = torch.full((len(inputs), width), pad_token_id, dtype=torch.long)
    label_batch = torch.full((len(inputs), width), -100, dtype=torch.long)
    attention = torch.zeros((len(inputs), width), dtype=torch.long)
    for row, (sequence, target) in enumerate(zip(inputs, labels)):
        length = int(sequence.shape[0])
        input_batch[row, :length] = sequence
        label_batch[row, :length] = target
        attention[row, :length] = 1
    return input_batch, label_batch, attention
