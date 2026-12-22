from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def _validate_trainable_abc(text: str, path: Path, patchilizer: Any) -> None:
    try:
        text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ConfigError(f"NotaGen ABC must contain only 7-bit ASCII characters: {path}") from exc

    lines = [line + "\n" for line in text.splitlines() if line]
    body_index = next((index for index, line in enumerate(lines) if re.search(r"\[V:\d+\]", line)), None)
    if body_index is None:
        raise ConfigError(f"NotaGen score has no [V:n] ABC body: {path}")
    bars = patchilizer.split_bars(lines[body_index:])
    musical_bars = [re.sub(r"\[(?:V|r):[^]]+\]", "", bar) for bar in bars]
    if not any(re.search(r"[A-Ga-gzZxX]", bar) for bar in musical_bars):
        raise ConfigError(f"NotaGen score has no trainable ABC bars: {path}")


class NotaGenManifestDataset:
    def __init__(self, config: RunConfig, patchilizer: Any):
        manifest = config.dataset.manifest_csv; assert manifest is not None
        self.manifest, self.section, self.patchilizer = manifest, config.notagen, patchilizer
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows: raise ConfigError("NotaGen manifest is empty")

    def __len__(self) -> int: return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]; raw = str(row.get(self.section.abc_column) or "").strip()
        path = _resolve(self.manifest, raw)
        if not path.is_file(): raise ConfigError(f"NotaGen ABC score is missing: {path}")
        text = path.read_text(encoding="utf-8")
        _validate_trainable_abc(text, path, self.patchilizer)
        patches = self.patchilizer.encode_train(text)
        if len(patches) < 2: raise ConfigError(f"NotaGen score has no trainable ABC body: {path}")
        return torch.tensor(patches, dtype=torch.long), torch.ones(len(patches), dtype=torch.long)


def collate_notagen(items: list[Any]):
    import torch

    patches, masks = zip(*items)
    return torch.nn.utils.rnn.pad_sequence(patches, batch_first=True, padding_value=0), torch.nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=0)


def prompt_from_config(config: RunConfig) -> tuple[str, str, str]:
    prompt = (config.eval.style_prompt or "").strip()
    if prompt:
        parts = [item.strip() for item in prompt.split("|")]
        return tuple((parts + ["Classical", "Unknown", "Keyboard"])[:3])  # type: ignore[return-value]
    manifest = config.dataset.manifest_csv; assert manifest is not None
    row = next(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
    section = config.notagen
    return (str(row.get(section.period_column) or "Classical"), str(row.get(section.composer_column) or "Unknown"), str(row.get(section.instrumentation_column) or "Keyboard"))
