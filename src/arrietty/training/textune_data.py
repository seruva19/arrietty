"""Dataset for Textune: a description and the tune it describes.

Two text columns, because both sides of this model are text. The ABC target is tokenised
with the same RoBERTa BPE as the English prompt - the released `vocab_size` is the stock
50265 - so there is no music vocabulary anywhere in this backend.

Two details come from upstream's own inference script rather than from convention:

* **Unicode-to-ASCII normalisation on the prompt.** Upstream normalises curly
  apostrophes and accented characters so captions tokenise consistently with the
  training data (implemented with Python's stdlib `unicodedata` plus transliteration
  tables instead of GPL `unidecode`).
* **The `X:N` header is not part of the target.** Upstream prints it before the model's
  output, so the model's sequences begin at `L:`. Including it in the labels would teach
  the model to emit a tune number, which the caller then duplicates.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.textune import MAX_LENGTH


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


_ASCII_TRANS = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": ",", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
    "\u00df": "ss", "\u00e6": "ae", "\u00c6": "AE", "\u0153": "oe", "\u0152": "OE",
    "\u00f8": "o", "\u00d8": "O", "\u0142": "l", "\u0141": "L", "\u0111": "d", "\u0110": "D",
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "Yo", "Ж": "Zh",
    "З": "Z", "И": "I", "Й": "Y", "К": "K", "Л": "L", "М": "M", "Н": "N", "О": "O",
    "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U", "Ф": "F", "Х": "Kh", "Ц": "Ts",
    "Ч": "Ch", "Ш": "Sh", "Щ": "Shch", "Ъ": "", "Ы": "Y", "Ь": "", "Э": "E", "Ю": "Yu", "Я": "Ya",
    "і": "i", "І": "I", "ї": "yi", "Ї": "Yi", "є": "ye", "Є": "Ye", "ґ": "g", "Ґ": "G", "ў": "u", "Ў": "U",
})


def to_ascii(text: str) -> str:
    """Stdlib Unicode-to-ASCII transliteration (no GPL unidecode) without silent data loss."""
    import unicodedata

    normalized = unicodedata.normalize("NFKD", text.translate(_ASCII_TRANS))
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    if not ascii_text.strip() and text.strip():
        return text.strip()
    return ascii_text


def normalise_prompt(text: str) -> str:
    """What upstream feeds the tokeniser."""
    return to_ascii(text.strip())


def strip_tune_number(abc: str) -> str:
    """Drop a leading `X:` line, which the caller supplies rather than the model."""
    lines = abc.strip().splitlines()
    while lines and lines[0].strip()[:2] == "X:":
        lines.pop(0)
    return "\n".join(lines)


class TextuneManifestDataset:
    def __init__(self, config: RunConfig, tokenizer: Any):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "textune")
        self.tokenizer = tokenizer
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("Textune manifest is empty")
        for column in (self.section.text_column, self.section.abc_column):
            if column not in self.rows[0]:
                raise ConfigError(
                    f"Textune manifest has no '{column}' column; it needs a description "
                    f"and the ABC it describes. Columns are {', '.join(self.rows[0])}"
                )

    def __len__(self) -> int:
        return len(self.rows)

    def description(self, index: int) -> str:
        return normalise_prompt(str(self.rows[index][self.section.text_column] or ""))

    def abc(self, index: int) -> str:
        raw = str(self.rows[index][self.section.abc_column] or "")
        # A manifest may carry the ABC inline or as a path to a `.abc` file.
        candidate = _resolve(self.manifest, raw) if raw.endswith(".abc") else None
        if candidate is not None:
            if not candidate.is_file():
                raise ConfigError(f"Textune ABC file is missing: {candidate}")
            raw = candidate.read_text(encoding="utf-8")
        if not raw.strip():
            raise ConfigError(f"Textune row {index} has an empty tune")
        return strip_tune_number(raw)

    def __getitem__(self, index: int) -> dict[str, Any]:
        limit = min(self.section.max_length, MAX_LENGTH)
        source = self.tokenizer(
            self.description(index), truncation=True, max_length=limit,
            return_tensors="pt",
        )
        target = self.tokenizer(
            self.abc(index), truncation=True, max_length=limit, return_tensors="pt",
        )
        return {
            "input_ids": source.input_ids[0],
            "attention_mask": source.attention_mask[0],
            "labels": target.input_ids[0],
        }


def collate_textune(items: list[dict[str, Any]], *, pad_token_id: int) -> dict[str, Any]:
    """Right-pad both sides; padded label positions leave the loss."""
    import torch

    source_width = max(int(item["input_ids"].shape[0]) for item in items)
    target_width = max(int(item["labels"].shape[0]) for item in items)
    count = len(items)

    input_ids = torch.full((count, source_width), pad_token_id, dtype=torch.long)
    attention = torch.zeros((count, source_width), dtype=torch.long)
    labels = torch.full((count, target_width), -100, dtype=torch.long)
    for row, item in enumerate(items):
        length = int(item["input_ids"].shape[0])
        input_ids[row, :length] = item["input_ids"]
        attention[row, :length] = item["attention_mask"]
        target = int(item["labels"].shape[0])
        labels[row, :target] = item["labels"]
    return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}
