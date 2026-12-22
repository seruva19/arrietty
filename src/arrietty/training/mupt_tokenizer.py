"""MuPT ABC preparation and restricted tokenizer loading.

The checkpoint vocabulary represents newlines as ``<n>`` and spaces as ``<pad>``.
Input preparation applies that representation and decoding reverses it. ``<pad>`` is
also vocabulary token 0, so batch padding uses the tokenizer's end token to avoid
decoding padding positions as spaces.

MuPT supplies a custom tokenizer class. Loading is local-only and requires both the
pinned Python-file digest and an ``auto_map`` target inside that reviewed module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

NEWLINE_TOKEN = "<n>"
SPACE_TOKEN = "<pad>"
TOKENIZER_CODE_SHA256 = "463c2ef33535476ab1dbce525c9b69e611425f1c33b36007c35245d956da44d3"


def prepare(text: str) -> str:
    """Rewrite ABC into the form MuPT was trained on."""
    return text.replace("\n", NEWLINE_TOKEN).replace(" ", SPACE_TOKEN)


def restore(text: str) -> str:
    """Invert `prepare`."""
    return text.replace(NEWLINE_TOKEN, "\n").replace(SPACE_TOKEN, " ")


class MuptTokenizer:
    """The released tokenizer, with the documented input preparation applied."""

    def __init__(self, base: Any):
        if not callable(base):
            raise ValueError("MuPT tokenizer must be callable; checkpoint layout changed")
        self._base = base
        self.unk_token_id = int(getattr(base, "unk_token_id", 1) or 1)
        # `<pad>` doubles as the space token, so it must never also be used to fill a
        # batch: padded positions would decode as spaces. Batches pad with `<eos>`.
        self.space_token_id = int(getattr(base, "pad_token_id", 0) or 0)
        eos = getattr(base, "eos_token_id", None)
        self.pad_token_id = int(eos) if eos is not None else self.unk_token_id
        self.eos_token_id = eos

    @property
    def vocab_size(self) -> int:
        return int(self._base.vocab_size)

    def encode(self, text: str, *, already_prepared: bool = False) -> list[int]:
        prepared = text if already_prepared else prepare(text)
        if not prepared:
            return []
        return list(self._base(prepared, add_special_tokens=False)["input_ids"])

    def decode(self, ids: list[int], *, restore_text: bool = True) -> str:
        decoded = self._base.decode(list(ids))
        return restore(decoded) if restore_text else decoded

    def unknown_count(self, ids: list[int]) -> int:
        return sum(1 for index in ids if int(index) == self.unk_token_id)


def load_tokenizer(model_dir: str) -> MuptTokenizer:
    from transformers import AutoTokenizer

    directory = Path(model_dir)
    code = directory / "tokenization_mupt.py"
    if not code.is_file() or hashlib.sha256(code.read_bytes()).hexdigest() != TOKENIZER_CODE_SHA256:
        raise ValueError("MuPT tokenizer code is missing or differs from the pinned release")
    tokenizer_config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    targets = tokenizer_config.get("auto_map", {}).get("AutoTokenizer", [])
    targets = targets if isinstance(targets, list) else [targets]
    if not targets or any(target and not str(target).startswith("tokenization_mupt.") for target in targets):
        raise ValueError("MuPT tokenizer auto_map does not reference only the reviewed tokenizer module")
    return MuptTokenizer(AutoTokenizer.from_pretrained(
        str(directory), trust_remote_code=True, local_files_only=True,
    ))
