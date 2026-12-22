"""The theme label, and the dataset that produces it.

One line in upstream's `preprocessREMI` decides what this model is:

    for i in range(1, len(theme_binary_msk)):
        theme_binary_msk[i] = theme_binary_msk[i-1] * theme_binary_msk[i] + theme_binary_msk[i]

It is called `theme_binary_msk`, and after that line **it is not binary**. Inside a
theme region the value counts up - 1, 2, 3, ... - and outside it is 0. That running
count is `tgt_label`, which drives the theme-aligned positional encoding and the
attention gate. A boolean mask has the same shape, the same dtype, passes every
assertion in the file, and silently removes the alignment the paper is about.

`theme_label` below computes it directly, so inference has it too - upstream recomputes
it inline in its generation loop, which is why the two can drift. This implementation
matches the vendored `preprocessREMI` behavior on annotated MIDI.

Two more things this module has to carry.

**A training MIDI is a POP909 file with a fourth track.** `midi2REMI` asserts there is
exactly one instrument named `theme info track`, whose notes mark where the theme
recurs, alongside `MELODY`, `BRIDGE` and `PIANO`. A plain MIDI fails on an `assert` with
no message. An *inference* theme is a different thing: encoded with
`theme_annotations=False`, it needs none of that structure.

**The source sequence is the first theme region only.** `preprocessREMI` slices `src`
from the first `Theme_Start` to the first `Theme_End`. Later recurrences are in the
target, not the condition - the model is meant to reproduce them, which is why
evaluating on a piece whose theme appears once tells you nothing.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError

PAD_TOKEN_ID = 0


def theme_label(vocab: Any, sequence: list[int]) -> list[int]:
    """The running theme count, 0 outside a theme and 1, 2, 3, ... inside one.

    Equivalent to the two loops in `preprocessREMI`, written out so that the meaning is
    visible: `Theme_Start` opens a region (and is itself inside it), `Theme_End` closes
    it (and is itself outside).
    """
    labels: list[int] = []
    inside = False
    for token in sequence:
        name = vocab.id2token[token]
        if name == "Theme_Start":
            inside = True
        elif name == "Theme_End":
            inside = False
        labels.append(1 if inside else 0)

    for index in range(1, len(labels)):
        if labels[index]:
            labels[index] = labels[index - 1] + 1
    return labels


def encode_theme(vocab: Any, theme_midi: Path) -> list[int]:
    """A theme MIDI to the source sequence the encoder reads.

    Three steps, all of them upstream's and none of them obvious:

    1. encoded with `theme_annotations=False`, so no `theme info track` is required;
    2. wrapped in `Theme_Start` / `Theme_End` by hand, because the encoding produced
       none;
    3. stripped of any `Tempo` token. Upstream calls those "error tempo": the tempo
       belongs to the piece being written, not to the fragment being quoted, and the
       tempo the piece uses is supplied separately.
    """
    if not Path(theme_midi).is_file():
        raise ConfigError(f"Theme MIDI does not exist: {theme_midi}")
    encoded = vocab.midi2REMI(str(theme_midi), theme_annotations=False)
    encoded = [
        token for token in encoded if not vocab.id2token[token].startswith("Tempo")
    ]
    if not encoded:
        raise ConfigError(
            f"{Path(theme_midi).name} encoded to nothing. The theme is read from the "
            f"first instrument track, so a file whose melody is not track 0 produces an "
            f"empty condition."
        )
    return (
        [vocab.token2id["Theme_Start"]] + encoded + [vocab.token2id["Theme_End"]]
    )


def nearest_tempo_token(vocab: Any, tempo: int) -> int:
    """The tempo token closest to a bpm. The bins are 17..196 in steps of 3."""
    import numpy as np

    bins = vocab._tempo_bins
    chosen = bins[int(np.argmin(abs(tempo - bins)))]
    return vocab.token2id[f"Tempo_{chosen}"]


class ThemeTransformerManifestDataset:
    """Theme-annotated MIDI files, sliced the way the released model was trained.

    Each file yields one source (its first theme region) and one target window per
    `Theme_Start` in the piece, cut to `max_length + 1` tokens. Upstream reaches the
    same slicing through `preprocessREMI(..., always_include=True)`, whose
    `always_include` argument has no effect because `strict` defaults to `True` and
    takes the other branch - so this calls it with `strict=True` explicitly.
    """

    def __init__(self, config: Any, vocab: Any) -> None:
        self.config = config
        self.section = config.themetransformer
        self.vocab = vocab
        self.examples = self._build(config.dataset.manifest_csv)
        # Upstream pads every batch to the longest sequence in the whole dataset rather
        # than per batch, and the model's assertions depend on that. Computed once.
        self.max_src = max(len(example["src"]) for example in self.examples)
        self.max_tgt = min(
            self.section.max_length,
            max(len(example["tgt"]) for example in self.examples),
        ) + 1

    def _paths(self, manifest: Path) -> list[Path]:
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"Theme Transformer manifest is empty: {manifest}")
        column = self.section.midi_column
        if column not in rows[0]:
            raise ConfigError(
                f"Theme Transformer needs a column of MIDI paths: expected {column!r} "
                f"in {manifest}, found {', '.join(sorted(rows[0]))}"
            )
        paths = [Path(str(row[column])) for row in rows if str(row.get(column) or "").strip()]
        if not paths:
            raise ConfigError(f"No MIDI paths in {manifest}")
        return paths

    def _build(self, manifest: Path) -> list[dict[str, list[int]]]:
        examples: list[dict[str, list[int]]] = []
        for path in self._paths(manifest):
            if not path.is_file():
                raise ConfigError(f"Theme Transformer corpus file is missing: {path}")
            try:
                sequence = self.vocab.midi2REMI(str(path))
            except AssertionError as error:
                raise ConfigError(
                    f"{path.name} is not theme-annotated. Training needs POP909 "
                    f"structure: tracks named MELODY, BRIDGE and PIANO, plus exactly "
                    f"one named 'theme info track' whose notes mark the theme regions. "
                    f"Upstream asserts this with no message."
                ) from error
            try:
                sliced = self.vocab.preprocessREMI(
                    sequence, max_seq_len=self.section.max_length, strict=True
                )
            except ValueError as error:
                raise ConfigError(
                    f"{path.name} has no theme region: `preprocessREMI` looks for the "
                    f"first Theme_Start and Theme_End and there is none."
                ) from error

            source = sliced["src"]
            source_label = theme_label(self.vocab, source)
            for target in sliced["tgt_segments"]:
                examples.append(
                    {
                        "src": list(source),
                        "src_label": list(source_label),
                        "tgt": list(target),
                        "tgt_label": theme_label(self.vocab, target),
                    }
                )
        if not examples:
            raise ConfigError(
                "The Theme Transformer corpus produced no training windows. Each file "
                "contributes one window per Theme_Start, so a piece whose theme is "
                "annotated once and near the end can contribute none."
            )
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Any:
        import torch

        example = self.examples[index]
        source, source_label = example["src"], example["src_label"]
        target, target_label = example["tgt"][: self.max_tgt], example["tgt_label"][: self.max_tgt]

        source_pad = self.max_src - len(source)
        target_pad = self.max_tgt - len(target)
        entry = {
            # The masks are `True` where a position is padding, which is what
            # `nn.MultiheadAttention` means by `key_padding_mask`. Upstream builds them
            # as 0/1 integers and casts with `.bool()` in the training loop; built as
            # bool here so there is one representation rather than two.
            "src": source + [PAD_TOKEN_ID] * source_pad,
            "src_msk": [False] * len(source) + [True] * source_pad,
            "src_label": source_label + [0] * source_pad,
            "tgt": target + [PAD_TOKEN_ID] * target_pad,
            "tgt_msk": [False] * len(target) + [True] * target_pad,
            "tgt_label": target_label + [0] * target_pad,
        }
        return {
            key: torch.tensor(
                value, dtype=torch.bool if key.endswith("_msk") else torch.long
            )
            for key, value in entry.items()
        }

    def theme_coverage(self) -> float:
        """The fraction of target tokens that sit inside a theme region.

        The one number that says whether the corpus can teach this model anything: if
        it is near zero the theme never recurs, the gate has nothing to gate, and the
        loss will still fall.
        """
        inside = sum(
            sum(1 for value in example["tgt_label"] if value) for example in self.examples
        )
        total = sum(len(example["tgt_label"]) for example in self.examples)
        return inside / total if total else 0.0
