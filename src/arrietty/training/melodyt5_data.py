"""MelodyT5's corpus: score-to-score pairs, patched at 64 slots.

The tokeniser is the shared one in `arrietty.training.bar_patching`, with two
parameters changed from TunesFormer's: 64-slot patches rather than 32, and **any** `%%`
line treated as a field rather than only `%%score`. That second change is what makes the
task marker work - `%%harmonization` gets a patch of its own instead of being folded
into the first bar.

An example is a pair. The input side carries the task name as its first line; the output
side is what the model should produce. Upstream's MelodyHub jsonl stores them exactly
that way, and this reads the same shape out of a CSV.

Two things to know about the pair.

**The output side must be complete.** `split_bars` drops a trailing fragment that has no
bar line after it, so an output ending mid-bar loses its tail silently. `incomplete_tail`
reports it per row, which is the only way to find it before training.

**Padding is a mask, and the mask does the shifting.** Both sides are padded to the
longest example in the batch and carry a 1/0 mask. The model uses those masks to pair
the vector after bar *i* with the characters of bar *i+1* across a ragged batch - see
`melodyt5_model.MelodyT5.forward`. A mask that does not match its padding therefore does
not merely waste compute; it pairs the wrong bars.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.melodyt5 import PATCH_LENGTH, PATCH_SIZE, TASKS
from arrietty.training.bar_patching import PAD_TOKEN_ID, Patchilizer as _BarPatchilizer


class Patchilizer(_BarPatchilizer):
    """The shared bar patchiliser at MelodyT5's size.

    `field_prefixes=("%%",)` where TunesFormer has `("%%score",)`: MelodyT5's task
    markers and the `%%input` / `%%output` separators all start with `%%` and each needs
    a patch of its own.
    """

    def __init__(self) -> None:
        super().__init__(
            patch_size=PATCH_SIZE,
            patch_length=PATCH_LENGTH,
            field_prefixes=("%%",),
        )


def with_task(abc: str, task: str) -> str:
    """Put the task marker in front of a score, if it is not already there."""
    body = abc.strip()
    if body.startswith("%%"):
        return body
    if task not in TASKS:
        raise ConfigError(
            f"Unknown MelodyT5 task {task!r}; expected one of {', '.join(TASKS)}"
        )
    return f"%%{task}\n{body}"


def incomplete_tail(abc: str, patchilizer: Patchilizer | None = None) -> str:
    """Whatever the bar split would drop from the end, or `""`.

    `split_bars` pairs text with a following delimiter, so a body whose last characters
    have no bar line after them is not a bar and disappears. On the output side of a
    training pair that is silent data loss.
    """
    patchilizer = patchilizer or Patchilizer()
    normalised = patchilizer.decode(patchilizer.encode(abc))
    from arrietty.training.bar_patching import normalise_abc

    original = normalise_abc(abc)
    # `encode` re-flows newlines, so compare on the characters rather than the layout.
    kept = normalised.replace("\n", "")
    whole = original.replace("\n", "")
    return whole[len(kept):] if whole.startswith(kept) and len(whole) > len(kept) else ""


class MelodyT5ManifestDataset:
    """Input/output score pairs, encoded as upstream's `MelodyHubDataset` does."""

    def __init__(self, config: Any, patchilizer: Patchilizer | None = None) -> None:
        self.config = config
        self.section = config.melodyt5
        self.patchilizer = patchilizer or Patchilizer()
        self.rows = self._read(config.dataset.manifest_csv)

    def _read(self, manifest: Path) -> list[dict[str, str]]:
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"MelodyT5 manifest is empty: {manifest}")
        for column in (self.section.input_column, self.section.output_column):
            if column not in rows[0]:
                raise ConfigError(
                    f"MelodyT5 needs a score-to-score pair: expected columns "
                    f"{self.section.input_column!r} and {self.section.output_column!r} "
                    f"in {manifest}, found {', '.join(sorted(rows[0]))}"
                )
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def _side(self, index: int, column: str) -> str:
        value = (self.rows[index].get(column) or "").strip()
        if not value:
            raise ConfigError(
                f"row {index} of the MelodyT5 manifest has an empty {column!r}; every "
                f"task here is score-to-score, so both sides are required"
            )
        candidate = Path(value)
        if value.endswith(".abc") and candidate.is_file():
            value = candidate.read_text(encoding="utf-8")
        return value

    def pair(self, index: int) -> tuple[str, str]:
        """The input score with its task marker, and the target score."""
        row = self.rows[index]
        task = (row.get(self.section.task_column) or self.section.task).strip()
        return (
            with_task(self._side(index, self.section.input_column), task),
            self._side(index, self.section.output_column),
        )

    def task_of(self, index: int) -> str:
        row = self.rows[index]
        return (row.get(self.section.task_column) or self.section.task).strip()

    def __getitem__(self, index: int) -> Any:
        import torch

        source, target = self.pair(index)
        source_patch = torch.tensor(
            self.patchilizer.encode(source, add_special_patches=True), dtype=torch.long
        )
        target_patch = torch.tensor(
            self.patchilizer.encode(target, add_special_patches=True), dtype=torch.long
        )
        if int(target_patch.sum()) == 0:
            raise ConfigError(
                f"row {index} of the MelodyT5 manifest encoded its output to nothing but "
                f"padding"
            )
        return source_patch, target_patch

    def dropped_tails(self) -> list[tuple[int, str]]:
        """Rows whose output ends mid-bar, with what would be lost."""
        dropped = []
        for index in range(len(self)):
            tail = incomplete_tail(self.pair(index)[1], self.patchilizer)
            if tail:
                dropped.append((index, tail))
        return dropped

    def task_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for index in range(len(self)):
            counts[self.task_of(index)] = counts.get(self.task_of(index), 0) + 1
        return counts


def collate_melodyt5(batch: list[tuple[Any, Any]]) -> tuple[Any, Any, Any, Any]:
    """Pad both sides to the batch's longest, and build the masks that pair the bars."""
    import torch

    sources = [source for source, _target in batch]
    targets = [target for _source, target in batch]
    source_masks = [torch.ones(source.shape[0], dtype=torch.long) for source in sources]
    target_masks = [torch.ones(target.shape[0], dtype=torch.long) for target in targets]

    pad = torch.nn.utils.rnn.pad_sequence
    return (
        pad(sources, batch_first=True, padding_value=PAD_TOKEN_ID),
        pad(source_masks, batch_first=True, padding_value=0),
        pad(targets, batch_first=True, padding_value=PAD_TOKEN_ID),
        pad(target_masks, batch_first=True, padding_value=0),
    )
