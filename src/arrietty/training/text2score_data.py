"""Text2Score's corpus: a plan and the score that realises it.

Each row is a pair. The plan is the structured per-measure block the model conditions
on; the score is interleaved ABC in NotaGen's dialect, patched at 16 characters by the
vendored patchiliser.

Three things are reported rather than assumed, because each is silent when wrong.

**A plan longer than 4096 tokens is truncated.** Upstream passes `truncation=True` and
says nothing. The tail of a plan is its last measures, so a cut plan conditions the
opening of a piece correctly and then stops describing it.

**A score that is not NotaGen-dialect ABC patchilises to nothing.** `split_bars` is
built around `V:` voice markers and bar delimiters; a plain single-voice tune produces a
handful of patches and trains on almost nothing. `patch_count` makes that visible per
row.

**Plans and scores can disagree about length.** A plan declaring 29 measures paired with
a four-bar tune is a valid row that teaches the model to ignore the count. `measure_gap`
reports the difference.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError


def plan_measures(plan: str) -> int:
    return sum(1 for line in plan.splitlines() if line.strip().startswith("Measure:"))


def score_bars(abc: str, patchilizer: Any) -> int:
    """How many bars the patchiliser finds - the score's own idea of its length."""
    lines = abc.splitlines()
    body = next(
        (index for index, line in enumerate(lines) if line.startswith("[V:") or line.startswith("V:")),
        None,
    )
    if body is None:
        return 0
    return len(patchilizer.split_bars([line + "\n" for line in lines[body:]]))


class Text2ScoreManifestDataset:
    """Plan/score pairs, encoded with the vendored NotaGen patchiliser."""

    def __init__(self, config: Any, patchilizer: Any, plan_encoder: Any) -> None:
        self.config = config
        self.section = config.text2score
        self.patchilizer = patchilizer
        self.plan_encoder = plan_encoder
        self.rows = self._read(config.dataset.manifest_csv)
        self.truncated_plans: list[int] = []

    def _read(self, manifest: Path) -> list[dict[str, str]]:
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"Text2Score manifest is empty: {manifest}")
        for column in (self.section.plan_column, self.section.abc_column):
            if column not in rows[0]:
                raise ConfigError(
                    f"Text2Score needs a plan and the score that realises it: expected "
                    f"columns {self.section.plan_column!r} and "
                    f"{self.section.abc_column!r} in {manifest}, found "
                    f"{', '.join(sorted(rows[0]))}"
                )
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def _side(self, index: int, column: str, suffix: str) -> str:
        value = (self.rows[index].get(column) or "").strip()
        if not value:
            raise ConfigError(
                f"row {index} of the Text2Score manifest has an empty {column!r}"
            )
        candidate = Path(value)
        if value.endswith(suffix) and candidate.is_file():
            value = candidate.read_text(encoding="utf-8")
        return value

    def pair(self, index: int) -> tuple[str, str]:
        return (
            self._side(index, self.section.plan_column, ".txt"),
            self._side(index, self.section.abc_column, ".abc"),
        )

    def __getitem__(self, index: int) -> Any:
        import torch

        plan, abc = self.pair(index)
        encoded_plan, truncated = self.plan_encoder.encode(plan)
        if truncated and index not in self.truncated_plans:
            self.truncated_plans.append(index)

        patches = self.patchilizer.encode_train(abc)
        if not patches:
            raise ConfigError(
                f"row {index} of the Text2Score manifest patchilised to nothing. The "
                f"score has to be interleaved ABC in NotaGen's dialect - with `V:` voice "
                f"markers - not a plain single-voice tune."
            )
        # Keep patches two-dimensional, `[patches, 16]`, with one mask entry per patch.
        tensor = torch.tensor(patches, dtype=torch.long)
        return tensor, encoded_plan, torch.ones(tensor.shape[0], dtype=torch.long)

    def patch_count(self, index: int) -> int:
        return len(self.patchilizer.encode_train(self.pair(index)[1]))

    def measure_gap(self, index: int) -> int:
        """Measures the plan declares, minus bars the score contains."""
        plan, abc = self.pair(index)
        return plan_measures(plan) - score_bars(abc, self.patchilizer)

    def report(self) -> dict[str, Any]:
        """The numbers worth printing before a run rather than after it."""
        gaps = [self.measure_gap(index) for index in range(len(self))]
        self.truncated_plans = [
            index for index in range(len(self))
            if self.plan_encoder.is_truncated(self._side(index, self.section.plan_column, ".txt"))
        ]
        return {
            "pairs": len(self),
            "median_patches": sorted(self.patch_count(i) for i in range(len(self)))[len(self) // 2],
            "plans_truncated": len(self.truncated_plans),
            "largest_measure_gap": max((abs(gap) for gap in gaps), default=0),
        }


def collate_text2score(batch: list[tuple[Any, Any, Any]]) -> tuple[Any, Any, Any]:
    """Pad the patches, the plan and the mask, each to the batch's longest."""
    import torch

    patches, plans, masks = zip(*batch)
    pad = torch.nn.utils.rnn.pad_sequence
    return (
        pad(list(patches), batch_first=True, padding_value=0),
        pad(list(plans), batch_first=True, padding_value=0),
        pad(list(masks), batch_first=True, padding_value=0),
    )
