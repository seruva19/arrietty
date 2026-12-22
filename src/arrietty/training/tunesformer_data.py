"""TunesFormer's corpus: the shared bar patching, plus this model's control codes.

The tokeniser itself lives in `arrietty.training.bar_patching`, because MelodyT5 - same
author, same representation - uses the same code with two parameters changed, and a copy
per backend would let them drift silently. What is specific to TunesFormer is here: the
32-slot patch, the `S:`/`B:`/`E:` control codes, and the annotation that derives them.

Read the `bar_patching` docstring first. The four properties that matter are there: the
128-wide character one-hot, the patch that includes its own bos and eos (so a bar longer
than 30 characters loses its tail), header lines occupying whole patches, and the
trailing fragment `split_bars` drops - which is what makes mid-bar prompting work.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.tunesformer import PATCH_LENGTH, PATCH_SIZE
from arrietty.training.bar_patching import (  # noqa: F401 - re-exported
    BOS_TOKEN_ID,
    DELIMITERS,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    assert_ascii,
    normalise_abc,
)
from arrietty.training.bar_patching import Patchilizer as _BarPatchilizer

# The non-ABC codes TunesFormer prepends. They look like ABC header fields and are
# tokenised as such, but no ABC parser accepts them.
CONTROL_PREFIXES = ("S:", "B:", "E:")


class Patchilizer(_BarPatchilizer):
    """The shared bar patchiliser at TunesFormer's size.

    `%%score` is the only non-header line upstream gives a patch of its own; MelodyT5
    widens that to any `%%` line, which is why the prefix is an argument.
    """

    def __init__(self) -> None:
        super().__init__(
            patch_size=PATCH_SIZE,
            patch_length=PATCH_LENGTH,
            field_prefixes=("%%score",),
        )


def strip_tune_number(abc: str) -> str:
    """Drop leading `X:` lines.

    Upstream's dataset builder keeps `control code + abc.split(chr(10))[1:]`, i.e. it
    throws away the first line - the `X:` index - so the model never sees one and the
    caller prints its own. Training on `X:` would teach the model to emit a tune number
    that the caller then prints a second time.
    """
    lines = abc.split("\n")
    while lines and (not lines[0].strip() or lines[0].startswith("X:")):
        lines.pop(0)
    return "\n".join(lines)


def strip_control_codes(abc: str) -> str:
    """Remove `S:`/`B:`/`E:` lines so what is left is ABC a parser will accept."""
    return "\n".join(
        line for line in abc.split("\n") if not line.startswith(CONTROL_PREFIXES)
    )


class TunesFormerManifestDataset:
    """Control block plus body, exactly as upstream assembles a training example.

    The manifest has two columns: the control code block and the ABC it describes. The
    control column may be left empty, in which case it is derived from the tune with
    `derive_control_code` - which is what the IrishMAN annotation does, and having it
    here means a corpus of bare ABC can be trained on without a separate pass.
    """

    def __init__(self, config: Any, patchilizer: Patchilizer | None = None) -> None:
        self.config = config
        self.section = config.tunesformer
        self.patchilizer = patchilizer or Patchilizer()
        manifest = Path(config.dataset.manifest_csv)
        self.manifest_dir = manifest.resolve().parent
        self.rows = self._read(manifest)

    def _read(self, manifest: Path) -> list[dict[str, str]]:
        with Path(manifest).open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ConfigError(f"TunesFormer manifest is empty: {manifest}")
        if self.section.abc_column not in rows[0]:
            raise ConfigError(
                f"TunesFormer needs a column of ABC notation: expected "
                f"{self.section.abc_column!r} in {manifest}, found "
                f"{', '.join(sorted(rows[0]))}"
            )
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def text(self, index: int) -> str:
        """The full training text: control block, newline, then the tune without `X:`."""
        row = self.rows[index]
        abc = (row.get(self.section.abc_column) or "").strip()
        if not abc:
            raise ConfigError(f"row {index} of the TunesFormer manifest has an empty tune")
        if abc.endswith(".abc"):
            candidate = Path(abc)
            if not candidate.is_absolute():
                candidate = self.manifest_dir / candidate
            if not candidate.is_file():
                raise ConfigError(
                    f"row {index} of the TunesFormer manifest references a missing "
                    f"ABC file: {candidate}"
                )
            abc = candidate.read_text(encoding="utf-8")
        abc = strip_tune_number(abc)

        control = (row.get(self.section.control_column) or "").strip()
        if not control:
            control = derive_control_code(abc, self.patchilizer)
        return f"{control}\n{abc}"

    def __getitem__(self, index: int) -> Any:
        import torch

        patches = self.patchilizer.encode(self.text(index), add_special_patches=True)
        tensor = torch.tensor(patches, dtype=torch.long)
        if int(tensor.sum()) == 0:
            raise ConfigError(
                f"row {index} of the TunesFormer manifest encoded to nothing but padding"
            )
        return tensor


def derive_control_code(abc: str, patchilizer: Patchilizer | None = None) -> str:
    """Annotate a tune with `S`/`B`/`E`, the way IrishMAN was annotated.

    Sections are counted on the boundary symbols; bars on `|` within each section; and
    `E` is the edit-distance similarity of a section to the one before it, discretised
    into eleven levels:

        eds(c, p) = 1 - lev(c, p) / max(|c|, |p|)

    Clamped to the ranges the released model saw, because a control code outside them is
    an unseen string rather than an out-of-range value - it would not error, it would
    just condition on nothing.
    """
    from arrietty.configs.tunesformer import BAR_RANGE, SECTION_RANGE, SIMILARITY_RANGE

    patchilizer = patchilizer or Patchilizer()
    body = "\n".join(
        line
        for line in strip_control_codes(strip_tune_number(abc)).split("\n")
        if not (len(line) > 1 and line[0].isalpha() and line[1] == ":")
    )

    boundaries = ("[|", "||", "|]", "|:", "::", ":|")
    sections = [part for part in re.split("|".join(map(re.escape, boundaries)), body) if part.strip()]
    if not sections:
        sections = [body]
    sections = sections[: SECTION_RANGE[1]]

    lines = [f"S:{max(SECTION_RANGE[0], min(len(sections), SECTION_RANGE[1]))}"]
    for index, section in enumerate(sections):
        if index:
            lines.append(f"E:{_similarity(sections[index - 1], section)}")
        count = section.count("|") + 1
        lines.append(f"B:{max(BAR_RANGE[0], min(count, BAR_RANGE[1]))}")
    assert SIMILARITY_RANGE == (0, 10)
    return "\n".join(lines)


def _similarity(previous: str, current: str) -> int:
    distance = _levenshtein(previous, current)
    longest = max(len(previous), len(current)) or 1
    return max(0, min(10, round((1 - distance / longest) * 10)))


def _levenshtein(left: str, right: str) -> int:
    if not left:
        return len(right)
    previous = list(range(len(right) + 1))
    for index, character in enumerate(left, start=1):
        current = [index]
        for position, other in enumerate(right, start=1):
            current.append(
                min(
                    previous[position] + 1,
                    current[position - 1] + 1,
                    previous[position - 1] + (character != other),
                )
            )
        previous = current
    return previous[-1]


def collate_tunesformer(batch: list[Any]) -> Any:
    """Flatten each example to one long vector of characters and pad the batch.

    Upstream reshapes `(patches, PATCH_SIZE)` to a flat vector before padding, and the
    model reshapes it back. Padding with `PAD_TOKEN_ID` is what makes the padded tail
    become a patch of zeros, which the character decoder then masks out via `-100`.
    """
    import torch

    flattened = [example.reshape(-1) for example in batch]
    return torch.nn.utils.rnn.pad_sequence(
        flattened, batch_first=True, padding_value=PAD_TOKEN_ID
    )
