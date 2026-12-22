"""Configuration for TunesFormer.

The model writes Irish tunes in ABC, and what makes it different from every other
symbolic backend here is *how* it is conditioned: not on a sentence (Textune), not on a
metadata prefix (NotaGen), but on three counted control codes that describe the musical
*form* before a single note exists.

    S:2      two sections
    B:9      section 1 has nine bars
    E:4      section 2 resembles section 1 at level 4 of 10
    B:9      ... and also has nine bars
    L:1/8
    M:3/4
    K:D
     de |"D"

Three things about that block are not obvious and are pinned here.

**The order is positional, not keyed.** `S` comes once; then one `B` per section; and
from the second section on, an `E` precedes its `B`. So `S:n` is followed by `B`, then
`(E, B)` repeated `n-1` times. A block with the right codes in the wrong order is
still valid ABC-ish text and the model still generates - it just conditions on
something other than what the caller meant. Hence `bars` and `similarity` are lists
whose lengths are checked against `sections`.

**The ranges come from the dataset, not the architecture.** IrishMAN annotates S in
1..8, B in 1..32 and E in 0..10. Outside those the codes are simply unseen strings.

**The last line is a lead-in, and it is not a control code.** Upstream's prompt ends
with an incomplete bar - ` de |"D"` - whose complete bars become input patches while
the dangling `"D"` is fed to the character decoder as a partial token sequence. That is
how generation continues *mid-bar*. See `arrietty.training.tunesformer` for the
mechanism; here it is just a string.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("tunesformer-base",)

# Architecture, from upstream's `config.py`. These are baked into the released weights:
# the patch embedding is a Linear over PATCH_SIZE * 128 one-hot characters, so neither
# number can be changed without retraining.
PATCH_LENGTH = 128
PATCH_SIZE = 32
# The character vocabulary is `ord(c)` straight into a 128-way one-hot. Anything above
# 127 indexes out of range, which is why the contract is ASCII - see `normalise_abc`.
CHAR_VOCAB_SIZE = 128

# The control-code ranges IrishMAN was annotated with.
SECTION_RANGE = (1, 8)
BAR_RANGE = (1, 32)
SIMILARITY_RANGE = (0, 10)


def _ints(value: Any) -> list[int]:
    """Accept a list, or the comma-separated string a text field in the UI produces."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [int(part) for part in value.replace(" ", "").split(",") if part]
    if isinstance(value, int):
        return [value]
    return [int(part) for part in value]


@dataclass(slots=True)
class TunesFormerConfig:
    abc_column: str = "abc"
    control_column: str = "control_code"

    # --- the control block ---
    sections: int = 2
    bars: list[int] = field(default_factory=lambda: [9, 9])
    similarity: list[int] = field(default_factory=lambda: [4])

    # --- the ABC header the model expects to be given ---
    note_length: str = "1/8"
    meter: str = "3/4"
    key: str = "D"

    # An incomplete first bar to continue from. Empty starts the tune from nothing.
    lead_in: str = ""

    # --- sampling, upstream's defaults ---
    max_patch: int = 128
    top_p: float = 0.8
    top_k: int = 8
    temperature: float = 1.2
    tunes: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "TunesFormerConfig":
        data = payload or {}
        return cls(
            abc_column=str(data.get("abc_column", "abc")),
            control_column=str(data.get("control_column", "control_code")),
            sections=int(data.get("sections", 2)),
            bars=_ints(data.get("bars", [9, 9])),
            similarity=_ints(data.get("similarity", [4])),
            note_length=str(data.get("note_length", "1/8")),
            meter=str(data.get("meter", "3/4")),
            key=str(data.get("key", "D")),
            lead_in=str(data.get("lead_in", "")),
            max_patch=int(data.get("max_patch", 128)),
            top_p=float(data.get("top_p", 0.8)),
            top_k=int(data.get("top_k", 8)),
            temperature=float(data.get("temperature", 1.2)),
            tunes=int(data.get("tunes", 1)),
        )

    def control_code(self) -> str:
        """The control block, in upstream's positional order.

        `S:n`, then `B` for the first section, then `E` and `B` for each section after
        it. Returns the lines without a trailing newline.
        """
        lines = [f"S:{self.sections}", f"B:{self.bars[0]}"]
        for index in range(1, self.sections):
            lines.append(f"E:{self.similarity[index - 1]}")
            lines.append(f"B:{self.bars[index]}")
        return "\n".join(lines)

    def build_prompt(self) -> str:
        """The complete conditioning text: control block, ABC header, then the lead-in.

        Upstream's `prompt.txt` ends `K:D` + newline + ` de |"D"` with nothing after the
        lead-in, because whatever follows the last complete bar is handed to the
        character decoder as an unfinished patch. A newline there would close the bar
        and change what the model continues.
        """
        header = f"L:{self.note_length}\nM:{self.meter}\nK:{self.key}"
        return f"{self.control_code()}\n{header}\n{self.lead_in}"


def validate_tunesformer_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("TunesFormer training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported TunesFormer variant; expected one of {', '.join(VARIANTS)}"
        )
    section = getattr(config, "tunesformer")

    low, high = SECTION_RANGE
    if not low <= section.sections <= high:
        raise ConfigError(
            f"tunesformer.sections must be in [{low}, {high}] - the range IrishMAN was "
            f"annotated with"
        )
    if len(section.bars) != section.sections:
        raise ConfigError(
            f"tunesformer.bars needs one entry per section: got {len(section.bars)} for "
            f"{section.sections} section(s). The control block carries a B: per section."
        )
    if len(section.similarity) != max(0, section.sections - 1):
        raise ConfigError(
            f"tunesformer.similarity needs one entry per section after the first: got "
            f"{len(section.similarity)} for {section.sections} section(s). E: describes "
            f"a section's resemblance to an earlier one, so the first has none."
        )
    low, high = BAR_RANGE
    for count in section.bars:
        if not low <= count <= high:
            raise ConfigError(f"tunesformer.bars entries must be in [{low}, {high}]")
    low, high = SIMILARITY_RANGE
    for level in section.similarity:
        if not low <= level <= high:
            raise ConfigError(
                f"tunesformer.similarity entries must be in [{low}, {high}] - the edit "
                f"distance is discretised into 11 levels"
            )

    if not section.key.strip():
        raise ConfigError(
            "tunesformer.key is required: the model was trained on bodies that always "
            "follow a K: line, and without one the first generated patch has to invent it"
        )
    if config.trainer.batch_size != 1:
        raise ConfigError(
            "TunesFormer requires trainer.batch_size: 1. The forward pass reshapes to "
            "(patches, PATCH_SIZE) and then squeezes the batch dimension away, so "
            "anything larger is a shape error after the first step. Raise "
            "trainer.gradient_accumulation instead - upstream did the same thing by "
            "setting batch_size to the GPU count and letting DataParallel split it."
        )
    if not 0 < section.max_patch <= PATCH_LENGTH:
        raise ConfigError(
            f"tunesformer.max_patch must be in (0, {PATCH_LENGTH}] - the patch-level "
            f"decoder has {PATCH_LENGTH} positions"
        )
    if not 0 < section.top_p <= 1:
        raise ConfigError("tunesformer.top_p must be in (0, 1]")
    if section.top_k < 0:
        raise ConfigError("tunesformer.top_k must not be negative (0 disables it)")
    if section.temperature <= 0:
        raise ConfigError("tunesformer.temperature must be positive")
    if section.tunes <= 0:
        raise ConfigError("tunesformer.tunes must be positive")
