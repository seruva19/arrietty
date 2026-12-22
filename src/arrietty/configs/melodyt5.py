"""Configuration for MelodyT5.

Seven melody tasks in one model, all of them expressed as **score to score**: ABC in,
ABC out. Generation continues a melody; harmonization adds chord symbols to one;
segmentation marks its phrase boundaries; melodization writes a melody over a given
harmony; transcription cleans up a raw transcription; variation rewrites a tune;
cataloging labels one.

The prompt is three markers and two bodies:

    %%input
    %%variation
    L:1/8
    M:6/8
    K:D
    |: AFD DFA | ... :|
    %%output
    E:8
    L:1/8
    M:6/8
    K:D
    |: B |

`%%input` opens the encoder's side, the line after it **names the task**, and `%%output`
opens the decoder's - which may be empty, a header, or a partial tune to continue. Both
markers are ordinary patches as far as the tokeniser is concerned, which is how the task
name conditions anything at all.

Two parts of the contract are pinned here.

**The output must not end mid-bar.** Upstream states it plainly and the reason is in the
tokeniser: `split_bars` drops a trailing fragment with no bar line after it, and unlike
TunesFormer - which feeds that fragment to the character decoder as a half-written
patch - MelodyT5's decoder side is encoded whole. A dangling fragment is silently
discarded, so the model continues from somewhere earlier than the caller intended.

**Harmonization and segmentation copy, and the alignment is by patch index.** For those
two tasks upstream's sampler overrides the model: output patch *n* is walked in step
with **input patch n**, and the input's character is substituted unless the output is
inside a `"` (chord symbol) or `!` (segment marker) pair. Without it the model rewrites
the melody instead of annotating it, and the result is plausible ABC that is no longer
the tune you gave it.

That index alignment has a consequence that cannot be guessed. The input side opens with
the `%%<task>` patch, so for the two sides to line up the output side needs a patch in
front of its header too - and in upstream's own published harmonization example it has
one: an `E:` control code.

    input      %%harmonization   L:1/4   M:4/4   K:B   | bars...
    output     E:5               L:1/4   M:4/4   K:B   | bars...

An output prefix that starts straight at `L:` is off by one patch for the whole piece,
which does not error: the copy simply reproduces the wrong bar each time. See
`arrietty.training.melodyt5` for the mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("melodyt5-base",)

# Architecture, from upstream's `config.py`. Baked into the released weights: the patch
# embedding is a `Linear(PATCH_SIZE * 128, n_embd)`.
PATCH_LENGTH = 256
PATCH_SIZE = 64
PATCH_NUM_LAYERS = 9
CHAR_NUM_LAYERS = 3
# `SHARE_WEIGHTS = True` upstream, and the released checkpoint was saved that way: the
# patch-level encoder and decoder are one tied GPT-2. See `melodyt5_model`.
SHARE_WEIGHTS = True

# The seven MelodyHub tasks. The name goes on the line after `%%input`, verbatim - it is
# tokenised as an ordinary patch, so a misspelling is an unseen string rather than an
# error, and the model falls back on whatever the rest of the prompt suggests.
TASKS = (
    "cataloging",
    "generation",
    "harmonization",
    "melodization",
    "segmentation",
    "transcription",
    "variation",
)

# The two tasks whose output is the input plus annotation, and which therefore copy.
# `"` delimits a chord symbol, `!` a segment marker.
COPY_TASKS = {"harmonization": '"', "segmentation": "!"}


@dataclass(slots=True)
class MelodyT5Config:
    input_column: str = "input"
    output_column: str = "output"
    task_column: str = "task"

    # --- generation ---
    task: str = "variation"
    # The score to transform. Inline ABC, or a path to a `.abc` file.
    input_abc: str = ""
    # What the decoder starts from. May be empty, a bare header, or a partial tune -
    # but it must not end mid-bar. See the module docstring.
    output_prefix: str = ""

    max_patch: int = 128
    top_p: float = 0.8
    top_k: int = 8
    # Upstream's default, and unusually hot. Left as upstream has it rather than
    # quietly normalised: the released weights were tuned with it.
    temperature: float = 2.6
    tunes: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MelodyT5Config":
        data = payload or {}
        return cls(
            input_column=str(data.get("input_column", "input")),
            output_column=str(data.get("output_column", "output")),
            task_column=str(data.get("task_column", "task")),
            task=str(data.get("task", "variation")),
            input_abc=str(data.get("input_abc", "")),
            output_prefix=str(data.get("output_prefix", "")),
            max_patch=int(data.get("max_patch", 128)),
            top_p=float(data.get("top_p", 0.8)),
            top_k=int(data.get("top_k", 8)),
            temperature=float(data.get("temperature", 2.6)),
            tunes=int(data.get("tunes", 1)),
        )

    def resolved_input(self) -> str:
        """The input score, read from disk when the setting names a file."""
        text = self.input_abc.strip()
        candidate = Path(text)
        if text.endswith(".abc") and candidate.is_file():
            return candidate.read_text(encoding="utf-8")
        return text

    def build_prompt(self) -> str:
        """Upstream's `prompt.txt`, assembled.

        `%%input`, the task name, the score, `%%output`, and whatever the decoder should
        start from. The trailing newline after the output prefix is deliberate: the
        prefix is encoded as complete bars, so it wants to be closed.
        """
        body = self.resolved_input().strip()
        prefix = self.output_prefix.strip()
        lines = [f"%%input\n%%{self.task}\n{body}\n%%output"]
        if prefix:
            lines.append(prefix)
        return "\n".join(lines) + "\n"

    def copies_its_input(self) -> bool:
        return self.task in COPY_TASKS


def validate_melodyt5_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("MelodyT5 training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported MelodyT5 variant; expected one of {', '.join(VARIANTS)}"
        )
    section = getattr(config, "melodyt5")

    if section.task not in TASKS:
        raise ConfigError(
            f"Unknown MelodyT5 task {section.task!r}. The seven MelodyHub tasks are "
            f"{', '.join(TASKS)}. The name is tokenised as ordinary text, so a "
            f"misspelling would not error - it would just condition on nothing."
        )
    if not 0 < section.max_patch <= PATCH_LENGTH:
        raise ConfigError(
            f"melodyt5.max_patch must be in (0, {PATCH_LENGTH}] - the patch-level "
            f"decoder has {PATCH_LENGTH} positions"
        )
    if not 0 < section.top_p <= 1:
        raise ConfigError("melodyt5.top_p must be in (0, 1]")
    if section.top_k < 0:
        raise ConfigError("melodyt5.top_k must not be negative (0 disables it)")
    if section.temperature <= 0:
        raise ConfigError("melodyt5.temperature must be positive")
    if section.tunes <= 0:
        raise ConfigError("melodyt5.tunes must be positive")

    if config.run_mode == "train":
        return

    if not section.resolved_input():
        raise ConfigError(
            "MelodyT5 needs a score to transform: set melodyt5.input_abc to ABC "
            "notation or to a .abc file. Every one of its tasks is score-to-score."
        )
    if section.copies_its_input():
        prefix = section.output_prefix.strip()
        if not prefix:
            raise ConfigError(
                f"the {section.task} task annotates its input rather than replacing it, "
                f"and the copy aligns output patch n with input patch n - so the output "
                f"needs a prefix. Upstream's own example starts it with an `E:` control "
                f"code followed by the input's L:/M:/K: lines."
            )
        if not prefix.startswith("E:"):
            # The input side opens with the `%%<task>` patch. Without a patch in front
            # of the output's header the two sides are off by one for the whole piece,
            # and the copy reproduces the wrong bar every time - silently.
            raise ConfigError(
                f"melodyt5.output_prefix must start with an `E:` line for the "
                f"{section.task} task: the input side opens with its `%%{section.task}` "
                f"patch, and the copy aligns the two sides by patch index, so without "
                f"one the output is off by a patch for the whole piece"
            )
