"""Configuration for Text2Score.

Sheet music from a **plan** - a structured, per-measure specification rather than a
sentence:

    Total Measures: 29

    Genre: classical piano

    Instruments: Cymbal, Maracas, Pan Flute, Saw Synthesizer, Timpani, Trombone, Violins

    Measure: 1
      Instruments: Violins, Saw Synthesizer
      Pitch Range: 43-66
      Note Density: Low
      Tempo: 124 BPM
      Time Signature: 4/4
      Key Signature: -1
      Chords: [0, 2, 6, 7]

    Measure: 2
      ...

Upstream writes that plan with an LLM: its `inference.py` requires an OpenAI API key and
calls GPT to turn a sentence into the block above. **Arrietty takes the plan itself as
the control.** The LLM step is upstream's convenience, not part of the model, and making
it a dependency would put a paid third-party service in the middle of a training run.
Anything that produces the format works, including writing it by hand.

Two other things are pinned here.

**The architecture is NotaGen's, at a size only the weights filename records.** The
released checkpoint is called
`weights_text2score_finetune_p_size_16_p_length_2048_p_layers_20_c_layers_6_h_size_768_...`
and those six numbers are the architecture. There is no config.json anywhere.

**The text encoder is frozen, and it is a specific one.** `answerdotai/ModernBERT-base`,
with its parameters frozen upstream and its last hidden state passed through a trainable
`LayerNorm` into the patch decoder's cross-attention. Substituting another encoder of
the same width would load and generate; it would just be conditioning on a different
embedding space than the one the decoder was trained against.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("text2score-finetune", "text2score-pretrain")

# From the weights filename, which is the only place the architecture is recorded.
PATCH_SIZE = 16
PATCH_LENGTH = 2048
PATCH_NUM_LAYERS = 20
CHAR_NUM_LAYERS = 6
HIDDEN_SIZE = 768

# The frozen text encoder. Named rather than configurable: the decoder's cross-attention
# was trained against this model's embedding space.
TEXT_ENCODER = "answerdotai/ModernBERT-base"
# Upstream truncates the plan here. A long plan is silently cut rather than refused, so
# the trainer reports how many measures survived.
MAX_PLAN_TOKENS = 4096


@dataclass(slots=True)
class Text2ScoreConfig:
    plan_column: str = "plan"
    abc_column: str = "abc"

    # --- generation ---
    # The plan to realise: the block itself, or a path to a `.txt` holding it.
    plan: str = ""

    max_patch: int = 2048
    # Upstream's defaults, and its order: top-k first, then nucleus, then temperature.
    # That is the opposite of the order its sibling models use, so it is not incidental.
    top_k: int = 9
    top_p: float = 0.9
    temperature: float = 1.2
    scores: int = 1

    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "Text2ScoreConfig":
        data = payload or {}
        soundfont = data.get("soundfont_path")
        return cls(
            plan_column=str(data.get("plan_column", "plan")),
            abc_column=str(data.get("abc_column", "abc")),
            plan=str(data.get("plan", "")),
            max_patch=int(data.get("max_patch", 2048)),
            top_k=int(data.get("top_k", 9)),
            top_p=float(data.get("top_p", 0.9)),
            temperature=float(data.get("temperature", 1.2)),
            scores=int(data.get("scores", 1)),
            soundfont_path=(base_dir / str(soundfont)).resolve() if soundfont else None,
        )

    def resolved_plan(self) -> str:
        """The plan text, read from disk when the setting names a file."""
        text = self.plan.strip()
        candidate = Path(text)
        if text.endswith(".txt") and candidate.is_file():
            return candidate.read_text(encoding="utf-8")
        return text

    def measures(self) -> int:
        """How many `Measure:` blocks the plan declares."""
        return sum(
            1 for line in self.resolved_plan().splitlines()
            if line.strip().startswith("Measure:")
        )


def validate_text2score_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Text2Score training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported Text2Score variant; expected one of {', '.join(VARIANTS)}"
        )
    section = getattr(config, "text2score")

    if not 0 < section.max_patch <= PATCH_LENGTH:
        raise ConfigError(
            f"text2score.max_patch must be in (0, {PATCH_LENGTH}] - the patch-level "
            f"decoder has {PATCH_LENGTH} positions"
        )
    if section.top_k < 0:
        raise ConfigError("text2score.top_k must not be negative (0 disables it)")
    if not 0 < section.top_p <= 1:
        raise ConfigError("text2score.top_p must be in (0, 1]")
    if section.temperature <= 0:
        raise ConfigError("text2score.temperature must be positive")
    if section.scores <= 0:
        raise ConfigError("text2score.scores must be positive")
    if section.soundfont_path is not None and not Path(section.soundfont_path).is_file():
        raise ConfigError(f"Soundfont does not exist: {section.soundfont_path}")

    if config.run_mode == "train":
        return

    plan = section.resolved_plan()
    if not plan:
        raise ConfigError(
            "Text2Score needs a plan: set text2score.plan to the plan block, or to a "
            ".txt file holding it. Upstream generates one from a sentence with an LLM; "
            "Arrietty takes the plan itself so no external service is in the loop."
        )
    if "Measure:" not in plan:
        raise ConfigError(
            "the Text2Score plan has no `Measure:` blocks. The model conditions on a "
            "per-measure specification - instruments, pitch range, note density, tempo, "
            "time signature, key signature and chords - not on prose."
        )
