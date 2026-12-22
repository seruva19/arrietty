"""Configuration for M2UGen (MuMu-LLaMA, Tencent ARC / NUS, 2023): instruction text to a reply and a piece of music.

LLaMA-2 7B reads an instruction in the Alpaca layout and writes a reply. When the reply contains the eight `[AUD0]`..`[AUD7]`
tokens, the reply text is the prompt MusicGen-medium renders. The release also carries MERT, ViT and ViViT encoders for
music, image and video input, but their only path into the LLM is scaled by attention gates that are exactly zero in the
checkpoint (all 1,024 values), so this backend reads text only.

Implementation details (see vendor/M2UGen/UPSTREAM_NOTICE.md):

* The release checkpoint matches the demo Space's `llama/m2ugen.py`, not the GitHub repository's later `mumu_llama.py`
  (whose MERT / ViViT pooling adds an RNN the checkpoint has no weights for).
* A training row is `format_prompt(instruction)` followed by the reply, tokenised with BOS and no EOS; the loss covers the
  reply. A row with a music caption ends its reply with ` [AUD0]..[AUD7]` and adds upstream's MSE between the output
  projector and 10x MusicGen's T5 encoding of the caption.
* Generation follows the demo: temperature 0.4, top-p 0.8, at most 200 new tokens, MusicGen at guidance 3.5.
* The default follows upstream's "Generate a music ..." instruction form. A reply must contain
  `[AUD0]`..`[AUD7]`; otherwise there is no MusicGen prompt and generation fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("m2ugen-musicgen-medium",)
MAX_WORDS = 1024  # ModelArgs.max_seq_len
DEFAULT_INSTRUCTION = "Generate a music of a slow, calm solo piano piece."


@dataclass(slots=True)
class M2UGenConfig:
    instruction_column: str = "instruction"
    response_column: str = "response"
    caption_column: str = "music_caption"
    max_words: int = 512

    # --- generation (the demo Space's defaults) ---
    instruction: str = DEFAULT_INSTRUCTION
    temperature: float = 0.4
    top_p: float = 0.8
    max_gen_len: int = 200
    audio_seconds: float = 10.0
    guidance_scale: float = 3.5

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "M2UGenConfig":
        data = payload or {}
        text = lambda name, default: str(data.get(name, default) or default)  # noqa: E731
        return cls(
            instruction_column=text("instruction_column", "instruction"),
            response_column=text("response_column", "response"),
            caption_column=str(data.get("caption_column", "music_caption") or ""),
            max_words=int(data.get("max_words", 512)),
            instruction=str(data.get("instruction", DEFAULT_INSTRUCTION) or ""),
            temperature=float(data.get("temperature", 0.4)),
            top_p=float(data.get("top_p", 0.8)),
            max_gen_len=int(data.get("max_gen_len", 200)),
            audio_seconds=float(data.get("audio_seconds", 10.0)),
            guidance_scale=float(data.get("guidance_scale", 3.5)),
        )


def validate_m2ugen_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported M2UGen variant; expected one of {', '.join(VARIANTS)}")
    section = config.m2ugen
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("M2UGen training requires dataset.manifest_csv (instruction and response per row, optionally a music caption)")
    if not 32 <= section.max_words <= MAX_WORDS:
        raise ConfigError(f"m2ugen.max_words must be within [32, {MAX_WORDS}]")
    if not 0.0 <= section.temperature <= 2.0 or not 0.0 < section.top_p <= 1.0:
        raise ConfigError("m2ugen.temperature must be within [0, 2] and top_p within (0, 1]")
    if not 16 <= section.max_gen_len <= 768:
        raise ConfigError("m2ugen.max_gen_len must be within [16, 768]")
    if not 1.0 <= section.audio_seconds <= 30.0:
        raise ConfigError("m2ugen.audio_seconds must be within [1, 30] (MusicGen writes 50 frames a second, trained on 30 s)")
    if not 1.0 <= section.guidance_scale <= 10.0:
        raise ConfigError("m2ugen.guidance_scale must be within [1, 10]")
    if config.run_mode == "generate" and not section.instruction.strip():
        raise ConfigError("M2UGen generation needs m2ugen.instruction")
