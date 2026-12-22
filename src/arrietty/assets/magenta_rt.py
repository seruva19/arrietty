"""Upstream Magenta RealTime assets and licensing."""
import json
import sys
from pathlib import Path

from arrietty.configs.magenta_rt import VARIANTS

SOURCE = "https://github.com/magenta/magenta-realtime"
MRT2_REPO = "google/magenta-realtime-2"
MRT3_REPO = "google/magenta-realtime-3"
TERMS = "Apache-2.0 code and CC BY 4.0 weights. Attribute Google when redistributing weights."
SAMPLE_RATE = 48_000
CHANNELS = 2
FRAME_MS = 40
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * CHANNELS * 2
PRESET_FILE = "conditioning.json"
PRESET_KIND = "magenta_rt_caption_conditioning_v1"


def read_conditioning_preset(path: Path) -> tuple[str, str]:
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Magenta RealTime conditioning preset exceeds 1 MiB.")
    preset = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(preset, dict) or preset.get("kind") != PRESET_KIND
        or preset.get("variant") not in VARIANTS
        or not isinstance(preset.get("prompt"), str) or not preset["prompt"].strip()
    ):
        raise ValueError("Magenta RealTime conditioning preset has an incompatible format or variant.")
    return preset["variant"], preset["prompt"]


def resolve_engine(engine: str) -> str:
    if engine == "auto":
        return "mlx" if sys.platform == "darwin" else "jax"
    return engine


def model_file(home: Path, variant: str, engine: str) -> Path:
    if engine == "jax":
        return home / "checkpoints" / f"{variant}.safetensors"
    return home / "models" / variant / f"{variant}.mlxfn"
