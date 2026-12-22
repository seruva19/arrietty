"""Bundled CC0-1.0 synthetic audio and MIDI quickstart reference assets."""
from __future__ import annotations

from pathlib import Path

QUICKSTART_ASSETS_DIR = Path(__file__).resolve().parent
QUICKSTART_ASSET_NAMES = (
    "quickstart_loop.flac",
    "quickstart_vocal.flac",
    "quickstart_drums.flac",
    "quickstart_melody.mid",
    "quickstart_manifest.csv",
)


QUICKSTART_URI_PREFIX = "quickstart://"


def quickstart_asset_path(name: str) -> Path:
    """Return the path to a bundled CC0 quickstart reference asset."""
    if name not in QUICKSTART_ASSET_NAMES:
        raise ValueError(
            f"Unknown quickstart asset {name!r}; expected one of {', '.join(QUICKSTART_ASSET_NAMES)}."
        )
    return QUICKSTART_ASSETS_DIR / name


def resolve_quickstart_uri(value: str) -> str:
    """Resolve ``quickstart://<asset>`` or ``quickstart://assets`` URIs to installed package paths."""
    if not value.startswith(QUICKSTART_URI_PREFIX):
        return value
    name = value[len(QUICKSTART_URI_PREFIX):].strip()
    if name == "assets":
        return str(QUICKSTART_ASSETS_DIR)
    return str(quickstart_asset_path(name))


__all__ = [
    "QUICKSTART_ASSETS_DIR",
    "QUICKSTART_ASSET_NAMES",
    "QUICKSTART_URI_PREFIX",
    "quickstart_asset_path",
    "resolve_quickstart_uri",
]
