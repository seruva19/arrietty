"""Parse MusiConGen chord labels without tensor or model dependencies."""

from __future__ import annotations

import re

from arrietty.config_base import ConfigError


PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITY_INTERVALS = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "m": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "m7": (0, 3, 7, 10),
}
_CHORD_RE = re.compile(r"^([A-Ga-g])([#b]?)(?::?([^/()]+))?(?:/[^/]+)?$")


def chord_pitch_indices(label: str) -> tuple[int, ...]:
    """Return pitch classes in interval order, or an empty tuple for no chord."""
    token = label.strip()
    if not token or token.upper() in {"N", "NC", "NO_CHORD"}:
        return ()
    match = _CHORD_RE.match(token)
    if match is None:
        raise ConfigError(f"Unsupported MusiConGen chord label: {label!r}")
    note, accidental, quality = match.groups()
    root = PITCH_CLASSES[note.upper()]
    root = (root + (1 if accidental == "#" else -1 if accidental == "b" else 0)) % 12
    normalized = (quality or "").lower()
    normalized = {"major": "maj", "minor": "min", "minor7": "min7", "major7": "maj7"}.get(
        normalized, normalized
    )
    intervals = QUALITY_INTERVALS.get(normalized)
    if intervals is None:
        raise ConfigError(f"Unsupported MusiConGen chord quality in {label!r}")
    return tuple((root + interval) % 12 for interval in intervals)
