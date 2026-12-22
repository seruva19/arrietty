"""Lightweight validation for DiffRhythm2 conditioning inputs."""
from __future__ import annotations

import re
from pathlib import Path

from arrietty.config_base import ConfigError

_TIMESTAMP = re.compile(r"\[([0-9]{1,6}):([0-5][0-9])(?:[.:]([0-9]{1,3}))?\]")
_TIMED_LINE = re.compile(r"\[\s*\d|\[\s*:")
_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".aif"}


def validate_lyrics(lyrics: str) -> None:
    if not lyrics.strip() or "\x00" in lyrics:
        raise ConfigError("DiffRhythm2 lyrics must contain non-empty text without NUL characters")
    previous = -1.0
    for line in lyrics.splitlines():
        line = line.strip()
        if not _TIMED_LINE.match(line):
            continue
        stamp = _TIMESTAMP.match(line)
        if not stamp or not line[stamp.end():].strip() or _TIMED_LINE.match(line[stamp.end():].lstrip()):
            raise ConfigError("DiffRhythm2 timestamped lyrics require [mm:ss.xx] followed by lyric text")
        minutes, seconds, fraction = stamp.groups()
        timestamp = int(minutes) * 60 + int(seconds) + float(f"0.{fraction or '0'}")
        if timestamp < previous:
            raise ConfigError("DiffRhythm2 lyric timestamps must be in chronological order")
        previous = timestamp


def resolve_style(value: str | Path, *, base: Path | None = None, check_files: bool = True) -> str | Path:
    if not str(value).strip() or "\x00" in str(value):
        raise ConfigError("DiffRhythm2 style must be non-empty text or a reference audio file")
    path = (base or Path.cwd()) / value
    audio_suffix = path.suffix.lower() in _AUDIO_SUFFIXES
    explicit_audio = isinstance(value, Path) or audio_suffix
    if not check_files:
        return path if explicit_audio else value
    try:
        if explicit_audio:
            if not audio_suffix or not path.is_file() or path.stat().st_size == 0:
                raise ConfigError(f"DiffRhythm2 reference audio must be a non-empty audio file: {path}")
            return path
        if path.exists():
            raise ConfigError(f"DiffRhythm2 style reference is not a supported audio file: {path}")
    except OSError as exc:
        if explicit_audio:
            raise ConfigError(f"DiffRhythm2 reference audio is unreadable: {path}") from exc
    return value


def resolve_row_conditioning(
    row: dict[str, str], section, base: Path, *, check_files: bool = True,
) -> tuple[str, str | Path]:
    path_column = getattr(section, "lyrics_path_column", "lyrics")
    style_column = getattr(section, "style_prompt_column", "style_prompt")
    field = next((name for name in (path_column, "lyrics_path", "lyrics") if (row.get(name) or "").strip()), "")
    lyrics = (row.get(field) or "").strip()
    if lyrics and check_files:
        explicit_path = field.endswith("_path") or Path(lyrics).suffix.lower() in {".lrc", ".txt"}
        try:
            path = base / lyrics
            if explicit_path or path.is_file():
                lyrics = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError, ValueError) as exc:
            if explicit_path:
                raise ConfigError(f"DiffRhythm2 lyric file is unreadable: {lyrics}") from exc
    if check_files or field != "lyrics_path":
        validate_lyrics(lyrics)
    style = next(((row.get(name) or "").strip() for name in (style_column, "caption", "tags")
                  if (row.get(name) or "").strip()), "")
    return lyrics, resolve_style(style, base=base, check_files=check_files)
