"""The Arrietty score: one versioned, backend-agnostic JSON document for symbolic music.

A score is what the Arrietty's piano roll edits and what a workflow hands to a symbolic backend. It is stored in a node
parameter as its canonical JSON text, so a saved workflow carries the score itself rather than a path to it. The same
model lives in `frontend/src/score/score-model.ts`; both sides serialise a score to byte-identical text, which
`tests/fixtures/score_v1.json` pins.

Times are integer ticks at `ppq` ticks per quarter note. A note is (pitch, start, duration, velocity) with an optional
lyric syllable for singing synthesis. Chord symbols are optional and sit on a bar and beat. Serialisation is
deterministic: keys in a fixed order, notes sorted, defaults omitted only where the TypeScript side omits them too.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any

SCORE_FORMAT = "arrietty.score"
SCORE_VERSION = 1
DEFAULT_PPQ = 480
MAX_TRACKS = 16
MAX_NOTES = 20_000
MAX_BARS = 512
MAX_LYRIC = 32
METER_DENOMINATORS = (1, 2, 4, 8, 16, 32)
KEY_PATTERN = re.compile(r"^[A-G](#|b)?m?$")
CHORD_PATTERN = re.compile(r"^[A-G](#|b)?[A-Za-z0-9()+#b-]{0,12}(/[A-G](#|b)?)?$")
DRUM_CHANNEL = 9


class ScoreError(ValueError):
    """A score document that cannot be read or breaks an invariant."""


@dataclass(frozen=True, slots=True)
class Note:
    pitch: int
    start: int
    duration: int
    velocity: int = 96
    lyric: str = ""

    @property
    def end(self) -> int:
        return self.start + self.duration


@dataclass(frozen=True, slots=True)
class Track:
    name: str
    program: int = 0
    drum: bool = False
    notes: tuple[Note, ...] = ()


@dataclass(frozen=True, slots=True)
class Chord:
    bar: int
    beat: int
    symbol: str


@dataclass(frozen=True, slots=True)
class Score:
    tempo: float = 120.0
    meter: tuple[int, int] = (4, 4)
    key: str = "C"
    bars: int = 4
    ppq: int = DEFAULT_PPQ
    title: str = ""
    tracks: tuple[Track, ...] = field(default_factory=lambda: (Track(name="Melody"),))
    chords: tuple[Chord, ...] = ()

    @property
    def beat_ticks(self) -> int:
        return self.ppq * 4 // self.meter[1]

    @property
    def bar_ticks(self) -> int:
        return self.meter[0] * self.beat_ticks

    @property
    def total_ticks(self) -> int:
        return self.bars * self.bar_ticks

    @property
    def note_count(self) -> int:
        return sum(len(track.notes) for track in self.tracks)

    def seconds(self, ticks: int) -> float:
        return ticks * 60.0 / (self.tempo * self.ppq)


def _int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value:
        raise ScoreError(f"{name} must be an integer")
    number = int(value)
    if not low <= number <= high:
        raise ScoreError(f"{name} must be between {low} and {high}")
    return number


def _text(value: Any, name: str, limit: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ScoreError(f"{name} must be text")
    if len(value) > limit or "\n" in value or "\r" in value:
        raise ScoreError(f"{name} must be one line of at most {limit} characters")
    return value


def note_sort_key(note: Note) -> tuple[int, int, int, int, str]:
    return (note.start, note.pitch, note.duration, note.velocity, note.lyric)


def empty_score(bars: int = 4) -> Score:
    return Score(bars=bars)


def score_from_dict(data: Any) -> Score:
    """Read and validate a score document; the result is normalised (sorted notes, bars covering every note)."""
    if not isinstance(data, dict):
        raise ScoreError("A score must be a JSON object")
    if data.get("format", SCORE_FORMAT) != SCORE_FORMAT:
        raise ScoreError(f"Not a score document: format is {data.get('format')!r}")
    version = data.get("version", SCORE_VERSION)
    if version != SCORE_VERSION:
        raise ScoreError(f"Unsupported score version {version!r}; Arrietty reads version {SCORE_VERSION}")
    ppq = _int(data.get("ppq", DEFAULT_PPQ), "ppq", 24, 3840)
    tempo = data.get("tempo", 120)
    if isinstance(tempo, bool) or not isinstance(tempo, (int, float)) or not math.isfinite(tempo) or not 20 <= tempo <= 400:
        raise ScoreError("tempo must be a number of beats per minute between 20 and 400")
    meter = data.get("meter", [4, 4])
    if not isinstance(meter, (list, tuple)) or len(meter) != 2:
        raise ScoreError("meter must be [beats, beat unit]")
    numerator = _int(meter[0], "meter beats", 1, 32)
    denominator = _int(meter[1], "meter beat unit", 1, 32)
    if denominator not in METER_DENOMINATORS:
        raise ScoreError(f"meter beat unit must be one of {', '.join(map(str, METER_DENOMINATORS))}")
    key = data.get("key", "C")
    if not isinstance(key, str) or not KEY_PATTERN.match(key):
        raise ScoreError("key must be a tonic such as C, F#, Bb, optionally followed by m for minor")
    raw_tracks = data.get("tracks", [])
    if not isinstance(raw_tracks, list) or not raw_tracks:
        raise ScoreError("a score needs at least one track")
    if len(raw_tracks) > MAX_TRACKS:
        raise ScoreError(f"a score holds at most {MAX_TRACKS} tracks")
    tracks: list[Track] = []
    total = 0
    last_end = 0
    for index, raw in enumerate(raw_tracks):
        if not isinstance(raw, dict):
            raise ScoreError(f"track {index + 1} must be an object")
        notes: list[Note] = []
        for note_index, item in enumerate(raw.get("notes", []) or []):
            where = f"track {index + 1} note {note_index + 1}"
            if not isinstance(item, dict):
                raise ScoreError(f"{where} must be an object")
            note = Note(
                pitch=_int(item.get("pitch"), f"{where} pitch", 0, 127),
                start=_int(item.get("start"), f"{where} start", 0, MAX_BARS * 32 * ppq * 4),
                duration=_int(item.get("duration"), f"{where} duration", 1, MAX_BARS * 32 * ppq * 4),
                velocity=_int(item.get("velocity", 96), f"{where} velocity", 1, 127),
                lyric=_text(item.get("lyric", ""), f"{where} lyric", MAX_LYRIC),
            )
            notes.append(note)
            last_end = max(last_end, note.end)
        total += len(notes)
        if total > MAX_NOTES:
            raise ScoreError(f"a score holds at most {MAX_NOTES} notes")
        drum = raw.get("drum", False)
        if not isinstance(drum, bool):
            raise ScoreError(f"track {index + 1} drum must be true or false")
        tracks.append(Track(
            name=_text(raw.get("name", ""), f"track {index + 1} name", 64) or f"Track {index + 1}",
            program=_int(raw.get("program", 0), f"track {index + 1} program", 0, 127),
            drum=drum,
            notes=tuple(sorted(notes, key=note_sort_key)),
        ))
    base = Score(tempo=float(tempo), meter=(numerator, denominator), key=key, bars=1, ppq=ppq)
    bars = _int(data.get("bars", 4), "bars", 1, MAX_BARS)
    needed = max(1, -(-last_end // base.bar_ticks))
    if needed > MAX_BARS:
        raise ScoreError(f"notes run past bar {MAX_BARS}")
    chords: list[Chord] = []
    for index, item in enumerate(data.get("chords", []) or []):
        if not isinstance(item, dict):
            raise ScoreError(f"chord {index + 1} must be an object")
        symbol = _text(item.get("symbol"), f"chord {index + 1} symbol", 24).strip()
        if not CHORD_PATTERN.match(symbol):
            raise ScoreError(f"chord {index + 1} symbol {symbol!r} is not a chord name such as C, F#m7 or G/B")
        chords.append(Chord(bar=_int(item.get("bar"), f"chord {index + 1} bar", 0, MAX_BARS - 1),
                            beat=_int(item.get("beat", 0), f"chord {index + 1} beat", 0, numerator - 1), symbol=symbol))
    unique = {(chord.bar, chord.beat): chord for chord in chords}
    return replace(base, bars=max(bars, needed, max((c.bar + 1 for c in unique.values()), default=1)),
                   title=_text(data.get("title", ""), "title", 120), tracks=tuple(tracks),
                   chords=tuple(sorted(unique.values(), key=lambda chord: (chord.bar, chord.beat))))


def _number(value: float) -> int | float:
    rounded = round(float(value), 3)
    return int(rounded) if rounded.is_integer() else rounded


def score_to_dict(score: Score) -> dict[str, Any]:
    """The canonical document. Key order is part of the format: the TypeScript side writes the same order."""
    tracks = []
    for track in score.tracks:
        notes = []
        for note in sorted(track.notes, key=note_sort_key):
            item: dict[str, Any] = {"pitch": note.pitch, "start": note.start, "duration": note.duration, "velocity": note.velocity}
            if note.lyric:
                item["lyric"] = note.lyric
            notes.append(item)
        tracks.append({"name": track.name, "program": track.program, "drum": track.drum, "notes": notes})
    return {
        "format": SCORE_FORMAT,
        "version": SCORE_VERSION,
        "title": score.title,
        "ppq": score.ppq,
        "tempo": _number(score.tempo),
        "meter": [score.meter[0], score.meter[1]],
        "key": score.key,
        "bars": score.bars,
        "tracks": tracks,
        "chords": [{"bar": chord.bar, "beat": chord.beat, "symbol": chord.symbol} for chord in score.chords],
    }


def serialize_score(score: Score) -> str:
    return json.dumps(score_to_dict(score), ensure_ascii=False, separators=(",", ":"))


def parse_score(text: str | dict[str, Any]) -> Score:
    if isinstance(text, dict):
        return score_from_dict(text)
    if not isinstance(text, str) or not text.strip():
        raise ScoreError("The score is empty")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ScoreError(f"The score is not valid JSON: {exc.msg} at character {exc.pos}") from exc
    return score_from_dict(data)


def score_is_set(value: Any) -> bool:
    """Whether a node parameter holds a score (an empty string or a score without notes does not count)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    return parse_score(value).note_count > 0


def transpose(score: Score, semitones: int, *, include_drums: bool = False) -> Score:
    tracks = []
    for track in score.tracks:
        if track.drum and not include_drums:
            tracks.append(track)
            continue
        moved = tuple(replace(note, pitch=note.pitch + semitones) for note in track.notes)
        if any(not 0 <= note.pitch <= 127 for note in moved):
            raise ScoreError(f"transposing {track.name} by {semitones} semitones leaves the MIDI range")
        tracks.append(replace(track, notes=moved))
    return replace(score, tracks=tuple(tracks))


def overlapping_notes(track: Track) -> list[tuple[Note, Note]]:
    """Pairs of notes in a track that sound at the same time: what a monophonic target cannot take."""
    pairs = []
    longest: Note | None = None
    for note in sorted(track.notes, key=note_sort_key):
        if longest is not None and longest.end > note.start:
            pairs.append((longest, note))
        if longest is None or note.end > longest.end:
            longest = note
    return pairs


KEY_FIFTHS = {
    "Cb": -7, "Gb": -6, "Db": -5, "Ab": -4, "Eb": -3, "Bb": -2, "F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4,
    "B": 5, "F#": 6, "C#": 7,
    "Abm": -7, "Ebm": -6, "Bbm": -5, "Fm": -4, "Cm": -3, "Gm": -2, "Dm": -1, "Am": 0, "Em": 1, "Bm": 2, "F#m": 3,
    "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7,
}
# Enharmonic spellings of keys outside the circle above.
KEY_ALIASES = {"D#": "Eb", "G#": "Ab", "A#": "Bb", "E#": "F", "B#": "C", "Fb": "E", "Dbm": "C#m", "Gbm": "F#m",
               "Cbm": "Bm", "E#m": "Fm", "B#m": "Cm", "Fbm": "Em"}


def key_fifths(key: str) -> tuple[int, bool]:
    """(sharps positive / flats negative, minor) of a key name."""
    name = KEY_ALIASES.get(key, key)
    if name not in KEY_FIFTHS:
        raise ScoreError(f"key {key!r} has no standard key signature")
    return KEY_FIFTHS[name], name.endswith("m")


def key_name(fifths: int, minor: bool) -> str:
    for name, value in KEY_FIFTHS.items():
        if value == fifths and name.endswith("m") == minor:
            return name
    return "Am" if minor else "C"
