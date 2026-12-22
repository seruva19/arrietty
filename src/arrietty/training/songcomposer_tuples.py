"""SongComposer's lyric/melody tuples, restated from upstream's finetune/utils.py.

A syllable is `lyric,<p1> <p2>,<d1><d2>,<rest>`: one or more pitch tokens (`<C-1>`..`<B9>`), one
duration token per pitch, and one rest token. Durations and rests are seconds on a 512-bin log
scale: clip to [-0.3, 6], take log(x + 1), and map log 0.7 .. log 7 onto 0..511. Token `<79>` is
where 0 s lands, and upstream decodes it as exactly 0. Extra notes of one syllable get the lyric
"-" and no rest. Lines are introduced by "The first line:" ... "The tenth line:".

Rendering follows upstream's dict2midi: one monophonic instrument, velocity 100, program 0, time
advancing by each note's duration plus its rest.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

BINS = 512
_X_MIN = math.log(1 - 0.3)
_X_MAX = math.log(6 + 1)
ZERO_TOKEN = 79
LINE_NAMES = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
_TOKEN = re.compile(r"<(.*?)>")


def seconds_to_bin(seconds: float) -> int:
    x = math.log(min(6.0, max(-0.3, seconds)) + 1)
    return int(round((x - _X_MIN) / (_X_MAX - _X_MIN) * (BINS - 1)))


def bin_to_seconds(index: int) -> float:
    if index == ZERO_TOKEN:
        return 0.0
    x = index * (_X_MAX - _X_MIN) / (BINS - 1) + _X_MIN
    return float(f"{math.exp(x) - 1:.3f}")


@dataclass(frozen=True, slots=True)
class Note:
    lyric: str
    pitch: str
    duration: float
    rest: float


def parse_melody(text: str) -> list[Note]:
    """Upstream's tuple2dict, returning notes; raises ValueError on a malformed tuple."""
    line = text.split("<bop>", 1)[-1].split("<eop>", 1)[0]
    line = re.sub(r"\. |\.", "", line.replace(" ", "").replace("\n", ""))
    for name in LINE_NAMES:
        line = line.replace(f"The{name}line:", " |")
    notes: list[Note] = []
    for item in line.split("|")[1:]:
        fields = item.split(",")
        if len(fields) < 4:
            raise ValueError(f"tuple has {len(fields)} fields, expected 4: {item!r}")
        pitches = _TOKEN.findall(fields[1])
        durations = _TOKEN.findall(fields[2])
        rests = _TOKEN.findall(fields[3])
        if not pitches or len(pitches) != len(durations) or not rests:
            raise ValueError(f"pitches {pitches} and durations {durations} do not pair: {item!r}")
        for position, (pitch, duration) in enumerate(zip(pitches, durations)):
            last = position == len(pitches) - 1
            notes.append(Note(
                lyric=fields[0] if position == 0 else "-",
                pitch=pitch,
                duration=bin_to_seconds(int(duration)),
                rest=bin_to_seconds(int(rests[0])) if last else 0.0,
            ))
    return notes


def write_midi(notes: list[Note], path: Path) -> Path:
    import pretty_midi

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    time = 0.0
    for note in notes:
        instrument.notes.append(pretty_midi.Note(velocity=100, pitch=int(pretty_midi.note_name_to_number(note.pitch)),
                                                 start=time, end=time + note.duration))
        time += note.duration + note.rest
    midi.instruments.append(instrument)
    midi.write(str(path))
    path.with_suffix(".txt").write_text(" ".join(note.lyric for note in notes), encoding="utf-8")
    return path
