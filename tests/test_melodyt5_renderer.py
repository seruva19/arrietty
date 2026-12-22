from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.training.melodyt5 import _write_midi


def _score(music21, *, balanced: bool):
    score = music21.stream.Score()
    part = music21.stream.Part()
    measure = music21.stream.Measure(number=1)
    measure.append(music21.meter.TimeSignature("2/4"))
    measure.leftBarline = music21.bar.Repeat(direction="start")
    measure.append(music21.note.Note("C4", quarterLength=1))
    measure.append(music21.note.Note("D4", quarterLength=1))
    if balanced:
        measure.rightBarline = music21.bar.Repeat(direction="end")
    part.append(measure)
    score.insert(0, part)
    return score


def _midi_note_count(music21, path: Path) -> int:
    rendered = music21.converter.parse(path, format="midi")
    return len(rendered.flatten().notes)


def test_malformed_repeat_renders_the_linear_notated_notes(tmp_path: Path) -> None:
    music21 = pytest.importorskip("music21")
    score = _score(music21, balanced=False)
    midi = tmp_path / "linear.mid"

    _write_midi(score, midi)

    assert _midi_note_count(music21, midi) == 2
    source_measure = score.parts[0].measure(1)
    assert isinstance(source_measure.leftBarline, music21.bar.Repeat)
    assert source_measure.rightBarline is None


def test_valid_repeat_keeps_music21_repeat_expansion(tmp_path: Path) -> None:
    music21 = pytest.importorskip("music21")
    score = _score(music21, balanced=True)
    midi = tmp_path / "expanded.mid"

    _write_midi(score, midi)

    assert _midi_note_count(music21, midi) == 4
    source_measure = score.parts[0].measure(1)
    assert isinstance(source_measure.leftBarline, music21.bar.Repeat)
    assert isinstance(source_measure.rightBarline, music21.bar.Repeat)
