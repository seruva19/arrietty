"""Score converters: MIDI both ways, ABC 2.1, YuE2's native two-voice ABC, MusicXML.

The standard-library readers and writers are pinned here; where music21 is installed its parsers read our ABC and
MusicXML back as an independent check.
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from arrietty.score_formats import (
    check_yue2_abc,
    lanes,
    score_from_midi,
    score_to_abc,
    score_to_midi,
    score_to_musicxml,
    score_to_yue2_abc,
    sung_track_index,
)
from arrietty.score_model import Chord, Note, Score, ScoreError, Track, parse_score, serialize_score

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "score_v1.json"


def fixture() -> Score:
    return parse_score(FIXTURE.read_text(encoding="utf-8"))


def melody_score(**overrides) -> Score:
    base = dict(
        tempo=100, meter=(4, 4), key="G", bars=2,
        tracks=(
            Track("Vocal", notes=(Note(67, 0, 480, 90, "ら"), Note(66, 480, 480, 90, "り"), Note(71, 960, 1440, 90, "る"))),
            Track("Bass", program=33, notes=(Note(43, 0, 1920), Note(38, 1920, 1920))),
        ),
        chords=(Chord(0, 0, "G"), Chord(1, 0, "D7")),
    )
    base.update(overrides)
    return Score(**base)


def test_midi_round_trips_the_fixture_exactly() -> None:
    score = fixture()
    back, warnings = score_from_midi(score_to_midi(score))
    assert warnings == []
    assert serialize_score(back) == serialize_score(score)


def test_midi_header_tracks_and_drum_channel() -> None:
    score = fixture()
    data = score_to_midi(score)
    assert data[:4] == b"MThd"
    fmt, count, division = struct.unpack(">HHH", data[8:14])
    assert (fmt, count, division) == (1, len(score.tracks) + 1, 480)
    drum_index = next(i for i, t in enumerate(score.tracks) if t.drum)
    assert score.tracks[drum_index].notes, "the fixture keeps a drum hit"
    assert bytes([0x99]) in data  # note-on on channel 10


def _track(events: bytes) -> bytes:
    return b"MTrk" + struct.pack(">I", len(events)) + events


def test_midi_reader_takes_format_0_running_status_and_another_resolution() -> None:
    # 96 ticks per quarter; one track, running status for the second note-on and the note-offs (velocity 0).
    events = (b"\x00\xff\x51\x03\x07\xa1\x20"  # 120 bpm
              b"\x00\xc0\x05"  # program 5
              b"\x00\x90\x3c\x64" b"\x00\x40\x50"  # C4 and E4 on, running status
              b"\x60\x3c\x00" b"\x00\x40\x00"  # both off after a quarter
              b"\x00\xff\x2f\x00")
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 96) + _track(events)
    score, warnings = score_from_midi(data)
    assert warnings == []
    notes = score.tracks[0].notes
    assert [(n.pitch, n.start, n.duration, n.velocity) for n in notes] == [(60, 0, 480, 100), (64, 0, 480, 80)]
    assert score.tracks[0].program == 5 and score.tempo == 120


def test_midi_reader_refuses_what_it_cannot_time() -> None:
    with pytest.raises(ScoreError, match="MThd"):
        score_from_midi(b"RIFF....")
    with pytest.raises(ScoreError, match="SMPTE"):
        score_from_midi(b"MThd" + struct.pack(">IHHH", 6, 0, 0, 0xE728))


def test_midi_reader_reports_dropped_tempo_changes() -> None:
    events = (b"\x00\xff\x51\x03\x07\xa1\x20" b"\x00\x90\x3c\x64" b"\x83\x60\x80\x3c\x00"
              b"\x00\xff\x51\x03\x0f\x42\x40" b"\x00\xff\x2f\x00")
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + _track(events)
    _, warnings = score_from_midi(data)
    assert warnings == ["tempo changes after the first were dropped"]


def test_lanes_group_chords_and_split_overlaps() -> None:
    track = Track("P", notes=(Note(60, 0, 960), Note(64, 0, 960), Note(67, 480, 960)))
    result = lanes(track)
    assert [[tuple(n.pitch for n in g.notes) for g in lane] for lane in result] == [[(60, 64)], [(67,)]]


def test_abc_output_is_stable() -> None:
    assert score_to_abc(melody_score()) == (
        "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=100\nK:G\n"
        'V:T1 name="Vocal"\n%%MIDI program 0\n"G"G4 F4 B8- | "D7"B4 z12 |]\nw: ら り る\n'
        'V:T2 name="Bass"\n%%MIDI program 33\nG,,16 | D,,16 |]\n'
    )


def test_abc_marks_accidentals_once_per_bar_against_the_key() -> None:
    score = Score(key="F", bars=1, tracks=(Track("A", notes=(Note(70, 0, 240), Note(70, 240, 240), Note(71, 480, 240), Note(71, 720, 240))),))
    body = score_to_abc(score).splitlines()[-1]
    assert body.startswith("B2 B2 =B2 B2")


def test_yue2_abc_is_the_native_dialect_and_checks_out() -> None:
    text = score_to_yue2_abc(melody_score())
    lines = text.split("\n")
    assert lines[:8] == ["X:1", "T:", "M:4/4", "L:1/32", "Q:1/4=100",
                         'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"', 'V: Ins clef=treble name="Ins Melody" snm="Inst."', "K:G"]
    assert lines[8:] == ["V: Vocal", '"G"G8F8B16-|"D7"B8z24|', "V: Ins", "G,,32|D,,32|"]
    assert check_yue2_abc(text) == {"bars": 2, "vocal_notes": 4, "ins_notes": 2}


def test_yue2_abc_splits_lengths_into_native_values_and_lines_into_four_bars() -> None:
    score = Score(bars=5, tracks=(Track("Lead", notes=(Note(60, 0, 60 * 7),)),))
    text = score_to_yue2_abc(score)
    assert "C6-C1z24z1|" in text  # 7 units = 6 + 1, tied
    assert text.count("V: Vocal") == 3 and check_yue2_abc(text)["bars"] == 5


@pytest.mark.parametrize(
    ("score", "message"),
    [
        (Score(tracks=(Track("A", notes=(Note(60, 0, 480), Note(64, 0, 480))),)), "monophonic"),
        (Score(tracks=(Track("A", notes=(Note(60, 10, 480),)),)), "finer than a 32nd"),
        (Score(tracks=(Track("D", drum=True, notes=(Note(36, 0, 480),)),)), "pitched track"),
    ],
)
def test_yue2_abc_refuses_what_the_dialect_cannot_hold(score: Score, message: str) -> None:
    with pytest.raises(ScoreError, match=message):
        score_to_yue2_abc(score)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda t: t.replace("L:1/32", "L:1/8x"), "L:1/<d>"),
        (lambda t: t.replace("B8z24|", "B8z16|"), "units"),
        (lambda t: t.replace("V: Ins\n", "V: Other\n"), "expected 'V: Ins'"),
        (lambda t: t.replace("G,,32|", '"C"G,,32|'), "Vocal voice"),
        (lambda t: t.replace("F8B16-|\"D7\"B8", "F8B16-|\"D7\"C8"), "tie"),
        (lambda t: t.replace("G8F8", "G5z3F8"), "native length"),
    ],
)
def test_yue2_checker_names_the_broken_line(mutate, message: str) -> None:
    with pytest.raises(ScoreError, match=message):
        check_yue2_abc(mutate(score_to_yue2_abc(melody_score())))


def test_musicxml_is_well_formed_with_ties_lyrics_harmony_and_voices() -> None:
    score = melody_score(tracks=melody_score().tracks + (Track("Pad", notes=(Note(60, 0, 1920), Note(64, 0, 1920), Note(67, 960, 1920))),))
    text = score_to_musicxml(score)
    root = ET.fromstring(text.split("\n", 1)[1])
    parts = root.findall("part")
    assert len(parts) == 3
    vocal_notes = parts[0].findall(".//note")
    assert [n.findtext("lyric/text") for n in vocal_notes if n.find("rest") is None] == ["ら", "り", "る", None]
    assert [t.get("type") for t in parts[0].findall(".//tie")] == ["start", "stop"]
    assert [h.findtext("kind") for h in parts[0].findall(".//harmony")] == ["major", "dominant"]
    pad = parts[2]
    assert pad.find(".//backup") is not None and pad.find(".//chord") is not None
    assert root.findtext(".//divisions") == "1"  # every time here falls on a quarter note


def test_musicxml_for_one_sung_track_leaves_chords_out() -> None:
    score = melody_score()
    index = sung_track_index(score)
    assert index == 0
    text = score_to_musicxml(score, tracks=[index], include_chords=False)
    root = ET.fromstring(text.split("\n", 1)[1])
    assert len(root.findall("part")) == 1 and root.find(".//harmony") is None


def test_music21_reads_our_musicxml_and_abc_to_the_same_pitches() -> None:
    music21 = pytest.importorskip("music21")
    score = melody_score()
    expected = [n.pitch for n in score.tracks[0].notes]
    def melody(stream) -> list[int]:
        # Notes only: chord symbols are music21 objects with pitches too.
        return [n.pitch.midi for n in stream.parts[0].flatten().notes if isinstance(n, music21.note.Note)][:3]

    assert melody(music21.converter.parseData(score_to_musicxml(score), format="musicxml")) == expected
    assert melody(music21.converter.parseData(score_to_abc(score), format="abc")) == expected
