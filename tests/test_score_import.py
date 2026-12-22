"""Reading scores from ABC and MusicXML files, and the round trips through our own writers."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from arrietty.score_formats import score_to_abc, score_to_midi, score_to_musicxml, score_to_yue2_abc
from arrietty.score_import import import_score, score_from_abc, score_from_musicxml
from arrietty.score_model import Chord, Note, Score, ScoreError, Track, parse_score, serialize_score

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "score_v1.json"


def fixture() -> Score:
    return parse_score(FIXTURE.read_text(encoding="utf-8"))


def shape(score: Score, *, velocity: bool = True) -> dict:
    return {
        "title": score.title, "tempo": score.tempo, "meter": score.meter, "key": score.key, "bars": score.bars,
        "chords": score.chords,
        "tracks": [(t.name, t.program, t.drum, [(n.pitch, n.start, n.duration, n.lyric) + ((n.velocity,) if velocity else ())
                                               for n in t.notes]) for t in score.tracks],
    }


def test_abc_round_trips_the_fixture_except_velocity() -> None:
    score = fixture()
    back, warnings = score_from_abc(score_to_abc(score))
    assert warnings == []
    assert shape(back, velocity=False) == shape(score, velocity=False)


def test_abc_round_trips_split_lanes_back_into_one_track() -> None:
    score = Score(bars=1, tracks=(Track("Pad", program=89, notes=(Note(60, 0, 1920), Note(64, 0, 1920), Note(67, 960, 960))),))
    text = score_to_abc(score)
    assert "V:T1a" in text and "V:T1b" in text
    back, _ = score_from_abc(text)
    assert shape(back, velocity=False) == shape(score, velocity=False)


def test_musicxml_round_trips_the_fixture_exactly() -> None:
    score = fixture()
    back, warnings = score_from_musicxml(score_to_musicxml(score))
    assert warnings == []
    assert serialize_score(back) == serialize_score(score)


def test_yue2_abc_reads_back_as_two_melodies() -> None:
    score = Score(tempo=100, key="Dm", bars=5, tracks=(
        Track("Vocal", notes=(Note(62, 0, 720), Note(65, 720, 2400))), Track("Ins", notes=(Note(50, 0, 7680),))),
        chords=(Chord(0, 0, "Dm"), Chord(1, 2, "Bb")))
    back, _ = score_from_abc(score_to_yue2_abc(score))
    assert [t.name for t in back.tracks] == ["Vocal Melody", "Ins Melody"]
    assert [(n.pitch, n.start, n.duration) for n in back.tracks[0].notes] == [(62, 0, 720), (65, 720, 2400)]
    assert [(n.pitch, n.start, n.duration) for n in back.tracks[1].notes] == [(50, 0, 7680)]
    assert back.chords == score.chords and back.key == "Dm"


def test_abc_reader_handles_the_common_notation() -> None:
    text = "\n".join([
        "X:1", "T:Tune", "M:3/4", "L:1/8", "Q:3/8=40", "K:Dmix",
        '"G"(3FGA B>c | [CE]2- [CE]2 z2 | _B B =B ^F2 F | Z |',
        "w: one two-o three four five * six _ sev-en eight",
        "X:2", "K:C", "C",
    ])
    score, warnings = score_from_abc(text)
    assert warnings == ["only the first tune of the file was read"]
    assert score.title == "Tune" and score.meter == (3, 4) and score.tempo == 60 and score.key == "G"
    notes = [(n.pitch, n.start, n.duration, n.lyric) for n in score.tracks[0].notes]
    # Dmix has one sharp (F#): the triplet F G A, then B>c as dotted and halved eighths.
    assert notes[:5] == [(66, 0, 160, "one"), (67, 160, 160, "two"), (69, 320, 160, "o"), (71, 480, 360, "three"),
                         (72, 840, 120, "four")]
    # The tied chord is one chord of a half note, then the rest.
    assert notes[5:7] == [(60, 960, 960, "five"), (64, 960, 960, "")]
    # Accidentals last to the bar line: _B B =B, then ^F and a plain F that stays sharp.
    assert [(n[0], n[3]) for n in notes[7:]] == [(70, ""), (70, "six"), (71, ""), (66, "sev"), (66, "en")]
    assert score.bars == 4 and score.chords == (Chord(0, 0, "G"),)


def test_abc_reader_warns_about_repeats_and_grace_notes() -> None:
    _, warnings = score_from_abc("X:1\nK:C\n|: {g}C D :|\n")
    assert warnings == ["repeats were read straight through, once", "grace notes were skipped"]


def test_abc_reader_takes_drums_and_programs_from_midi_directives() -> None:
    score, _ = score_from_abc("X:1\nL:1/4\nK:C\nV:1 name=\"Lead\"\n%%MIDI program 73\nC D\nV:2\n%%MIDI channel 10\nC,, C,,\n")
    assert [(t.name, t.program, t.drum) for t in score.tracks] == [("Lead", 73, False), ("2", 0, True)]


def test_abc_without_a_tune_is_refused() -> None:
    with pytest.raises(ScoreError, match="No ABC tune"):
        score_from_abc("hello")


MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <movement-title>Imported</movement-title>
  <part-list><score-part id="P1"><part-name>Flute</part-name>
    <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-program>74</midi-program></midi-instrument></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><key><fifths>-1</fifths><mode>minor</mode></key><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="72"/></direction>
      <harmony><root><root-step>D</root-step></root><kind>minor</kind></harmony>
      <note><grace/><pitch><step>E</step><octave>5</octave></pitch><voice>1</voice></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><lyric><text>la</text></lyric></note>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>2</duration><tie type="start"/><voice>1</voice></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice></note>
      <note><chord/><pitch><step>A</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice></note>
    </measure>
    <measure number="2">
      <attributes><divisions>4</divisions></attributes>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>2</duration><tie type="stop"/><voice>1</voice></note>
      <note><rest/><duration>6</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>
"""


def test_musicxml_reader_merges_ties_across_measures_and_reads_voices() -> None:
    score, warnings = score_from_musicxml(MUSICXML)
    assert warnings == []
    assert (score.title, score.tempo, score.meter, score.key, score.bars) == ("Imported", 72, (2, 4), "Dm", 2)
    track = score.tracks[0]
    assert (track.name, track.program, track.drum) == ("Flute", 73, False)
    assert [(n.pitch, n.start, n.duration, n.lyric) for n in track.notes] == [
        (50, 0, 960, ""), (57, 0, 960, ""), (74, 0, 480, "la"), (70, 480, 720, "")]
    assert score.chords == (Chord(0, 0, "Dm"),)


def test_compressed_musicxml_and_dispatch_by_content() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>')
        archive.writestr("score.xml", MUSICXML)
    score, _, fmt = import_score("upload.mxl", buffer.getvalue())
    assert fmt == "musicxml" and score.note_count == 4
    assert import_score("x.bin", score_to_midi(fixture()))[2] == "midi"
    assert import_score("notes.txt", b"X:1\nK:C\nCDE\n")[2] == "abc"
    with pytest.raises(ScoreError, match="Unrecognised"):
        import_score("noise.bin", b"\x00\x01")
    with pytest.raises(ScoreError, match="Timewise"):
        score_from_musicxml("<score-timewise/>")


def test_music21_written_musicxml_imports_with_the_same_pitches() -> None:
    music21 = pytest.importorskip("music21")
    stream = music21.stream.Score()
    part = music21.stream.Part()
    for name, length in (("C4", 1.0), ("E-4", 0.5), ("G#4", 0.5), ("B4", 2.0)):
        part.append(music21.note.Note(name, quarterLength=length))
    stream.insert(0, part)
    exported = music21.musicxml.m21ToXml.GeneralObjectExporter(stream).parse()
    score, _ = score_from_musicxml(exported)
    assert [(n.pitch, n.start, n.duration) for n in score.tracks[0].notes] == [(60, 0, 480), (63, 480, 240), (68, 720, 240), (71, 960, 960)]
