"""The score document: canonical serialisation (shared byte-for-byte with the TypeScript model), validation, helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arrietty.score_model import (
    Note,
    Score,
    ScoreError,
    Track,
    key_fifths,
    key_name,
    overlapping_notes,
    parse_score,
    score_is_set,
    serialize_score,
    transpose,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "score_v1.json"


def test_the_shared_fixture_is_canonical_and_round_trips() -> None:
    text = FIXTURE.read_text(encoding="utf-8").strip()
    score = parse_score(text)
    assert serialize_score(score) == text
    assert serialize_score(parse_score(serialize_score(score))) == text


def test_serialisation_is_independent_of_input_order_and_defaults() -> None:
    a = parse_score({"tracks": [{"name": "A", "notes": [
        {"pitch": 64, "start": 480, "duration": 480}, {"pitch": 60, "start": 0, "duration": 480, "velocity": 96}]}]})
    b = parse_score(json.dumps({"version": 1, "format": "arrietty.score", "ppq": 480, "meter": [4, 4], "key": "C", "tempo": 120.0,
                                "tracks": [{"notes": [{"duration": 480, "start": 0, "pitch": 60},
                                                      {"velocity": 96, "pitch": 64, "duration": 480, "start": 480}],
                                            "name": "A", "program": 0, "drum": False}]}))
    assert serialize_score(a) == serialize_score(b)
    assert json.loads(serialize_score(a))["tracks"][0]["notes"][0] == {"pitch": 60, "start": 0, "duration": 480, "velocity": 96}


def test_bars_grow_to_cover_notes_and_chords() -> None:
    score = parse_score({"bars": 1, "tracks": [{"name": "A", "notes": [{"pitch": 60, "start": 1920 * 2, "duration": 10}]}],
                         "chords": [{"bar": 5, "beat": 0, "symbol": "C"}]})
    assert score.bars == 6


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"version": 2, "tracks": [{"name": "A"}]}, "Unsupported score version"),
        ({"format": "other", "tracks": [{"name": "A"}]}, "Not a score document"),
        ({"tracks": []}, "at least one track"),
        ({"tempo": 1000, "tracks": [{"name": "A"}]}, "tempo"),
        ({"meter": [4, 3], "tracks": [{"name": "A"}]}, "beat unit"),
        ({"key": "H", "tracks": [{"name": "A"}]}, "key"),
        ({"tracks": [{"name": "A", "notes": [{"pitch": 128, "start": 0, "duration": 1}]}]}, "pitch"),
        ({"tracks": [{"name": "A", "notes": [{"pitch": 60, "start": 0, "duration": 0}]}]}, "duration"),
        ({"tracks": [{"name": "A", "notes": [{"pitch": 60, "start": 0.5, "duration": 1}]}]}, "integer"),
        ({"tracks": [{"name": "A", "notes": [{"pitch": 60, "start": 0, "duration": 1, "lyric": "a\nb"}]}]}, "lyric"),
        ({"tracks": [{"name": "A"}], "chords": [{"bar": 0, "beat": 0, "symbol": "not a chord"}]}, "chord"),
        ({"tracks": [{"name": "A"}], "chords": [{"bar": 0, "beat": 4, "symbol": "C"}]}, "beat"),
        ({"tracks": [{"name": "A", "drum": "yes"}]}, "drum"),
    ],
)
def test_invalid_documents_are_refused_with_a_reason(document: dict, message: str) -> None:
    with pytest.raises(ScoreError, match=message):
        parse_score(document)


def test_not_json_is_reported_as_such() -> None:
    with pytest.raises(ScoreError, match="not valid JSON"):
        parse_score("{nope")


def test_score_is_set_needs_notes() -> None:
    assert not score_is_set("")
    assert not score_is_set(None)
    assert not score_is_set(serialize_score(Score()))
    assert score_is_set(serialize_score(Score(tracks=(Track("A", notes=(Note(60, 0, 1),)),))))


def test_transpose_leaves_drums_and_refuses_the_edge_of_the_range() -> None:
    score = Score(tracks=(Track("A", notes=(Note(60, 0, 1),)), Track("D", drum=True, notes=(Note(36, 0, 1),))))
    moved = transpose(score, 5)
    assert moved.tracks[0].notes[0].pitch == 65 and moved.tracks[1].notes[0].pitch == 36
    with pytest.raises(ScoreError, match="MIDI range"):
        transpose(score, 100)


def test_overlaps_are_found_including_after_a_long_note() -> None:
    track = Track("A", notes=(Note(60, 0, 2000), Note(62, 480, 100), Note(64, 1000, 100), Note(65, 2000, 10)))
    assert [(a.pitch, b.pitch) for a, b in overlapping_notes(track)] == [(60, 62), (60, 64)]


def test_timing_helpers_follow_the_meter() -> None:
    score = Score(tempo=90, meter=(6, 8), bars=2)
    assert score.beat_ticks == 240 and score.bar_ticks == 1440 and score.total_ticks == 2880
    assert score.seconds(480) == pytest.approx(60 / 90)


def test_keys_map_to_signatures_and_back() -> None:
    assert key_fifths("Bb") == (-2, False)
    assert key_fifths("F#m") == (3, True)
    assert key_fifths("A#") == (-2, False)  # spelt as Bb
    assert key_name(-3, True) == "Cm"
