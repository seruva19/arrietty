"""Scores for backends: materialisation at compile time and validation through each backend's own reader.

Checks that need a backend's environment (miditoolkit for Composer's Assistant, the anticipation library, pysinsy) are
reported as skipped where it is missing; the strict tests below require them and are skipped the same way, so they
prove the readers only where the dependencies are installed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from arrietty.score_backends import (
    TARGETS,
    materialize_score,
    resolve_score_source,
    score_field,
    validate_score,
)
from arrietty.score_model import Note, Score, ScoreError, Track, serialize_score

ROOT = Path(__file__).resolve().parent.parent


def has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def statuses(report: dict) -> dict[str, str]:
    return {check["id"]: check["status"] for check in report["checks"]}


def song(lyrics: tuple[str, ...] = ("さ", "く", "ら", "さ")) -> str:
    notes = tuple(Note(60 + i * 2, i * 480, 480, 90, lyric) for i, lyric in enumerate(lyrics))
    return serialize_score(Score(tempo=110, bars=2, tracks=(
        Track("Vocal", notes=notes),
        Track("Piano", program=0, notes=(Note(48, 0, 1920), Note(52, 0, 1920), Note(55, 1920, 1920))),
        Track("Drums", drum=True, notes=tuple(Note(36, i * 480, 120) for i in range(8))),
    )))


def test_every_target_has_a_field_spec_the_studio_understands() -> None:
    for target, spec in TARGETS.items():
        field = score_field(target, section="Score")
        assert field["kind"] == "score" and field["default"] == ""
        assert field["score"] == {"target": target, "format": spec.format, "monophonic": spec.monophonic, "lyrics": spec.lyrics}


def test_materialisation_is_content_addressed_and_written_once(tmp_path: Path) -> None:
    first = Path(materialize_score(song(), target="composers_assistant", output_dir=tmp_path, stem="song node"))
    assert first.parent == tmp_path / "scores" and first.suffix == ".mid" and first.name.startswith("song-node-")
    stamp = first.stat().st_mtime_ns
    again = Path(materialize_score(song(), target="composers_assistant", output_dir=tmp_path, stem="song node"))
    assert again == first and first.stat().st_mtime_ns == stamp
    other = Path(materialize_score(song(("あ", "い", "う", "え")), target="composers_assistant", output_dir=tmp_path, stem="song node"))
    assert other != first  # lyrics are MIDI lyric events, so they change the file


def test_inline_targets_return_text(tmp_path: Path) -> None:
    mono = serialize_score(Score(tracks=(Track("Vocal", notes=(Note(60, 0, 480),)),)))
    text = materialize_score(mono, target="yue2", output_dir=tmp_path, stem="x")
    assert text.startswith("X:1\nT:\n") and not (tmp_path / "scores").exists()


def test_nnsvs_gets_only_the_sung_track(tmp_path: Path) -> None:
    path = Path(materialize_score(song(), target="nnsvs", output_dir=tmp_path, stem="nnsvs_score"))
    text = path.read_text(encoding="utf-8")
    assert path.suffix == ".musicxml" and text.count("<part ") == 1 and "<text>さ</text>" in text


def test_the_existing_field_is_used_when_no_score_is_drawn(tmp_path: Path) -> None:
    empty = serialize_score(Score())
    for value in ("", None, empty):
        assert resolve_score_source({"score": value}, target="midi", output_dir=tmp_path, stem="s", fallback="/x/song.mid") == "/x/song.mid"
    assert resolve_score_source({}, target="midi", output_dir=tmp_path, stem="s", fallback="") is None
    drawn = resolve_score_source({"score": song()}, target="midi", output_dir=tmp_path, stem="s", fallback="/x/song.mid")
    assert drawn is not None and Path(drawn).is_file()


def test_a_broken_score_fails_the_compile(tmp_path: Path) -> None:
    with pytest.raises(ScoreError):
        resolve_score_source({"score": "{broken"}, target="midi", output_dir=tmp_path, stem="s", fallback="")


def test_structure_failures_stop_the_report() -> None:
    report = validate_score("{", "midi")
    assert not report["ok"] and statuses(report) == {"structure": "failed"}
    assert validate_score(song(), "nope")["checks"][0]["id"] == "target"
    empty = validate_score(serialize_score(Score()), "midi")
    assert statuses(empty) == {"structure": "passed", "notes": "failed"}


def test_generic_midi_reads_back() -> None:
    report = validate_score(song(), "midi")
    assert report["ok"] and statuses(report)["reader"] == "passed"
    assert report["summary"]["notes"] == 4 + 3 + 8


def test_nnsvs_refuses_missing_and_non_kana_lyrics_before_sinsy() -> None:
    report = validate_score(song(("さ", "", "la", "さ")), "nnsvs")
    checks = statuses(report)
    assert not report["ok"]
    assert checks["lyrics"] == "failed" and checks["kana"] == "failed" and checks["reader"] == "skipped"
    assert checks["sung_track"] == "warning"


def test_nnsvs_refuses_overlapping_notes() -> None:
    score = Score(tracks=(Track("Vocal", notes=(Note(60, 0, 960, 90, "あ"), Note(62, 480, 480, 90, "い"))),))
    assert statuses(validate_score(serialize_score(score), "nnsvs"))["monophonic"] == "failed"


def test_yue2_checks_the_dialect_and_the_vendored_request() -> None:
    mono = serialize_score(Score(tracks=(Track("Vocal", notes=(Note(60, 0, 480, 90, "la"),)), Track("Ins", notes=(Note(48, 0, 1920),)))))
    report = validate_score(mono, "yue2", project_root=ROOT)
    checks = statuses(report)
    assert report["ok"] and checks["dialect"] == "passed" and checks["lyrics"] == "warning"
    expected = "passed" if (ROOT / "vendor" / "YuE2" / "src" / "yue2" / "protocol.py").is_file() else "skipped"
    assert checks["request"] == expected
    off = validate_score(mono, "yue2", project_root=ROOT, context={"cot": "off"})
    assert statuses(off)["cot"] == "failed" and not off["ok"]
    poly = validate_score(song(), "yue2", project_root=ROOT)
    assert statuses(poly)["export"] == "failed"


def test_backend_readers_report_skipped_not_passed_without_their_environment() -> None:
    for target, module in (("composers_assistant", "miditoolkit"), ("anticipatory", "anticipation"), ("nnsvs", "pysinsy")):
        report = validate_score(song(), target, project_root=ROOT)
        reader = statuses(report)["reader"]
        if not has(module):
            assert reader == "skipped", (target, report)
            assert module in next(c["detail"] for c in report["checks"] if c["id"] == "reader")


@pytest.mark.skipif(not has("miditoolkit") or not has("portion"), reason="needs Composer's Assistant's environment")
def test_composers_assistant_pipeline_reads_the_score_and_counts_its_measures() -> None:
    report = validate_score(song(), "composers_assistant", project_root=ROOT, context={"start_measure": 0, "end_measure": 2})
    checks = statuses(report)
    assert checks["reader"] == "passed", report
    assert checks["measures"] == "passed"
    # Upstream counts the bar that starts where the last note ends as a (silent) measure: 2 bars read as 2 or 3.
    detail = next(c["detail"] for c in report["checks"] if c["id"] == "reader")
    assert detail.startswith(("2 measures", "3 measures")), detail
    late = validate_score(song(), "composers_assistant", project_root=ROOT, context={"start_measure": 5, "end_measure": 8})
    assert statuses(late)["measures"] == "failed"


@pytest.mark.skipif(not has("anticipation") or not has("mido"), reason="needs the anticipation library")
def test_anticipation_tokenises_the_score() -> None:
    report = validate_score(song(), "anticipatory", project_root=ROOT, context={"infill_start": 1.0, "infill_end": 2.0})
    checks = statuses(report)
    assert checks["reader"] == "passed", report
    late = validate_score(song(), "anticipatory", project_root=ROOT, context={"infill_start": 30.0, "infill_end": 31.0})
    assert statuses(late)["span"] == "failed"


@pytest.mark.skipif(not has("pysinsy"), reason="needs Sinsy (pysinsy)")
def test_sinsy_turns_the_score_into_full_context_labels() -> None:
    report = validate_score(song(), "nnsvs", project_root=ROOT)
    checks = statuses(report)
    assert checks["reader"] == "passed", report
    assert report["ok"]
