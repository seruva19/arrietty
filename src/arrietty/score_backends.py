"""Scores for backends: what each target reads, materialising a score at compile time, and validating it with the
target's own reader.

A backend node that accepts a score declares a `score` field (`score_field`) next to its existing path or text field.
At compile time `resolve_score_source` turns a non-empty score into what the backend already reads - a MIDI or
MusicXML file under `<output_dir>/scores/`, named by content hash, or YuE2's ABC as a string - and otherwise falls back
to the existing field. So a workflow with a typed-in path keeps working, and the backend code is unchanged.

`validate_score` runs the reader the backend itself uses where its environment has it (Composer's Assistant's
cleaning pipeline, the anticipation library's `midi_to_events`, Sinsy's full-context extraction, YuE2's request check)
and reports each check as passed, failed, warning or skipped. A skipped check names the missing dependency; it is not a
pass.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.score_formats import (
    check_yue2_abc,
    score_from_midi,
    score_to_abc,
    score_to_midi,
    score_to_musicxml,
    score_to_yue2_abc,
    sung_track_index,
    where,
    yue2_voice_tracks,
)
from arrietty.score_model import Score, ScoreError, overlapping_notes, parse_score, serialize_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KANA = re.compile(r"^[ぁ-ゖゝ-ゟァ-ヺーヽ-ヿ]+$")


@dataclass(frozen=True, slots=True)
class ScoreTarget:
    id: str
    label: str
    format: str  # midi | musicxml | abc | yue2_abc
    suffix: str
    monophonic: bool = False
    lyrics: bool = False
    inline: bool = False
    note: str = ""


TARGETS: dict[str, ScoreTarget] = {
    "midi": ScoreTarget("midi", "Standard MIDI", "midi", ".mid"),
    "musicxml": ScoreTarget("musicxml", "MusicXML", "musicxml", ".musicxml"),
    "abc": ScoreTarget("abc", "ABC", "abc", ".abc"),
    "composers_assistant": ScoreTarget(
        "composers_assistant", "Composer's Assistant", "midi", ".mid",
        note="Multitrack MIDI; measures are counted from the score's bars, so First/End Measure refer to them."),
    "anticipatory": ScoreTarget(
        "anticipatory", "Anticipatory Music Transformer", "midi", ".mid",
        note="MIDI source piece; Fill From/To are seconds of this score at its tempo."),
    "nnsvs": ScoreTarget(
        "nnsvs", "NNSVS", "musicxml", ".musicxml", monophonic=True, lyrics=True,
        note="One sung melody with a Japanese kana syllable on every note; Sinsy turns it into labels."),
    "themetransformer": ScoreTarget(
        "themetransformer", "Theme Transformer", "midi", ".mid",
        note="Exactly three note-bearing tracks named MELODY, BRIDGE, PIANO in that order; the melody needs later note onsets."),
    "yue2": ScoreTarget(
        "yue2", "YuE2", "yue2_abc", ".abc", monophonic=True, inline=True,
        note="Two monophonic melodies (Vocal and Ins) on a 32nd-note grid, with optional chords; lyrics stay in the prompt."),
}


def score_field(target: str, *, section: str, label: str = "Score Editor", help: str | None = None) -> dict[str, Any]:
    spec = TARGETS[target]
    return {
        "key": "score", "label": label, "kind": "score", "section": section, "default": "",
        "help": help or f"Draw the score here instead of giving a file. {spec.note} A non-empty score takes precedence.",
        "score": {"target": spec.id, "format": spec.format, "monophonic": spec.monophonic, "lyrics": spec.lyrics},
    }


def _check_theme_score_contract(score: Score) -> None:
    """Reject editor scores the released three-track REMI reader would misread."""
    expected = ("MELODY", "BRIDGE", "PIANO")
    if tuple(track.name for track in score.tracks) != expected:
        raise ScoreError("Theme Transformer needs exactly three tracks in order: MELODY, BRIDGE, PIANO")
    if any(track.drum or not track.notes for track in score.tracks):
        raise ScoreError("Theme Transformer needs pitched notes in all three tracks")
    if not any(note.start > 0 for note in score.tracks[0].notes):
        raise ScoreError("Theme Transformer melody needs a later note onset, not only notes at tick zero")


def target_content(score: Score, target: str) -> bytes | str:
    spec = TARGETS.get(target)
    if spec is None:
        raise ScoreError(f"Unknown score target {target!r}; expected one of {', '.join(TARGETS)}")
    if target == "themetransformer":
        _check_theme_score_contract(score)
    if spec.format == "midi":
        return score_to_midi(score)
    if spec.format == "abc":
        return score_to_abc(score)
    if spec.format == "yue2_abc":
        return score_to_yue2_abc(score)
    if target == "nnsvs":
        index = sung_track_index(score)
        if index is None:
            raise ScoreError("NNSVS needs a pitched track with notes to sing")
        return score_to_musicxml(score, tracks=[index], include_chords=False)
    return score_to_musicxml(score)


EXPORT_FORMATS = {
    "midi": ("audio/midi", ".mid"),
    "musicxml": ("application/vnd.recordare.musicxml+xml", ".musicxml"),
    "abc": ("text/vnd.abc", ".abc"),
    "yue2_abc": ("text/vnd.abc", ".abc"),
}


def export_score(score: Score, fmt: str) -> tuple[bytes, str, str]:
    if fmt not in EXPORT_FORMATS:
        raise ScoreError(f"Unknown export format {fmt!r}; expected one of {', '.join(EXPORT_FORMATS)}")
    content = {"midi": score_to_midi, "musicxml": score_to_musicxml, "abc": score_to_abc, "yue2_abc": score_to_yue2_abc}[fmt](score)
    media, suffix = EXPORT_FORMATS[fmt]
    return (content if isinstance(content, bytes) else content.encode("utf-8")), media, suffix


def materialize_score(value: Any, *, target: str, output_dir: Path, stem: str) -> str:
    """What the backend's existing field takes: a path under `<output_dir>/scores/` (content-addressed, written once)
    or, for an inline target, the text itself."""
    score = parse_score(value)
    if score.note_count == 0:
        raise ScoreError("The score has no notes")
    content = target_content(score, target)
    if TARGETS[target].inline:
        return content if isinstance(content, str) else content.decode("utf-8")
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()[:12]
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", stem).strip("-") or "score"
    path = Path(output_dir) / "scores" / f"{safe_stem}-{digest}{TARGETS[target].suffix}"
    if not path.is_file() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return str(path)


def score_value_set(value: Any) -> bool:
    return isinstance(value, (str, dict)) and bool(value.strip() if isinstance(value, str) else value)


def resolve_score_source(node_params: dict[str, Any], *, target: str, output_dir: Path, stem: str,
                         fallback: Any) -> str | None:
    """The score materialised for `target` when the node holds one with notes; otherwise the existing field's value."""
    raw = node_params.get("score")
    if score_value_set(raw) and parse_score(raw).note_count > 0:
        return materialize_score(raw, target=target, output_dir=output_dir, stem=stem)
    text = str(fallback or "")
    return text or None


# ---------------------------------------------------------------------------------------------------------------------
# Validation


class _Report:
    def __init__(self, target: str) -> None:
        self.target = target
        self.checks: list[dict[str, str]] = []

    def add(self, check: str, label: str, status: str, detail: str = "") -> None:
        self.checks.append({"id": check, "label": label, "status": status, "detail": detail})

    def failed(self) -> bool:
        return any(check["status"] == "failed" for check in self.checks)


def _missing(exc: BaseException) -> str:
    name = getattr(exc, "name", None) or str(exc)
    return f"not checked: this environment lacks {name}"


def validate_score(value: Any, target: str, *, project_root: Path | None = None,
                   context: dict[str, Any] | None = None) -> dict[str, Any]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    context = context or {}
    spec = TARGETS.get(target)
    report = _Report(target)
    summary: dict[str, Any] = {}
    if spec is None:
        report.add("target", "Target", "failed", f"unknown target {target!r}; expected one of {', '.join(TARGETS)}")
        return _finish(report, spec, summary)
    try:
        score = parse_score(value)
    except ScoreError as exc:
        report.add("structure", "Score document", "failed", str(exc))
        return _finish(report, spec, summary)
    summary = {"tracks": len(score.tracks), "notes": score.note_count, "bars": score.bars,
               "seconds": round(score.seconds(score.total_ticks), 3), "canonical": serialize_score(score)}
    report.add("structure", "Score document", "passed", f"{score.note_count} notes in {len(score.tracks)} tracks over {score.bars} bars")
    if score.note_count == 0:
        report.add("notes", "Notes", "failed", "the score has no notes")
        return _finish(report, spec, summary)
    try:
        content = target_content(score, target)
    except ScoreError as exc:
        report.add("export", f"{spec.label} export", "failed", str(exc))
        return _finish(report, spec, summary)
    report.add("export", f"{spec.label} export", "passed", f"{len(content)} {'bytes' if isinstance(content, bytes) else 'characters'}")
    checker = {"midi": _check_midi, "musicxml": _check_musicxml, "abc": _check_nothing, "composers_assistant": _check_composers_assistant,
               "anticipatory": _check_anticipatory, "nnsvs": _check_nnsvs, "themetransformer": _check_midi, "yue2": _check_yue2}[target]
    checker(report, score, content, root, context)
    return _finish(report, spec, summary)


def _finish(report: _Report, spec: ScoreTarget | None, summary: dict[str, Any]) -> dict[str, Any]:
    return {"target": report.target, "format": spec.format if spec else None, "ok": not report.failed(),
            "checks": report.checks, "summary": summary}


def _check_nothing(*_args: Any) -> None:
    return None


def _check_midi(report: _Report, score: Score, content: bytes, *_: Any) -> None:
    back, _warnings = score_from_midi(content)
    same = serialize_score(back) == serialize_score(score)
    report.add("reader", "MIDI read-back", "passed" if same else "failed",
               "the file reads back to the same score" if same else "the file reads back differently")


def _check_musicxml(report: _Report, _score: Score, content: str, *_: Any) -> None:
    try:
        ET.fromstring(content.split("\n", 1)[1])
    except ET.ParseError as exc:
        report.add("reader", "MusicXML well-formed", "failed", str(exc))
        return
    report.add("reader", "MusicXML well-formed", "passed")


def _with_file(content: bytes | str, suffix: str, action):
    with tempfile.TemporaryDirectory(prefix="score-check-") as directory:
        path = Path(directory) / f"score{suffix}"
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return action(path)


def _check_composers_assistant(report: _Report, score: Score, content: bytes, root: Path, context: dict[str, Any]) -> None:
    label = "Composer's Assistant song loader"
    # Upstream catches a failed import inside its loader and reports an unreadable file, so check first.
    for module in ("miditoolkit", "portion"):
        if importlib.util.find_spec(module) is None:
            report.add("reader", label, "skipped", f"not checked: this environment lacks {module}")
            return
    try:
        from arrietty.training.composers_assistant_runtime import load_song, load_vendor

        upstream = load_vendor(root / "vendor" / "ComposersAssistant")
        song = _with_file(content, ".mid", lambda path: load_song(upstream, path))
    except ImportError as exc:
        report.add("reader", label, "skipped", _missing(exc))
        return
    except Exception as exc:  # noqa: BLE001 - upstream raises anything; the message is the finding
        report.add("reader", label, "failed", str(exc))
        return
    measures, tracks = song.get_n_measures(), len(song.tracks)
    report.add("reader", label, "passed", f"{measures} measures and {tracks} tracks after upstream's cleaning")
    if tracks < len([track for track in score.tracks if track.notes]):
        report.add("tracks", "Tracks kept", "warning",
                   f"upstream kept {tracks} of {len([t for t in score.tracks if t.notes])} tracks (near-duplicates are merged)")
    try:
        start, end = int(context.get("start_measure", 0)), int(context.get("end_measure", measures))
    except (TypeError, ValueError):
        return
    if start >= min(end, measures):
        report.add("measures", "Measures to fill", "failed", f"First Measure {start} is at or past the song's {measures} measures")
    elif end > measures:
        report.add("measures", "Measures to fill", "warning", f"End Measure {end} is past the song's {measures} measures; the fill stops there")
    else:
        report.add("measures", "Measures to fill", "passed", f"measures {start}-{end - 1} of {measures}")


def _check_anticipatory(report: _Report, score: Score, content: bytes, _root: Path, context: dict[str, Any]) -> None:
    label = "anticipation midi_to_events"
    try:
        from anticipation import ops
        from anticipation.convert import midi_to_events

        events = _with_file(content, ".mid", lambda path: midi_to_events(str(path)))
    except ImportError as exc:
        report.add("reader", label, "skipped", _missing(exc))
        return
    except Exception as exc:  # noqa: BLE001
        report.add("reader", label, "failed", str(exc))
        return
    if not events or len(events) % 3:
        report.add("reader", label, "failed", f"{len(events)} tokens is not a non-empty whole number of events")
        return
    total = float(ops.max_time(events, seconds=True))
    report.add("reader", label, "passed", f"{len(events) // 3} events over {total:.2f} s")
    try:
        start, end = float(context.get("infill_start", 0.0)), float(context.get("infill_end", 0.0))
    except (TypeError, ValueError):
        return
    if "infill_start" in context and start >= total:
        report.add("span", "Span to fill", "failed", f"Fill From {start:g} s is past the end of the score ({total:.2f} s)")
    elif "infill_end" in context and end > score.seconds(score.total_ticks) + 1e-6:
        report.add("span", "Span to fill", "warning", f"Fill To {end:g} s runs past the score's {score.seconds(score.total_ticks):.2f} s")


def _check_nnsvs(report: _Report, score: Score, content: str, *_: Any) -> None:
    index = sung_track_index(score)
    assert index is not None  # target_content already refused a score without one
    track = score.tracks[index]
    others = [t.name for i, t in enumerate(score.tracks) if i != index and t.notes]
    if others:
        report.add("sung_track", "Sung track", "warning", f"NNSVS sings {track.name}; {', '.join(others)} are left out")
    else:
        report.add("sung_track", "Sung track", "passed", track.name)
    overlaps = overlapping_notes(track)
    if overlaps:
        report.add("monophonic", "One note at a time", "failed",
                   f"{len(overlaps)} overlaps, first at {where(score, overlaps[0][1].start)}")
    else:
        report.add("monophonic", "One note at a time", "passed")
    missing = [note for note in track.notes if not note.lyric]
    if missing:
        report.add("lyrics", "A syllable on every note", "failed",
                   f"{len(missing)} notes without a lyric, first at {where(score, missing[0].start)}")
    else:
        report.add("lyrics", "A syllable on every note", "passed")
    foreign = [note for note in track.notes if note.lyric and not KANA.match(note.lyric)]
    if foreign:
        report.add("kana", "Japanese kana lyrics", "failed",
                   f"{foreign[0].lyric!r} at {where(score, foreign[0].start)} is not kana; Sinsy's Japanese front end reads kana")
    elif not missing:
        report.add("kana", "Japanese kana lyrics", "passed")
    label = "Sinsy full-context labels"
    if overlaps or missing or foreign:
        report.add("reader", label, "skipped", "not run: fix the failures above first")
        return
    try:
        import pysinsy

        lines = _with_file(content, ".musicxml", lambda path: pysinsy.extract_fullcontext(str(path)))
    except ImportError as exc:
        report.add("reader", label, "skipped", _missing(exc))
        return
    except Exception as exc:  # noqa: BLE001
        report.add("reader", label, "failed", str(exc))
        return
    if not lines:
        report.add("reader", label, "failed", "Sinsy produced no labels from this score")
    else:
        report.add("reader", label, "passed", f"{len(lines)} full-context labels")


def _yue2_protocol(root: Path):
    path = root / "vendor" / "YuE2" / "src" / "yue2" / "protocol.py"
    if not path.is_file():
        return None
    name = "arrietty_score_yue2_protocol"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # dataclasses look their module up in sys.modules while the class body is built.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _check_yue2(report: _Report, score: Score, content: str, root: Path, context: dict[str, Any]) -> None:
    if str(context.get("cot", "full")) == "off":
        report.add("cot", "Chain of Thought", "failed", "YuE2 only takes an external score with Chain of Thought set to melody or full")
    vocal, instrument = yue2_voice_tracks(score)
    used = {id(vocal), id(instrument)}
    left = [track.name for track in score.tracks if track.notes and id(track) not in used]
    if left:
        report.add("voices", "Vocal and Ins voices", "warning",
                   f"YuE2 reads two melodies ({vocal.name}{', ' + instrument.name if instrument else ''}); {', '.join(left)} are left out")
    else:
        report.add("voices", "Vocal and Ins voices", "passed", f"Vocal: {vocal.name}; Ins: {instrument.name if instrument else 'rests'}")
    if any(note.lyric for track in score.tracks for note in track.notes):
        report.add("lyrics", "Lyrics", "warning", "YuE2 takes lyrics from the prompt; syllables in the score are not sent")
    try:
        counts = check_yue2_abc(content)
    except ScoreError as exc:
        report.add("dialect", "Native two-voice ABC", "failed", str(exc))
        return
    report.add("dialect", "Native two-voice ABC", "passed",
               f"{counts['bars']} bars; {counts['vocal_notes']} Vocal and {counts['ins_notes']} Ins notes")
    label = "YuE2 SongRequest"
    try:
        protocol = _yue2_protocol(root)
    except Exception as exc:  # noqa: BLE001
        report.add("request", label, "skipped", f"not checked: vendored protocol failed to import ({exc})")
        return
    if protocol is None:
        report.add("request", label, "skipped", "not checked: vendor/YuE2 is absent")
        return
    try:
        protocol.SongRequest(style="", lyrics="", cot="full", abc=content)
    except (TypeError, ValueError) as exc:
        report.add("request", label, "failed", str(exc))
        return
    report.add("request", label, "passed", "accepted as an external score with cot=full")
