from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from arrietty.config_base import ConfigError
from arrietty.musicon_chords import (
    PITCH_CLASSES, QUALITY_INTERVALS, _CHORD_RE, chord_pitch_indices,
)


@pytest.mark.parametrize(
    ("quality", "expected"),
    [
        ("maj", (0, 4, 7)),
        ("min", (0, 3, 7)),
        ("m", (0, 3, 7)),
        ("dim", (0, 3, 6)),
        ("aug", (0, 4, 8)),
        ("sus2", (0, 2, 7)),
        ("sus4", (0, 5, 7)),
        ("7", (0, 4, 7, 10)),
        ("maj7", (0, 4, 7, 11)),
        ("min7", (0, 3, 7, 10)),
        ("m7", (0, 3, 7, 10)),
        ("major", (0, 4, 7)),
        ("minor", (0, 3, 7)),
        ("minor7", (0, 3, 7, 10)),
        ("major7", (0, 4, 7, 11)),
    ],
)
@pytest.mark.parametrize("separator", ["", ":"])
def test_quality_grammar(
    quality: str, expected: tuple[int, ...], separator: str,
) -> None:
    assert chord_pitch_indices(f"C{separator}{quality}") == expected
    assert chord_pitch_indices(f"c{separator}{quality.upper()}") == expected


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("C", (0, 4, 7)),
        ("D", (2, 6, 9)),
        ("E", (4, 8, 11)),
        ("F", (5, 9, 0)),
        ("G", (7, 11, 2)),
        ("A", (9, 1, 4)),
        ("B", (11, 3, 6)),
        ("Cb", (11, 3, 6)),
        ("B#", (0, 4, 7)),
        ("c#min7", (1, 4, 8, 11)),
        ("A:min/G", (9, 0, 4)),
        (" F#maj7/(ignored) ", (6, 10, 1, 5)),
        ("C/H", (0, 4, 7)),
        ("C/anything with spaces", (0, 4, 7)),
    ],
)
def test_roots_accidentals_and_ignored_slash(
    label: str, expected: tuple[int, ...],
) -> None:
    assert chord_pitch_indices(label) == expected


@pytest.mark.parametrize(
    "label", ["", " ", "\t\n", "N", "n", "NC", "nc", "NO_CHORD", "no_chord", " No_ChOrD "],
)
def test_no_chord_labels(label: str) -> None:
    assert chord_pitch_indices(label) == ()


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ("H", "Unsupported MusiConGen chord label: 'H'"),
        ("  H:maj  ", "Unsupported MusiConGen chord label: '  H:maj  '"),
        ("C/", "Unsupported MusiConGen chord label: 'C/'"),
        ("C//G", "Unsupported MusiConGen chord label: 'C//G'"),
        ("C:(maj)", "Unsupported MusiConGen chord label: 'C:(maj)'"),
        ("N/G", "Unsupported MusiConGen chord label: 'N/G'"),
        ("C:", "Unsupported MusiConGen chord quality in 'C:'"),
        ("C::maj", "Unsupported MusiConGen chord quality in 'C::maj'"),
        ("C:9", "Unsupported MusiConGen chord quality in 'C:9'"),
        ("C##", "Unsupported MusiConGen chord quality in 'C##'"),
        ("CB", "Unsupported MusiConGen chord quality in 'CB'"),
        ("C:add9", "Unsupported MusiConGen chord quality in 'C:add9'"),
    ],
)
def test_invalid_labels_preserve_error_class_and_message(label: str, message: str) -> None:
    with pytest.raises(ConfigError) as error:
        chord_pitch_indices(label)
    assert str(error.value) == message


def test_training_vector_matches_parser_when_torch_is_available() -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is an optional training dependency")
    import torch

    from arrietty.training.musicon_gen_conditioning import (
        PITCH_CLASSES as training_pitch_classes,
        QUALITY_INTERVALS as training_quality_intervals,
        _CHORD_RE as training_chord_re,
        chord_to_pitch_classes,
    )

    assert training_pitch_classes is PITCH_CLASSES
    assert training_quality_intervals is QUALITY_INTERVALS
    assert training_chord_re is _CHORD_RE
    for label in ("", "N", "nc", "NO_CHORD", "C", "C:MAJOR7", "Cb:dim", "a:min/G", "F#maj7/H", "C7"):
        indices = chord_pitch_indices(label)
        vector = chord_to_pitch_classes(label)
        assert isinstance(vector, torch.Tensor)
        assert vector.shape == (12,)
        assert vector.dtype == torch.float32
        assert vector.tolist() == [float(index in indices) for index in range(12)]
    for label in ("H", "C/", "C:9"):
        with pytest.raises(ConfigError) as pure_error:
            chord_pitch_indices(label)
        with pytest.raises(ConfigError) as training_error:
            chord_to_pitch_classes(label)
        assert training_error.value.args == pure_error.value.args


_BLOCK_TORCH = r"""
import importlib
import importlib.abc
import json
from pathlib import Path
import sys


def is_torch(name):
    return name == "torch" or name.startswith("torch.")


if any(is_torch(name) for name in sys.modules):
    raise AssertionError("torch was already loaded before installing the blocker")


class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if is_torch(fullname):
            raise ModuleNotFoundError("torch blocked by test", name=fullname)
        return None


sys.meta_path.insert(0, BlockTorch())
try:
    importlib.import_module("torch")
except ModuleNotFoundError as exc:
    if exc.name != "torch" or str(exc) != "torch blocked by test":
        raise
else:
    raise AssertionError("torch import blocker did not intercept the import")

from arrietty.data.dataset_validation import validate_canonical_dataset

target, missing, controls = sys.argv[1:]
reports = [
    validate_canonical_dataset(Path(path), target_backend=target, check_files=True)
    for path in (missing, controls)
]
if any(is_torch(name) for name in sys.modules):
    raise AssertionError("validation loaded torch")
if "arrietty.training.musicon_gen_conditioning" in sys.modules:
    raise AssertionError("validation loaded MusiConGen training conditioning")
print("REPORTS=" + json.dumps(reports))
"""


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("target", ["musicon_gen", "all"])
def test_canonical_validation_with_torch_blocked(tmp_path: Path, target: str) -> None:
    (tmp_path / "clip.wav").write_bytes(b"placeholder")
    (tmp_path / "chords.lab").write_text("0 1 C\n", encoding="utf-8")
    missing = tmp_path / "missing.csv"
    missing.write_text(
        "id,audio_path,caption,duration_sec,split\n"
        "track,clip.wav,,42,train\n",
        encoding="utf-8",
    )
    controls = tmp_path / "controls.csv"
    fields = ("id", "audio_path", "caption", "chords", "chord_path", "split")
    control_rows = [
        ("valid", "clip.wav", "music", "C:maj7/H,A:min/G N,NO_CHORD", "", "train"),
        ("bad-quality", "clip.wav", "music", "C,C:9 G", "", "train"),
        ("bad-label", "clip.wav", "music", "H:maj", "", "train"),
        ("blank-audio", "  ", "music", "NC", "", "train"),
        ("from-file", "clip.wav", "music", "H:maj", "chords.lab", "train"),
        ("no-labels", "clip.wav", "music", ",,", "", "train"),
    ]
    with controls.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(control_rows)

    before_files = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    before_rows = {path.name: _read_rows(path) for path in (missing, controls)}
    assert [tuple(row[field] for field in fields) for row in before_rows[controls.name]] == control_rows

    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo_root / "src"), env.get("PYTHONPATH", "")) if part
    )
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, "-B", "-c", _BLOCK_TORCH, target, str(missing), str(controls)],
        cwd=repo_root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    markers = [line[len("REPORTS="):] for line in result.stdout.splitlines() if line.startswith("REPORTS=")]
    assert len(markers) == 1, result.stdout
    missing_report, controls_report = json.loads(markers[0])

    assert missing_report["manifest"] == str(missing.resolve())
    assert controls_report["manifest"] == str(controls.resolve())
    assert missing_report["examples"] == 1
    assert controls_report["examples"] == len(control_rows)
    assert controls_report["columns"] == sorted(fields)
    for report in (missing_report, controls_report):
        assert report["target_backend"] == target
        assert report["compatible"] is False
        assert report["compatibility_status"] == "incompatible"
        if target == "musicon_gen":
            assert [item["backend"] for item in report["backends"]] == ["musicon_gen"]

    missing_by_backend = {item["backend"]: item for item in missing_report["backends"]}
    controls_by_backend = {item["backend"]: item for item in controls_report["backends"]}
    missing_musicon = missing_by_backend["musicon_gen"]
    controls_musicon = controls_by_backend["musicon_gen"]
    for item, error_count in ((missing_musicon, 2), (controls_musicon, 4)):
        assert item["compatible"] is False
        assert item["compatibility_status"] == "incompatible"
        assert item["schema_status"] == "supported"
        assert item["error_count"] == error_count

    assert missing_musicon["issues"] == [
        {
            "severity": "error", "code": "missing_column",
            "message": "MusiConGen needs an inline chord or chord-path column.",
            "suggestion": "Add chords or chord_path to the manifest.", "field": "chords",
        },
        {
            "severity": "error", "code": "missing_value",
            "message": "MusiConGen manifest has no rows with audio, caption, and chord controls.",
            "suggestion": "Populate audio, caption, and inline chords or a chord path in at least one row.",
        },
    ]
    chord_suggestion = "Use a chord label supported by the MusiConGen conditioning grammar."
    assert controls_musicon["issues"] == [
        {
            "severity": "error", "code": "invalid_chords",
            "message": "Unsupported MusiConGen chord quality in 'C:9'",
            "suggestion": chord_suggestion, "row": 3, "field": "chords",
        },
        {
            "severity": "error", "code": "invalid_chords",
            "message": "Unsupported MusiConGen chord label: 'H:maj'",
            "suggestion": chord_suggestion, "row": 4, "field": "chords",
        },
        {
            "severity": "error", "code": "missing_value",
            "message": "MusiConGen audio path is empty.",
            "suggestion": "Populate audio_path with a local audio path.", "row": 5, "field": "audio_path",
        },
        {
            "severity": "error", "code": "invalid_chords",
            "message": "MusiConGen inline chord text is empty.",
            "suggestion": "Provide whitespace-separated bars containing comma-separated chord labels.",
            "row": 7, "field": "chords",
        },
    ]
    if target == "all":
        assert missing_by_backend["shao"]["compatible"] is True
        assert {issue["code"] for issue in missing_by_backend["musicgen"]["issues"]} == {
            "missing_conditioning", "duration_too_long",
        }
        assert missing_by_backend["funmusic"]["issues"][0]["suggestion"]
        assert missing_by_backend["muse"]["issues"][0]["code"] == "preprocessing_required"

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()} == before_files
    assert {path.name: _read_rows(path) for path in (missing, controls)} == before_rows
