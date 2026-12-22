from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arrietty.data.noncanonical_validation import validate_noncanonical_dataset


def _config(backend: str, **values: object) -> SimpleNamespace:
    return SimpleNamespace(trainer=SimpleNamespace(backend=backend),
                           **{backend: SimpleNamespace(**values)})


def test_deepafx_manifest_contract(tmp_path: Path) -> None:
    (tmp_path / "clean.wav").touch()
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("recording_wav_path\nclean.wav\n", encoding="utf-8")
    assert validate_noncanonical_dataset(
        _config("deepafx_st", paired_manifest_csv=manifest))["compatible"]
    manifest.write_text("source,target\na,b\n", encoding="utf-8")
    report = validate_noncanonical_dataset(_config("deepafx_st", paired_manifest_csv=manifest))
    assert {item["code"] for item in report["issues"]} == {"invalid_columns"}


def test_diffsinger_checks_native_row_and_wav(tmp_path: Path) -> None:
    (tmp_path / "wavs").mkdir()
    (tmp_path / "wavs" / "song.wav").touch()
    transcription = tmp_path / "transcriptions.txt"
    transcription.write_text("song|lyrics|a a|A3 A3|.5 .5|.5 .5|0 0\n", encoding="utf-8")
    assert validate_noncanonical_dataset(_config("diffsinger", raw_data_dir=tmp_path))["compatible"]
    transcription.write_text("song|bad\n", encoding="utf-8")
    assert not validate_noncanonical_dataset(_config("diffsinger", raw_data_dir=tmp_path))["compatible"]


def test_folkrnn_is_utf8_blocks_not_vocab_proof(tmp_path: Path) -> None:
    corpus = tmp_path / "tunes.txt"
    corpus.write_text("X:1 K:C C D\n\nX:2 K:G G A\n", encoding="utf-8")
    report = validate_noncanonical_dataset(_config("folkrnn", abc_corpus_path=corpus))
    assert report["compatible"] and "not loaded" in report["limitations"][0]
    corpus.write_bytes(b"\xff")
    assert not validate_noncanonical_dataset(_config("folkrnn", abc_corpus_path=corpus))["compatible"]


def test_rule_guided_path_class_and_shape(tmp_path: Path) -> None:
    roll = tmp_path / "roll.npy"
    np.save(roll, np.zeros((3, 128, 2689), dtype=np.uint8))
    csvs = []
    for name in ("train.csv", "test.csv"):
        path = tmp_path / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["midi_filename", "classes"])
            writer.writeheader()
            writer.writerow({"midi_filename": str(roll.resolve()), "classes": "2"})
        csvs.append(path)
    config = _config("rule_guided_music", train_csv=csvs[0], test_csv=csvs[1])
    assert validate_noncanonical_dataset(config)["compatible"]
    np.save(roll, np.zeros((3, 128, 100), dtype=np.uint8))
    report = validate_noncanonical_dataset(config)
    assert not report["compatible"]
    assert {item["code"] for item in report["issues"]} == {"invalid_piano_roll_shape"}


def test_rule_guided_rejects_npz_disguised_as_npy(tmp_path: Path) -> None:
    roll = tmp_path / "roll.npy"
    with roll.open("wb") as stream:
        np.savez(stream, roll=np.zeros((3, 128, 2689), dtype=np.uint8))
    csvs = []
    for name in ("train.csv", "test.csv"):
        path = tmp_path / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["midi_filename", "classes"])
            writer.writeheader()
            writer.writerow({"midi_filename": str(roll.resolve()), "classes": "2"})
        csvs.append(path)
    report = validate_noncanonical_dataset(_config("rule_guided_music", train_csv=csvs[0], test_csv=csvs[1]))
    assert not report["compatible"]
    assert {item["code"] for item in report["issues"]} == {"invalid_piano_roll_format"}


def test_unsupported_backend_is_explicit() -> None:
    report = validate_noncanonical_dataset(_config("other"))
    assert not report["compatible"]
    assert report["issues"][0]["severity"] == "error"
