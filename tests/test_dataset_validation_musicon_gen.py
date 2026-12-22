from __future__ import annotations

from types import SimpleNamespace

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(**overrides):
    defaults = {
        "caption_column": "caption", "chord_column": "chords",
        "chord_path_column": "chord_path", "beat_path_column": "beats_path",
        "bpm_column": "bpm", "meter_column": "meter",
    }
    defaults.update(overrides)
    return SimpleNamespace(musicon_gen=SimpleNamespace(**defaults))


def test_musicon_gen_accepts_configured_columns_and_selected_existing_paths(tmp_path) -> None:
    for name in ("audio.wav", "chords.lab", "beats.npy"):
        (tmp_path / name).write_bytes(b"light preflight does not decode this")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,text,harmony,harmony_file,rhythm_file,tempo,meter_value\n"
        "audio.wav,track,,chords.lab,beats.npy,120,4\n",
        encoding="utf-8",
    )
    config = _config(
        caption_column="text", chord_column="harmony", chord_path_column="harmony_file",
        beat_path_column="rhythm_file", bpm_column="tempo", meter_column="meter_value",
    )

    report = validate_canonical_dataset(manifest, target_backend="musicon_gen", config=config)

    assert report["compatible"]
    assert report["backends"][0]["issues"] == []


def test_musicon_gen_skips_native_unusable_rows_and_requires_one_usable_row(tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,chords\n"
        ",caption,C\n"
        "audio.wav,,C\n"
        "audio.wav,caption,\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="musicon_gen")

    issues = report["backends"][0]["issues"]
    assert [(issue["code"], issue.get("row")) for issue in issues] == [("missing_value", None)]


def test_musicon_gen_checks_only_paths_selected_by_usable_rows(tmp_path) -> None:
    (tmp_path / "audio.wav").write_bytes(b"audio")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,chords,chord_path,beats_path\n"
        "missing-skipped.wav,,C,,missing-skipped.npy\n"
        "audio.wav,caption,C,,missing-beats.npy\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="musicon_gen")

    issues = report["backends"][0]["issues"]
    assert [(issue["code"], issue.get("row"), issue.get("field")) for issue in issues] == [
        ("missing_file", 3, "beats_path"),
    ]


def test_musicon_gen_rejects_bad_numbers_and_inline_chord_grammar(tmp_path) -> None:
    (tmp_path / "audio.wav").write_bytes(b"audio")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,chords,bpm,meter\n"
        "audio.wav,caption,H:maj,fast,0\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="musicon_gen")

    assert [issue["code"] for issue in report["backends"][0]["issues"]] == [
        "invalid_number", "invalid_number", "invalid_chords",
    ]


def test_musicon_gen_check_files_false_does_not_decode_or_open_media(tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,chords,chord_path,beats_path\n"
        "missing.wav,caption,,missing.lab,missing.npy\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(
        manifest, target_backend="musicon_gen", check_files=False,
    )

    assert report["compatible"]


def test_musicon_gen_reports_whitespace_paths_that_pass_native_initial_filter(tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,chords,chord_path\n"
        "   ,caption,C,\n"
        "missing.wav,caption,,   \n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(
        manifest, target_backend="musicon_gen", check_files=False,
    )

    issues = report["backends"][0]["issues"]
    assert [(issue["code"], issue.get("row")) for issue in issues] == [
        ("missing_value", 2), ("invalid_chords", 3),
    ]
