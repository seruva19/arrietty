import csv
from types import SimpleNamespace

from arrietty.data.dataset_validation import validate_canonical_dataset


def _manifest(tmp_path, rows):
    path = tmp_path / "manifest.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption", "audio_path", "mel_path", "latent_path"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_lumina_accepts_single_existing_source_without_id(tmp_path):
    (tmp_path / "clip.wav").write_bytes(b"test")
    manifest = _manifest(tmp_path, [{"caption": "piano", "audio_path": "clip.wav"}])
    report = validate_canonical_dataset(manifest, target_backend="lumina_t2music")
    assert report["compatible"]
    assert report["unknown_columns"] == []


def test_lumina_rejects_missing_or_ambiguous_source(tmp_path):
    manifest = _manifest(tmp_path, [
        {"caption": "piano"},
        {"caption": "strings", "audio_path": "a.wav", "mel_path": "a.npy"},
    ])
    report = validate_canonical_dataset(manifest, target_backend="lumina_t2music", check_files=False)
    assert not report["compatible"]
    assert [issue["code"] for issue in report["backends"][0]["issues"]] == ["invalid_source", "invalid_source"]


def test_lumina_source_must_match_configured_mode(tmp_path):
    (tmp_path / "mel.npy").write_bytes(b"test")
    manifest = _manifest(tmp_path, [{"caption": "piano", "mel_path": "mel.npy"}])
    config = SimpleNamespace(lumina_t2music=SimpleNamespace(
        data_mode="mel", caption_column="caption", audio_column="audio_path",
        mel_column="mel_path", latent_column="latent_path",
    ))
    assert validate_canonical_dataset(manifest, target_backend="lumina_t2music", config=config)["compatible"]
    assert not validate_canonical_dataset(manifest, target_backend="lumina_t2music")["compatible"]
