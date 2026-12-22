from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(**sections):
    return SimpleNamespace(**sections)


def test_jukebox_uses_configured_column_skips_blanks_and_checks_retained_paths(tmp_path) -> None:
    cache = tmp_path / "cache.pt"
    cache.write_bytes(b"not deserialized by light validation")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("vq_cache\n  \ncache.pt\nmissing.pt\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="jukebox", config=_config(jukebox=SimpleNamespace(cache_column="vq_cache")),
    )

    backend = report["backends"][0]
    assert not backend["compatible"]
    assert [(issue["code"], issue.get("row")) for issue in backend["issues"]] == [("missing_file", 4)]


def test_jukebox_requires_configured_header_and_nonblank_entry(tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("other\nvalue\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend="jukebox")

    codes = [issue["code"] for issue in report["backends"][0]["issues"]]
    assert codes == ["missing_column", "missing_value"]


def test_phraseldm_validates_configured_latent_column_without_loading_models(tmp_path) -> None:
    latent = np.ones((8, 64), dtype=np.float32)
    np.save(tmp_path / "phrase.npy", latent)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("latent,midi\nphrase.npy,\n", encoding="utf-8")
    config = _config(phraseldm=SimpleNamespace(
        latent_column="latent", midi_column="midi", midi_key_normalized=False,
        vae_dir=None, tokenizer_dir=None,
    ))

    report = validate_canonical_dataset(manifest, target_backend="phraseldm", config=config)

    assert report["compatible"]
    assert report["backends"][0]["issues"] == []


def test_phraseldm_rejects_bad_xor_suffix_and_latent_contents(tmp_path) -> None:
    np.save(tmp_path / "bad.npy", np.ones((2, 63), dtype=np.float32))
    (tmp_path / "score.txt").write_text("not midi", encoding="utf-8")
    vae_dir = tmp_path / "vae"
    tokenizer_dir = tmp_path / "tokenizer"
    vae_dir.mkdir()
    tokenizer_dir.mkdir()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "latent_path,midi_path\n"
        ",\n"
        "bad.npy,\n"
        "bad.npy,score.mid\n"
        ",score.txt\n",
        encoding="utf-8",
    )

    config = _config(phraseldm=SimpleNamespace(
        latent_column="latent_path", midi_column="midi_path", midi_key_normalized=True,
        vae_dir=vae_dir, tokenizer_dir=tokenizer_dir,
    ))
    report = validate_canonical_dataset(manifest, target_backend="phraseldm", config=config)

    codes = [issue["code"] for issue in report["backends"][0]["issues"]]
    assert codes == ["invalid_source", "invalid_latent", "invalid_source", "invalid_format"]


def test_phraseldm_midi_requires_normalization_assets_and_existing_file(tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("latent_path,midi_path\n,score.mid\n", encoding="utf-8")
    config = _config(phraseldm=SimpleNamespace(
        latent_column="latent_path", midi_column="midi_path", midi_key_normalized=False,
        vae_dir=None, tokenizer_dir=None,
    ))

    report = validate_canonical_dataset(manifest, target_backend="phraseldm", config=config)

    codes = [issue["code"] for issue in report["backends"][0]["issues"]]
    assert codes == ["missing_file", "midi_not_normalized", "missing_config", "missing_config"]


def test_phraseldm_check_files_false_does_not_open_inputs_or_require_asset_directories(tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("latent_path,midi_path\nmissing.npy,\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="phraseldm", check_files=False,
    )

    assert report["compatible"]


def test_phraseldm_rejects_zip_archive_disguised_as_npy(tmp_path) -> None:
    archive = tmp_path / "archive.npy"
    with archive.open("wb") as handle:
        np.savez(handle, latent=np.ones((2, 64), dtype=np.float32))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("latent_path,midi_path\narchive.npy,\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend="phraseldm")

    assert [issue["code"] for issue in report["backends"][0]["issues"]] == ["invalid_latent"]
