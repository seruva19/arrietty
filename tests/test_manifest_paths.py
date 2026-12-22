from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.data.manifest_paths import (
    GENERATION_MANIFEST_BACKENDS,
    GENERATION_MANIFEST_COLUMNS,
    materialize_manifest_paths,
    resolve_manifest_path,
)


def test_every_generation_manifest_consumer_has_a_selected_column() -> None:
    assert set(GENERATION_MANIFEST_COLUMNS) == GENERATION_MANIFEST_BACKENDS


@pytest.mark.parametrize(
    ("backend", "section", "mode"),
    [
        ("musegran", "musegran", "latent"),
        ("mulacover", "mulacover", "exact"),
    ],
)
def test_precomputed_training_does_not_require_unused_audio_path(
    tmp_path: Path, backend: str, section: str, mode: str,
) -> None:
    manifest = _manifest(tmp_path / "dataset.csv", "missing.wav")
    config = SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend=backend),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=None),
        **{section: SimpleNamespace(**{"data_mode" if backend == "musegran" else "token_source": mode})},
    )

    assert materialize_manifest_paths(config, tmp_path / "run") is None


def test_musegran_audio_training_defers_selected_audio_check_to_native_preflight(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path / "dataset.csv", "missing.wav")
    config = SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend="musegran"),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=None),
        musegran=SimpleNamespace(data_mode="audio"),
    )

    assert materialize_manifest_paths(config, tmp_path / "run") is None


def _config(manifest: Path, audio_dir: Path | None = None) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "paths",
            "output_dir": str(manifest.parent / "output"),
            "dataset": {"manifest_csv": str(manifest), "audio_dir": str(audio_dir) if audio_dir else None},
            "trainer": {
                "backend": "shao",
                "model_variant": "shao_v1",
                "vendor_repo": str(manifest.parent / "vendor" / "Shao"),
                "checkpoints_dir": str(manifest.parent / "checkpoints"),
            },
        }
    )


def _yue2_config(manifest: Path, *, objective: str, audio_dir: Path | None = None,
                 custom_columns: bool = False) -> RunConfig:
    yue2 = {"objective": objective}
    if custom_columns:
        yue2.update(audio_column="wave", semantic_tokens_column="codes", latents_column="vae")
    return RunConfig.from_dict(
        {
            "project_name": "yue2-paths",
            "output_dir": str(manifest.parent / "output"),
            "dataset": {"manifest_csv": str(manifest), "audio_dir": str(audio_dir) if audio_dir else None},
            "trainer": {
                "backend": "yue2", "model_variant": "YuE2-3B",
                "vendor_repo": str(manifest.parent / "vendor" / "YuE2"),
                "checkpoints_dir": str(manifest.parent / "checkpoints"),
            },
            "yue2": yue2,
        }
    )


def _songgen_config(manifest: Path) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "songgen-paths",
            "output_dir": str(manifest.parent / "output"),
            "dataset": {"manifest_csv": str(manifest), "max_duration": 30},
            "trainer": {
                "backend": "songgen",
                "model_variant": "interleaving_A_V",
                "vendor_repo": str(manifest.parent / "vendor" / "SongGen"),
                "checkpoints_dir": str(manifest.parent / "checkpoints"),
            },
            "songgen": {
                "vocal_audio_column": "lead_stem",
                "accompaniment_audio_column": "backing_stem",
            },
        }
    )


def _tunesformer_config(manifest: Path) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "tunesformer-paths",
            "output_dir": str(manifest.parent / "output"),
            "dataset": {"manifest_csv": str(manifest)},
            "trainer": {
                "backend": "tunesformer",
                "model_variant": "tunesformer-base",
                "checkpoints_dir": str(manifest.parent / "checkpoints"),
            },
            "tunesformer": {"abc_column": "score"},
        }
    )


def _songcomposer_config(manifest: Path, *, answer_column: str = "answer") -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "songcomposer-paths",
            "output_dir": str(manifest.parent / "output"),
            "dataset": {"manifest_csv": str(manifest)},
            "trainer": {
                "backend": "songcomposer",
                "model_variant": "songcomposer-pretrain",
                "checkpoints_dir": str(manifest.parent / "checkpoints"),
            },
            "songcomposer": {"answer_column": answer_column},
        }
    )


def _manifest(path: Path, audio_path: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "audio_path", "split"])
        writer.writeheader()
        writer.writerow({"id": "one", "audio_path": audio_path, "split": "train"})
    return path


def test_materializes_relative_audio_paths(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "one.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"RIFF")
    manifest = _manifest(tmp_path / "dataset.csv", "audio/one.wav")

    report = materialize_manifest_paths(_config(manifest), tmp_path / "run")

    assert report is not None
    resolved = Path(report["output_manifest"])
    assert str(audio.resolve()) in resolved.read_text(encoding="utf-8")


@pytest.mark.parametrize("answer_column", ["answer", "melody_answer"])
def test_songcomposer_materializes_relative_answer_path_before_manifest_moves(
    tmp_path: Path, answer_column: str,
) -> None:
    answer = tmp_path / "answers" / "one.txt"
    answer.parent.mkdir()
    answer.write_text("[(60, 1.0, 'la')]", encoding="utf-8")
    path_column = f"{answer_column}_path"
    manifest = tmp_path / "dataset.csv"
    manifest.write_text(
        f"question,{path_column}\nCompose,answers/one.txt\n",
        encoding="utf-8",
    )
    config = _songcomposer_config(manifest, answer_column=answer_column)

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_path_columns"] == [path_column]
    with config.dataset.manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row[path_column] == str(answer.resolve())


def test_songcomposer_missing_answer_path_fails_before_manifest_moves(tmp_path: Path) -> None:
    manifest = tmp_path / "dataset.csv"
    manifest.write_text("question,answer_path\nCompose,missing.txt\n", encoding="utf-8")
    config = _songcomposer_config(manifest)

    with pytest.raises(ConfigError, match=r"column answer_path"):
        materialize_manifest_paths(config, tmp_path / "run")

    assert config.dataset.manifest_csv == manifest
    assert not (tmp_path / "run/dataset.resolved.csv").exists()


def test_songcomposer_inline_answer_does_not_require_answer_path(tmp_path: Path) -> None:
    manifest = tmp_path / "dataset.csv"
    manifest.write_text("question,answer,answer_path\nCompose,inline melody,\n", encoding="utf-8")
    config = _songcomposer_config(manifest)

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    with config.dataset.manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row == {"question": "Compose", "answer": "inline melody", "answer_path": ""}


def test_sonicmaster_materializes_both_custom_pair_columns(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    degraded, clean = media / "degraded.wav", media / "clean.wav"
    degraded.write_bytes(b"RIFF")
    clean.write_bytes(b"RIFF")
    manifest = tmp_path / "dataset.csv"
    manifest.write_text("input_wav,clean_wav,caption\ndegraded.wav,clean.wav,restore clarity\n", encoding="utf-8")
    config = SimpleNamespace(
        run_mode="train", trainer=SimpleNamespace(backend="sonicmaster"),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=media),
        sonicmaster=SimpleNamespace(audio_column="input_wav", target_column="clean_wav"),
    )

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_path_columns"] == ["input_wav", "clean_wav"]
    with Path(report["output_manifest"]).open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["input_wav"] == str(degraded.resolve())
    assert row["clean_wav"] == str(clean.resolve())


def test_sonicmaster_missing_clean_pair_fails_before_resolved_manifest_write(tmp_path: Path) -> None:
    degraded = tmp_path / "degraded.wav"
    degraded.write_bytes(b"RIFF")
    manifest = tmp_path / "dataset.csv"
    manifest.write_text("audio_path,target_path,caption\ndegraded.wav,missing.wav,restore clarity\n", encoding="utf-8")
    config = SimpleNamespace(
        run_mode="train", trainer=SimpleNamespace(backend="sonicmaster"),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=None),
        sonicmaster=SimpleNamespace(audio_column="audio_path", target_column="target_path"),
    )

    with pytest.raises(ConfigError, match="column target_path"):
        materialize_manifest_paths(config, tmp_path / "run")
    assert config.dataset.manifest_csv == manifest
    assert not (tmp_path / "run/dataset.resolved.csv").exists()


def test_training_manifest_does_not_block_unrelated_generation(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path / "dataset.csv", "missing.wav")
    config = _config(manifest)
    config.run_mode = "generate"

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is None
    assert config.dataset.manifest_csv == manifest


def test_manifest_generation_still_materializes_its_selected_source(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "one.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"RIFF")
    manifest = _manifest(tmp_path / "dataset.csv", "audio/one.wav")
    config = _config(manifest)
    config.run_mode = "generate"
    config.trainer.backend = "pop2piano"

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert str(audio.resolve()) in Path(report["output_manifest"]).read_text(encoding="utf-8")


def test_generation_does_not_check_unused_columns_or_rows(tmp_path: Path) -> None:
    audio = tmp_path / "source.wav"
    audio.write_bytes(b"RIFF")
    manifest = tmp_path / "dataset.csv"
    manifest.write_text(
        "audio_path,midi_path\nsource.wav,missing.mid\nmissing.wav,missing.mid\n",
        encoding="utf-8",
    )
    config = _config(manifest)
    config.run_mode = "generate"
    config.trainer.backend = "pop2piano"

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_paths"] == 1
    assert report["resolved_path_columns"] == ["audio_path"]
    assert report["resolved_audio_paths"] == 1
    assert "missing.wav" in Path(report["output_manifest"]).read_text(encoding="utf-8")


def test_jukebox_generation_resolves_cache_not_unrelated_audio(tmp_path: Path) -> None:
    cache = tmp_path / "sample.pt"
    cache.touch()
    manifest = tmp_path / "dataset.csv"
    manifest.write_text("audio_path,jukebox_cache\nmissing.wav,sample.pt\n", encoding="utf-8")
    config = _config(manifest)
    config.run_mode = "generate"
    config.trainer.backend = "jukebox"

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_path_columns"] == ["jukebox_cache"]
    assert report["resolved_audio_paths"] == 0
    assert str(cache.resolve()) in Path(report["output_manifest"]).read_text(encoding="utf-8")


def test_direct_generation_source_ignores_stale_training_manifest(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path / "dataset.csv", "missing.wav")
    config = _config(manifest)
    config.run_mode = "generate"
    config.trainer.backend = "seedvc"
    config.seedvc.source_audio = tmp_path / "source.wav"

    assert materialize_manifest_paths(config, tmp_path / "run") is None
    assert config.dataset.manifest_csv == manifest


def test_songgen_rebases_custom_dual_stem_columns_with_manifest(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    mix = audio_dir / "mix.wav"
    vocal = audio_dir / "vocal.wav"
    accompaniment = audio_dir / "accompaniment.wav"
    for path in (mix, vocal, accompaniment):
        path.write_bytes(b"RIFF")
    manifest = tmp_path / "songgen.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "audio_path", "caption", "lyrics", "lead_stem", "backing_stem"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "id": "one",
                "audio_path": "audio/mix.wav",
                "caption": "dream pop",
                "lyrics": "la la",
                "lead_stem": "audio/vocal.wav",
                "backing_stem": "audio/accompaniment.wav",
            }
        )

    report = materialize_manifest_paths(_songgen_config(manifest), tmp_path / "run")

    assert report is not None
    with Path(report["output_manifest"]).open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["audio_path"] == str(mix.resolve())
    assert row["lead_stem"] == str(vocal.resolve())
    assert row["backing_stem"] == str(accompaniment.resolve())
    assert {"audio_path", "lead_stem", "backing_stem"} <= set(report["resolved_path_columns"])


def test_windows_path_uses_audio_dir_override(tmp_path: Path) -> None:
    audio_dir = tmp_path / "portable-audio"
    audio_dir.mkdir()
    audio = audio_dir / "one.wav"
    audio.write_bytes(b"RIFF")

    assert resolve_manifest_path(r"H:\dataset\one.wav", tmp_path, audio_dir) == audio.resolve()


def test_windows_path_without_mapping_has_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Audio Dir Override"):
        resolve_manifest_path(r"H:\dataset\one.wav", tmp_path)


def test_materializes_relative_symbolic_paths_without_audio_column(tmp_path: Path) -> None:
    score = tmp_path / "scores" / "one.abc"
    score.parent.mkdir()
    score.write_text("X:1\nK:C\nCDEF|", encoding="utf-8")
    manifest = tmp_path / "symbolic.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "abc_path", "split"])
        writer.writeheader()
        writer.writerow({"id": "one", "abc_path": "scores/one.abc", "split": "train"})

    report = materialize_manifest_paths(_config(manifest), tmp_path / "run")

    assert report is not None
    assert report["resolved_path_columns"] == ["abc_path"]
    assert str(score.resolve()) in Path(report["output_manifest"]).read_text(encoding="utf-8")


def test_materializes_only_tunesformer_file_cells_before_manifest_relocation(tmp_path: Path) -> None:
    relative = tmp_path / "scores" / "relative.abc"
    relative.parent.mkdir()
    relative.write_text("X:1\nK:C\nCDEF|", encoding="utf-8")
    absolute = tmp_path / "absolute.abc"
    absolute.write_text("X:2\nK:G\nGABc|", encoding="utf-8")
    inline = "X:3\nK:D\nDEFG|"
    manifest = tmp_path / "dataset.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "score", "unrelated"])
        writer.writeheader()
        writer.writerows(
            [
                {"id": "relative", "score": "scores/relative.abc", "unrelated": "keep.txt"},
                {"id": "absolute", "score": str(absolute), "unrelated": "keep.txt"},
                {"id": "inline", "score": inline, "unrelated": "keep.txt"},
            ]
        )

    report = materialize_manifest_paths(_tunesformer_config(manifest), tmp_path / "run")

    assert report is not None
    assert report["resolved_path_columns"] == ["score"]
    with Path(report["output_manifest"]).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["score"] == str(relative.resolve())
    assert rows[1]["score"] == str(absolute.resolve())
    assert rows[2]["score"] == inline
    assert {row["unrelated"] for row in rows} == {"keep.txt"}


def test_missing_tunesformer_file_cell_fails_before_relocated_manifest_write(tmp_path: Path) -> None:
    manifest = tmp_path / "dataset.csv"
    manifest.write_text("score\nmissing.abc\n", encoding="utf-8")
    output = tmp_path / "run" / "dataset.resolved.csv"

    with pytest.raises(ConfigError, match=r"row 2, column score: .*missing\.abc"):
        materialize_manifest_paths(_tunesformer_config(manifest), tmp_path / "run")

    assert not output.exists()


def test_yue2_relocates_custom_audio_semantic_and_latent_columns(tmp_path: Path) -> None:
    audio_dir = tmp_path / "relocated-audio"
    audio_dir.mkdir()
    audio = audio_dir / "clip.wav"
    audio.write_bytes(b"RIFF")
    tokens = tmp_path / "features" / "tokens.npy"
    latent = tmp_path / "features" / "latent.npy"
    tokens.parent.mkdir()
    tokens.write_bytes(b"tokens")
    latent.write_bytes(b"latent")
    manifest = tmp_path / "dataset.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "wave", "codes", "vae", "caption"])
        writer.writeheader()
        writer.writerow({"id": "one", "wave": "old/location/clip.wav", "codes": "features/tokens.npy",
                         "vae": "features/latent.npy", "caption": "keep me"})

    report = materialize_manifest_paths(
        _yue2_config(manifest, objective="joint", audio_dir=audio_dir, custom_columns=True),
        tmp_path / "run",
    )

    assert report is not None
    with Path(report["output_manifest"]).open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row == {"id": "one", "wave": str(audio.resolve()), "codes": str(tokens.resolve()),
                   "vae": str(latent.resolve()), "caption": "keep me"}
    assert {"wave", "codes", "vae"} <= set(report["resolved_path_columns"])
    assert report["resolved_audio_paths"] == 1


def test_yue2_semantic_only_allows_empty_audio(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens.npy"
    tokens.write_bytes(b"tokens")
    manifest = tmp_path / "semantic.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption", "wave", "codes"])
        writer.writeheader()
        writer.writerow({"caption": "song", "wave": "", "codes": "tokens.npy"})

    report = materialize_manifest_paths(_yue2_config(manifest, objective="semantic", custom_columns=True), tmp_path / "run")

    assert report is not None
    text = Path(report["output_manifest"]).read_text(encoding="utf-8")
    assert str(tokens.resolve()) in text


def test_yue2_latent_only_allows_empty_audio(tmp_path: Path) -> None:
    latent = tmp_path / "latent.npy"
    latent.write_bytes(b"latent")
    manifest = tmp_path / "latent.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption", "wave", "vae"])
        writer.writeheader()
        writer.writerow({"caption": "song", "wave": "", "vae": "latent.npy"})

    report = materialize_manifest_paths(_yue2_config(manifest, objective="acoustic", custom_columns=True), tmp_path / "run")

    assert report is not None
    text = Path(report["output_manifest"]).read_text(encoding="utf-8")
    assert str(latent.resolve()) in text
