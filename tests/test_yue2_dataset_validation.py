from __future__ import annotations

from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.config_training import DatasetConfig
from arrietty.data.dataset_validation import validate_canonical_dataset
from arrietty.data.pipeline import materialize_dataset_pipeline


def _config(manifest, *, objective="acoustic", steps=()):
    return SimpleNamespace(
        dataset=DatasetConfig(manifest_csv=manifest, preprocess_steps=list(steps)),
        trainer=SimpleNamespace(backend="yue2"), muse=SimpleNamespace(train_jsonl=None),
        yue2=SimpleNamespace(objective=objective, cot="off", caption_column="caption",
                             audio_column="audio_path", semantic_tokens_column="semantic_tokens_path",
                             latents_column="latents_path", abc_column="abc"),
    )


def test_yue2_semantic_validation_accepts_tokens_without_audio(tmp_path):
    (tmp_path / "tokens.npy").write_bytes(b"placeholder")
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,semantic_tokens_path\nsong,tokens.npy\n", encoding="utf-8")
    report = validate_canonical_dataset(manifest, target_backend="yue2", config=_config(manifest, objective="semantic"))
    assert report["compatible"]


def test_yue2_acoustic_validation_accepts_latents_without_audio(tmp_path):
    (tmp_path / "latent.npy").write_bytes(b"placeholder")
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,latents_path\nsong,latent.npy\n", encoding="utf-8")
    report = validate_canonical_dataset(manifest, target_backend="yue2", config=_config(manifest))
    assert report["compatible"]


def test_yue2_joint_reports_missing_features(tmp_path):
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption\nsong\n", encoding="utf-8")
    report = validate_canonical_dataset(manifest, target_backend="yue2", check_files=False,
                                        config=_config(manifest, objective="joint"))
    codes = {issue["code"] for issue in report["backends"][0]["issues"]}
    assert {"missing_column", "missing_value"} <= codes
    assert not report["compatible"]


def test_yue2_paired_validation_requires_and_accepts_both_stage_features(tmp_path):
    (tmp_path / "tokens.npy").write_bytes(b"placeholder")
    (tmp_path / "latent.npy").write_bytes(b"placeholder")
    manifest = tmp_path / "data.csv"
    manifest.write_text(
        "caption,semantic_tokens_path,latents_path\nsong,tokens.npy,latent.npy\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(
        manifest, target_backend="yue2", config=_config(manifest, objective="paired")
    )

    assert report["compatible"]


def test_yue2_audio_transform_rejects_cached_features(tmp_path):
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,audio_path,latents_path\nsong,a.wav,latent.npy\n", encoding="utf-8")
    steps = [{"type": "audio_resample", "params": {"sample_rate": 48000, "channels": "stereo"}}]
    config = _config(manifest, steps=steps)
    with pytest.raises(ConfigError, match="regenerate aligned features"):
        materialize_dataset_pipeline(config, tmp_path / "run")
