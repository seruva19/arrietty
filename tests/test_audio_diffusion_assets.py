import json
from pathlib import Path

import pytest

from arrietty.audio_diffusion_assets import (
    _missing_diffusers_snapshot,
    download_audio_diffusion_checkpoints,
    missing_audio_diffusion_checkpoints,
)


def _write(path: Path, content: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _snapshot(root: Path, variant: str) -> Path:
    directory = root / variant
    components = {"scheduler", "text_encoder", "tokenizer", "unet", "vae", "vocoder"}
    if variant.startswith("audioldm2"):
        components |= {"feature_extractor", "language_model", "projection_model", "text_encoder_2", "tokenizer_2"}
    _write(directory / "model_index.json", json.dumps({name: ["library", "Class"] for name in components}))
    for name in components:
        if name == "scheduler":
            _write(directory / name / "scheduler_config.json", "{}")
        elif name == "feature_extractor":
            _write(directory / name / "preprocessor_config.json", "{}")
        elif name.startswith("tokenizer"):
            _write(directory / name / "tokenizer_config.json", "{}")
            _write(directory / name / "tokenizer.json", "{}")
        else:
            _write(directory / name / "config.json", "{}")
            filename = "diffusion_pytorch_model.safetensors" if name in {"projection_model", "unet", "vae"} else "model.safetensors"
            _write(directory / name / filename)
    return directory


def test_model_index_alone_does_not_mark_diffusers_snapshot_complete(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    _write(tmp_path / variant / "model_index.json", "{}")

    missing = _missing_diffusers_snapshot(tmp_path / variant, variant)

    assert missing
    assert f"{variant}/model_index.json (unet)" in missing


def test_audioldm_v1_uses_the_exact_immutable_inventory(tmp_path: Path) -> None:
    variant = "audioldm-s-full-v2"
    missing = missing_audio_diffusion_checkpoints(tmp_path, variant)
    assert f"{variant}/README.md" in missing
    assert f"{variant}/unet/diffusion_pytorch_model.safetensors" in missing


def test_non_object_model_index_is_rejected(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    _write(tmp_path / variant / "model_index.json", "[]")

    assert _missing_diffusers_snapshot(tmp_path / variant, variant) == [
        f"{variant}/model_index.json (invalid)"
    ]


def test_complete_audioldm2_snapshot_is_accepted_by_legacy_family_validator(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    _snapshot(tmp_path, variant)
    assert _missing_diffusers_snapshot(tmp_path / variant, variant) == []


def test_empty_component_weight_is_rejected(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    directory = _snapshot(tmp_path, variant)
    (directory / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(b"")

    assert f"{variant}/unet/model weights" in _missing_diffusers_snapshot(tmp_path / variant, variant)


def test_empty_preferred_safetensors_is_not_masked_by_bin_weight(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    directory = _snapshot(tmp_path, variant)
    preferred = directory / "unet" / "diffusion_pytorch_model.safetensors"
    preferred.write_bytes(b"")
    _write(directory / "unet" / "diffusion_pytorch_model.bin")

    assert f"{variant}/unet/model weights" in _missing_diffusers_snapshot(tmp_path / variant, variant)


def test_weight_index_requires_every_nonempty_shard(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    directory = _snapshot(tmp_path, variant)
    weights = directory / "language_model" / "model.safetensors"
    weights.unlink()
    _write(
        directory / "language_model" / "model.safetensors.index.json",
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
    )
    _write(directory / "language_model" / "model-00001-of-00002.safetensors")

    assert f"{variant}/language_model/model weights" in _missing_diffusers_snapshot(tmp_path / variant, variant)


def test_weight_index_rejects_non_weight_and_nested_references(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    for reference in ("config.json", "nested/model.safetensors", r"nested\model.safetensors", "../model.safetensors"):
        directory = _snapshot(tmp_path, variant)
        (directory / "language_model" / "model.safetensors").unlink()
        _write(
            directory / "language_model" / "model.safetensors.index.json",
            json.dumps({"weight_map": {"a": reference}}),
        )
        target = directory / "language_model" / reference
        _write(target)

        assert f"{variant}/language_model/model weights" in _missing_diffusers_snapshot(tmp_path / variant, variant)


def test_transformer_component_rejects_diffusers_weight_filename(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    directory = _snapshot(tmp_path, variant)
    (directory / "text_encoder" / "model.safetensors").unlink()
    _write(directory / "text_encoder" / "diffusion_pytorch_model.safetensors")

    assert f"{variant}/text_encoder/model weights" in _missing_diffusers_snapshot(tmp_path / variant, variant)


def test_safetensors_index_takes_priority_over_binary_weight(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    directory = _snapshot(tmp_path, variant)
    (directory / "unet" / "diffusion_pytorch_model.safetensors").unlink()
    _write(directory / "unet" / "diffusion_pytorch_model.safetensors.index.json", "{}")
    _write(directory / "unet" / "diffusion_pytorch_model.bin")

    assert f"{variant}/unet/model weights" in _missing_diffusers_snapshot(tmp_path / variant, variant)


def test_non_mapping_weight_map_is_rejected_without_crashing(tmp_path: Path) -> None:
    variant = "audioldm2-full"
    directory = _snapshot(tmp_path, variant)
    (directory / "language_model" / "model.safetensors").unlink()
    _write(directory / "language_model" / "model.safetensors.index.json", json.dumps({"weight_map": []}))

    assert f"{variant}/language_model/model weights" in _missing_diffusers_snapshot(tmp_path / variant, variant)


def test_partial_audioldm_snapshot_is_never_replaced(tmp_path: Path, monkeypatch) -> None:
    variant = "audioldm-s-full-v2"
    directory = tmp_path / variant
    _write(directory / "model_index.json", "{}")
    calls = []
    monkeypatch.setattr(
        "arrietty.audio_diffusion_assets.snapshot_download",
        lambda **kwargs: calls.append(kwargs),
    )

    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        download_audio_diffusion_checkpoints(tmp_path, variant)
    assert calls == []


def test_tango_marker_does_not_hide_missing_model_files(tmp_path: Path) -> None:
    directory = tmp_path / "tango2"
    _write(directory / "main_config.json", "{}")
    missing = missing_audio_diffusion_checkpoints(tmp_path, "tango2")
    assert "tango2/pytorch_model_main.bin" in missing
    assert "tango2/pytorch_model_vae.bin" in missing
    assert "tango2/pytorch_model_stft.bin" in missing
    assert "tango2/vae_config.json" in missing
    assert "tango2/stft_config.json" in missing


def _tango_snapshot(root: Path, variant: str) -> Path:
    directory = root / variant
    for name in ("vae_config.json", "stft_config.json"):
        _write(directory / name, "{}")
    _write(directory / "main_config.json", json.dumps({
        "text_encoder_name": "google/flan-t5-large",
        "scheduler_name": "sd2-community/stable-diffusion-2-1",
    }))
    for name in ("pytorch_model_main.bin", "pytorch_model_vae.bin", "pytorch_model_stft.bin"):
        _write(directory / name)
    return directory


def test_tango_complete_model_still_requires_managed_nested_assets(tmp_path: Path) -> None:
    _tango_snapshot(tmp_path, "tango2")

    missing = missing_audio_diffusion_checkpoints(tmp_path, "tango2")

    assert "tango_shared/flan-t5-large" in missing
    assert "tango_shared/schedulers/sd2-community--stable-diffusion-2-1" in missing


def test_tango_nested_assets_download_at_pinned_revisions(tmp_path: Path, monkeypatch) -> None:
    _tango_snapshot(tmp_path, "tango2")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        destination = Path(kwargs["local_dir"]); destination.mkdir(parents=True, exist_ok=True)
        if kwargs["repo_id"] == "google/flan-t5-large":
            for name in ("config.json", "model.safetensors", "tokenizer_config.json", "spiece.model"):
                _write(destination / name)
        else:
            _write(destination / "scheduler" / "scheduler_config.json", "{}")

    monkeypatch.setattr("arrietty.audio_diffusion_assets.snapshot_download", download)
    result = download_audio_diffusion_checkpoints(tmp_path, "tango2")

    assert [call["revision"] for call in calls] == [
        "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a",
        "bb2154823665391b4fb29b0b9cf82a198964ee05",
    ]
    assert set(result) == {"flan_t5", "scheduler"}


def test_tango_runtime_rewrites_exact_nested_ids_to_local_paths(tmp_path: Path) -> None:
    from arrietty.training.audio_diffusion_runtime import _localize_tango_config

    result = _localize_tango_config({
        "text_encoder_name": "google/flan-t5-large",
        "scheduler_name": "sd2-community/stable-diffusion-2-1",
    }, tmp_path)

    assert result["text_encoder_name"] == str((tmp_path / "tango_shared" / "flan-t5-large").resolve())
    assert result["text_encoder_name"].endswith("flan-t5-large")
    assert result["scheduler_name"] == str(
        (tmp_path / "tango_shared" / "schedulers" / "sd2-community--stable-diffusion-2-1").resolve()
    )
