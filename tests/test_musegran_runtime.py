from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from arrietty.training import musegran


def test_default_adapter_targets_match_author_all_linear_contract() -> None:
    from arrietty.graph_templates import _format_adapter_targets
    from arrietty.model_backends import musegran as backend

    assert backend.ADAPTER_TARGETS == ("all-linear",)
    assert _format_adapter_targets(backend.ADAPTER_TARGETS) == "all-linear"


def _config(tmp_path: Path, variant: str = "musegran-qo") -> SimpleNamespace:
    section = SimpleNamespace(
        data_mode="latent", audio_column="audio", caption_column="caption", latent_column="latent",
        key_column="key", bpm_column="bpm", beat_path_column="beat", structure_column="structure",
        prompt="warm piano", negative_prompt="", duration_seconds=4.0, bpm=120.0, meter="4/4",
        music_key="C major", structure_segments_json="", steps=8, cfg_scale=3.0,
        sampler_type="dpmpp-3m-sde", sigma_min=0.3, sigma_max=20.0, seed=7,
    )
    return SimpleNamespace(
        musegran=section,
        trainer=SimpleNamespace(model_variant=variant, checkpoints_dir=tmp_path, vendor_repo=tmp_path),
    )


def test_metadata_uses_manifest_controls_and_wraps_structure(tmp_path: Path) -> None:
    section = _config(tmp_path, "musegran-co").musegran
    metadata = musegran._metadata(section, {
        "caption": "brass finale", "key": "D minor", "bpm": "96",
        "structure": '[{"label":"outro","start":0,"end":4}]',
    })
    assert metadata["prompt"] == "brass finale"
    assert metadata["music_key"] == "D minor"
    assert metadata["seconds_total"] == 4
    assert isinstance(metadata["seconds_total"], int)
    assert metadata["beat"]["bpm"] == 96
    assert metadata["beat"]["meter"] == 4
    assert metadata["structure"]["structure_infos"][0]["label"] == "outro"


def test_beat_file_is_routed_as_safe_upstream_beat_path(tmp_path: Path) -> None:
    import numpy as np

    section = _config(tmp_path).musegran
    beats = tmp_path / "beat.npy"
    np.save(beats, np.array([[0.0, 1.0], [0.5, 0.0]], dtype=np.float32))
    metadata = musegran._metadata(section, {"beat": beats.name}, manifest_dir=tmp_path)
    assert metadata["beat"] == {
        "beat_path": str(beats.resolve()), "meter": 4,
        "seconds_start": 0, "seconds_end": 4.0,
    }
    unsafe = tmp_path / "objects.npy"
    np.save(unsafe, np.array([["object", "array"]], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        musegran._metadata(section, {"beat": unsafe.name}, manifest_dir=tmp_path)


@pytest.mark.parametrize(("configured", "canonical"), [
    ("Qo", "musegran-qo"), ("Co", "musegran-co"),
    ("musegran-qo", "musegran-qo"), ("musegran-co", "musegran-co"),
])
def test_variant_config_names_normalize_to_asset_slugs(
    tmp_path: Path, configured: str, canonical: str,
) -> None:
    assert musegran._variant(_config(tmp_path, configured)) == canonical


@pytest.mark.parametrize("meter", ["", "common", "0/4", "-3"])
def test_invalid_meter_is_rejected(meter: str) -> None:
    with pytest.raises(Exception, match="meter"):
        musegran._meter_numerator(meter)


def test_asset_verification_precedes_vendor_model_construction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(tmp_path)
    constructed = False

    def forbidden_vendor(_: object) -> Path:
        nonlocal constructed
        constructed = True
        raise AssertionError("vendor inspection must not happen before verification")

    monkeypatch.setattr(musegran, "_vendor_root", forbidden_vendor)
    monkeypatch.setattr(musegran, "verify_musegran_converted", lambda *_: (_ for _ in ()).throw(RuntimeError("bad manifest")))
    with pytest.raises(RuntimeError, match="bad manifest"):
        musegran._load_model(config)
    assert not constructed


def test_runtime_source_never_loads_pickle_checkpoints() -> None:
    source = Path(musegran.__file__).read_text(encoding="utf-8")
    assert "torch.load(" not in source
    assert "verify_musegran_converted" in source
    assert "load_file(" in source


def test_variant_specific_yaml_is_selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vendor = tmp_path / "vendor"
    model_dir = vendor / "configs" / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "musegran_co.yaml").write_text("sample_rate: 44100\nsample_size: 1\n", encoding="utf-8")
    config = _config(tmp_path, "musegran-co")
    monkeypatch.setattr(musegran, "_vendor_root", lambda _: vendor)
    payload = musegran._model_config(config)
    assert payload["sample_size"] == 176400


def test_audio_examples_follow_upstream_pretransform_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    config = _config(tmp_path)
    config.musegran.data_mode = "audio"
    config.musegran.duration_seconds = 1.0
    config.dataset = SimpleNamespace(manifest_csv=tmp_path / "manifest.csv")
    (tmp_path / "manifest.csv").write_text(
        "audio,caption,key,bpm,beat,structure\nclip.wav,test,C major,120,,\n",
        encoding="utf-8",
    )
    # Three channels make truncation (upstream Stereo) distinguishable from averaging.
    loaded = torch.stack((torch.full((4,), 2.0), torch.full((4,), -2.0), torch.full((4,), 0.25)))
    fake_torchaudio = SimpleNamespace(
        load=lambda _: (loaded, 2),
        functional=SimpleNamespace(resample=lambda audio, source, target: audio.repeat_interleave(target // source, -1)),
    )
    monkeypatch.setitem(sys.modules, "torchaudio", fake_torchaudio)
    model = SimpleNamespace(
        sample_rate=4, io_channels=64,
        pretransform=SimpleNamespace(downsampling_ratio=2),
    )

    examples = musegran._load_examples(config, model)

    audio, metadata = examples[0]
    assert audio.shape == (2, 4)
    assert torch.equal(audio[0], torch.ones(4))
    assert torch.equal(audio[1], -torch.ones(4))
    assert metadata["seconds_total"] == 2
    assert metadata["style"] == {"audio": audio, "seconds_start": 0, "seconds_end": 1.0}


def test_latent_examples_use_floor_length_expected_by_upstream_conditioners(
    tmp_path: Path,
) -> None:
    import numpy as np

    config = _config(tmp_path)
    config.musegran.duration_seconds = 1.0
    config.dataset = SimpleNamespace(manifest_csv=tmp_path / "manifest.csv")
    (tmp_path / "manifest.csv").write_text(
        "latent,caption,key,bpm,beat,structure\nlatent.npy,test,C major,120,,\n",
        encoding="utf-8",
    )
    np.save(tmp_path / "latent.npy", np.ones((3, 9), dtype=np.float32))
    model = SimpleNamespace(
        sample_rate=5, io_channels=3,
        pretransform=SimpleNamespace(downsampling_ratio=2),
    )

    latent, _ = musegran._load_examples(config, model)[0]

    assert latent.shape == (3, 2)  # sample_size // downsampling_ratio, not round(2.5)
