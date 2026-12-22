from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_musicon_gen import validate_musicon_gen_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["train", "generate"])
def test_manifest_is_required_for_training_and_generation(tmp_path: Path, mode: str) -> None:
    config = load_run_config(ROOT / "configs" / "musicon_gen" / "example.yaml")
    config.run_mode = mode
    config.dataset.manifest_csv = None
    with pytest.raises(ConfigError, match=r"requires dataset\.manifest_csv"):
        validate_musicon_gen_config(config)


@pytest.mark.parametrize("mode", ["train", "generate"])
def test_control_manifest_is_valid_without_generation_audio(tmp_path: Path, mode: str) -> None:
    config = load_run_config(ROOT / "configs" / "musicon_gen" / "example.yaml")
    config.run_mode = mode
    manifest = tmp_path / "controls.csv"
    manifest.write_text("caption,chords,bpm,meter\nKnown chord,C,120,4\n", encoding="utf-8")
    config.dataset.manifest_csv = manifest
    validate_musicon_gen_config(config)
    assert config.dataset.manifest_csv == manifest
