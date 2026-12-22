from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_sonicmaster import validate_sonicmaster_config


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_is_required_only_for_training(tmp_path: Path) -> None:
    config = load_run_config(ROOT / "configs" / "sonicmaster" / "example.yaml")
    config.dataset.manifest_csv = None
    with pytest.raises(ConfigError, match="training requires dataset.manifest_csv"):
        validate_sonicmaster_config(config)

    config.run_mode = "generate"
    source_audio = tmp_path / "source.wav"
    source_audio.touch()
    config.sonicmaster.source_audio = source_audio
    validate_sonicmaster_config(config)
