from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_themetransformer import validate_themetransformer_config


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_is_required_only_for_training(tmp_path: Path) -> None:
    config = load_run_config(ROOT / "configs" / "themetransformer" / "example.yaml")
    config.dataset.manifest_csv = None
    with pytest.raises(ConfigError, match="training requires dataset.manifest_csv"):
        validate_themetransformer_config(config)

    config.run_mode = "generate"
    theme_midi = tmp_path / "theme.mid"
    theme_midi.touch()
    config.themetransformer.theme_midi = theme_midi
    validate_themetransformer_config(config)
