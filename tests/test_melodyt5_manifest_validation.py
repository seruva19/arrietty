from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_melodyt5 import validate_melodyt5_config


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_is_required_only_for_training(tmp_path: Path) -> None:
    config = load_run_config(ROOT / "configs" / "melodyt5" / "example.yaml")
    config.dataset.manifest_csv = None
    with pytest.raises(ConfigError, match="training requires dataset.manifest_csv"):
        validate_melodyt5_config(config)

    config.run_mode = "generate"
    config.melodyt5.input_abc = "X:1\\nL:1/8\\nK:C\\nCDEF|\\n"
    validate_melodyt5_config(config)
