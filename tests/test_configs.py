"""Every shipped config under configs/ must be valid YAML.

A malformed example config would break copy-paste onboarding, so we parse each one
with yaml.safe_load and assert it yields a mapping.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml


def test_config_aggregator_exports_every_public_config_class() -> None:
    import arrietty.config as config_module

    public_configs = {name for name in vars(config_module) if name.endswith("Config")}
    assert public_configs <= set(config_module.__all__)


def _config_files() -> list[Path]:
    root = Path(__file__).resolve().parent.parent
    return sorted((root / "configs").rglob("*.yaml"))


CONFIG_FILES = _config_files()


def test_configs_directory_is_not_empty() -> None:
    assert CONFIG_FILES, "no configs/**/*.yaml found"


@pytest.mark.parametrize("config_path", CONFIG_FILES, ids=lambda p: p.name)
def test_config_parses_as_yaml(config_path: Path) -> None:
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    assert isinstance(payload, dict), f"{config_path} did not parse to a mapping"
