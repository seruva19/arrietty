"""Contract tests for the ``arrietty.configs`` / ``arrietty.assets`` layout and PEP 451 compat shim."""
from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

import arrietty
import arrietty.assets as assets_pkg
import arrietty.configs as configs_pkg

PKG_ROOT = Path(arrietty.__file__).resolve().parent


def test_package_root_module_count_and_subpackage_layouts() -> None:
    root_py = sorted(p.name for p in PKG_ROOT.glob("*.py"))
    cfg_names = sorted(i.name for i in pkgutil.iter_modules(configs_pkg.__path__) if not i.name.startswith("_"))
    asset_names = sorted(i.name for i in pkgutil.iter_modules(assets_pkg.__path__) if not i.name.startswith("_"))

    assert len(cfg_names) >= 103
    assert len(asset_names) >= 102
    # Only config.py, config_base.py, config_run.py remain at root; no per-backend config_* or *_assets files
    leftover_cfg = [n for n in root_py if n.startswith("config_") and n not in {"config_base.py", "config_run.py"}]
    leftover_assets = [n for n in root_py if n.endswith("_assets.py")]
    assert leftover_cfg == [], f"Unexpected root config_*.py modules: {leftover_cfg}"
    assert leftover_assets == [], f"Unexpected root *_assets.py modules: {leftover_assets}"


def test_all_moved_modules_preserve_identity_via_legacy_aliases() -> None:
    cfg_names = sorted(i.name for i in pkgutil.iter_modules(configs_pkg.__path__) if not i.name.startswith("_"))
    asset_names = sorted(i.name for i in pkgutil.iter_modules(assets_pkg.__path__) if not i.name.startswith("_"))

    for stem in cfg_names:
        canon = importlib.import_module(f"arrietty.configs.{stem}")
        alias = importlib.import_module(f"arrietty.config_{stem}")
        assert alias is canon
        assert sys.modules[f"arrietty.config_{stem}"] is canon
        assert canon.__name__ == f"arrietty.configs.{stem}"
        assert canon.__spec__ is not None and canon.__spec__.name == f"arrietty.configs.{stem}"
        assert getattr(arrietty, f"config_{stem}") is canon

    for stem in asset_names:
        canon = importlib.import_module(f"arrietty.assets.{stem}")
        alias = importlib.import_module(f"arrietty.{stem}_assets")
        assert alias is canon
        assert sys.modules[f"arrietty.{stem}_assets"] is canon
        assert canon.__name__ == f"arrietty.assets.{stem}"
        assert canon.__spec__ is not None and canon.__spec__.name == f"arrietty.assets.{stem}"
        assert getattr(arrietty, f"{stem}_assets") is canon


def test_mock_patch_on_legacy_alias_affects_canonical_module() -> None:
    from arrietty.configs import audiox as canon_cfg

    with mock.patch("arrietty.config_audiox.AudioXConfig", "patched-sentinel"):
        assert canon_cfg.AudioXConfig == "patched-sentinel"
    assert canon_cfg.AudioXConfig != "patched-sentinel"


def test_unknown_legacy_names_raise_standard_errors() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("arrietty.config_definitely_nonexistent_backend")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("arrietty.definitely_nonexistent_assets")
    with pytest.raises(AttributeError):
        getattr(arrietty, "config_definitely_nonexistent_backend")
    with pytest.raises(AttributeError):
        getattr(arrietty, "definitely_nonexistent_assets")


@pytest.mark.parametrize(
    ("module_name", "args", "expected_rc", "expected_snippet"),
    [
        ("arrietty.assets.stable_audio3", ["--help"], 0, "usage:"),
        ("arrietty.stable_audio3_assets", ["--help"], 0, "usage:"),
        ("arrietty.assets.diffsinger", [], 2, "usage: python -m arrietty.assets.diffsinger"),
        ("arrietty.diffsinger_assets", [], 2, "usage: python -m arrietty.assets.diffsinger"),
    ],
)
def test_python_m_execution_works_for_canonical_and_legacy_asset_cli(
    module_name: str,
    args: list[str],
    expected_rc: int,
    expected_snippet: str,
) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", module_name, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout + proc.stderr).lower()
    assert proc.returncode == expected_rc, f"{module_name} exited {proc.returncode}: {combined}"
    assert expected_snippet.lower() in combined


def test_component_integrity_package_files_exist() -> None:
    from arrietty.lada_band_codec_component import PACKAGE_FILES

    missing = [rel for rel in PACKAGE_FILES if not (PKG_ROOT / rel).is_file()]
    assert missing == [], f"Missing PACKAGE_FILES entries in installed arrietty package: {missing}"
