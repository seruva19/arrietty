import csv
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_tunesformer import validate_tunesformer_config
from arrietty.training.tunesformer_data import TunesFormerManifestDataset


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_is_required_only_for_training(tmp_path: Path) -> None:
    config = load_run_config(ROOT / "configs" / "tunesformer" / "example.yaml")
    config.dataset.manifest_csv = None
    with pytest.raises(ConfigError, match="training requires dataset.manifest_csv"):
        validate_tunesformer_config(config)

    config.run_mode = "generate"
    validate_tunesformer_config(config)


def test_manifest_abc_paths_are_resolved_from_manifest_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir = tmp_path / "corpus"
    manifest_dir.mkdir()
    relative_abc = manifest_dir / "relative.abc"
    absolute_abc = tmp_path / "absolute.abc"
    relative_abc.write_text("X:1\nT:Relative\nK:C\nC D E F|", encoding="utf-8")
    absolute_abc.write_text("X:2\nT:Absolute\nK:G\nG A B c|", encoding="utf-8")
    inline_abc = "X:3\nT:Inline\nK:D\nD E F G|"
    manifest = manifest_dir / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("abc", "control_code"))
        writer.writeheader()
        writer.writerows(
            [
                {"abc": relative_abc.name, "control_code": "S:1\nB:1"},
                {"abc": str(absolute_abc), "control_code": "S:1\nB:1"},
                {"abc": inline_abc, "control_code": "S:1\nB:1"},
            ]
        )

    worker_dir = tmp_path / "unrelated-worker-cwd"
    worker_dir.mkdir()
    monkeypatch.chdir(worker_dir)
    config = load_run_config(ROOT / "configs" / "tunesformer" / "example.yaml")
    config.dataset.manifest_csv = manifest
    dataset = TunesFormerManifestDataset(config)

    assert dataset.text(0) == "S:1\nB:1\nT:Relative\nK:C\nC D E F|"
    assert dataset.text(1) == "S:1\nB:1\nT:Absolute\nK:G\nG A B c|"
    assert dataset.text(2) == "S:1\nB:1\nT:Inline\nK:D\nD E F G|"


def test_manifest_missing_abc_path_is_a_configuration_error(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("abc,control_code\nmissing.abc,S:1 B:1\n", encoding="utf-8")
    config = load_run_config(ROOT / "configs" / "tunesformer" / "example.yaml")
    config.dataset.manifest_csv = manifest
    dataset = TunesFormerManifestDataset(config)

    with pytest.raises(ConfigError, match=r"row 0.*missing ABC file: .*missing\.abc"):
        dataset.text(0)
