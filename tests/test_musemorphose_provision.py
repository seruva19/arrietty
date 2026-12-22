from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from arrietty.config import load_run_config
from arrietty.training.musemorphose_data import MuseMorphoseManifestDataset, load_piece, load_vocabulary

ROOT = Path(__file__).resolve().parents[1]


def _provisioner():
    spec = importlib.util.spec_from_file_location(
        "provision_musemorphose_example", ROOT / "scripts/provision_musemorphose_example.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_fixture_is_exact_schema_and_cli_readable(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    paths = _provisioner().provision(tmp_path)
    positions, events = load_piece(paths["piece"])
    assert len(positions) == 4 and positions[0] == 0
    assert sum(event["name"] == "Note_Pitch" for event in events) == 16
    config = load_run_config(paths["config"], base_dir=paths["config"].parent)
    vocabulary, _ = load_vocabulary(ROOT / "vendor/MuseMorphose/pickles/remi_vocab.pkl")
    dataset = MuseMorphoseManifestDataset(config, vocabulary)
    sample = dataset[0]
    assert len(dataset) == 1 and sample is not None
    # Re-provisioning is idempotent; different user contents are not overwritten.
    assert _provisioner().provision(tmp_path) == paths
    paths["manifest"].write_text("user data\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        _provisioner().provision(tmp_path)
    assert paths["manifest"].read_text(encoding="utf-8") == "user data\n"
