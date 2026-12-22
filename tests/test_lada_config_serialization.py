from pathlib import Path

import yaml

from arrietty.config_lada_band import LadaBandConfig
from arrietty.config_run import RunConfig, dump_run_config
from arrietty.config_yue2 import Yue2Config


def test_dump_run_config_serializes_all_lada_and_yue2_paths(tmp_path: Path) -> None:
    lada_paths = {
        "vocal_path": tmp_path / "vocal.wav",
        "vocal_tokens_path": tmp_path / "vocal.npy",
        "text_embedding_path": tmp_path / "text.npy",
        "reference_embedding_path": tmp_path / "reference.npy",
        "codec_component_root": tmp_path / "codec-component",
    }
    yue2_paths = {
        "cache_dir": tmp_path / "yue-cache",
        "ar_manifest_csv": tmp_path / "ar.csv",
        "nar_manifest_csv": tmp_path / "nar.csv",
    }
    config = RunConfig(
        project_name="config-serialization",
        output_dir=tmp_path / "output",
        lada_band=LadaBandConfig(**lada_paths),
        yue2=Yue2Config(**yue2_paths),
    )

    payload = yaml.safe_load(dump_run_config(config))

    for field, path in lada_paths.items():
        assert payload["lada_band"][field] == str(path)
    for field, path in yue2_paths.items():
        assert payload["yue2"][field] == str(path)
