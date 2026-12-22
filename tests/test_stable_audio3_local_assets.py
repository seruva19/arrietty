import copy
import hashlib
from pathlib import Path

import pytest

from arrietty.config_base import ConfigError
from arrietty import stable_audio3_assets as assets


@pytest.mark.parametrize("variant", assets.VARIANTS)
def test_local_encoder_route_preserves_original_model_and_source_config(variant: str, tmp_path: Path) -> None:
    original = {"sample_size": 5324800, "sample_rate": 44100, "model": {
        "io_channels": 256, "diffusion": {"config": {"embed_dim": 1024, "depth": 20}},
        "pretransform": {"config": {"downsampling_ratio": 4096}},
        "conditioning": {"configs": [{"id": "prompt", "type": "t5gemma", "config": {
            "repo_id": "stabilityai/stable-audio-3-" + variant.removesuffix("-base"),
            "subfolder": "t5gemma-b-b-ul2", "max_length": 256, "padding_mode": "learned"}}]}}}
    unchanged = copy.deepcopy(original)
    resolved = assets.local_model_config(original, tmp_path / "shared-encoder", variant)
    expected = copy.deepcopy(original)
    expected["model"]["conditioning"]["configs"][0]["config"] = {
        "model_path": str(tmp_path / "shared-encoder"), "max_length": 256, "padding_mode": "learned"}
    assert resolved == expected
    assert original == unchanged


def test_missing_or_corrupt_selected_variant_never_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    variant = "small-music-base"
    selected = [row for row in assets.ASSET_PINS if variant in row["required_by_variants"]]
    pins = []
    for index, row in enumerate(selected):
        payload = ("pinned-asset-" + str(index)).encode()
        path = tmp_path / row["destination"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        pins.append({**row, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    monkeypatch.setattr(assets, "ASSET_PINS", tuple(pins))
    assert assets.verify_local_assets(tmp_path, variant)["checkpoint"] == tmp_path / "variants" / variant / "model.safetensors"
    checkpoint = tmp_path / "variants" / variant / "model.safetensors"
    checkpoint.write_bytes(b"wrong-base")
    with pytest.raises(ConfigError, match="exact official"):
        assets.verify_local_assets(tmp_path, variant)
    checkpoint.unlink()
    with pytest.raises(ConfigError, match="not a fallback"):
        assets.verify_local_assets(tmp_path, variant)
