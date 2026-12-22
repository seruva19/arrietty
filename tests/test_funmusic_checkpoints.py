import hashlib
import sys
import types
from pathlib import Path

import pytest

import arrietty.funmusic_assets as assets
from arrietty.config import ConfigError


def _small_manifest(monkeypatch, variant: str = "InspireMusic-Base") -> dict[str, object]:
    monkeypatch.setattr(assets, "CODEC_48K_VARIANTS", set())
    payloads = {
        "llm.pt": b"llm.ptl", "flow.pt": b"flow.ptf",
        "music_tokenizer/config.json": b"cfg", "music_tokenizer/model.pt": b"mod",
        "wavtokenizer/config.yaml": b"wav", "wavtokenizer/model.pt": b"tok",
        "inspiremusic.yaml": b"yml", "config.json": b"model-cfg",
        "tokenizer_config.json": b"tokenizer-cfg", "vocab.json": b"vocab",
        "merges.txt": b"merges",
    }
    files = {name: [len(data), hashlib.sha256(data).hexdigest()]
             for name, data in payloads.items()}
    spec = {"repo": "iic/InspireMusic", "revision": "a" * 40, "files": files}
    monkeypatch.setitem(assets.ASSETS, variant, spec)
    return {**spec, "payloads": payloads}


def test_funmusic_provisions_exact_revision_and_allowlist(monkeypatch, tmp_path: Path) -> None:
    spec = _small_manifest(monkeypatch)
    calls = []

    def snapshot_download(**kwargs) -> None:
        calls.append(kwargs)
        root = Path(kwargs["local_dir"])
        for relative, data in spec["payloads"].items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    snapshot_module = types.ModuleType("modelscope.hub.snapshot_download")
    snapshot_module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "modelscope", types.ModuleType("modelscope"))
    monkeypatch.setitem(sys.modules, "modelscope.hub", types.ModuleType("modelscope.hub"))
    monkeypatch.setitem(sys.modules, "modelscope.hub.snapshot_download", snapshot_module)
    result = assets.provision_funmusic_assets(tmp_path, "InspireMusic-Base")
    target = tmp_path / "InspireMusic-Base"
    assert result["variant"] == str(target)
    assert calls[0]["model_id"] == spec["repo"]
    assert calls[0]["revision"] == spec["revision"]
    assert calls[0]["allow_file_pattern"] == list(spec["files"])
    assets.verify_funmusic_assets(target, "InspireMusic-Base")


def test_funmusic_partial_existing_directory_is_preserved(monkeypatch, tmp_path: Path) -> None:
    _small_manifest(monkeypatch)
    target = tmp_path / "InspireMusic-Base"
    target.mkdir()
    foreign = target / "user.txt"
    foreign.write_text("keep", encoding="utf-8")
    with pytest.raises(ConfigError, match="Refusing to replace"):
        assets.provision_funmusic_assets(tmp_path, "InspireMusic-Base")
    assert foreign.read_text(encoding="utf-8") == "keep"


def test_funmusic_corrupt_download_rolls_back_owned_stage(monkeypatch, tmp_path: Path) -> None:
    spec = _small_manifest(monkeypatch)

    def snapshot_download(**kwargs) -> None:
        root = Path(kwargs["local_dir"])
        for relative in spec["files"]:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"wrong")

    snapshot_module = types.ModuleType("modelscope.hub.snapshot_download")
    snapshot_module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "modelscope", types.ModuleType("modelscope"))
    monkeypatch.setitem(sys.modules, "modelscope.hub", types.ModuleType("modelscope.hub"))
    monkeypatch.setitem(sys.modules, "modelscope.hub.snapshot_download", snapshot_module)
    with pytest.raises(ConfigError, match="differs from the pinned release"):
        assets.provision_funmusic_assets(tmp_path, "InspireMusic-Base")
    assert not (tmp_path / "InspireMusic-Base").exists()
    assert not list(tmp_path.glob(".InspireMusic-Base.funmusic-*.tmp"))


def test_funmusic_missing_reports_complete_pinned_inventory(monkeypatch, tmp_path: Path) -> None:
    spec = _small_manifest(monkeypatch)
    target = tmp_path / "InspireMusic-Base"
    target.mkdir()
    (target / "llm.pt").write_bytes(spec["payloads"]["llm.pt"])
    assert assets.missing_funmusic_assets(target, "InspireMusic-Base") == list(spec["files"])


def test_funmusic_base_uses_public_modelscope_repository() -> None:
    spec = assets.asset_spec("InspireMusic-Base")
    assert spec["repo"] == "iic/InspireMusic"
    assert len(spec["revision"]) == 40


def test_funmusic_48khz_variants_require_the_pinned_supplemental_codec_config() -> None:
    spec = assets.asset_spec("InspireMusic-Base")
    files = assets._files_for_variant("InspireMusic-Base", spec)
    assert files[assets.CODEC_48K_CONFIG] == [
        914,
        "d4f180b8b5a045be86f2bddcffa8f7dda5a6c7e0500019a113554023221ad0bb",
    ]
    assert assets.CODEC_48K_SOURCE["repo"] == "iic/InspireMusic-1.5B"
    assert assets.CODEC_48K_CONFIG not in assets._files_for_variant(
        "InspireMusic-Base-24kHz", assets.asset_spec("InspireMusic-Base-24kHz")
    )


def test_funmusic_manifests_include_exact_local_config_and_tokenizer_inventory() -> None:
    expected_counts = {
        "InspireMusic-Base": 11,
        "InspireMusic-Base-24kHz": 11,
        "InspireMusic-1.5B": 12,
        "InspireMusic-1.5B-24kHz": 11,
        "InspireMusic-1.5B-Long": 12,
    }
    for variant, count in expected_counts.items():
        files = assets.asset_spec(variant)["files"]
        assert len(files) == count
        assert {"config.json", "tokenizer_config.json", "vocab.json", "merges.txt"} <= files.keys()
        assert ("tokenizer.json" in files) == (variant in {
            "InspireMusic-1.5B", "InspireMusic-1.5B-Long",
        })
        assert "model.safetensors" not in files
        assert "generation_config.json" not in files


def test_funmusic_rejects_tokenizer_directory_symlink(monkeypatch, tmp_path: Path) -> None:
    spec = _small_manifest(monkeypatch)
    target = tmp_path / "InspireMusic-Base"
    foreign = tmp_path / "foreign"
    target.mkdir()
    foreign.mkdir()
    for relative, data in spec["payloads"].items():
        if relative.startswith("music_tokenizer/"):
            path = foreign / Path(relative).name
        else:
            path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    try:
        (target / "music_tokenizer").symlink_to(foreign, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    with pytest.raises(ConfigError, match="must not contain links"):
        assets.verify_funmusic_assets(target, "InspireMusic-Base")


def test_funmusic_unknown_variant_is_controlled_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Unsupported FunMusic variant"):
        assets.missing_funmusic_assets(tmp_path / "unknown", "unknown")


def test_funmusic_rejects_linked_checkpoint_ancestor_before_download(
    monkeypatch, tmp_path: Path,
) -> None:
    _small_manifest(monkeypatch)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    linked = tmp_path / "linked-checkpoints"
    try:
        linked.symlink_to(foreign, target_is_directory=True)
    except OSError:
        pytest.skip("directory links are unavailable")
    with pytest.raises(ConfigError, match="ancestors must not contain links"):
        assets.provision_funmusic_assets(linked, "InspireMusic-Base")
    assert list(foreign.iterdir()) == []


@pytest.mark.parametrize("replacement_nonce", [None, "foreign-owner"])
def test_funmusic_missing_or_wrong_stage_nonce_preserves_replaced_directory(
    monkeypatch, tmp_path: Path, replacement_nonce: str | None,
) -> None:
    spec = _small_manifest(monkeypatch)

    def snapshot_download(**kwargs) -> None:
        root = Path(kwargs["local_dir"])
        marker = root / assets.STAGE_MARKER
        marker.unlink()
        if replacement_nonce is not None:
            marker.write_text(replacement_nonce, encoding="ascii")
        for relative in spec["files"]:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"wrong")

    snapshot_module = types.ModuleType("modelscope.hub.snapshot_download")
    snapshot_module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "modelscope", types.ModuleType("modelscope"))
    monkeypatch.setitem(sys.modules, "modelscope.hub", types.ModuleType("modelscope.hub"))
    monkeypatch.setitem(sys.modules, "modelscope.hub.snapshot_download", snapshot_module)
    with pytest.raises(ConfigError, match="differs from the pinned release"):
        assets.provision_funmusic_assets(tmp_path, "InspireMusic-Base")
    stages = list(tmp_path.glob(".InspireMusic-Base.funmusic-*.tmp"))
    assert len(stages) == 1
    marker = stages[0] / assets.STAGE_MARKER
    if replacement_nonce is None:
        assert not marker.exists()
    else:
        assert marker.read_text(encoding="ascii") == replacement_nonce
