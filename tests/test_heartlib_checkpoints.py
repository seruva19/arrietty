from pathlib import Path

import pytest

from arrietty import checkpoints
from arrietty.heartlib_assets import PROVENANCE


def _write_config(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")


def test_heartlib_missing_checkpoints_rejects_legacy_marker_only_layout(tmp_path: Path) -> None:
    for variant, model_dir in checkpoints.HEARTLIB_MODEL_DIRS.items():
        root = checkpoints.expected_variant_dir(tmp_path, variant, backend="heartlib")
        root.mkdir(parents=True)
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        (root / "gen_config.json").write_text("{}", encoding="utf-8")
        _write_config(root / model_dir)
        _write_config(root / checkpoints.HEARTLIB_CODEC_DIR)

        assert checkpoints.missing_checkpoints(tmp_path, variant, backend="heartlib") == [
            str(root / PROVENANCE)
        ]


def test_heartlib_auto_download_routes_through_exact_asset_delegate(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[Path, str]] = []

    def fake_download(root: Path, variant: str) -> dict[str, str]:
        calls.append((root, variant))
        target = root / variant
        return {"variant_dir": str(target), "manifest": str(target / PROVENANCE)}

    monkeypatch.setattr(checkpoints, "download_heartlib_assets", fake_download)
    monkeypatch.setattr(
        checkpoints, "snapshot_download",
        lambda **_kwargs: pytest.fail("HeartLib must use its exact asset delegate"),
    )
    monkeypatch.setattr(
        checkpoints, "hf_hub_download",
        lambda **_kwargs: pytest.fail("HeartLib must use its exact asset delegate"),
    )

    results = checkpoints.download_required_checkpoints(tmp_path, "heartmula_rl_3b", backend="heartlib")

    target = tmp_path / "heartmula_rl_3b"
    assert results == {"variant_dir": str(target), "manifest": str(target / PROVENANCE)}
    assert calls == [(tmp_path, "heartmula_rl_3b")]
    assert checkpoints.auto_download_supported("heartlib") is True
