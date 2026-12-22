from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.checkpoint_paths import expected_variant_dir
from arrietty.checkpoints import auto_download_supported, download_required_checkpoints, missing_checkpoints


def test_musegran_checkpoint_route_requires_safe_conversion(tmp_path: Path) -> None:
    assert expected_variant_dir(tmp_path, "musegran-qo", backend="musegran") == tmp_path
    assert auto_download_supported("musegran") is False
    missing = missing_checkpoints(tmp_path, "musegran-qo", backend="musegran")
    assert any("converted" in item for item in missing)
    assert any("components" in item for item in missing)
    with pytest.raises(RuntimeError, match="isolated"):
        download_required_checkpoints(tmp_path, "musegran-qo", backend="musegran")


def test_musegran_checkpoint_route_accepts_verified_assets(tmp_path: Path, monkeypatch) -> None:
    import arrietty.musegran_assets as assets
    import arrietty.musegran_components as components

    calls = []
    monkeypatch.setattr(assets, "verify_musegran_converted", lambda path, variant: calls.append((path, variant)))
    monkeypatch.setattr(components, "verify_musegran_components", lambda path, variant: calls.append((path, variant)))
    assert missing_checkpoints(tmp_path, "musegran-co", backend="musegran") == []
    assert calls == [
        (tmp_path / "converted" / "musegran-co", "musegran-co"),
        (tmp_path / "components", "musegran-co"),
    ]
    calls.clear()
    assert missing_checkpoints(tmp_path, "Qo", backend="musegran") == []
    assert calls == [
        (tmp_path / "converted" / "musegran-qo", "musegran-qo"),
        (tmp_path / "components", "musegran-qo"),
    ]
