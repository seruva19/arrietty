"""Pinned TRIA asset provisioning boundary."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts import provision_tria


def test_selected_asset_constants() -> None:
    assert provision_tria.SOURCE_COMMIT == "332a82c3cce9f49d8004a201100325491c1ca8db"
    assert provision_tria.ASSETS["model"][1:] == (
        172260091, "5434f0c6bd26de5629179c6c209f44415ef444fa3dca9da1a672068926a1b643"
    )
    assert provision_tria.ASSETS["dac"][1:] == (
        306721572, "9ffa16e9cd52d67dadef026823403481930942f3fead32f44b75c4b60627246a"
    )
    assert provision_tria.MODEL_ASSETS["small_musdb_moises_2b"][1:] == (
        172260091, "4e20c3850253ba7fb267440573137f4b6099cad1e437fcfd574b84d60138155c"
    )
    assert provision_tria.MODEL_ASSETS["distilled_tiny_musdb_moises_fsl_2b"][1:] == (
        57925525, "e980e5a5c4fd41ca82e9cf487d25082c6373cc7cf5f0ab891c0b47feed27e88b"
    )


def test_invalid_asset_rejected_before_destination_write(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    dac = tmp_path / "dac_44.1kHz_7.7kbps.pt"
    model.write_bytes(b"wrong")
    dac.write_bytes(b"wrong")
    target = tmp_path / "provisioned"
    with pytest.raises(ValueError, match="size"):
        provision_tria.provision(target, model, dac)
    assert not target.exists()


def test_verified_asset_rejects_modified_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(b"bad")
    monkeypatch.setitem(provision_tria.MODEL_ASSETS, "small_musdb_moises_fsl_2b", (
        provision_tria.MODEL_RELATIVE, 3, hashlib.sha256(b"good").hexdigest()
    ))
    with pytest.raises(ValueError, match="SHA-256"):
        provision_tria.verify_asset(path, "model")
