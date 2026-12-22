"""Acceptance tests for 2026 open-weights backends and BS-RoFormer-SW integration."""
from __future__ import annotations

from pathlib import Path

from arrietty.backend_manifest import BACKEND_MANIFESTS


def test_backend_catalog_has_172_backends_and_new_2026_manifests() -> None:
    assert len(BACKEND_MANIFESTS) == 172, f"Expected 172 backends (169 + 3), got {len(BACKEND_MANIFESTS)}"
    for backend_id in ("openbeats1", "qwen3_tts", "voxcpm2"):
        assert backend_id in BACKEND_MANIFESTS, f"Missing 2026 backend manifest: {backend_id}"

    # OpenBeats-1: CC-BY-NC-4.0, non-commercial, ungated
    ob = BACKEND_MANIFESTS["openbeats1"]
    assert ob.license.non_commercial is True
    assert ob.license.gated is False
    assert "CC-BY-NC-4.0" in ob.license.note or "CC BY-NC" in ob.license.note

    # Qwen3-TTS: Apache-2.0, commercial OK, ungated
    qwen = BACKEND_MANIFESTS["qwen3_tts"]
    assert qwen.license.status == "standard"
    assert qwen.license.non_commercial is False
    assert qwen.license.gated is False
    assert "Apache-2.0" in qwen.license.note

    # VoxCPM2: Apache-2.0, commercial OK, ungated
    vox = BACKEND_MANIFESTS["voxcpm2"]
    assert vox.license.status == "standard"
    assert vox.license.non_commercial is False
    assert vox.license.gated is False
    assert "Apache-2.0" in vox.license.note

    # bs_roformer_sw is a variant of existing bs_roformer (NOT a 4th backend!)
    assert "bs_roformer_sw" not in BACKEND_MANIFESTS
    bs = BACKEND_MANIFESTS["bs_roformer"]
    variant_ids = [v["id"] for v in bs.card.get("variants", ())]
    assert "bs_roformer_sw" in variant_ids


def test_new_2026_backends_have_isolated_env_profiles_and_configs() -> None:
    root = Path(__file__).resolve().parents[1]
    for backend_id in ("openbeats1", "qwen3_tts", "voxcpm2"):
        assert (root / "environments" / f"{backend_id}-uv.toml").is_file(), f"Missing env profile for {backend_id}"
        assert (root / "configs" / backend_id / "example.yaml").is_file(), f"Missing example.yaml for {backend_id}"
    assert (root / "configs" / "bs_roformer" / "variant-bs_roformer_sw.yaml").is_file()
