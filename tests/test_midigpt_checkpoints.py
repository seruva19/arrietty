from pathlib import Path

from arrietty.checkpoints import missing_checkpoints
from arrietty.config_midigpt import CHECKPOINTS


def test_midigpt_routes_both_variants_to_distinct_canonical_roots(tmp_path: Path, monkeypatch) -> None:
    import arrietty.midigpt_assets as assets

    calls = []
    monkeypatch.setattr(
        assets, "missing_midigpt_assets",
        lambda root, **kwargs: calls.append((root, kwargs)) or ["missing"],
    )
    for variant, (filename, _size, _digest) in CHECKPOINTS.items():
        assert missing_checkpoints(tmp_path, variant, backend="midigpt") == ["missing"]
        root, values = calls[-1]
        assert root == tmp_path / variant
        assert values == {
            "variant": variant,
            "source_dir": None,
            "checkpoint_path": None,
        }
        assert filename in {"yellow_small-final.safetensors", "yellow_medium-final.safetensors"}


def test_midigpt_rejects_unknown_variant_without_fallback(tmp_path: Path) -> None:
    missing = missing_checkpoints(tmp_path, "unknown", backend="midigpt")
    assert missing == ["unsupported variant: unknown"]
