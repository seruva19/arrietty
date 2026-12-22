"""Tests that backend modules declare readiness facts and lookup uses them first.

The central readiness table supplies fallback values for backends without module-level
declarations. These tests cover lookup precedence and backend declarations.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.backend_facts import DeclaredFirst, backend_attribute, declared_backends
from arrietty.backend_readiness import BACKEND_RELEASE_READINESS, backend_release_readiness
from arrietty.graph_layout import DEFAULT_NODE_POSITIONS
from arrietty.graph_paths import _default_paths
from arrietty.model_backends.registry import all_backend_ids
from arrietty.runtime_capabilities import runtime_fields_for_backend

CASE_SENSITIVE_VENDOR_DIRS = (
    ("gansynth", "GANSynth"),
    ("jukebox", "Jukebox"),
    ("nsynth", "NSynth"),
)

MIGRATED = ("midi_llm", "mupt")


def test_migrated_backends_declare_readiness_in_their_own_module() -> None:
    for backend in MIGRATED:
        declared = backend_attribute(backend, "READINESS")
        assert isinstance(declared, dict), f"{backend} stopped declaring READINESS"
        assert {"support", "note", "terms"} <= set(declared)


def test_declared_readiness_reaches_the_public_descriptor() -> None:
    for backend in MIGRATED:
        descriptor = backend_release_readiness(backend)
        declared = backend_attribute(backend, "READINESS")
        assert descriptor["support"] == declared["support"]
        assert descriptor["note"] == declared["note"]
        assert descriptor["terms"] == declared["terms"]


def test_readiness_covers_every_registered_backend() -> None:
    """The lazy table must resolve all of them, declared or not."""
    ids = set(all_backend_ids())
    assert set(BACKEND_RELEASE_READINESS.resolved()) == ids
    assert len(BACKEND_RELEASE_READINESS) == len(ids)
    for backend in ids:
        assert backend in BACKEND_RELEASE_READINESS


def test_an_unregistered_backend_still_raises() -> None:
    with pytest.raises(KeyError):
        backend_release_readiness("not-a-backend")


def test_declared_runtime_flags_win_over_the_central_sets() -> None:
    fields = [{"key": key} for key in ("device", "num_workers", "gradient_checkpointing")]
    for backend in MIGRATED:
        keys = [field["key"] for field in runtime_fields_for_backend(backend, fields)]
        assert "gradient_checkpointing" in keys, f"{backend} declares it as supported"
        assert "num_workers" not in keys, f"{backend} declares it as unsupported"


def test_declared_first_prefers_the_module_then_the_table() -> None:
    table = DeclaredFirst({"acestep": "from-table"}, "READINESS")
    assert table["acestep"] == "from-table", "an existing entry stays authoritative"
    assert isinstance(table["mupt"], dict), "a declared backend resolves without an entry"
    assert table.get("not-a-backend", "fallback") == "fallback"
    assert "mupt" in table and "not-a-backend" not in table


def test_declared_backends_lists_only_those_that_declare() -> None:
    found = declared_backends("READINESS")
    assert set(MIGRATED) <= set(found)
    assert set(found) <= set(all_backend_ids())


def test_node_positions_derive_from_the_prefix_for_a_new_backend() -> None:
    """A new backend must not need an entry in the layout table."""
    for prefix, expected in (
        ("model_", {"x": 320, "y": 340}),
        ("assets_", {"x": 620, "y": 340}),
        ("runtime_", {"x": 920, "y": 340}),
        ("trainer_", {"x": 1780, "y": 430}),
    ):
        assert DEFAULT_NODE_POSITIONS[f"{prefix}brand_new_backend"] == expected
        assert DEFAULT_NODE_POSITIONS.get(f"{prefix}brand_new_backend") == expected
    # An explicit entry still wins, and a genuinely unknown key still fails.
    assert DEFAULT_NODE_POSITIONS["dataset_source"] == {"x": 320, "y": 80}
    with pytest.raises(KeyError):
        DEFAULT_NODE_POSITIONS["runtime"]
    with pytest.raises(KeyError):
        DEFAULT_NODE_POSITIONS["not_a_node_type_at_all"]


def test_graph_defaults_derive_backend_paths_by_convention(tmp_path) -> None:
    defaults = _default_paths(tmp_path)
    assert defaults["brand_new_checkpoints"].endswith("brand_new")
    assert "checkpoints" in defaults["brand_new_checkpoints"]
    assert defaults["BrandNew_vendor"].endswith("BrandNew")
    # Entries that deliberately differ from the convention are preserved.
    assert defaults["notagen_checkpoints"].endswith("notagen")
    assert defaults.get("not_a_path_key") is None


def test_graph_defaults_keep_canonical_vendor_spelling_for_absent_paths(tmp_path) -> None:
    defaults = _default_paths(tmp_path)
    for backend, directory in CASE_SENSITIVE_VENDOR_DIRS:
        path = Path(defaults[f"{backend}_vendor"])
        relative = path.relative_to(tmp_path.resolve())
        assert relative.as_posix() == f"vendor/{directory}"
        assert not path.exists()


def test_graph_defaults_point_at_the_checked_in_vendor_trees() -> None:
    root = Path(__file__).resolve().parents[1]
    defaults = _default_paths(root)
    for backend, directory in CASE_SENSITIVE_VENDOR_DIRS:
        path = Path(defaults[f"{backend}_vendor"])
        assert path == (root / "vendor" / directory).resolve()
        assert path.is_dir()
