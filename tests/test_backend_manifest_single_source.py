"""Single-source-of-truth contract tests for ``BackendManifest`` and the 12 registry projections."""
from __future__ import annotations

import ast
import dataclasses
import importlib
import pkgutil
from pathlib import Path
from types import MappingProxyType

import pytest

import arrietty.backend_extras as be
import arrietty.backend_install_policy as bip
import arrietty.backend_licenses as bl
import arrietty.backend_manifest as bm
import arrietty.backend_model_card_data as mcd
import arrietty.backend_model_cards as bmc
import arrietty.backend_provenance as bp
import arrietty.backend_readiness as br
import arrietty.backend_weight_source_data as wsd
import arrietty.config_run as cr
import arrietty.generation_capabilities as gc
import arrietty.manifests as manifests_pkg
import arrietty.production_specs as ps
import arrietty.training.optimization_capabilities as oc
import arrietty.vendor_contracts as vc
from arrietty.config_run import RunConfig
from arrietty.model_backends.registry import all_backend_ids

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTION_MODULES = (
    "src/arrietty/backend_model_card_data.py",
    "src/arrietty/backend_weight_source_data.py",
    "src/arrietty/backend_licenses.py",
    "src/arrietty/backend_provenance.py",
    "src/arrietty/backend_readiness.py",
    "src/arrietty/backend_extras.py",
    "src/arrietty/backend_install_policy.py",
    "src/arrietty/production_specs.py",
    "src/arrietty/vendor_contracts.py",
    "src/arrietty/generation_capabilities.py",
    "src/arrietty/training/optimization_capabilities.py",
)


def test_manifests_exact_bijection_with_backend_registry() -> None:
    registry_ids = set(all_backend_ids())
    manifest_ids = set(bm.BACKEND_MANIFESTS.keys())
    assert manifest_ids == registry_ids, (
        f"Drift between registry and BACKEND_MANIFESTS: "
        f"missing={sorted(registry_ids - manifest_ids)}, extra={sorted(manifest_ids - registry_ids)}"
    )
    assert len(manifest_ids) >= 165
    assert isinstance(bm.BACKEND_MANIFESTS, MappingProxyType)
    assert bm.all_manifest_ids() == tuple(sorted(registry_ids))


def test_manifests_unique_across_family_modules() -> None:
    seen: dict[str, str] = {}
    family_modules = [
        info.name
        for info in sorted(pkgutil.iter_modules(manifests_pkg.__path__), key=lambda i: i.name)
        if not info.name.startswith("_")
    ]
    assert len(family_modules) >= 7
    for mod_name in family_modules:
        mod = importlib.import_module(f"{manifests_pkg.__name__}.{mod_name}")
        items = getattr(mod, "MANIFESTS", ())
        assert len(items) > 0, f"{mod.__name__} exports empty MANIFESTS"
        for manifest in items:
            assert manifest.id not in seen, (
                f"Duplicate manifest id {manifest.id!r} in {mod.__name__} and {seen[manifest.id]}"
            )
            seen[manifest.id] = mod.__name__
    assert set(seen) == set(bm.BACKEND_MANIFESTS)


def test_all_twelve_registries_project_exact_manifest_set() -> None:
    expected = set(bm.BACKEND_MANIFESTS.keys())
    run_config_fields = {f.name for f in dataclasses.fields(RunConfig)}

    assert set(mcd._CARDS.keys()) == expected
    assert set(mcd._PLATFORMS.keys()) == expected
    assert set(wsd._WEIGHT_SOURCES.keys()) == expected
    assert set(bl.BACKEND_LICENSES.keys()) == expected
    assert {row.backend for row in bp.PROVENANCE} == expected
    assert len(bp.PROVENANCE) == len(expected)
    assert set(ps.BACKEND_PRODUCTION_SPECS.keys()) == expected
    assert set(vc.VENDOR_CONTRACTS.keys()) == expected
    assert set(gc.GENERATION_ADAPTER_POLICIES.keys()) == expected
    assert set(cr.BACKEND_CONFIG_SECTIONS.keys()) == expected

    # Optimization capabilities & exclusions must form a complete disjoint partition of all backends
    opt_ids = {b for b, m in bm.BACKEND_MANIFESTS.items() if m.optimization_capabilities is not None}
    excl_ids = {b for b, m in bm.BACKEND_MANIFESTS.items() if m.optimization_exclusion is not None}
    assert set(oc.BACKEND_OPTIMIZATIONS.keys()) == opt_ids
    assert set(oc.BACKEND_OPTIMIZATION_EXCLUSIONS.keys()) == excl_ids
    assert opt_ids.isdisjoint(excl_ids)
    assert opt_ids | excl_ids == expected, (
        f"Backends missing optimization declaration/exclusion: {sorted(expected - (opt_ids | excl_ids))}"
    )

    for backend, manifest in bm.BACKEND_MANIFESTS.items():
        # Effective optimization capabilities match manifest exactly
        if backend in opt_ids:
            assert oc.optimization_capabilities(backend) == manifest.optimization_capabilities
            assert oc.optimization_exclusion_reason(backend) is None
        else:
            assert oc.optimization_capabilities(backend) == bm.OptimizationCapabilities()
            assert oc.optimization_exclusion_reason(backend) == manifest.optimization_exclusion

        # Model card + readiness + install policy + extra + config_run section
        card = bmc.backend_model_card(backend)
        assert card["backend"] == backend
        assert card["display_name"] == manifest.card["display_name"]

        readiness = br.backend_release_readiness(backend)
        assert manifest.readiness is not None
        assert readiness["support"] == manifest.readiness.support
        assert readiness["note"] == manifest.readiness.note

        expected_extra = manifest.extras if manifest.extras is not None else backend
        assert be.extra_for_backend(backend) == expected_extra

        policy = bip.backend_install_policy(backend)
        assert policy.backend == backend
        assert policy.installer == manifest.install_policy.installer
        assert policy.profile == manifest.install_policy.profile

        assert manifest.config_spec is not None, f"{backend} missing config_spec"
        section = cr.config_section_for_backend(backend)
        assert section == manifest.config_spec.section
        assert section in run_config_fields, (
            f"{backend} config_spec.section={section!r} not in RunConfig fields"
        )
        # If the backend has its own dedicated RunConfig field, section must match it
        if backend in run_config_fields:
            assert section == backend, f"{backend} has dedicated RunConfig field but section={section!r}"


def test_manifest_validation_invariants() -> None:
    sample = next(iter(bm.BACKEND_MANIFESTS.values()))

    with pytest.raises(ValueError, match="non-empty"):
        dataclasses.replace(sample, id="  ")

    with pytest.raises(ValueError, match="provenance.backend"):
        dataclasses.replace(
            sample,
            provenance=dataclasses.replace(sample.provenance, backend="wrong_backend_id"),
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        dataclasses.replace(
            sample,
            optimization_capabilities=bm.OptimizationCapabilities(gradient_checkpointing=True),
            optimization_exclusion="external_subprocess",
        )

    with pytest.raises(ValueError, match="must declare either"):
        dataclasses.replace(
            sample,
            optimization_capabilities=None,
            optimization_exclusion=None,
        )

    bad_group_card = {**sample.card, "task": {**sample.card["task"], "group": "Ad-hoc bucket"}}
    with pytest.raises(ValueError, match="TASK_GROUPS"):
        dataclasses.replace(sample, card=bad_group_card)

    bad_subtask_card = {**sample.card, "task": {**sample.card["task"], "subtask": "Unknown subtask"}}
    with pytest.raises(ValueError, match="allowed subtasks"):
        dataclasses.replace(sample, card=bad_subtask_card)


def test_manifest_task_taxonomy_is_closed_and_non_empty() -> None:
    group_counts: dict[str, int] = {group: 0 for group in bm.TASK_GROUPS}
    subtask_counts: dict[tuple[str, str], int] = {
        (group, subtask): 0
        for group, subtasks in bm.TASK_SUBTASKS.items()
        for subtask in subtasks
    }
    for backend, manifest in bm.BACKEND_MANIFESTS.items():
        task = manifest.card["task"]
        group = task["group"]
        subtask = task["subtask"]
        assert group in bm.TASK_SUBTASKS, f"{backend}: unknown group {group!r}"
        assert subtask in bm.TASK_SUBTASKS[group], f"{backend}: invalid subtask {subtask!r} for {group!r}"
        group_counts[group] += 1
        subtask_counts[(group, subtask)] += 1

    for group, count in group_counts.items():
        assert count > 0, f"Canonical TASK_GROUP {group!r} has 0 backends"
    for (group, subtask), count in subtask_counts.items():
        assert count > 0, f"Canonical subtask ({group!r}, {subtask!r}) has 0 backends"


def test_manifest_nested_metadata_is_deeply_immutable_and_isolated() -> None:
    manifest = bm.backend_manifest("yue2")

    assert isinstance(manifest.card, MappingProxyType)
    assert isinstance(manifest.weights, MappingProxyType)
    assert isinstance(manifest.weights["sources"], tuple)

    with pytest.raises(TypeError):
        manifest.card["display_name"] = "corrupted"  # type: ignore[index]

    with pytest.raises(AttributeError):
        manifest.weights["sources"].clear()  # type: ignore[attr-defined]

    # Mutating a compatibility projection must never mutate the canonical manifest
    orig_count = len(manifest.weights["sources"])
    compat_weights = bm.thaw_metadata(manifest.weights)
    compat_weights["sources"].clear()
    assert len(bm.backend_manifest("yue2").weights["sources"]) == orig_count
    assert wsd._WEIGHT_SOURCES["yue2"] is not manifest.weights
    assert mcd._CARDS["yue2"] is not manifest.card

    # Passing a MappingProxyType backed by a mutable dict must not allow post-freeze mutation
    backing = {"nested": {"k": "v"}, "items": [1, 2]}
    frozen = bm._freeze_metadata(MappingProxyType(backing))
    backing["nested"]["k"] = "mutated"
    backing["items"].append(3)
    assert frozen["nested"]["k"] == "v"
    assert frozen["items"] == (1, 2)


def test_readiness_skips_legacy_declared_fallback_when_manifest_present(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(_backend: str) -> None:
        raise AssertionError("_declared should not be evaluated when manifest readiness exists")

    monkeypatch.setattr(br, "_declared", _boom)
    descriptor = br._descriptor("yue2")
    assert descriptor["support"] == bm.backend_manifest("yue2").readiness.support


@pytest.mark.parametrize("rel_path", PROJECTION_MODULES)
def test_legacy_registry_modules_do_not_reintroduce_hardcoded_tables(rel_path: str) -> None:
    """Prevent backsliding: legacy registries must project from BACKEND_MANIFESTS, not hardcode backend IDs."""
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)

    imports_manifests = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "arrietty.backend_manifest"
        and any(alias.name == "BACKEND_MANIFESTS" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert imports_manifests, f"{rel_path} must import BACKEND_MANIFESTS from arrietty.backend_manifest"

    backend_ids = set(bm.BACKEND_MANIFESTS.keys())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            literal_backend_keys = sum(
                1
                for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value in backend_ids
            )
            assert literal_backend_keys < 2, (
                f"{rel_path}:{node.lineno} contains a hardcoded dict with {literal_backend_keys} backend IDs; "
                "declare per-backend metadata in src/arrietty/manifests/*.py instead"
            )
        elif isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            literal_backend_elts = sum(
                1
                for elt in node.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value in backend_ids
            )
            assert literal_backend_elts < 2, (
                f"{rel_path}:{node.lineno} contains a hardcoded collection with {literal_backend_elts} backend IDs; "
                "project backend membership from BACKEND_MANIFESTS instead"
            )
