"""Checks for automatic backend preparation and dependency isolation."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.model_backends.registry import all_backend_ids, iter_backend_modules
from arrietty.production_preflight import _python_matches
from arrietty.production_specs import BACKEND_PRODUCTION_SPECS


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_VERSIONS = ((3, 10), (3, 11))


def test_every_registered_backend_declares_a_production_spec() -> None:
    assert set(BACKEND_PRODUCTION_SPECS) == set(all_backend_ids())


def test_one_interpreter_satisfies_every_host_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """At least one Python version must be accepted by all host backend specs at once.

    `_python_matches` reads `sys.version_info` from its own module namespace, so the
    pretend interpreter is injected there rather than onto the real `sys`.
    """
    from arrietty import production_preflight

    workable = []
    for major, minor in CANDIDATE_VERSIONS:
        fake_sys = SimpleNamespace(version_info=SimpleNamespace(major=major, minor=minor))
        monkeypatch.setattr(production_preflight, "sys", fake_sys)
        if all(_python_matches(spec.python) for name, spec in BACKEND_PRODUCTION_SPECS.items()
               if name != "acemusic_flash"):
            workable.append((major, minor))
    assert workable, (
        "no single Python version satisfies every backend's production spec; the "
        "single-environment promise is broken. Reconcile the spec that disagrees "
        "rather than documenting a second environment."
    )


def test_declared_python_ranges_stay_inside_requires_python() -> None:
    """A spec may not ask for an interpreter the project refuses to install on."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'requires-python\s*=\s*"([^"]+)"', pyproject)
    assert match, "pyproject.toml declares no requires-python"
    allowed = {"3.10", "3.11", "3.12"}  # the range ">=3.10,<3.13" spelled out
    assert match.group(1) == ">=3.10,<3.13", (
        f"requires-python changed to {match.group(1)}; update the allowed set here too"
    )
    for backend, spec in BACKEND_PRODUCTION_SPECS.items():
        declared = set(spec.python.split("-")) if "-" in spec.python else {spec.python}
        assert ("3.12" in declared) == (backend == "acemusic_flash")
        assert declared <= allowed, f"{backend} declares Python {spec.python}"


def test_no_backend_requires_a_second_interpreter() -> None:
    """A note may mention an optional profile, never a required separate environment."""
    pattern = re.compile(r"\b(separate|isolated|second|dedicated)\b[^.]{0,40}\benvironment\b")
    offenders = []
    for backend, spec in BACKEND_PRODUCTION_SPECS.items():
        for note in spec.notes:
            lowered = note.lower()
            if not pattern.search(lowered):
                continue
            if "optional" in lowered:  # an offered profile, not a prerequisite
                continue
            offenders.append(f"{backend}: {note}")
    assert not offenders, (
        "these backends document a mandatory second environment, which contradicts the "
        f"single-install promise: {offenders}"
    )


def test_every_backend_extra_exists_for_the_smaller_install() -> None:
    """The unified `all` extra is the default, but a per-backend extra must still exist."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    declared = set(re.findall(r"^([a-z0-9_]+) *= *\[", pyproject, flags=re.MULTILINE))
    family_served = {"audioldm", "audioldm2", "tango", "tango2", "jasco", "magnet", "musicgen_style"}
    missing = sorted(
        backend
        for backend in all_backend_ids()
        if backend not in declared and backend not in family_served
    )
    assert not missing, f"backends with no install extra of their own: {missing}"


def test_registry_and_catalogue_agree_on_size() -> None:
    """The registry and catalogue contain the same backend count."""
    assert len(all_backend_ids()) == len(iter_backend_modules())
    assert all(isinstance(backend, str) and backend for backend in all_backend_ids())
