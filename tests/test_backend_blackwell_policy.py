"""Host selection must not import Torch or silently upgrade backend dependencies."""
from dataclasses import replace
import subprocess
from types import SimpleNamespace

import pytest

from arrietty import backend_install_policy as policies


@pytest.fixture(autouse=True)
def _clear_host_probe_cache():
    policies._host_requires_cuda128.cache_clear()
    yield
    policies._host_requires_cuda128.cache_clear()


@pytest.mark.parametrize(("output", "expected"), [
    ("6.1\n", False), ("8.9\n", False), ("9.0\n", False),
    ("10.0\n", True), ("12.0\n", True), ("8.0\n12.0\n", True),
    ("[N/A]\n", False), ("garbage\n12.0\n", True), ("\n", False),
])
def test_host_probe_uses_reported_compute_capability(monkeypatch, output, expected):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=output)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(policies.subprocess, "run", run)
    assert policies._host_requires_cuda128() is expected
    assert policies._host_requires_cuda128() is expected
    assert len(calls) == 1
    command, options = calls[0]
    assert command == ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"]
    assert options["timeout"] == 5
    assert options["capture_output"] and not options["check"]
    assert not options.get("shell", False)


@pytest.mark.parametrize("backend", ["acestep", "moonbeam", "mlp_singer"])
@pytest.mark.parametrize("failure", [
    FileNotFoundError("nvidia-smi"),
    subprocess.TimeoutExpired("nvidia-smi", 5),
    SimpleNamespace(returncode=1, stdout="12.0\n"),
])
def test_unavailable_host_probe_preserves_legacy_policy(monkeypatch, failure, backend):
    def run(*args, **kwargs):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(policies.subprocess, "run", run)
    assert policies.select_backend_install_policy(backend) == policies.backend_install_policy(backend)


@pytest.mark.parametrize(
    "backend", sorted(set(policies.BLACKWELL_INSTALL_POLICIES) - {"moonbeam", "mlp_singer"}),
)
def test_blackwell_profiles_preserve_versions_constraints_and_identity(monkeypatch, backend):
    monkeypatch.setattr(policies, "_host_requires_cuda128", lambda: True)
    legacy = policies.backend_install_policy(backend)
    selected = policies.select_backend_install_policy(backend)
    assert selected == policies.BLACKWELL_INSTALL_POLICIES[backend]
    legacy_path = policies.resolve_profile_path(legacy)
    selected_path = policies.resolve_profile_path(selected)
    assert selected_path.read_bytes() == (
        legacy_path.read_bytes().replace(b"cu126", b"cu128").replace(b"12.6", b"12.8")
    )
    assert replace(selected, profile=legacy.profile, profile_sha256=legacy.profile_sha256) == legacy
    assert policies.policy_identity(selected) != policies.policy_identity(legacy)
    with pytest.raises(ValueError, match="does not match the registry"):
        policies.resolve_profile_path(replace(selected, profile_sha256="f" * 64))


@pytest.mark.parametrize(("backend", "legacy_profile"), [
    ("moonbeam", "moonbeam-torch26-cu124"),
    ("mlp_singer", "mlp-singer-torch26-cu126"),
])
def test_torch26_backends_select_torch28_only_on_blackwell(monkeypatch, backend, legacy_profile):
    monkeypatch.setattr(policies, "_host_requires_cuda128", lambda: False)
    legacy = policies.select_backend_install_policy(backend)
    assert legacy.profile == legacy_profile
    assert policies.resolve_profile_path(legacy).name == f"{legacy_profile}-uv.toml"

    monkeypatch.setattr(policies, "_host_requires_cuda128", lambda: True)
    selected = policies.select_backend_install_policy(backend)
    assert selected.profile == "torch-cu128"
    assert policies.resolve_profile_path(selected).name == "torch-cu128-uv.toml"
    assert replace(selected, profile=legacy.profile, profile_sha256=legacy.profile_sha256) == legacy
    assert policies.policy_identity(selected) != policies.policy_identity(legacy)


def test_blackwell_does_not_change_existing_cuda128_cpu_or_pip_policies(monkeypatch):
    monkeypatch.setattr(policies, "_host_requires_cuda128", lambda: True)
    for backend, policy in policies.BACKEND_INSTALL_POLICIES.items():
        if backend not in policies.BLACKWELL_INSTALL_POLICIES:
            assert policies.select_backend_install_policy(backend) == policy


def test_registry_scan_probes_once_and_static_profile_reads_do_not_probe(monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout="12.0\n")

    monkeypatch.setattr(policies.subprocess, "run", run)
    for backend in policies.ALL_BACKENDS:
        policies.resolve_profile_path(policies.backend_install_policy(backend))
    assert calls == []
    for backend in policies.ALL_BACKENDS:
        policies.select_backend_install_policy(backend)
    assert len(calls) == 1
