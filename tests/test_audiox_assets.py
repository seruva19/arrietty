from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from types import ModuleType, SimpleNamespace

import pytest
import torch

from arrietty import audiox_assets


def test_checkpoint_download_event_payload_is_json_serializable(tmp_path, monkeypatch):
    from arrietty.checkpoints import download_required_checkpoints
    from arrietty.training.runtime_io import append_jsonl

    cancellation = lambda: False
    expected = {name: tmp_path / filename for name, filename in {
        "config": "config.json", "model": "model.safetensors", "manifest": "conversion.json"
    }.items()}

    def provision(root, *, cancel_requested):
        assert root == tmp_path
        assert cancel_requested is cancellation
        return expected

    monkeypatch.setattr(audiox_assets, "download_audiox_base_assets", provision)
    payload = download_required_checkpoints(
        tmp_path, "audiox-base", backend="audiox", cancel_requested=cancellation
    )
    event_file = tmp_path / "events.jsonl"
    append_jsonl(event_file, {"kind": "download", "payload": payload})
    saved = json.loads(event_file.read_text())
    assert saved["payload"] == {name: str(path) for name, path in expected.items()}


class _MaliciousPayload:
    def __reduce__(self):
        return (os.system, ("echo unsafe",))


def _pin(monkeypatch: pytest.MonkeyPatch, filename: str, path: Path) -> None:
    monkeypatch.setitem(
        audiox_assets.SOURCE_ASSETS,
        filename,
        {"size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    )


def _safe_checkpoint(path: Path, state_dict: dict) -> None:
    torch.save({"state_dict": state_dict}, path)


def _synthetic_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict], list[tuple[str, ...]]]:
    cache = tmp_path / "cache"
    cache.mkdir()
    base = cache / "base"
    base.mkdir()
    (base / "config.json").write_bytes(b"{}")
    _safe_checkpoint(base / "model.ckpt", {"weight": torch.arange(6).reshape(2, 3)})
    for filename in ("config.json", "model.ckpt"):
        _pin(monkeypatch, filename, base / filename)

    component_payloads = {
        "t5-base": {"config.json": b"t5"},
        "clip-vit-base-patch32": {"config.json": b"clip"},
    }
    component_sources: dict[tuple[str, str], Path] = {}
    for name, payloads in component_payloads.items():
        source_dir = cache / name
        source_dir.mkdir()
        specification = audiox_assets.COMPONENTS[name]
        monkeypatch.setitem(specification, "files", {
            filename: (len(payload), hashlib.sha256(payload).hexdigest())
            for filename, payload in payloads.items()
        })
        for filename, payload in payloads.items():
            source = source_dir / filename
            source.write_bytes(payload)
            component_sources[(specification["repository"], filename)] = source

    preview = tmp_path / "preview"
    audiox_assets.convert_audiox_base_checkpoint(base / "model.ckpt", preview)
    inventory = json.loads(
        (preview / audiox_assets.CONVERSION_MANIFEST).read_text(encoding="utf-8")
    )["inventory"]
    monkeypatch.setattr(audiox_assets, "CONVERTED_INVENTORY_PIN", inventory)
    calls: list[dict] = []

    def download(**kwargs):
        calls.append(kwargs)
        if kwargs["repo_id"] == audiox_assets.AUDIOX_REPO:
            source = base / kwargs["filename"]
        else:
            source = component_sources[(kwargs["repo_id"], kwargs["filename"])]
        destination = Path(kwargs["local_dir"]) / kwargs["filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        return str(destination)

    commands: list[tuple[str, ...]] = []

    def run_bwrap(command, *, cancel_requested, deadline):
        commands.append(command)
        assert not (cancel_requested and cancel_requested())
        checkpoint = next(
            Path(command[index - 1]) for index, value in enumerate(command)
            if value == "/input/model.ckpt" and command[index - 2] == "--ro-bind"
        )
        output = next(
            Path(command[index - 1]) for index, value in enumerate(command)
            if value == "/output" and command[index - 2] == "--bind"
        )
        audiox_assets.convert_audiox_base_checkpoint(checkpoint, output)

    def rename(source: Path, destination: Path) -> None:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        source.rename(destination)

    monkeypatch.setattr(audiox_assets, "hf_hub_download", download)
    monkeypatch.setattr(audiox_assets, "_require_bwrap", lambda _deadline: Path("/usr/bin/bwrap"))
    monkeypatch.setattr(audiox_assets, "_run_bwrap_command", run_bwrap)
    monkeypatch.setattr(audiox_assets, "_rename_noreplace", rename)
    _managed_python_310_environment(tmp_path, monkeypatch)
    return calls, commands


def test_hash_mismatch_stops_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"not the pinned checkpoint")
    monkeypatch.setitem(
        audiox_assets.SOURCE_ASSETS,
        "model.ckpt",
        {"size": checkpoint.stat().st_size, "sha256": "0" * 64},
    )
    called = False

    def forbidden_load(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("deserialization must not be reached")

    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(RuntimeError, match="sha256"):
        audiox_assets.convert_audiox_base_checkpoint(checkpoint, tmp_path / "converted")
    assert not called


def test_safe_checkpoint_converts_only_tensor_state_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "model.ckpt"
    _safe_checkpoint(
        checkpoint,
        {"layer.weight": torch.arange(6).reshape(2, 3), "layer.bias": torch.ones(2)},
    )
    _pin(monkeypatch, "model.ckpt", checkpoint)

    outputs = audiox_assets.convert_audiox_base_checkpoint(checkpoint, tmp_path / "converted")

    from safetensors.torch import load_file

    tensors = load_file(outputs["model"])
    manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
    assert set(tensors) == {"layer.weight", "layer.bias"}
    assert manifest["tensors"]["layer.weight"] == {
        "dtype": "torch.int64",
        "shape": [2, 3],
    }
    assert manifest["source"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def test_non_tensor_state_dict_value_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "model.ckpt"
    _safe_checkpoint(checkpoint, {"weight": torch.ones(1), "epoch": 7})
    _pin(monkeypatch, "model.ckpt", checkpoint)

    with pytest.raises(ValueError, match="epoch.*not a tensor"):
        audiox_assets.convert_audiox_base_checkpoint(checkpoint, tmp_path / "converted")
    assert not (tmp_path / "converted" / "model.safetensors").exists()


def test_malicious_pickle_is_rejected_by_weights_only_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "model.ckpt"
    torch.save({"state_dict": {"weight": torch.ones(1)}, "payload": _MaliciousPayload()}, checkpoint)
    _pin(monkeypatch, "model.ckpt", checkpoint)

    with pytest.raises(ValueError, match="restricted PyTorch loader"):
        audiox_assets.convert_audiox_base_checkpoint(checkpoint, tmp_path / "converted")


def test_conversion_calls_torch_load_with_restricted_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"synthetic")
    _pin(monkeypatch, "model.ckpt", checkpoint)
    calls = []

    def restricted_load(path, **kwargs):
        calls.append((path, kwargs))
        return {"state_dict": {"weight": torch.ones(1)}}

    monkeypatch.setattr(torch, "load", restricted_load)
    audiox_assets.convert_audiox_base_checkpoint(checkpoint, tmp_path / "converted")

    assert calls == [(checkpoint, {"map_location": "cpu", "weights_only": True})]


def test_runtime_verifier_requires_converted_assets_and_checks_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.json"
    config.write_text('{"model": "base"}', encoding="utf-8")
    _pin(monkeypatch, "config.json", config)
    checkpoint = tmp_path / "model.ckpt"
    _safe_checkpoint(checkpoint, {"weight": torch.ones(2)})
    _pin(monkeypatch, "model.ckpt", checkpoint)

    with pytest.raises(RuntimeError, match="manifest"):
        audiox_assets.verify_audiox_assets(tmp_path)

    audiox_assets.convert_audiox_base_checkpoint(checkpoint, tmp_path)
    verified = audiox_assets.verify_audiox_assets(tmp_path)
    assert set(verified) == {"config", "model", "manifest"}

    verified["model"].write_bytes(verified["model"].read_bytes() + b"tamper")
    with pytest.raises(RuntimeError, match="bytes"):
        audiox_assets.verify_audiox_assets(tmp_path)


def _managed_python_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
    version: tuple[int, int, int] = (3, 11, 16),
):
    major, minor, patch = version
    python_name = f"python{major}.{minor}"
    runtime = tmp_path / "python" / f"cpython-{major}.{minor}.{patch}-linux-x86_64-gnu"
    runtime_alias = runtime.with_name(f"cpython-{major}.{minor}-linux-x86_64-gnu")
    executable = runtime / "bin" / python_name
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"synthetic Python runtime")
    executable.chmod(0o755)
    stdlib = runtime / "lib" / python_name
    (stdlib / "encodings").mkdir(parents=True)
    (stdlib / "os.py").write_bytes(b"")
    (stdlib / "encodings" / "__init__.py").write_bytes(b"")
    runtime_alias.symlink_to(runtime, target_is_directory=True)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    venv_python = venv / "bin" / "python"
    venv_python.symlink_to(runtime_alias / "bin" / python_name)

    # Keep synthetic metadata local to this module while exercising the real
    # guard against actual files and symlinks.
    runtime_sys = SimpleNamespace(
        prefix=str(venv), exec_prefix=str(venv),
        base_prefix=str(runtime), base_exec_prefix=str(runtime_alias),
        executable=str(venv_python),
        _base_executable=str(runtime_alias / "bin" / python_name),
        version_info=SimpleNamespace(
            major=major, minor=minor, micro=patch, releaselevel="final", serial=0,
        ),
        platform=os.sys.platform,
    )
    runtime_os = ModuleType("os")
    runtime_os.__dict__.update(vars(os))
    runtime_os.__file__ = str(stdlib / "os.py")
    monkeypatch.setattr(audiox_assets, "sys", runtime_sys)
    monkeypatch.setattr(audiox_assets, "os", runtime_os)
    return venv, runtime, runtime_alias, executable, stdlib


def _managed_python_310_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    venv, runtime, runtime_alias, executable, stdlib = _managed_python_environment(
        tmp_path, monkeypatch, version=(3, 10, 21)
    )
    monkeypatch.setattr(audiox_assets.sys, "base_prefix", str(runtime_alias))
    monkeypatch.setattr(audiox_assets.sys, "_base_executable", str(venv / "bin" / "python"))
    monkeypatch.setattr(
        audiox_assets.os, "__file__", str(runtime_alias / "lib" / "python3.10" / "os.py")
    )
    return venv, runtime, runtime_alias, executable, stdlib


def test_bubblewrap_mounts_only_verified_managed_python_runtime(tmp_path, monkeypatch):
    venv, runtime, runtime_alias, _executable, _stdlib = _managed_python_environment(
        tmp_path, monkeypatch
    )
    assert audiox_assets._installed_environment() == (
        venv.resolve(), Path("/opt/arrietty-venv/bin/python"),
        ((runtime.resolve(), runtime.resolve()), (runtime.resolve(), runtime_alias.absolute())),
    )
    checkpoint = tmp_path / "model.ckpt"
    output = tmp_path / "output"
    command = audiox_assets._bubblewrap_command(Path("/usr/bin/bwrap"), checkpoint, output)
    mounts = [command[index:index + 3] for index, value in enumerate(command) if value in ("--bind", "--ro-bind")]
    assert ("--ro-bind", str(runtime.resolve()), str(runtime.resolve())) in mounts
    assert ("--ro-bind", str(runtime.resolve()), str(runtime_alias.absolute())) in mounts
    assert ("--ro-bind", str(venv.resolve()), "/opt/arrietty-venv") in mounts
    assert [mount for mount in mounts if mount[0] == "--bind"] == [("--bind", str(output), "/output")]
    assert all(str(runtime.parent) not in mount[1:] for mount in mounts)
    assert all(str(tmp_path) not in mount[1:] for mount in mounts)
    assert "--unshare-net" in command
    assert "--clearenv" in command
    assert command[command.index("--") + 1:command.index("--") + 3] == (
        "/opt/arrietty-venv/bin/python", "-I",
    )


def test_python310_venv_base_executable_mounts_only_verified_aliases(tmp_path, monkeypatch):
    venv, runtime, runtime_alias, executable, stdlib = _managed_python_310_environment(
        tmp_path, monkeypatch
    )
    venv_python = venv / "bin" / "python"
    assert Path(audiox_assets.sys._base_executable) == venv_python
    assert Path(audiox_assets.sys.executable) == venv_python
    assert Path(audiox_assets.sys.base_prefix) == runtime_alias
    assert Path(audiox_assets.sys.base_exec_prefix) == runtime_alias
    assert Path(audiox_assets.os.__file__) == runtime_alias / "lib" / "python3.10" / "os.py"
    assert venv_python.resolve(strict=True) == executable.resolve(strict=True)
    assert Path(audiox_assets.os.__file__).resolve(strict=True) == (stdlib / "os.py").resolve(strict=True)
    assert audiox_assets._installed_environment() == (
        venv.resolve(), Path("/opt/arrietty-venv/bin/python"),
        ((runtime.resolve(), runtime.resolve()), (runtime.resolve(), runtime_alias.absolute())),
    )

    checkpoint = tmp_path / "model.ckpt"
    output = tmp_path / "output"
    command = audiox_assets._bubblewrap_command(Path("/usr/bin/bwrap"), checkpoint, output)
    mounts = [
        command[index:index + 3] for index, value in enumerate(command)
        if value in ("--bind", "--ro-bind")
    ]
    expected_mounts = [("--ro-bind", "/usr", "/usr")]
    expected_mounts.extend(
        ("--ro-bind", str(path), str(path))
        for path in (Path("/lib"), Path("/lib64")) if path.exists()
    )
    expected_mounts.extend([
        ("--ro-bind", str(runtime.resolve()), str(runtime.resolve())),
        ("--ro-bind", str(runtime.resolve()), str(runtime_alias.absolute())),
        ("--ro-bind", str(venv.resolve()), "/opt/arrietty-venv"),
        ("--ro-bind", str(checkpoint), "/input/model.ckpt"),
        ("--bind", str(output), "/output"),
    ])
    assert mounts == expected_mounts
    assert "--unshare-net" in command
    assert "--clearenv" in command
    assert command[command.index("--") + 1:command.index("--") + 3] == (
        "/opt/arrietty-venv/bin/python", "-I",
    )


def test_real_python310_managed_venv_alias_when_available():
    import sys

    if sys.version_info[:2] != (3, 10) or sys.prefix == sys.base_prefix:
        pytest.skip("requires a Python 3.10 virtual environment")
    if not hasattr(sys, "_base_executable") or not sys._base_executable or not sys.executable:
        pytest.skip("requires base executable metadata")
    lexical_prefix = Path(sys.prefix).absolute()
    lexical_executable = Path(sys.executable).absolute()
    if (
        Path(sys._base_executable).absolute() != lexical_executable
        or lexical_executable.parent != lexical_prefix / "bin"
    ):
        pytest.skip("requires the Python 3.10 venv executable alias")
    try:
        physical_prefix = lexical_prefix.resolve(strict=True)
        physical_executable = lexical_executable.resolve(strict=True)
        base_prefix = Path(sys.base_prefix).absolute()
        base_exec_prefix = Path(sys.base_exec_prefix).absolute()
        physical_base = base_prefix.resolve(strict=True)
        stdlib = physical_base / "lib" / "python3.10"
        runtime_files = (stdlib / "os.py", stdlib / "encodings" / "__init__.py")
        matches = (
            physical_base != Path(physical_base.anchor)
            and base_exec_prefix.resolve(strict=True) == physical_base
            and physical_executable == physical_base / "bin" / "python3.10"
            and physical_executable.is_file()
            and Path(os.__file__).resolve(strict=True) == runtime_files[0]
            and all(
                path.is_file() and path.resolve(strict=True).is_relative_to(physical_base)
                for path in runtime_files
            )
        )
    except (AttributeError, OSError, TypeError, ValueError):
        pytest.skip("requires complete managed Python 3.10 metadata")
    if not matches or any(
        physical_executable.is_relative_to(root)
        for root in (physical_prefix, Path("/usr"), Path("/lib"), Path("/lib64"))
    ):
        pytest.skip("requires the verified non-system managed Python 3.10 layout")
    assert audiox_assets._installed_environment() == (
        physical_prefix,
        Path("/opt/arrietty-venv") / lexical_executable.relative_to(lexical_prefix),
        tuple(
            (physical_base, destination)
            for destination in dict.fromkeys((physical_base, base_prefix, base_exec_prefix))
        ),
    )


@pytest.mark.parametrize("mismatch", [
    "interpreter", "base_executable", "other_venv_alias", "external_alias",
    "executable_outside_bin", "other_runtime_executable", "missing_versioned_executable",
    "redirected_versioned_executable", "base_prefix", "base_exec_prefix", "both_prefixes",
    "root_base", "stdlib", "stdlib_escape", "stdlib_missing", "encodings_escape",
    "encodings_missing",
])
def test_python310_venv_alias_rejects_unverified_paths(tmp_path, monkeypatch, mismatch):
    venv, _runtime, _runtime_alias, executable, stdlib = _managed_python_310_environment(
        tmp_path, monkeypatch
    )
    venv_python = venv / "bin" / "python"
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    other_executable = unrelated / "python"
    other_executable.write_bytes(b"unrelated executable")
    if mismatch == "interpreter":
        venv_python.unlink()
        venv_python.symlink_to(other_executable)
    elif mismatch == "base_executable":
        monkeypatch.setattr(audiox_assets.sys, "_base_executable", str(other_executable))
    elif mismatch in ("other_venv_alias", "external_alias"):
        other_alias = (
            venv / "bin" / "other-python"
            if mismatch == "other_venv_alias" else unrelated / "other-python"
        )
        other_alias.symlink_to(executable)
        monkeypatch.setattr(audiox_assets.sys, "_base_executable", str(other_alias))
    elif mismatch == "executable_outside_bin":
        other_alias = venv / "tools" / "python"
        other_alias.parent.mkdir()
        other_alias.symlink_to(executable)
        monkeypatch.setattr(audiox_assets.sys, "executable", str(other_alias))
        monkeypatch.setattr(audiox_assets.sys, "_base_executable", str(other_alias))
    elif mismatch in (
        "other_runtime_executable", "missing_versioned_executable",
        "redirected_versioned_executable",
    ):
        replacement = executable.with_name("other-python")
        if mismatch == "other_runtime_executable":
            replacement.write_bytes(b"unrelated runtime entry")
        else:
            executable.rename(replacement)
        if mismatch == "redirected_versioned_executable":
            executable.symlink_to(replacement)
        else:
            venv_python.unlink()
            venv_python.symlink_to(replacement)
    elif mismatch in ("base_prefix", "base_exec_prefix"):
        monkeypatch.setattr(audiox_assets.sys, mismatch, str(unrelated))
    elif mismatch == "both_prefixes":
        monkeypatch.setattr(audiox_assets.sys, "base_prefix", str(unrelated))
        monkeypatch.setattr(audiox_assets.sys, "base_exec_prefix", str(unrelated))
    elif mismatch == "root_base":
        monkeypatch.setattr(audiox_assets.sys, "base_prefix", "/")
        monkeypatch.setattr(audiox_assets.sys, "base_exec_prefix", "/")
    elif mismatch == "stdlib":
        monkeypatch.setattr(audiox_assets.os, "__file__", str(other_executable))
    elif mismatch in ("stdlib_escape", "stdlib_missing"):
        os_file = stdlib / "os.py"
        os_file.unlink()
        if mismatch == "stdlib_escape":
            os_file.symlink_to(other_executable)
    elif mismatch in ("encodings_escape", "encodings_missing"):
        encodings = stdlib / "encodings" / "__init__.py"
        encodings.unlink()
        if mismatch == "encodings_escape":
            encodings.symlink_to(other_executable)
    else:
        raise AssertionError(mismatch)
    with pytest.raises(RuntimeError, match="without a verified Python base runtime"):
        audiox_assets._bubblewrap_command(
            Path("/usr/bin/bwrap"), tmp_path / "model.ckpt", tmp_path / "output"
        )


@pytest.mark.parametrize(("owner", "attribute"), [
    ("sys", "prefix"), ("sys", "base_prefix"), ("sys", "base_exec_prefix"),
    ("sys", "executable"), ("sys", "_base_executable"), ("sys", "version_info"),
    ("os", "__file__"),
])
def test_python310_managed_venv_requires_metadata(tmp_path, monkeypatch, owner, attribute):
    _managed_python_310_environment(tmp_path, monkeypatch)
    monkeypatch.delattr(getattr(audiox_assets, owner), attribute)
    with pytest.raises((AttributeError, RuntimeError)):
        audiox_assets._installed_environment()


@pytest.mark.parametrize("mismatch", [
    "interpreter", "base_executable", "base_prefix", "base_exec_prefix", "stdlib", "stdlib_escape",
])
def test_managed_python_rejects_unrelated_runtime_paths(tmp_path, monkeypatch, mismatch):
    venv, _runtime, _runtime_alias, _executable, stdlib = _managed_python_environment(tmp_path, monkeypatch)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    other_executable = unrelated / "python3.11"
    other_executable.write_bytes(b"unrelated executable")
    if mismatch == "interpreter":
        (venv / "bin" / "python").unlink()
        (venv / "bin" / "python").symlink_to(other_executable)
    elif mismatch == "base_executable":
        monkeypatch.setattr(audiox_assets.sys, "_base_executable", str(other_executable))
    elif mismatch in ("base_prefix", "base_exec_prefix"):
        monkeypatch.setattr(audiox_assets.sys, mismatch, str(unrelated))
    elif mismatch == "stdlib":
        monkeypatch.setattr(audiox_assets.os, "__file__", str(other_executable))
    else:
        (stdlib / "os.py").unlink()
        (stdlib / "os.py").symlink_to(other_executable)
    with pytest.raises(RuntimeError, match="without a verified Python base runtime"):
        audiox_assets._bubblewrap_command(Path("/usr/bin/bwrap"), tmp_path / "model.ckpt", tmp_path / "output")


def test_automatic_publisher_uses_exact_pins_and_bubblewrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, commands = _synthetic_publisher(tmp_path, monkeypatch)
    root = tmp_path / "assets"
    outputs = audiox_assets.download_audiox_base_assets(root)

    assert outputs == {
        "config": root / "config.json",
        "model": root / "model.safetensors",
        "manifest": root / "model.metadata.json",
    }
    assert not (root / "model.ckpt").exists()
    assert {call["filename"] for call in calls} == {
        "config.json", "model.ckpt",
    }
    assert all(
        call["revision"] == audiox_assets.AUDIOX_REVISION
        for call in calls if call["repo_id"] == audiox_assets.AUDIOX_REPO
    )
    assert all(
        call["revision"] == next(
            specification["revision"] for specification in audiox_assets.COMPONENTS.values()
            if specification["repository"] == call["repo_id"]
        )
        for call in calls if call["repo_id"] != audiox_assets.AUDIOX_REPO
    )
    command = commands[0]
    assert "--die-with-parent" in command
    assert "--unshare-net" in command
    assert "--clearenv" in command
    assert any(
        command[index:index + 3]
        == ("--ro-bind", str(Path(audiox_assets.sys.prefix).resolve()), "/opt/arrietty-venv")
        for index in range(len(command) - 2)
    )
    assert "-I" in command
    assert (root / "components" / "t5-base" / "config.json").read_bytes() == b"t5"
    assert not list(tmp_path.glob(".assets.audiox-*.partial"))


def test_runtime_snapshot_rejects_incomplete_components_and_self_signed_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    root = tmp_path / "assets"
    audiox_assets.download_audiox_base_assets(root)
    audiox_assets.verify_audiox_runtime_assets(root)

    component = root / "components" / "t5-base" / "config.json"
    payload = component.read_bytes()
    component.unlink()
    with pytest.raises(RuntimeError, match="inventory mismatch"):
        audiox_assets.verify_audiox_runtime_assets(root)
    component.write_bytes(payload)

    manifest_path = root / audiox_assets.CONVERSION_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["inventory"]["tensor_count"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="independently qualified pin"):
        audiox_assets.verify_audiox_runtime_assets(root)


def test_automatic_publisher_requires_independent_inventory_pin_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audiox_assets, "CONVERTED_INVENTORY_PIN", None)
    monkeypatch.setattr(
        audiox_assets, "hf_hub_download",
        lambda **_kwargs: pytest.fail("qualification must precede downloads"),
    )
    with pytest.raises(RuntimeError, match="not been independently qualified"):
        audiox_assets.download_audiox_base_assets(tmp_path / "assets")
    assert not (tmp_path / "assets").exists()


def test_automatic_publisher_fails_closed_without_bubblewrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audiox_assets, "CONVERTED_INVENTORY_PIN", {
        "tensor_count": 1, "parameter_count": 1,
        "tensor_inventory_sha256": "1" * 64,
        "model_size": 1, "model_sha256": "2" * 64,
    })
    monkeypatch.setattr(audiox_assets.sys, "platform", "linux")
    monkeypatch.setattr(
        audiox_assets, "_installed_environment",
        lambda: (tmp_path / "venv", Path("/opt/arrietty-venv/bin/python"), ()),
    )
    monkeypatch.setattr(audiox_assets.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="bwrap was not found"):
        audiox_assets.download_audiox_base_assets(tmp_path / "assets")


def test_automatic_publisher_preserves_symlink_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audiox_assets, "CONVERTED_INVENTORY_PIN", {
        "tensor_count": 1, "parameter_count": 1,
        "tensor_inventory_sha256": "1" * 64,
        "model_size": 1, "model_sha256": "2" * 64,
    })
    monkeypatch.setattr(audiox_assets, "_require_bwrap", lambda _deadline: Path("/usr/bin/bwrap"))
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("keep", encoding="utf-8")
    target = tmp_path / "assets"
    target.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(RuntimeError, match="linked"):
        audiox_assets.download_audiox_base_assets(target)
    assert (foreign / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_automatic_publisher_preserves_racing_target_and_cleans_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    root = tmp_path / "assets"

    def race(_source: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "foreign.txt").write_text("foreign", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(audiox_assets, "_rename_noreplace", race)
    with pytest.raises(FileExistsError):
        audiox_assets.download_audiox_base_assets(root)
    assert (root / "foreign.txt").read_text(encoding="utf-8") == "foreign"
    assert not list(tmp_path.glob(".assets.audiox-*.partial"))


def test_automatic_publisher_cleans_owned_stage_after_converter_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    monkeypatch.setattr(
        audiox_assets, "_run_bwrap_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("converter failed")),
    )
    root = tmp_path / "assets"
    with pytest.raises(RuntimeError, match="converter failed"):
        audiox_assets.download_audiox_base_assets(root)
    assert not root.exists()
    assert not list(tmp_path.glob(".assets.audiox-*.partial"))


def test_automatic_publisher_cleans_stage_when_cancelled_after_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.owned_process import OwnedProcessCancelled

    _synthetic_publisher(tmp_path, monkeypatch)
    cancelled = False
    seen_commands = []

    def cancel_during_sandbox(command, *, cancel_requested, deadline):
        nonlocal cancelled
        assert cancel_requested is not None and not cancel_requested()
        seen_commands.append(command)
        cancelled = True

    monkeypatch.setattr(audiox_assets, "_run_bwrap_command", cancel_during_sandbox)
    root = tmp_path / "assets"
    with pytest.raises(OwnedProcessCancelled, match="cancelled"):
        audiox_assets.download_audiox_base_assets(root, cancel_requested=lambda: cancelled)
    assert len(seen_commands) == 1
    assert not root.exists()
    assert not list(tmp_path.glob(".assets.audiox-*.partial"))


def test_automatic_publisher_rejects_unqualified_inventory_and_cleans_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    wrong = dict(audiox_assets.CONVERTED_INVENTORY_PIN)
    wrong["tensor_inventory_sha256"] = "0" * 64
    monkeypatch.setattr(audiox_assets, "CONVERTED_INVENTORY_PIN", wrong)
    root = tmp_path / "assets"
    with pytest.raises(RuntimeError, match="independently qualified pin"):
        audiox_assets.download_audiox_base_assets(root)
    assert not root.exists()
    assert not list(tmp_path.glob(".assets.audiox-*.partial"))


@pytest.mark.skipif(os.name == "nt", reason="open directory replacement contract is POSIX-specific")
def test_automatic_publisher_preserves_substituted_stage_with_copied_nonce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    original = audiox_assets._copy_pinned_download
    replaced: list[Path] = []

    def substitute(**kwargs) -> None:
        destination = Path(kwargs["destination"])
        stage = next(parent for parent in destination.parents if parent.name.endswith(".partial"))
        if not replaced:
            record = json.loads(
                (stage / audiox_assets.ASSET_PUBLICATION_MANIFEST).read_text(encoding="utf-8")
            )
            shutil.rmtree(stage)
            stage.mkdir()
            (stage / audiox_assets.ASSET_PUBLICATION_MANIFEST).write_text(
                json.dumps(record), encoding="utf-8"
            )
            (stage / "foreign.txt").write_text("keep", encoding="utf-8")
            replaced.append(stage)
            raise RuntimeError("injected stage replacement")
        original(**kwargs)

    monkeypatch.setattr(audiox_assets, "_copy_pinned_download", substitute)
    with pytest.raises(RuntimeError, match="unowned AudioX staging path"):
        audiox_assets.download_audiox_base_assets(tmp_path / "assets")
    assert (replaced[0] / "foreign.txt").read_text(encoding="utf-8") == "keep"


def test_automatic_publisher_cleans_empty_stage_when_initial_marker_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    monkeypatch.setattr(
        audiox_assets, "_write_json_fsync",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("marker write failed")),
    )
    with pytest.raises(OSError, match="marker write failed"):
        audiox_assets.download_audiox_base_assets(tmp_path / "assets")
    assert not list(tmp_path.glob(".assets.audiox-*.partial"))


def test_automatic_publisher_rejects_linked_parent_before_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    foreign = tmp_path / "foreign-parent"
    foreign.mkdir()
    linked = tmp_path / "linked-parent"
    linked.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(RuntimeError, match="path is linked"):
        audiox_assets.download_audiox_base_assets(linked / "assets")
    assert not (foreign / "assets").exists()


def test_automatic_publisher_rejects_linked_nested_component_on_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    root = tmp_path / "assets"
    audiox_assets.download_audiox_base_assets(root)
    component = root / "components" / "t5-base"
    foreign = tmp_path / "foreign-t5"
    component.rename(foreign)
    component.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(RuntimeError, match="contains a linked path"):
        audiox_assets.download_audiox_base_assets(root)
    assert (foreign / "config.json").read_bytes() == b"t5"


def test_automatic_publisher_preserves_stage_with_unexpected_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    write_json = audiox_assets._write_json_fsync
    staged: list[Path] = []

    def inject(path: Path, payload: dict) -> None:
        write_json(path, payload)
        if payload.get("state") == "ready":
            (path.parent / "foreign.bin").write_bytes(b"foreign")
            staged.append(path.parent)

    monkeypatch.setattr(audiox_assets, "_write_json_fsync", inject)
    monkeypatch.setattr(
        audiox_assets, "_rename_noreplace",
        lambda *_args: pytest.fail("stage with an extra file must not publish"),
    )
    with pytest.raises(RuntimeError, match="file inventory mismatch"):
        audiox_assets.download_audiox_base_assets(tmp_path / "assets")
    assert staged and (staged[0] / "foreign.bin").read_bytes() == b"foreign"


def test_automatic_publisher_rejects_extra_file_on_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _synthetic_publisher(tmp_path, monkeypatch)
    root = tmp_path / "assets"
    audiox_assets.download_audiox_base_assets(root)
    extra = root / "pytorch_model.bin"
    extra.write_bytes(b"alternate")
    with pytest.raises(RuntimeError, match="file inventory mismatch"):
        audiox_assets.download_audiox_base_assets(root)
    assert extra.read_bytes() == b"alternate"


def test_component_verifier_and_download_use_exact_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payloads = {"t5-base": {"config.json": b"t5"},
                "clip-vit-base-patch32": {"config.json": b"clip"}}
    for name, spec in audiox_assets.COMPONENTS.items():
        monkeypatch.setitem(spec, "files", {
            filename: (len(data), hashlib.sha256(data).hexdigest())
            for filename, data in payloads[name].items()
        })
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        name = "t5-base" if kwargs["repo_id"] == "google-t5/t5-base" else "clip-vit-base-patch32"
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(payloads[name][kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(audiox_assets, "hf_hub_download", download)
    root = tmp_path / "assets"
    result = audiox_assets.download_audiox_base_components(root)
    assert set(result) == set(payloads)
    assert all(call["revision"] == audiox_assets.COMPONENTS[
        "t5-base" if call["repo_id"] == "google-t5/t5-base" else "clip-vit-base-patch32"
    ]["revision"] for call in calls)
    (result["t5-base"] / "config.json").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="t5-base/config.json"):
        audiox_assets.verify_audiox_components(root)
