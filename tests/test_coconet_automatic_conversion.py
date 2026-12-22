from __future__ import annotations

import subprocess

import pytest


def test_converter_uses_exact_installed_artifact_owned_commands_and_cleans(tmp_path, monkeypatch):
    from arrietty import coconet_assets

    root=tmp_path/"assets"; root.mkdir(); source=root/".coconet-64layers-128filters.tensorflow"; source.mkdir(); target=root/"coconet-64layers-128filters"
    wheel=tmp_path/"exact.whl"; wheel.write_bytes(b"wheel"); commands=[]
    monkeypatch.setattr(coconet_assets,"acquire_backend_install_artifact",None,raising=False)
    monkeypatch.setattr("arrietty.backend_install_artifact.acquire_backend_install_artifact",lambda cache_root: wheel)
    monkeypatch.setattr("arrietty.backend_installer.owned_uv_command",lambda *args: ("uv",*args))
    def run(command,**kwargs):
        commands.append(tuple(command))
        if "arrietty.coconet_port" in " ".join(command): target.mkdir(); (target/"done").write_text("ok")
    monkeypatch.setattr("arrietty.owned_process.run_owned_process",run)
    coconet_assets._convert_downloaded_checkpoint(root,"coconet-64layers-128filters",source,target)
    assert commands[0][0:2]==("uv","venv")
    assert any("--no-deps" in command and str(wheel) in command for command in commands)
    assert any(all(requirement in command for requirement in coconet_assets.CONVERSION_DEPENDENCIES) for command in commands)
    conversion=commands[-1]; assert "arrietty.coconet_port" in " ".join(conversion) and "CUDA_VISIBLE_DEVICES" in " ".join(conversion)
    assert not list(root.glob(".coconet-64layers-128filters.converter-*"))
    assert not list(root.glob(".coconet-64layers-128filters.converter-artifact-*"))


def test_converter_failure_cleans_owned_environment_without_touching_source_or_target(tmp_path, monkeypatch):
    from arrietty import coconet_assets

    root=tmp_path/"assets"; root.mkdir(); source=root/".coconet-64layers-128filters.tensorflow"; source.mkdir(); marker=source/"keep"; marker.write_text("foreign")
    target=root/"coconet-64layers-128filters"
    wheel=tmp_path/"exact.whl"; wheel.write_bytes(b"wheel")
    monkeypatch.setattr("arrietty.backend_install_artifact.acquire_backend_install_artifact",lambda cache_root: wheel)
    monkeypatch.setattr("arrietty.backend_installer.owned_uv_command",lambda *args: ("uv",*args))
    monkeypatch.setattr("arrietty.owned_process.run_owned_process",lambda *a,**k: (_ for _ in ()).throw(subprocess.CalledProcessError(2,a[0])))
    with pytest.raises(RuntimeError,match="Automatic Coconet conversion failed"):
        coconet_assets._convert_downloaded_checkpoint(root,"coconet-64layers-128filters",source,target)
    assert marker.read_text()=="foreign" and not target.exists()
    assert not list(root.glob(".coconet-64layers-128filters.converter-*"))


def test_download_refuses_unverified_existing_conversion_inputs(tmp_path):
    from arrietty.coconet_assets import CHECKPOINT_NAME, download_coconet_checkpoints, tensorflow_dir

    source=tensorflow_dir(tmp_path,CHECKPOINT_NAME); source.mkdir(parents=True); marker=source/"user-file"; marker.write_text("keep")
    with pytest.raises(RuntimeError,match="Refusing to replace unverified"):
        download_coconet_checkpoints(tmp_path,CHECKPOINT_NAME)
    assert marker.read_text()=="keep"


def test_converter_forwards_runtime_cancellation_and_cleans(tmp_path, monkeypatch):
    from arrietty import coconet_assets
    from arrietty.owned_process import OwnedProcessCancelled

    root=tmp_path/"assets"; root.mkdir(); source=root/"source"; source.mkdir(); target=root/"target"
    wheel=tmp_path/"exact.whl"; wheel.write_bytes(b"wheel"); cancelled=lambda: True
    monkeypatch.setattr("arrietty.backend_install_artifact.acquire_backend_install_artifact",lambda cache_root: wheel)
    monkeypatch.setattr("arrietty.backend_installer.owned_uv_command",lambda *args: ("uv",*args))
    def run(_command,*,cancel_requested):
        assert cancel_requested()
        raise OwnedProcessCancelled("cancelled")
    monkeypatch.setattr("arrietty.owned_process.run_owned_process",run)
    with pytest.raises(RuntimeError,match="Automatic Coconet conversion failed"):
        coconet_assets._convert_downloaded_checkpoint(root,"variant",source,target,cancel_requested=cancelled)
    assert not list(root.glob(".variant.converter-*"))


def test_converter_preserves_workspace_when_ownership_marker_changes(tmp_path, monkeypatch):
    from arrietty import coconet_assets

    root=tmp_path/"assets"; root.mkdir(); source=root/"source"; source.mkdir(); target=root/"target"
    wheel=tmp_path/"exact.whl"; wheel.write_bytes(b"wheel")
    monkeypatch.setattr("arrietty.backend_install_artifact.acquire_backend_install_artifact",lambda cache_root: wheel)
    monkeypatch.setattr("arrietty.backend_installer.owned_uv_command",lambda *args: ("uv",*args))
    def replace_marker(_command,**_kwargs):
        workspace=next(root.glob(".variant.converter-*")); (workspace/".arrietty-coconet-converter-owner").write_text("foreign")
        raise subprocess.CalledProcessError(2,_command)
    monkeypatch.setattr("arrietty.owned_process.run_owned_process",replace_marker)
    with pytest.raises(RuntimeError,match="Refusing to remove unowned"):
        coconet_assets._convert_downloaded_checkpoint(root,"variant",source,target)
    workspace=next(root.glob(".variant.converter-*")); assert (workspace/".arrietty-coconet-converter-owner").read_text()=="foreign"
