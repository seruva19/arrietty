from __future__ import annotations

import asyncio
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
import yaml
from starlette.testclient import TestClient


def test_core_modules_import_when_ml_stack_is_unavailable() -> None:
    import subprocess
    import sys

    source = Path(__file__).resolve().parents[1] / "src"
    script = f"""
import builtins, sys
sys.path.insert(0, {str(source)!r})
real = builtins.__import__
blocked = ('torch', 'torchaudio', 'peft', 'transformers', 'diffusers')
def guarded(name, *args, **kwargs):
    if name in blocked or name.startswith(tuple(item + '.' for item in blocked)):
        raise ImportError('blocked heavy import: ' + name)
    return real(name, *args, **kwargs)
builtins.__import__ = guarded
import arrietty.cli, arrietty.api, arrietty.graph
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_release_readiness_covers_every_backend_and_catalog_node(project_root: Path) -> None:
    from collections import Counter

    from arrietty.backend_readiness import BACKEND_RELEASE_READINESS
    from arrietty.graph import graph_catalog
    from arrietty.model_backends.registry import iter_backend_modules

    backends = {str(module.BACKEND) for module in iter_backend_modules()}
    assert set(BACKEND_RELEASE_READINESS) == backends
    assert BACKEND_RELEASE_READINESS["jasco"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["heartlib"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["minimax_music3"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["tango"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["tango2"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["mustango"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["openmusic"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["stable_audio_open"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["musecontrollite"]["support"] == "implemented"
    assert BACKEND_RELEASE_READINESS["fluxmusic"]["non_commercial"] is True
    levels = Counter(item["support"] for item in BACKEND_RELEASE_READINESS.values())
    # Every classification describes operational scope rather than execution evidence.
    assert set(levels) <= {"implemented", "limited", "experimental"}
    assert sum(levels.values()) == len(backends)
    assert levels["implemented"] >= 29

    catalog = graph_catalog(project_root)
    assert set(catalog["backend_readiness"]) == backends
    backend_nodes = [node for node in catalog["node_types"] if node.get("backend")]
    assert backend_nodes
    assert all(node["release_readiness"] == catalog["backend_readiness"][node["backend"]] for node in backend_nodes)


def test_vendor_contracts_are_exhaustive_and_validate_required_files(tmp_path: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.model_backends.registry import iter_backend_modules
    from arrietty.training.runtime_prepare import validate_vendor_repo
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    backends = {str(module.BACKEND) for module in iter_backend_modules()}
    assert set(VENDOR_CONTRACTS) == backends
    for backend, contract in VENDOR_CONTRACTS.items():
        vendor = tmp_path / backend
        if backend == "ezaudio":
            from arrietty.ezaudio_assets import bundled_source_dir

            shutil.copytree(bundled_source_dir(), vendor)
        elif backend == "audiox":
            from arrietty.vendor_assets import bundled_vendor_source

            source_checkout = Path(__file__).resolve().parents[1] / "vendor" / "AudioX"
            source = source_checkout if source_checkout.is_dir() else bundled_vendor_source("audiox")
            assert source is not None
            shutil.copytree(source, vendor)
        elif backend == "vampnet":
            from arrietty.vendor_assets import bundled_vendor_source

            source_checkout = Path(__file__).resolve().parents[1] / "vendor" / "VampNet"
            source = source_checkout if source_checkout.is_dir() else bundled_vendor_source("vampnet")
            assert source is not None
            shutil.copytree(source, vendor)
        else:
            for relative in contract.required_files:
                path = vendor / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("marker", encoding="utf-8")
        config = SimpleNamespace(
            run_mode="train",
            trainer=SimpleNamespace(
                backend=backend,
                vendor_repo=vendor if contract.required else None,
                sample_every_n_epochs=0,
            ),
            ezaudio=SimpleNamespace(source_dir=vendor if backend == "ezaudio" else None),
            muse=SimpleNamespace(mucodec_repo=None),
            ultimate_drums=SimpleNamespace(source_dir=None),
            yingmusic_singer=SimpleNamespace(engine="native"),
        )
        validate_vendor_repo(config)
        if contract.required:
            required = vendor / contract.required_files[0]
            original = required.read_bytes()
            required.unlink()
            expected_error = (
                "exact verified source inventory" if backend == "ezaudio"
                else "AudioX source" if backend == "audiox"
                else "missing"
            )
            with pytest.raises(ConfigError, match=expected_error):
                validate_vendor_repo(config)
            if backend == "ezaudio":
                required.write_bytes(original + b"\nmodified")
                with pytest.raises(ConfigError, match="exact verified source inventory"):
                    validate_vendor_repo(config)
            elif backend == "audiox":
                assert original
                modified = bytes([original[0] ^ 1]) + original[1:]
                required.write_bytes(modified)
                with pytest.raises(ConfigError, match="AudioX source digest mismatch"):
                    validate_vendor_repo(config)
            elif backend == "vampnet":
                assert original
                modified = bytes([original[0] ^ 1]) + original[1:]
                required.write_bytes(modified)
                with pytest.raises(ConfigError, match="VampNet source identity mismatch"):
                    validate_vendor_repo(config)


def test_server_security_rejects_remote_bind_and_external_outputs(tmp_path: Path, monkeypatch) -> None:
    from arrietty.cli import serve_command
    from arrietty.server_security import validate_config_output_scope

    monkeypatch.setattr("arrietty.cli.uvicorn.run", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit, match="loopback"):
        serve_command("0.0.0.0", 8765)

    config = SimpleNamespace(
        output_dir=tmp_path.parent / "outside",
        eval=SimpleNamespace(audio_output=None),
    )
    with pytest.raises(ValueError, match="project root"):
        validate_config_output_scope(config, tmp_path, allow_external=False)
    validate_config_output_scope(config, tmp_path, allow_external=True)


def test_local_only_middleware_rejects_remote_client() -> None:
    from arrietty.server_security import LocalOnlyMiddleware

    called = False
    sent: list[dict[str, object]] = []

    async def app(scope, receive, send):
        nonlocal called
        called = True

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/health",
        "headers": [],
        "client": ("192.0.2.10", 1234),
    }
    asyncio.run(LocalOnlyMiddleware(app)(scope, receive, send))
    assert called is False
    assert sent[0]["status"] == 403


def test_origin_guard_accepts_loopback_aliases_only_on_the_same_port() -> None:
    from arrietty.server_security import cross_origin_rejection

    assert cross_origin_rejection(
        {"origin": "http://localhost:8890"},
        scheme="http",
        authority="127.0.0.1:8890",
    ) is None
    assert cross_origin_rejection(
        {"origin": "http://[::1]:8890"},
        scheme="http",
        authority="localhost:8890",
    ) is None
    assert cross_origin_rejection(
        {"origin": "http://localhost:8891"},
        scheme="http",
        authority="127.0.0.1:8890",
    ) == "Origin must match this local server."
    assert cross_origin_rejection(
        {"origin": "http://example.test:8890"},
        scheme="http",
        authority="127.0.0.1:8890",
    ) == "Origin must match this local server."


def test_installed_resources_remain_read_only_and_bundled_config_is_launchable(
    tmp_path: Path, monkeypatch,
) -> None:
    import arrietty.api as api_module
    import arrietty.contracts as contracts
    from arrietty.graph_shared import GRAPH_VERSION
    from arrietty.graph_storage import save_graph_workflow

    workspace = tmp_path / "workspace"
    resources = tmp_path / "prefix" / "share" / "arrietty"
    (resources / "web").mkdir(parents=True)
    (resources / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    config_dir = resources / "configs" / "musicgen"
    config_dir.mkdir(parents=True)
    manifest = workspace / "data.csv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("audio_path,caption\nclip.wav,test\n", encoding="utf-8")
    config_path = config_dir / "example.yaml"
    config_path.write_text(yaml.safe_dump({
        "project_name": "packaged-config",
        "output_dir": str(workspace / "output"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 30},
        "trainer": {
            "backend": "musicgen",
            "model_variant": "musicgen-small",
            "checkpoints_dir": str(workspace / "checkpoints"),
            "sample_every_n_epochs": 0,
        },
    }), encoding="utf-8")
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "prefix"))

    paths = contracts.discover_project_paths(workspace)
    assert paths.configs == resources / "configs"
    assert paths.graph_configs == workspace / "configs" / "graphs"
    workflow = save_graph_workflow(
        {"version": GRAPH_VERSION, "nodes": [], "edges": []},
        name="Local",
        project_root=workspace,
    )
    assert workflow.path.is_relative_to(workspace)
    assert not (resources / "configs" / "graphs" / "local.json").exists()
    assert contracts.discover_project_paths(workspace).configs == resources / "configs"

    captured = []

    class Manager:
        def start_run(self, config):
            captured.append(config)
            return SimpleNamespace(to_dict=lambda: {"run_id": "test", "status": "queued"})

        def list_runs(self):
            return []

    monkeypatch.setattr(api_module, "get_trainer_manager", lambda _root: Manager())
    with TestClient(api_module.create_app(workspace, trusted_test_client=True)) as client:
        response = client.post("/api/runs", json={"config_path": str(config_path)})
    assert response.status_code == 200, response.text
    assert captured[0].output_dir == workspace / "output"


def _songgeneration_config(manifest: Path) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest, max_duration=30.0),
        songgeneration=SimpleNamespace(
            description_column="descriptions",
            fallback_caption_column="caption",
            normalize_case=False,
            prompt_audio_column="prompt_audio_path",
            auto_prompt_column="auto_prompt_audio_type",
            prompt_seconds=2.0,
        ),
    )


def test_songgeneration_prompt_audio_is_validated_and_encoded(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.songgeneration_support as support

    audio = tmp_path / "clip.wav"
    prompt = tmp_path / "prompt.wav"
    audio.write_bytes(b"audio")
    prompt.write_bytes(b"prompt")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,lyrics,descriptions,prompt_audio_path,auto_prompt_audio_type\n"
        "one,clip.wav,hello,style,prompt.wav,\n",
        encoding="utf-8",
    )
    config = _songgeneration_config(manifest)
    rows = support._read_rows(config)
    monkeypatch.setattr(support, "_load_audio", lambda *args, **kwargs: torch.zeros(1, 10))
    monkeypatch.setattr(
        support,
        "_encode_3stream",
        lambda **kwargs: torch.arange(30, dtype=torch.long).reshape(3, 10),
    )
    encoder = support.SongGenerationPromptEncoder(
        config,
        vendor_repo=tmp_path,
        audio_tokenizer=object(),
        seperate_tokenizer=object(),
        demucs=object(),
        device="cpu",
        sample_rate=48000,
    )
    encoded = encoder.batch(support._collate(rows))
    assert encoded.shape == (1, 3, 50)
    assert torch.equal(encoded[0, :, :10], torch.arange(30).reshape(3, 10))
    assert torch.all(encoded[0, :, 10:] == 16385)


def test_songgeneration_inference_template_does_not_claim_manifest_prompt_audio(project_root: Path) -> None:
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, "songgeneration")
    assert all(node["type"] != "songgeneration_prompt_audio" for node in graph["nodes"])


def test_workspace_root_ignores_enclosing_repo_for_installed_wheel_venv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty import contracts

    repo = tmp_path / "repo"
    (repo / "src" / "arrietty").mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "arrietty"\n', encoding="utf-8")
    installed_file = (
        repo / ".wheel-smoke" / "lib" / "python3.11" / "site-packages" / "arrietty" / "contracts.py"
    )
    installed_file.parent.mkdir(parents=True)
    installed_file.write_text("# installed\n", encoding="utf-8")
    outside_cwd = tmp_path / "smoke_dir"
    outside_cwd.mkdir()

    monkeypatch.delenv("ARRIETTY_PROJECT_ROOT", raising=False)
    monkeypatch.setattr(contracts, "__file__", str(installed_file))
    monkeypatch.chdir(outside_cwd)
    assert contracts._workspace_root(None) == outside_cwd.resolve()

    # Source checkout __file__ still resolves the checkout even when cwd is outside.
    source_file = repo / "src" / "arrietty" / "contracts.py"
    source_file.write_text("# source\n", encoding="utf-8")
    monkeypatch.setattr(contracts, "__file__", str(source_file))
    assert contracts._workspace_root(None) == repo.resolve()
