from __future__ import annotations

import json
import os
import py_compile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.config import ConfigError
from arrietty.custom_nodes import (
    apply_environment_params,
    reload_custom_nodes,
    reset_custom_nodes_registry,
)
from arrietty.graph import compile_graph_spec, materialize_graph_run
from arrietty.graph_catalog import _builtin_node_type_map, _node_type_map
from arrietty.graph_node_order import SHARED_NODE_TYPE_ORDER
from arrietty.graph_templates import _inference_template_graph
from arrietty.workspace_audio import measure_loudness_lufs, normalize_audio_file
from arrietty.workspace_controls import (
    apply_process_priority,
    cache_status,
    flush_vram,
    prune_cache,
    reset_seed_recipe_state,
    validate_extra_packages,
)
from arrietty.workspace_watch import configure_watch_folder, reset_watch_registry, scan_watch_folder

WORKSPACE_TYPES = [
    "custom_nodes",
    "hardware_guard",
    "python_environment",
    "weights_cache",
    "seed_recipe",
    "watch_folder",
    "monitor_loudness",
]


@pytest.fixture(autouse=True)
def clean_workspace_registries(tmp_path: Path):
    reset_custom_nodes_registry(tmp_path)
    reset_watch_registry(tmp_path)
    reset_seed_recipe_state(tmp_path)
    yield
    reset_custom_nodes_registry(tmp_path)
    reset_watch_registry(tmp_path)
    reset_seed_recipe_state(tmp_path)


def _builtin_types(root: Path) -> set[str]:
    return set(_builtin_node_type_map(root))


def _inference_graph(root: Path) -> dict:
    graph = _inference_template_graph(root, "acestep")
    graph["name"] = "Workspace test"
    for node in graph["nodes"]:
        params = node["params"]
        if node["type"] == "checkpoint_index":
            params["selected_checkpoint_path"] = str(root / "adapter")
        if node["type"] == "assets_acestep":
            params["download_checkpoints"] = False
        if node["type"] == "runtime_acestep":
            params.update(device="cpu", precision="fp32")
    return graph


def _append_workspace_nodes(graph: dict, **params_by_type) -> None:
    for node_type in WORKSPACE_TYPES:
        graph["nodes"].append({
            "id": node_type,
            "type": node_type,
            "params": params_by_type.get(node_type, {}),
        })


def test_workspace_nodes_are_standalone_catalog_singletons(tmp_path: Path) -> None:
    definitions = _node_type_map(tmp_path)
    for node_type in WORKSPACE_TYPES:
        definition = definitions[node_type]
        assert definition["category"] == "workspace"
        assert definition["role"] == "workspace_control"
        assert definition["singleton"] is True
        assert definition["inputs"] == []
        assert definition["outputs"] == []
        assert definition["fields"]
    assert SHARED_NODE_TYPE_ORDER[:7] == WORKSPACE_TYPES


def test_compile_applies_all_workspace_nodes_and_preserves_standalone_nodes(tmp_path: Path) -> None:
    graph = _inference_graph(tmp_path)
    _append_workspace_nodes(
        graph,
        hardware_guard={"preferred_device": "cpu", "vram_budget_gb": 12, "idle_unload_seconds": 60, "process_priority": "below_normal"},
        python_environment={"backend": "auto", "python_version": "3.11", "auto_prepare": True, "extra_packages": "numpy>=1.26, soundfile"},
        weights_cache={"hf_hub_offline": True, "hf_transfer_enabled": False, "cache_limit_gb": 25, "prefer_local_mirror": False},
        seed_recipe={"seed_mode": "fixed", "master_seed": 123, "deterministic_algorithms": True, "embed_recipe_metadata": True},
        watch_folder={"enabled": True, "file_extensions": ".wav", "poll_interval_seconds": 4, "debounce_seconds": 1, "auto_launch_mode": "enqueue_job"},
        monitor_loudness={"auto_preview": False, "target_lufs": -16.0, "normalize_on_export": True, "export_format": "flac", "ab_level_match": False},
    )

    compiled = compile_graph_spec(graph, tmp_path)

    assert set(compiled["workspace"]) == set(WORKSPACE_TYPES)
    assert set(compiled.to_dict()["workspace"]) == set(WORKSPACE_TYPES)
    assert {node["type"] for node in compiled.graph["nodes"]} >= set(WORKSPACE_TYPES)
    hardware = compiled.workspace["hardware_guard"]
    assert hardware["preferred_device"] == "cpu"
    assert hardware["auto_optimizations"] == {
        "gradient_checkpointing": True,
        "offload_encoder": True,
        "block_swap_enabled": True,
    }
    assert compiled.config.trainer.device == "cpu"
    assert compiled.config.trainer.gradient_checkpointing is True
    assert compiled.config.trainer.offload_encoder is True
    assert compiled.config.trainer.block_swap_count > 0
    assert compiled.workspace["python_environment"]["resolved_backend"] == "acestep"
    assert compiled.workspace["python_environment"]["extra_packages"] == ["numpy>=1.26", "soundfile"]
    assert compiled.config.trainer.asset_offline_mode is True
    assert compiled.workspace["weights_cache"]["env"] == {"HF_HUB_OFFLINE": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"}
    assert compiled.config.eval.seed == 123
    assert compiled.workspace["seed_recipe"]["effective_seed"] == 123
    assert compiled.workspace["seed_recipe"]["env"]["ARRIETTY_DETERMINISTIC"] == "1"
    assert compiled.workspace["watch_folder"]["auto_launch_mode"] == "enqueue_job"
    assert compiled.workspace["monitor_loudness"]["export_format"] == "flac"


def test_python_environment_rejects_shell_metacharacters_in_packages(tmp_path: Path) -> None:
    assert validate_extra_packages("numpy>=1.26, sound_file==0.12.1") == ["numpy>=1.26", "sound_file==0.12.1"]
    for malicious in ["numpy; rm -rf /", "$(evil)", "pkg`whoami`", "pkg && calc", "pkg|sh"]:
        with pytest.raises(ConfigError, match="Invalid extra package"):
            validate_extra_packages(malicious)
    graph = _inference_graph(tmp_path)
    _append_workspace_nodes(graph, python_environment={"extra_packages": "numpy; rm -rf /"})
    with pytest.raises(ConfigError, match="Invalid extra package"):
        compile_graph_spec(graph, tmp_path)


def test_seed_recipe_increment_random_and_recipe_json(tmp_path: Path) -> None:
    def compile_with(seed_mode: str):
        graph = _inference_graph(tmp_path)
        _append_workspace_nodes(graph, seed_recipe={"seed_mode": seed_mode, "master_seed": 7, "embed_recipe_metadata": True})
        return compile_graph_spec(graph, tmp_path)

    assert compile_with("increment").workspace["seed_recipe"]["effective_seed"] == 7
    assert compile_with("increment").workspace["seed_recipe"]["effective_seed"] == 8
    random_seed = compile_with("random").workspace["seed_recipe"]["effective_seed"]
    assert 0 <= random_seed < 2**31 - 1

    compiled = compile_with("increment")
    config_path, graph_path = materialize_graph_run(compiled, tmp_path)
    recipe_path = config_path.parent / "recipe.json"
    assert recipe_path.is_file()
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert recipe["kind"] == "arrietty.recipe"
    assert recipe["effective_seed"] == compiled.workspace["seed_recipe"]["effective_seed"]
    assert recipe["backend"] == "acestep"
    assert recipe["config_sha256"]
    assert recipe["graph"]["nodes"]
    assert graph_path.parent == recipe_path.parent


def test_custom_nodes_hot_reload_add_edit_delete_and_catalog_merge(tmp_path: Path) -> None:
    directory = tmp_path / "custom_nodes"
    directory.mkdir()
    module = directory / "hello_node.py"
    spec_template = (
        "NODE_SPEC={{'type':'hello_node','title':'{title}','inputs':[],'outputs':[],"
        "'fields':[{{'key':'text','kind':'string','default':'hello'}}]}}\n"
    )
    module.write_text(spec_template.format(title="Hello One"), encoding="utf-8")
    original = module.stat()
    py_compile.compile(module, doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)

    first = reload_custom_nodes(tmp_path, builtin_types=_builtin_types(tmp_path))
    assert first["revision"] >= 1
    assert first["loaded_count"] == 1
    definitions = _node_type_map(tmp_path)
    assert definitions["hello_node"]["role"] == "custom_node"
    assert definitions["hello_node"]["source"] == "custom"
    assert definitions["hello_node"]["inputs"] == []
    assert definitions["hello_node"]["outputs"] == []

    module.write_text(spec_template.format(title="Hello Two"), encoding="utf-8")
    os.utime(module, ns=(original.st_atime_ns, original.st_mtime_ns))
    second = reload_custom_nodes(tmp_path, builtin_types=_builtin_types(tmp_path))
    assert second["revision"] > first["revision"]
    assert _node_type_map(tmp_path)["hello_node"]["title"] == "Hello Two"

    module.unlink()
    third = reload_custom_nodes(tmp_path, builtin_types=_builtin_types(tmp_path))
    assert third["revision"] > second["revision"]
    assert third["loaded_count"] == 0
    assert "hello_node" not in _node_type_map(tmp_path)


def test_custom_nodes_error_isolation_collision_auto_scan_and_standalone_compile(tmp_path: Path) -> None:
    directory = tmp_path / "custom_nodes"
    directory.mkdir()
    (directory / "broken.py").write_text("def nope(:\n", encoding="utf-8")
    (directory / "collision.py").write_text(
        "NODE_SPEC={'type':'dataset_source','title':'Bad','inputs':[],'outputs':[]}\n",
        encoding="utf-8",
    )
    (directory / "valid.py").write_text(
        "NODE_SPEC={'type':'valid_custom','title':'Valid','inputs':[],'outputs':[]}\n",
        encoding="utf-8",
    )
    status = reload_custom_nodes(tmp_path, builtin_types=_builtin_types(tmp_path))
    assert status["loaded_count"] == 1
    assert len(status["errors"]) == 2
    assert {Path(item["file"]).name for item in status["errors"]} == {"broken.py", "collision.py"}

    graph = _inference_graph(tmp_path)
    graph["nodes"].append({"id": "custom-control", "type": "valid_custom", "params": {}})
    compiled = compile_graph_spec(graph, tmp_path)
    assert any(node["type"] == "valid_custom" for node in compiled.graph["nodes"])

    disabled = apply_environment_params(
        tmp_path,
        {"auto_scan_custom_nodes": False},
        builtin_types=_builtin_types(tmp_path),
    )
    assert disabled["loaded_count"] == 0
    assert "valid_custom" not in _node_type_map(tmp_path)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="platform has no symlink support")
def test_custom_nodes_rejects_symlinked_module(tmp_path: Path) -> None:
    directory = tmp_path / "custom_nodes"
    directory.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("NODE_SPEC={'type':'symlinked','title':'Bad','inputs':[],'outputs':[]}\n", encoding="utf-8")
    try:
        os.symlink(outside, directory / "linked.py")
    except OSError as exc:
        pytest.skip(f"symlink unavailable: {exc}")
    status = reload_custom_nodes(tmp_path, builtin_types=_builtin_types(tmp_path))
    assert status["loaded_count"] == 0
    assert any("symlink" in item["error"].lower() for item in status["errors"])


def test_hardware_helpers_report_safe_results() -> None:
    flushed = flush_vram()
    assert "python_objects_collected" in flushed
    assert "cuda" in flushed
    invalid = apply_process_priority("realtime")
    assert invalid["applied"] is False
    normal = apply_process_priority("normal")
    assert normal["requested"] == "normal"


def test_cache_status_and_prune_are_scoped_and_support_dry_run(tmp_path: Path) -> None:
    cache_dir = tmp_path / "checkpoints" / "cache"
    cache_dir.mkdir(parents=True)
    old_file = cache_dir / "old.bin"
    new_file = cache_dir / "new.bin"
    old_file.write_bytes(b"x" * 10)
    new_file.write_bytes(b"y" * 10)
    os.utime(old_file, ns=(1_000_000_000, 1_000_000_000))
    os.utime(new_file, ns=(2_000_000_000, 2_000_000_000))
    model_file = tmp_path / "checkpoints" / "model.safetensors"
    model_file.write_bytes(b"m" * 10)

    status = cache_status(tmp_path)
    assert status["checkpoints_bytes"] == 30
    assert status["prune_scopes"] == [str(cache_dir)]
    limit_gb = 15 / (1024 ** 3)
    planned = prune_cache(tmp_path, limit_gb=limit_gb, dry_run=True)
    assert planned["dry_run"] is True
    assert planned["candidate_count"] == 1
    assert planned["candidates"][0]["relative_path"] == "cache/old.bin"
    assert all("model.safetensors" not in item["relative_path"] for item in planned["candidates"])
    assert old_file.exists()

    applied = prune_cache(tmp_path, limit_gb=limit_gb, dry_run=False)
    assert applied["removed_files"] == 1
    assert not old_file.exists()
    assert new_file.exists()
    assert model_file.exists()


def test_watch_folder_scan_dedupes_changes_and_rejects_symlinks(tmp_path: Path) -> None:
    configure_watch_folder(tmp_path, {"enabled": True, "file_extensions": ".wav,.mid", "debounce_seconds": 1})
    inbox = tmp_path / "watch_inbox"
    inbox.mkdir()
    audio = inbox / "take.wav"
    ignored = inbox / "notes.txt"
    audio.write_bytes(b"wav-one")
    ignored.write_bytes(b"ignore")
    old_ns = 3_000_000_000
    os.utime(audio, ns=(old_ns, old_ns))
    os.utime(ignored, ns=(old_ns, old_ns))

    first = scan_watch_folder(tmp_path)
    assert first["new_count"] == 1
    assert first["entries"][0]["relative_path"] == "take.wav"
    assert first["entries"][0]["outbox_dir"] == str((tmp_path / "watch_outbox").resolve())
    second = scan_watch_folder(tmp_path)
    assert second["new_count"] == 0

    audio.write_bytes(b"wav-one-changed")
    os.utime(audio, ns=(old_ns, old_ns))
    changed = scan_watch_folder(tmp_path)
    assert changed["new_count"] == 1

    if hasattr(os, "symlink"):
        outside = tmp_path / "outside.wav"
        outside.write_bytes(b"outside")
        try:
            os.symlink(outside, inbox / "linked.wav")
        except OSError:
            pass
        else:
            scanned = scan_watch_folder(tmp_path)
            assert all(entry["relative_path"] != "linked.wav" for entry in scanned["entries"])
            assert any("symlink" in error.lower() for error in scanned["errors"])


def test_loudness_measurement_and_real_audio_exports(tmp_path: Path) -> None:
    sample_rate = 48_000
    t = np.arange(sample_rate, dtype=np.float64) / sample_rate
    audio = 0.05 * np.sin(2 * np.pi * 440 * t)
    measured = measure_loudness_lufs(audio, sample_rate)
    assert measured["integrated_lufs"] == pytest.approx(-29.7, abs=0.2)
    assert measured["rms_dbfs"] == pytest.approx(-29.0, abs=0.2)
    assert measured["true_peak_dbfs"] < 0

    source = tmp_path / "input.wav"
    sf.write(source, audio, sample_rate, subtype="PCM_16")
    for export_format, subtype, container in [
        ("wav24", "PCM_24", "WAV"),
        ("wav16", "PCM_16", "WAV"),
        ("flac", "PCM_24", "FLAC"),
    ]:
        destination = tmp_path / f"normalized-{export_format}{'.flac' if export_format == 'flac' else '.wav'}"
        result = normalize_audio_file(source, destination, target_lufs=-14.0, export_format=export_format)
        info = sf.info(destination)
        assert result["after"]["integrated_lufs"] == pytest.approx(-14.0, abs=0.05)
        assert result["gain_db"] > 0
        assert info.subtype == subtype
        assert info.format == container


def _client(root: Path) -> TestClient:
    (root / "web").mkdir(exist_ok=True)
    (root / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    return TestClient(create_app(root, trusted_test_client=True), base_url="http://127.0.0.1")


def test_workspace_http_api_routes(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        custom_status = client.get("/api/custom-nodes/status")
        assert custom_status.status_code == 200
        assert custom_status.json()["directory"] == str((tmp_path / "custom_nodes").resolve())
        configured = client.post("/api/custom-nodes/config", json={"poll_interval_seconds": 3, "hot_reload_custom_nodes": True})
        assert configured.status_code == 200
        assert configured.json()["config"]["poll_interval_seconds"] == 3
        reloaded = client.post("/api/custom-nodes/reload")
        assert reloaded.status_code == 200
        assert "revision" in reloaded.json()

        assert client.get("/api/workspace/hardware").status_code == 200
        flushed = client.post("/api/workspace/hardware/flush-vram")
        assert flushed.status_code == 200
        assert "python_objects_collected" in flushed.json()
        assert client.get("/api/workspace/cache/status").status_code == 200
        prune = client.post("/api/workspace/cache/prune", json={"limit_gb": 0, "dry_run": True})
        assert prune.status_code == 200
        assert prune.json()["dry_run"] is True

        watch_config = client.post("/api/workspace/watch/config", json={"enabled": True, "file_extensions": ".wav"})
        assert watch_config.status_code == 200
        assert watch_config.json()["config"]["enabled"] is True
        assert client.get("/api/workspace/watch/status").status_code == 200
        scan = client.post("/api/workspace/watch/scan")
        assert scan.status_code == 200
        assert scan.json()["new_count"] == 0

        sample_rate = 24_000
        audio = 0.03 * np.sin(2 * np.pi * 220 * np.arange(sample_rate) / sample_rate)
        sf.write(tmp_path / "preview.wav", audio, sample_rate)
        preview = client.post("/api/workspace/audio/loudness-preview", json={"path": "preview.wav", "target_lufs": -14})
        assert preview.status_code == 200
        assert preview.json()["gain_db"] > 0
        endpoint = "/api/workspace/audio/loudness-preview"
        for zero in (0, 0.0):
            response = client.post(endpoint, json={"path": "preview.wav", "target_lufs": zero})
            assert response.status_code == 200
            assert response.json()["target_lufs"] == 0.0
        for invalid in (True, False, None, "-14", [], {}, float("nan"), float("inf"), -float("inf")):
            body = json.dumps({"path": "preview.wav", "target_lufs": invalid})
            assert client.post(endpoint, content=body, headers={"Content-Type": "application/json"}).status_code == 400
        traversal = client.post("/api/workspace/audio/loudness-preview", json={"path": "../outside.wav"})
        assert traversal.status_code == 400

        catalog = client.get("/api/graphs/catalog")
        assert catalog.status_code == 200
        node_types = {item["type"]: item for item in catalog.json()["node_types"]}
        assert set(WORKSPACE_TYPES) <= set(node_types)
        assert all(node_types[node_type]["category"] == "workspace" for node_type in WORKSPACE_TYPES)
        assert "custom_nodes" in catalog.json()


def test_sanitized_worker_env_strips_host_python_overrides() -> None:
    from arrietty.training.runtime import _sanitized_worker_env

    cleaned = _sanitized_worker_env(
        {
            "PATH": "/usr/bin",
            "PYTHONPATH": "/host/site",
            "PYTHONHOME": "/host/python",
            "PYTHONSTARTUP": "/host/startup.py",
            "PYTHONUSERBASE": "/host/userbase",
            "CUDA_VISIBLE_DEVICES": "0",
        }
    )
    for forbidden in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE"):
        assert forbidden not in cleaned
    assert cleaned["PYTHONNOUSERSITE"] == "1"
    assert cleaned["PATH"] == "/usr/bin"
    assert cleaned["CUDA_VISIBLE_DEVICES"] == "0"


def test_flush_vram_lazy_torch_check(monkeypatch) -> None:
    import sys
    import types
    from arrietty.workspace_controls import flush_vram

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    res_no_torch = flush_vram(load_torch=False)
    assert res_no_torch["cuda"] == {"available": False, "cache_cleared": False}
    assert "torch" not in sys.modules

    cleared = {"count": 0}
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: cleared.__setitem__("count", cleared["count"] + 1),
            device_count=lambda: 1,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    res_with_torch = flush_vram(load_torch=False)
    assert res_with_torch["cuda"] == {"available": True, "cache_cleared": True, "device_count": 1}
    assert cleared["count"] == 1
