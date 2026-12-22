"""Tests for 1-click GPU profiles, Environments v2 API, and 60-second quickstart assets."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from arrietty import api_studio_environments, gpu_profiles
from arrietty.api import create_app
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.quickstart_assets import (
    QUICKSTART_ASSET_NAMES,
    quickstart_asset_path,
    resolve_quickstart_uri,
)


def _client(tmp_path: Path) -> TestClient:
    (tmp_path / "web").mkdir(exist_ok=True)
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    return TestClient(create_app(tmp_path, trusted_test_client=True), base_url="http://127.0.0.1")


def test_gpu_profile_endpoint_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(gpu_profiles, "_detect_via_nvidia_smi", lambda: None)
    monkeypatch.setattr(gpu_profiles, "_detect_via_torch", lambda: None)

    with _client(tmp_path) as client:
        response = client.get("/api/system/gpu-profile")
    assert response.status_code == 200
    payload = response.json()
    assert payload["detected"] is False
    assert payload["recommended_profile"] == "cpu"
    assert set(payload["profiles"]) == {"cpu", "8gb", "12gb", "16gb", "24gb"}
    assert "acestep" in payload["backend_fit"]
    assert payload["backend_fit"]["fluidsynth"]["cpu_only"] is True
    assert payload["backend_fit"]["fluidsynth"]["min_vram_gb"] == 0


def test_gpu_profile_detection_maps_vram_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_profiles, "_detect_via_nvidia_smi", lambda: ("RTX 4070", 12.0))
    hw = gpu_profiles.detect_gpu_hardware()
    assert hw["detected"] is True
    assert hw["device_name"] == "RTX 4070"
    assert hw["recommended_profile"] == "12gb"
    assert gpu_profiles.recommended_profile_for_vram(8.0) == "8gb"
    assert gpu_profiles.recommended_profile_for_vram(16.0) == "16gb"
    assert gpu_profiles.recommended_profile_for_vram(32.0) == "24gb"


def test_apply_gpu_profile_respects_backend_and_mode_capabilities() -> None:
    root = Path(__file__).resolve().parents[1]
    defs = _node_type_map(root)

    # ACE-Step training supports NF4 + gradient checkpointing
    train_graph = _template_graph(root, "acestep", defs)
    tuned_train = gpu_profiles.apply_gpu_profile_to_graph(train_graph, "8gb", defs)
    opt_node = next(n for n in tuned_train["nodes"] if n["type"] == "model_optimization")
    rt_node = next(n for n in tuned_train["nodes"] if n["type"] == "runtime_acestep")
    assert opt_node["params"]["quantization_mode"] == "nf4"
    assert rt_node["params"]["gradient_checkpointing"] is True
    assert rt_node["params"]["batch_size"] == 1

    # ACE-Step generate does NOT implement frozen NF4; profile must leave it untouched so it compiles!
    gen_graph = _inference_template_graph(root, "acestep", defs, review=False)
    for n in gen_graph["nodes"]:
        if n["type"] == "checkpoint_index":
            n["params"]["selected_checkpoint_path"] = "output/acestep-quickstart-lora/final_adapter"
            n["params"]["selected_checkpoint_step"] = 1
    tuned_gen = gpu_profiles.apply_gpu_profile_to_graph(gen_graph, "8gb", defs)
    gen_opt = next(n for n in tuned_gen["nodes"] if n["type"] == "model_optimization")
    assert gen_opt["params"]["quantization_mode"] == "none"
    compile_graph_spec(tuned_gen, project_root=root)


def test_environments_v2_summary_and_safe_cache_clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_root = tmp_path / "envs"
    hf_root = tmp_path / "hf_hub"
    (env_root / "demucs").mkdir(parents=True)
    (env_root / "demucs" / api_studio_environments.METADATA_NAME).write_text('{"backend":"demucs"}', encoding="utf-8")
    (env_root / "demucs" / "bin.dat").write_bytes(b"x" * 2048)
    (env_root / "unmanaged_dir").mkdir(parents=True)
    (env_root / "unmanaged_dir" / "keep.txt").write_text("keep", encoding="utf-8")
    (hf_root / "models--org--demo").mkdir(parents=True)
    (hf_root / "models--org--demo" / "weights.bin").write_bytes(b"y" * 4096)
    (hf_root / "models--org--small").mkdir(parents=True)
    (hf_root / "models--org--small" / "tiny.bin").write_bytes(b"z" * 128)

    monkeypatch.setattr(api_studio_environments, "default_environment_root", lambda: env_root)
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_root))

    with _client(tmp_path) as client:
        resp = client.get("/api/environments/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert [e["name"] for e in data["environments"]] == ["demucs"]
        assert data["total_env_bytes"] > 2048
        assert data["total_cache_bytes"] == 4096 + 128
        assert data["weight_caches"][0]["name"] == "models--org--demo"
        assert data["weight_caches"][0]["repo_id"] == "org/demo"

        # Path traversal, non-model cache names, and unmanaged env dirs are rejected
        bad = client.post("/api/environments/cache/clean", json={"target_type": "hf_cache", "target_name": "../envs"})
        assert bad.status_code == 400
        bad2 = client.post("/api/environments/cache/clean", json={"target_type": "hf_cache", "target_name": "other_dir"})
        assert bad2.status_code == 400
        bad3 = client.post("/api/environments/cache/clean", json={"target_type": "env", "target_name": "unmanaged_dir"})
        assert bad3.status_code == 400
        assert (env_root / "unmanaged_dir" / "keep.txt").is_file()

        # Symlinks / Windows junctions / reparse points are rejected before resolve()
        monkeypatch.setattr(
            api_studio_environments,
            "_is_reparse_or_symlink",
            lambda p: p.name == "models--org--small",
        )
        reparse_resp = client.post("/api/environments/cache/clean", json={"target_type": "hf_cache", "target_name": "models--org--small"})
        assert reparse_resp.status_code == 400
        assert (hf_root / "models--org--small" / "tiny.bin").is_file()
        monkeypatch.undo()
        monkeypatch.setattr(api_studio_environments, "default_environment_root", lambda: env_root)
        monkeypatch.setenv("HF_HUB_CACHE", str(hf_root))

        # Valid clean removes target and reports exact freed bytes
        ok = client.post("/api/environments/cache/clean", json={"target_type": "hf_cache", "target_name": "models--org--demo"})
        assert ok.status_code == 200
        assert ok.json()["deleted"] is True
        assert ok.json()["freed_bytes"] == 4096
        assert not (hf_root / "models--org--demo").exists()

        # Valid recognized Arrietty env removes cleanly under install lock
        ok_env = client.post("/api/environments/cache/clean", json={"target_type": "env", "target_name": "demucs"})
        assert ok_env.status_code == 200
        assert ok_env.json()["deleted"] is True
        assert not (env_root / "demucs").exists()


def test_environments_v2_hf_token_verify_and_weight_download_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from arrietty.checkpoints import download_required_checkpoints
    from huggingface_hub.errors import GatedRepoError

    monkeypatch.setattr(api_studio_environments, "get_token", lambda: None)
    with _client(tmp_path) as client:
        missing = client.get("/api/environments/hf-token/verify")
        assert missing.status_code == 200
        assert missing.json()["present"] is False
        assert missing.json()["valid"] is False

    # Fake valid token & HfApi using auth_check()
    class _FakeApi:
        def __init__(self, token=None):
            self.token = token

        def whoami(self):
            return {"name": "tester"}

        def auth_check(self, repo_id: str):
            return None

    monkeypatch.setattr(api_studio_environments, "get_token", lambda: "hf_secret_never_echoed")
    monkeypatch.setattr(api_studio_environments, "HfApi", _FakeApi)
    with _client(tmp_path) as client:
        verified = client.get("/api/environments/hf-token/verify?backend=acestep")
        assert verified.status_code == 200
        body = verified.json()
        assert body["valid"] is True
        assert body["username"] == "tester"
        assert body["gated_access"] == "granted"
        assert "hf_secret_never_echoed" not in json.dumps(body)

    # Distinguish access denial vs connectivity error
    class _DeniedApi(_FakeApi):
        def auth_check(self, repo_id: str):
            err = GatedRepoError.__new__(GatedRepoError)
            Exception.__init__(err, "gated")
            raise err

    class _OfflineApi(_FakeApi):
        def auth_check(self, repo_id: str):
            raise ConnectionError("offline")

    monkeypatch.setattr(api_studio_environments, "HfApi", _DeniedApi)
    with _client(tmp_path) as client:
        denied = client.get("/api/environments/hf-token/verify?backend=acestep").json()
        assert denied["gated_access"] == "denied"

    monkeypatch.setattr(api_studio_environments, "HfApi", _OfflineApi)
    with _client(tmp_path) as client:
        offline = client.get("/api/environments/hf-token/verify?backend=acestep").json()
        assert offline["gated_access"] == "error"

    # Unsupported backends must be rejected before creating any download job
    # and download_required_checkpoints must never fall back to ACE-Step!
    called = []
    monkeypatch.setattr(
        api_studio_environments,
        "download_required_checkpoints",
        lambda *args, **kwargs: (called.append((args, kwargs)), {"downloaded": ["mock.safetensors"]})[1],
    )
    repo_root = Path(__file__).resolve().parents[1]
    with TestClient(create_app(repo_root, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        for unsupported in ("fluidsynth", "basic_pitch", "demucs"):
            rejected = client.post("/api/environments/weights/download", json={"backend": unsupported})
            assert rejected.status_code == 400
            assert rejected.json()["code"] == "auto_download_unsupported"
        assert called == []

        # Mismatched backend vs config_path is rejected
        mismatch = client.post(
            "/api/environments/weights/download",
            json={"backend": "acestep", "config_path": "configs/demucs/example.yaml"},
        )
        assert mismatch.status_code == 400
        assert mismatch.json()["code"] == "backend_mismatch"

        # Supported backend (acestep) starts and completes cleanly
        start = client.post("/api/environments/weights/download", json={"backend": "acestep"})
        assert start.status_code == 202
        job_id = start.json()["job_id"]
        final = None
        for _ in range(40):
            poll = client.get(f"/api/environments/weights/download/{job_id}")
            assert poll.status_code == 200
            final = poll.json()
            if final["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)
        assert final is not None and final["status"] == "completed"
        assert final["progress_pct"] == 100

    with pytest.raises(ValueError, match="not supported"):
        download_required_checkpoints(tmp_path / "ckpts", "htdemucs", backend="demucs")


def test_weight_download_admission_bounded_when_no_terminal_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    submitted: list[object] = []

    class _NoopExecutor:
        def submit(self, fn):
            submitted.append(fn)
            return None

    monkeypatch.setattr(api_studio_environments, "_DOWNLOAD_EXECUTOR", _NoopExecutor())
    monkeypatch.setattr(api_studio_environments, "_MAX_DOWNLOAD_JOBS", 2)
    with api_studio_environments._DOWNLOAD_LOCK:
        saved_jobs = dict(api_studio_environments._DOWNLOAD_JOBS)
        saved_keys = dict(api_studio_environments._ACTIVE_DOWNLOAD_KEYS)
        api_studio_environments._DOWNLOAD_JOBS.clear()
        api_studio_environments._ACTIVE_DOWNLOAD_KEYS.clear()

    try:
        with TestClient(create_app(repo_root, trusted_test_client=True), base_url="http://127.0.0.1") as client:
            r1 = client.post("/api/environments/weights/download", json={"backend": "acestep"})
            assert r1.status_code == 202
            r2 = client.post("/api/environments/weights/download", json={"backend": "acemusic_flash"})
            assert r2.status_code == 202
            # Deduplicating an already-running job still succeeds with 202
            r1_dup = client.post("/api/environments/weights/download", json={"backend": "acestep"})
            assert r1_dup.status_code == 202
            assert r1_dup.json()["job_id"] == r1.json()["job_id"]
            # A 3rd distinct download when all slots are running is rejected with 429
            r3 = client.post("/api/environments/weights/download", json={"backend": "yue"})
            assert r3.status_code == 429
            assert r3.json()["code"] == "download_queue_full"
            assert len(submitted) == 2
            assert len(api_studio_environments._DOWNLOAD_JOBS) == 2

            # Once one job reaches terminal state, a new job evicts it and is admitted
            with api_studio_environments._DOWNLOAD_LOCK:
                api_studio_environments._DOWNLOAD_JOBS[r1.json()["job_id"]]["status"] = "completed"
            r3_ok = client.post("/api/environments/weights/download", json={"backend": "yue"})
            assert r3_ok.status_code == 202
            assert len(submitted) == 3
            assert len(api_studio_environments._DOWNLOAD_JOBS) == 2
    finally:
        with api_studio_environments._DOWNLOAD_LOCK:
            api_studio_environments._DOWNLOAD_JOBS.clear()
            api_studio_environments._DOWNLOAD_JOBS.update(saved_jobs)
            api_studio_environments._ACTIVE_DOWNLOAD_KEYS.clear()
            api_studio_environments._ACTIVE_DOWNLOAD_KEYS.update(saved_keys)


def test_quickstart_cc0_assets_and_templates_compile_under_all_gpu_profiles(tmp_path: Path) -> None:
    from arrietty.data.manifest import validate_manifest

    total_bytes = 0
    for name in QUICKSTART_ASSET_NAMES:
        asset = quickstart_asset_path(name)
        assert asset.is_file(), f"Missing quickstart asset: {name}"
        total_bytes += asset.stat().st_size
        assert resolve_quickstart_uri(f"quickstart://{name}") == str(asset)
    assert total_bytes <= 540 * 1024

    # Packaged quickstart manifest validates cleanly with all bundled audio files present
    manifest_report = validate_manifest(quickstart_asset_path("quickstart_manifest.csv"))
    assert manifest_report.issues == []
    assert len(manifest_report.examples) == 3

    repo_root = Path(__file__).resolve().parents[1]
    defs = _node_type_map(repo_root)
    quickstart_files = sorted(repo_root.glob("configs/*/workflow-quickstart-*.json"))
    assert len(quickstart_files) == 5
    for wf in quickstart_files:
        graph = json.loads(wf.read_text(encoding="utf-8"))
        # Base unmodified quickstart compiles
        compiled = compile_graph_spec(graph, project_root=tmp_path)
        assert compiled.config is not None
        if wf.name == "workflow-quickstart-music-gen.json":
            assert compiled.config.eval.adapter_path is None
        # Every GPU profile (including cpu, 8gb, 12gb, 16gb, 24gb) preserves compilability!
        for profile_id in ("cpu", "8gb", "12gb", "16gb", "24gb"):
            tuned = gpu_profiles.apply_gpu_profile_to_graph(graph, profile_id, defs)
            tuned_compiled = compile_graph_spec(tuned, project_root=tmp_path)
            assert tuned_compiled.config is not None, (wf.name, profile_id)


def test_gpu_fit_distinguishes_measured_and_binds_default_device(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = gpu_profiles.backend_gpu_fit_map()
    assert fit["musegran"]["fit_source"] == "measured"
    assert fit["musegran"]["measured_peak_gb"] == pytest.approx(10.42, abs=0.05)
    assert fit["musegran"]["min_vram_gb"] >= 11
    assert fit["fluidsynth"]["fit_source"] == "cpu_only"
    assert fit["acestep"]["fit_source"] == "estimated"

    class _Proc:
        returncode = 0
        stdout = "0, GPU-aaa, RTX 3060, 12288\n1, GPU-bbb, RTX 5090, 32768\n"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu_profiles.subprocess, "run", lambda *a, **kw: _Proc())
    assert gpu_profiles._detect_via_nvidia_smi() == ("RTX 3060", 12.0)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert gpu_profiles._detect_via_nvidia_smi() == ("RTX 5090", 32.0)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu_profiles._detect_via_nvidia_smi() is None


def test_gpu_fit_parameter_aware_lalm_and_a100_receipts() -> None:
    gpu_profiles._cached_backend_gpu_fit.cache_clear()
    fit = gpu_profiles.backend_gpu_fit_map()
    # 30B MoE must never be estimated as 8 GB without measurements
    assert fit["qwen3_omni_30b"]["fit_source"] == "unknown"
    assert fit["qwen3_omni_30b"]["min_vram_gb"] >= 48
    assert fit["qwen3_omni_30b"]["verified_on_gpu"] is False
    # 7B-11B unmeasured LALMs must not claim 8 GB
    assert fit["acestep_captioner"]["min_vram_gb"] >= 12
    assert fit["music_flamingo"]["min_vram_gb"] >= 12
    # Confirmed A100 receipts promote deformer, xcodec2, and audio_flamingo_3 to measured
    for backend, expected_min in (("deformer", 25), ("xcodec2", 3), ("audio_flamingo_3", 6)):
        assert fit[backend]["fit_source"] == "measured"
        assert fit[backend]["verified_on_gpu"] is True
        assert fit[backend]["min_vram_gb"] == expected_min


def test_system_doctor_endpoint_returns_environment_report(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.get("/api/system/doctor")
    assert response.status_code == 200
    payload = response.json()
    assert "python_version" in payload
    assert "cuda_available" in payload
    assert "dependencies" in payload
    assert "soundfile" in payload["dependencies"]


def test_synthetic_cpu_engine_gated_and_removed_from_ui_selector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from arrietty.config import ConfigError
    from arrietty.model_backends import demucs
    from arrietty.training.audio_midi import (
        SYNTHETIC_CPU_ENGINE_ENV,
        require_synthetic_cpu_engine_allowed,
    )

    defs = demucs.build_node_definitions(tmp_path, {})
    cond_fields = {f["key"]: f for f in defs["demucs_condition"]["fields"]}
    assert cond_fields["engine"]["default"] == "native"
    assert cond_fields["engine"]["options"] == ["native"]

    monkeypatch.delenv(SYNTHETIC_CPU_ENGINE_ENV, raising=False)
    with pytest.raises(ConfigError, match="synthetic CPU fallback engine"):
        require_synthetic_cpu_engine_allowed("demucs")

    monkeypatch.setenv(SYNTHETIC_CPU_ENGINE_ENV, "1")
    require_synthetic_cpu_engine_allowed("demucs")
