from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from arrietty import server_security


def _minimal_app(tmp_path: Path, monkeypatch, *, manager=None):
    import arrietty.api as api_module
    import arrietty.contracts as contracts

    (tmp_path / "web").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "missing-prefix"))
    monkeypatch.setattr(api_module, "get_trainer_manager", lambda _root: manager or SimpleNamespace())
    return api_module.create_app(tmp_path, trusted_test_client=True)


@pytest.mark.parametrize(("opt_in", "marker"), [(False, False), (False, True), (True, False)])
def test_bridge_requires_both_image_opt_in_and_docker_marker(tmp_path, monkeypatch, opt_in, marker):
    from arrietty.cli import build_parser

    assert build_parser().parse_args(["serve"]).host == "127.0.0.1"
    monkeypatch.delenv("ARRIETTY_ALLOW_CONTAINER_BRIDGE", raising=False)
    if opt_in:
        monkeypatch.setenv("ARRIETTY_ALLOW_CONTAINER_BRIDGE", "1")
    monkeypatch.setenv("ARRIETTY_SERVER_TOKEN", "bridge-test-token")
    monkeypatch.setattr(server_security, "_DOCKER_MARKER", tmp_path / "marker")
    if marker:
        (tmp_path / "marker").touch()
    with pytest.raises(ValueError, match="loopback"):
        server_security.require_loopback_bind("0.0.0.0")
    with TestClient(_minimal_app(tmp_path, monkeypatch), base_url="http://localhost",
                    client=("172.17.0.1", 50000)) as client:
        assert client.get("/api/health").status_code == 403


def test_docker_command_keeps_host_and_origin_checks(tmp_path, monkeypatch):
    import arrietty.cli as cli

    dockerfile_lines = (Path(__file__).parents[1] / "Dockerfile").read_text(encoding="utf-8").splitlines()
    assert "ENV ARRIETTY_ALLOW_CONTAINER_BRIDGE=1" not in dockerfile_lines
    assert "USER arrietty" in dockerfile_lines
    command = json.loads(next(line[4:] for line in dockerfile_lines if line.startswith("CMD ")))
    assert command == ["arrietty", "serve", "--host", "127.0.0.1", "--port", "8765"]
    monkeypatch.setenv("ARRIETTY_ALLOW_CONTAINER_BRIDGE", "1")
    monkeypatch.setenv("ARRIETTY_SERVER_TOKEN", "bridge-test-token")
    monkeypatch.setattr(server_security, "_DOCKER_MARKER", tmp_path / "marker")
    (tmp_path / "marker").touch()
    monkeypatch.delenv("ARRIETTY_BRIDGE_PEERS", raising=False)
    routes = tmp_path / "route"
    monkeypatch.setattr(server_security, "_PROC_NET_ROUTE", routes)
    routes.write_text(
        "Iface Destination Gateway Flags\n"
        "eth0 00000000 010011AC 0003\n"
        "eth1 00000000 0200000A 0001\n"
        "eth2 000011AC 030011AC 0003\n"
        "eth3 00000000 invalid 0003\n",
        encoding="ascii",
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "web").mkdir()
    servers = []
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **kwargs: servers.append((app, kwargs)))
    bridge_command = ["arrietty", "serve", "--host", "0.0.0.0", "--port", "8765"]
    assert cli._dispatch(cli.build_parser().parse_args(bridge_command[1:])) == 0
    [(app, options)] = servers
    assert (options["host"], options["port"]) == ("0.0.0.0", 8765)
    with pytest.raises(ValueError):
        server_security.require_loopback_bind("192.168.1.1")
    auth_hdr = {"Authorization": "Bearer bridge-test-token"}
    url = "http://127.0.0.1:8765"
    with TestClient(app, base_url=url, client=("172.17.0.1", 50000)) as client:
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/health", headers=auth_hdr).status_code == 200
        for host in ("evil.example:8765", "172.17.0.2:8765"):
            assert client.get("/api/health", headers={"Host": host, **auth_hdr}).status_code == 403
        for headers in ({"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
            assert client.post("/api/graphs/compile", json={}, headers={**headers, **auth_hdr}).status_code == 403
            with pytest.raises(WebSocketDisconnect) as closed:
                with client.websocket_connect("ws://127.0.0.1:8765/api/magenta-rt/mock/stream", headers={**headers, **auth_hdr}):
                    pytest.fail("Cross-origin WebSocket accepted")
            assert closed.value.code == 1008
    assert server_security.is_loopback_host("[::ffff:127.0.0.1]")
    for peer in ("127.0.0.1", "::ffff:127.0.0.1", "::ffff:172.17.0.1"):
        with TestClient(app, base_url=url, client=(peer, 50000)) as client:
            assert client.get("/api/health", headers=auth_hdr).status_code == 200, peer
    for peer in ("10.0.0.2", "192.168.1.2", "172.17.0.3", "::ffff:172.17.0.3",
                 "169.254.1.2", "fd00::1", "fe80::1", "203.0.113.10", "8.8.8.8"):
        with TestClient(app, base_url=url, client=(peer, 50000)) as client:
            assert client.get("/api/health", headers=auth_hdr).status_code == 403, peer

    monkeypatch.setenv("ARRIETTY_BRIDGE_PEERS", "invalid, 10.0.0.0/8, ::ffff:192.168.1.2, fd00::1")
    for peer, status in (("192.168.1.2", 200), ("fd00::1", 200), ("10.0.0.2", 403), ("172.17.0.1", 403)):
        with TestClient(app, base_url=url, client=(peer, 50000)) as client:
            assert client.get("/api/health", headers=auth_hdr).status_code == status, peer
    monkeypatch.delenv("ARRIETTY_BRIDGE_PEERS")
    monkeypatch.setattr(server_security, "_PROC_NET_ROUTE", tmp_path / "missing")
    assert not server_security._is_bridge_client("172.17.0.1")


def test_file_browser_handles_denied_access_off_event_loop(tmp_path, monkeypatch):
    app = _minimal_app(tmp_path, monkeypatch)

    def denied(path):
        assert path == tmp_path
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        raise PermissionError

    with TestClient(app) as client:
        monkeypatch.setattr(Path, "iterdir", denied)
        response = client.get("/api/files")
    assert response.status_code == 403
    assert response.json()["code"] == "forbidden"


def test_relative_run_output_is_resolved_inside_project(tmp_path, monkeypatch):
    import arrietty.api as api

    root = tmp_path / "project"
    monkeypatch.chdir(tmp_path)
    manager = SimpleNamespace(get_run=lambda _: {"output_dir": "output/run"})
    app = _minimal_app(root, monkeypatch, manager=manager)
    monkeypatch.setattr(api, "metric_history", lambda path: {"path": str(path)})
    with TestClient(app) as client:
        response = client.get("/api/runs/r1/metrics")
    assert response.status_code == 200
    assert response.json()["path"] == str(root / "output" / "run")


def test_workspace_audio_dependency_error(tmp_path, monkeypatch):
    app = _minimal_app(tmp_path, monkeypatch)
    (tmp_path / "preview.wav").touch()
    monkeypatch.setitem(sys.modules, "soundfile", None)
    with TestClient(app) as client:
        response = client.post("/api/workspace/audio/loudness-preview", json={"path": "preview.wav"})
    assert response.status_code == 503
    assert response.json()["code"] == "missing_dependency"
    assert "soundfile" in response.json()["hint"]


def test_workspace_requires_json_content_type(tmp_path, monkeypatch):
    with TestClient(_minimal_app(tmp_path, monkeypatch)) as client:
        for route in ("cache/prune", "watch/config", "audio/loudness-preview"):
            response = client.post(f"/api/workspace/{route}", content="{}", headers={"Content-Type": "text/plain"})
            assert response.status_code == 415
            assert response.json()["code"] == "invalid_content_type"
        response = client.post(
            "/api/workspace/cache/prune", content='{"limit_gb": 0.5}',
            headers={"Content-Type": "application/vnd.test+json; charset=utf-8"},
        )
        assert response.status_code == 200


def test_cache_prune_rejects_invalid_limits(tmp_path, monkeypatch):
    with TestClient(_minimal_app(tmp_path, monkeypatch)) as client:
        for value in (True, False, [], {}, "", None, "NaN", "inf", -1, 10**400):
            response = client.post("/api/workspace/cache/prune", json={"limit_gb": value})
            assert response.status_code == 400, value
            assert response.json()["code"] == "invalid_request"


def test_api_rejects_dns_rebinding_cross_origin_and_non_json(tmp_path: Path, monkeypatch) -> None:
    app = _minimal_app(tmp_path, monkeypatch)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 403
        assert client.get("/api/health", headers={"Host": "evil.example@127.0.0.1"}).status_code == 403
        cross_site = client.post(
            "/api/graphs/compile",
            json={},
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        assert cross_site.status_code == 403
        evil_origin = client.post(
            "/api/graphs/compile",
            json={},
            headers={"Origin": "https://evil.example"},
        )
        assert evil_origin.status_code == 403
        plain = client.post(
            "/api/graphs/compile",
            content="{}",
            headers={"Content-Type": "text/plain"},
        )
        assert plain.status_code == 415


        same_origin = client.post(
            "/api/graphs/compile",
            json={},
            headers={"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"},
        )
        assert same_origin.status_code == 400
        proxied_same_origin = client.post(
            "/api/graphs/compile",
            json={},
            headers={"Origin": "http://127.0.0.1:5173", "Sec-Fetch-Site": "same-origin"},
        )
        assert proxied_same_origin.status_code == 400


def test_file_browser_uses_nearest_existing_project_directory_for_future_paths(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "manifest.csv").write_text("midi_path\n", encoding="utf-8")
    app = _minimal_app(tmp_path, monkeypatch)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get(
            "/api/files",
            params={"path": str(tmp_path / "checkpoints" / "coconet")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["directory"] == str(tmp_path.resolve())
    assert payload["entries"] == [
        {
            "name": "datasets",
            "path": str((tmp_path / "datasets").resolve()),
            "is_dir": True,
        },
        {
            "name": "web",
            "path": str((tmp_path / "web").resolve()),
            "is_dir": True,
        },
    ]


def _scope_config(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        output_dir=root / "output",
        eval=SimpleNamespace(audio_output=root / "output" / "sample.wav"),
        dataset=SimpleNamespace(dataset_json=None, yue_jsonl=None, tensor_dir=root / "tensors"),
        trainer=SimpleNamespace(
            backend="musicgen",
            checkpoints_dir=root.parent / "external-checkpoints",
            precompute_cache_dir=root / "cache",
            sample_subdir="samples",
        ),
        yue=SimpleNamespace(mmap_dir=None, data_cache_dir=None, model_cache_dir=None),
    )


def test_scope_validator_covers_downloads_caches_and_sample_traversal(tmp_path: Path) -> None:
    from arrietty.server_security import validate_config_output_scope

    root = tmp_path / "workspace"
    config = _scope_config(root)
    validate_config_output_scope(config, root, allow_external=False)
    with pytest.raises(ValueError, match="checkpoints_dir"):
        validate_config_output_scope(config, root, allow_external=False, include_checkpoint_download=True)

    config.trainer.checkpoints_dir = root / "checkpoints"
    for owner, field in (
        (config.dataset, "dataset_json"),
        (config.dataset, "tensor_dir"),
        (config.trainer, "precompute_cache_dir"),
        (config.yue, "mmap_dir"),
        (config.yue, "data_cache_dir"),
        (config.yue, "model_cache_dir"),
    ):
        original = getattr(owner, field)
        setattr(owner, field, tmp_path / f"external-{field}")
        with pytest.raises(ValueError, match=field):
            validate_config_output_scope(config, root, allow_external=False)
        setattr(owner, field, original)

    config.trainer.sample_subdir = "../escaped-samples"
    with pytest.raises(ValueError, match="sample_subdir"):
        validate_config_output_scope(config, root, allow_external=False)
    validate_config_output_scope(config, root, allow_external=True, include_checkpoint_download=True)


def test_yue_default_model_cache_is_treated_as_a_write(tmp_path: Path) -> None:
    from arrietty.server_security import validate_config_output_scope

    root = tmp_path / "workspace"
    config = _scope_config(root)
    config.trainer.backend = "yue"
    config.yue.model_cache_dir = None
    with pytest.raises(ValueError, match="model_cache_dir"):
        validate_config_output_scope(config, root, allow_external=False)


def test_checkpoint_endpoint_always_confines_download_destination(tmp_path: Path, monkeypatch) -> None:
    import arrietty.api as api_module
    import arrietty.contracts as contracts

    root = tmp_path / "workspace"
    (root / "web").mkdir(parents=True)
    (root / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    config_path = root / "config.yaml"
    config_path.write_text(
        "\n".join(
            (
                "project_name: download-scope",
                "output_dir: output",
                "dataset:",
                "  manifest_csv: data.csv",
                "  max_duration: 30",
                "trainer:",
                "  backend: musicgen",
                "  model_variant: musicgen-small",
                f"  checkpoints_dir: {tmp_path.as_posix()}/external-checkpoints",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "missing-prefix"))
    monkeypatch.setattr(api_module, "get_trainer_manager", lambda _root: SimpleNamespace())
    with TestClient(api_module.create_app(root, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        response = client.post("/api/checkpoints/download", json={"config_path": str(config_path)})
    assert response.status_code == 404


def test_installed_configs_resolve_against_workspace_and_merge_custom_presets(
    tmp_path: Path, monkeypatch,
) -> None:
    import arrietty.api as api_module
    import arrietty.contracts as contracts

    source_root = Path(__file__).resolve().parents[1]
    workspace = tmp_path / "workspace"
    resources = tmp_path / "prefix" / "share" / "arrietty"
    packaged = resources / "configs" / "acestep" / "example.yaml"
    packaged.parent.mkdir(parents=True)
    packaged.write_text((source_root / "configs" / "acestep" / "example.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (resources / "web").mkdir(parents=True)
    (resources / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    custom = workspace / "configs" / "custom" / "local.yaml"
    custom.parent.mkdir(parents=True)
    custom.write_text(
        "project_name: local\noutput_dir: ../../output/local\n"
        "dataset:\n  manifest_csv: ../../data.csv\n  max_duration: 30\n"
        "trainer:\n  backend: musicgen\n  model_variant: musicgen-small\n  checkpoints_dir: ../../checkpoints\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "prefix"))

    captured: list[object] = []

    class Manager:
        def start_run(self, config):
            captured.append(config)
            return SimpleNamespace(to_dict=lambda: {"run_id": "test", "status": "queued"})

        def list_runs(self):
            return []

    monkeypatch.setattr(api_module, "get_trainer_manager", lambda _root: Manager())
    paths = contracts.discover_project_paths(workspace)
    assert paths.configs == resources / "configs"
    with TestClient(api_module.create_app(workspace, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        listed = client.get("/api/configs")
        started = client.post("/api/runs", json={"config_path": str(packaged)})
    assert listed.status_code == 200
    assert {item["project_name"] for item in listed.json()} == {"acestep-example-lora", "local"}
    packaged_item = next(item for item in listed.json() if item["project_name"] == "acestep-example-lora")
    assert Path(packaged_item["checkpoints_dir"]) == workspace / "checkpoints"
    assert Path(packaged_item["dataset_json"]).is_relative_to(workspace / "output")
    assert started.status_code == 200, started.text
    assert captured[0].source_path == packaged
    assert captured[0].output_dir.is_relative_to(workspace / "output")

    (workspace / "configs" / "graphs").mkdir(parents=True)
    rediscovered = contracts.discover_project_paths(workspace)
    assert rediscovered.configs == resources / "configs"


def test_scope_validator_confines_vendor_and_mucodec_repos(tmp_path: Path) -> None:
    from arrietty.server_security import validate_config_output_scope

    root = tmp_path / "workspace"
    config = _scope_config(root)
    config.trainer.checkpoints_dir = root / "checkpoints"
    config.trainer.vendor_repo = root / "vendor" / "upstream"
    config.muse = SimpleNamespace(mucodec_repo=root / "vendor" / "mucodec")
    validate_config_output_scope(config, root, allow_external=False)

    for owner, field in ((config.trainer, "vendor_repo"), (config.muse, "mucodec_repo")):
        original = getattr(owner, field)
        setattr(owner, field, tmp_path / f"external-{field}")
        with pytest.raises(ValueError, match=field):
            validate_config_output_scope(config, root, allow_external=False)
        validate_config_output_scope(config, root, allow_external=True)
        setattr(owner, field, original)


def test_test_client_identities_are_only_trusted_when_opted_in(tmp_path: Path, monkeypatch) -> None:
    import arrietty.api as api_module
    import arrietty.contracts as contracts

    (tmp_path / "web").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "missing-prefix"))
    monkeypatch.setattr(api_module, "get_trainer_manager", lambda _root: SimpleNamespace())

    with TestClient(api_module.create_app(tmp_path)) as client:
        assert client.get("/api/health").status_code == 403
    with TestClient(api_module.create_app(tmp_path, trusted_test_client=True)) as client:
        assert client.get("/api/health").status_code == 200


def _artifact_app(tmp_path: Path, monkeypatch, calls: list[bool]):
    import arrietty.api as api_module
    import arrietty.contracts as contracts

    (tmp_path / "web").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    output_dir = tmp_path / "output" / "run"
    output_dir.mkdir(parents=True)
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "missing-prefix"))
    monkeypatch.setattr(
        api_module,
        "get_trainer_manager",
        lambda _root: SimpleNamespace(get_run=lambda run_id: {"output_dir": str(output_dir)} if run_id == "r1" else None),
    )

    def index(_path, *, refresh=False):
        calls.append(refresh)
        return {"version": 1, "run_dir": str(output_dir), "artifacts": []}

    monkeypatch.setattr(api_module, "load_artifact_index", index)
    return api_module.create_app(tmp_path, trusted_test_client=True)


def test_artifact_refresh_requires_same_origin_and_has_a_post_endpoint(tmp_path: Path, monkeypatch) -> None:
    calls: list[bool] = []
    app = _artifact_app(tmp_path, monkeypatch, calls)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        plain = client.get("/api/runs/r1/artifacts")
        assert plain.status_code == 200
        assert calls == [False]

        cross_site = client.get(
            "/api/runs/r1/artifacts?refresh=true",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert cross_site.status_code == 403
        cross_origin = client.get(
            "/api/runs/r1/artifacts?refresh=true",
            headers={"Origin": "https://evil.example"},
        )
        assert cross_origin.status_code == 403
        assert calls == [False]

        same_origin = client.get(
            "/api/runs/r1/artifacts?refresh=true",
            headers={"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"},
        )
        assert same_origin.status_code == 200
        assert calls == [False, True]

        posted = client.post("/api/runs/r1/artifacts/refresh")
        assert posted.status_code == 200
        assert calls == [False, True, True]
        assert client.post("/api/runs/missing/artifacts/refresh").status_code == 404
        assert client.post(
            "/api/runs/r1/artifacts/refresh",
            headers={"Sec-Fetch-Site": "cross-site"},
        ).status_code == 403


def test_file_browser_supports_paging_and_search_inside_workspace(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "datasets"
    dataset.mkdir()
    for index in range(201):
        (dataset / f"track-{index:03d}.wav").touch()
    app = _minimal_app(tmp_path, monkeypatch)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        first = client.get("/api/files", params={"path": "datasets"}).json()
        assert len(first["entries"]) == 200 and first["total"] == 201
        last = client.get("/api/files", params={"path": "datasets", "offset": first["next_offset"]}).json()
        assert [entry["name"] for entry in last["entries"]] == ["track-200.wav"]
        assert last["next_offset"] is None
        found = client.get("/api/files", params={"path": "datasets", "q": "TRACK-200"}).json()
        assert found["entries"] == last["entries"]


def test_security_headers_and_cross_site_api_get_blocked(tmp_path: Path, monkeypatch) -> None:
    app = _minimal_app(tmp_path, monkeypatch)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.headers.get("x-frame-options") == "DENY"
        assert "frame-ancestors 'none'" in root_resp.headers.get("content-security-policy", "")

        health_resp = client.get("/api/health", headers={"Sec-Fetch-Site": "same-origin"})
        assert health_resp.status_code == 200
        assert health_resp.headers.get("x-frame-options") == "DENY"

        for bad_site in ("cross-site", "same-site"):
            blocked = client.get("/api/health", headers={"Sec-Fetch-Site": bad_site})
            assert blocked.status_code == 403
            assert blocked.headers.get("x-frame-options") == "DENY"


def test_recipes_instantiate_rejects_malformed_json_and_non_finite_vram(tmp_path: Path, monkeypatch) -> None:
    app = _minimal_app(tmp_path, monkeypatch)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        for body in (
            ["not-a-dict"],
            {"recipe_id": "quick_lora", "backend_id": "acestep", "vram_gb": [24]},
            {"recipe_id": "quick_lora", "backend_id": "acestep", "vram_gb": True},
            {"recipe_id": "quick_lora", "backend_id": "acestep", "vram_gb": False},
            {"recipe_id": "quick_lora", "backend_id": "acestep", "vram_gb": "nan"},
            {"recipe_id": "quick_lora", "backend_id": "acestep", "vram_gb": "inf"},
            {"recipe_id": "quick_lora", "backend_id": "acestep", "vram_gb": 10**400},
            {"recipe_id": "quick_lora", "backend_id": "acestep", "target_component": ["dit"]},
        ):
            resp = client.post("/api/studio/recipes/instantiate", json=body)
            assert resp.status_code == 400, (body, resp.status_code, resp.text)


def test_audition_checks_mime_type_after_symlink_resolution(tmp_path: Path, monkeypatch) -> None:
    secret_env = tmp_path / ".env"
    secret_env.write_text("HF_TOKEN=hf_secret\n", encoding="utf-8")
    link = tmp_path / "sneaky.wav"
    try:
        link.symlink_to(secret_env)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")
    app = _minimal_app(tmp_path, monkeypatch)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        resp = client.get("/api/files/audition", params={"path": "sneaky.wav"})
        assert resp.status_code == 404


def test_seedvc_worker_main_refuses_inprocess_call() -> None:
    import sys
    from arrietty.training import seedvc_loader, seedvc_worker

    with pytest.raises(RuntimeError, match="isolated subprocess"):
        seedvc_worker.main(["train", "cfg.yaml", "out"])
    assert seedvc_loader._IN_ISOLATED_SEEDVC_WORKER is False
    assert not any(
        mod == "modules" or mod.startswith("modules.")
        for mod in sys.modules
        if getattr(sys.modules[mod], "__file__", "") and "SeedVC" in str(getattr(sys.modules[mod], "__file__", ""))
    )


def test_seedvc_launcher_uses_isolated_subprocess_interpreter(tmp_path: Path, monkeypatch) -> None:
    import io
    import sys
    from arrietty.config import RunConfig
    from arrietty.training import seedvc, seedvc_loader

    vendor_dir = tmp_path / "vendor" / "SeedVC"
    (vendor_dir / "modules").mkdir(parents=True)
    (vendor_dir / "modules" / "commons.py").write_text("# stub\n", encoding="utf-8")
    base_dir = tmp_path / "ckpt"
    (base_dir / "seedvc-xlsr-tiny").mkdir(parents=True)
    (base_dir / "seedvc-xlsr-tiny" / "dit.pth").write_bytes(b"stub")
    isolated_py = tmp_path / "isolated_venv" / "bin" / "python"
    isolated_py.parent.mkdir(parents=True)
    isolated_py.write_text("", encoding="utf-8")

    cfg = RunConfig(project_name="seedvc-test", output_dir=tmp_path / "out")
    cfg.trainer.backend = "seedvc"
    cfg.trainer.model_variant = "seedvc-xlsr-tiny"
    cfg.trainer.vendor_repo = vendor_dir
    cfg.trainer.checkpoints_dir = base_dir
    cfg.trainer.device = "cpu"

    captured: dict[str, object] = {}

    class _FakeProc:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = list(cmd)
            captured["env"] = dict(kwargs.get("env") or {})
            self.stdout = io.StringIO("")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(seedvc, "resolve_seedvc_python", lambda: [str(isolated_py)])
    monkeypatch.setattr(seedvc.subprocess, "Popen", _FakeProc)

    events: list[tuple] = []
    seedvc.train_seedvc_lora(
        cfg,
        run_dir=tmp_path / "run",
        log_event=lambda *a: events.append(a),
        update_metrics=lambda *a: None,
    )
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[0] == str(isolated_py)
    assert Path(cmd[0]).resolve() != Path(sys.executable).resolve()
    assert cmd[1:4] == ["-m", "arrietty.training.seedvc_worker", "train"]
    assert seedvc_loader._IN_ISOLATED_SEEDVC_WORKER is False


def test_jupyter_style_token_auth_http_cookie_and_headers(tmp_path: Path) -> None:
    from arrietty import api as api_module

    secret = "test-session-token-9f8e7d6c"
    app = api_module.create_app(tmp_path, trusted_test_client=True, auth_token=secret)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        # Unauthenticated API request is rejected with 401 + Bearer challenge + hardening headers
        r_unauth = client.get("/api/health")
        assert r_unauth.status_code == 401
        assert r_unauth.headers.get("www-authenticate") == "Bearer"
        assert r_unauth.headers.get("x-content-type-options") == "nosniff"
        assert r_unauth.headers.get("referrer-policy") == "no-referrer"

        # Wrong Bearer token is rejected
        r_wrong = client.get("/api/health", headers={"Authorization": "Bearer wrong-token"})
        assert r_wrong.status_code == 401

        # Valid Bearer and X-Arrietty-Token headers pass
        r_bearer = client.get("/api/health", headers={"Authorization": f"Bearer {secret}"})
        assert r_bearer.status_code == 200
        r_hdr = client.get("/api/health", headers={"X-Arrietty-Token": secret})
        assert r_hdr.status_code == 200

        # Browser GET / without token renders offline login HTML form
        r_root = client.get("/")
        assert r_root.status_code == 401
        assert "/_arrietty_auth" in r_root.text
        assert "http://" not in r_root.text and "https://" not in r_root.text

        # Tokenized URL /?token=... redirects to clean / and sets HttpOnly session cookie
        r_redir = client.get(f"/?token={secret}", follow_redirects=False)
        assert r_redir.status_code == 302
        assert r_redir.headers["location"] == "/"
        set_cookie = r_redir.headers.get("set-cookie", "")
        assert "arrietty_token=" in set_cookie
        assert "httponly" in set_cookie.lower()

        # Subsequent API call uses the session cookie automatically
        r_cookie_api = client.get("/api/health")
        assert r_cookie_api.status_code == 200


def test_jupyter_style_token_login_post_and_bridge_no_token_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty import api as api_module
    from arrietty import cli as cli_module

    secret = "post-login-token-123456"
    app = api_module.create_app(tmp_path, trusted_test_client=True, auth_token=secret)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        r_bad = client.post(
            "/_arrietty_auth",
            data={"token": "nope"},
            headers={"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"},
            follow_redirects=False,
        )
        assert r_bad.status_code == 401

        r_ok = client.post(
            "/_arrietty_auth",
            data={"token": secret},
            headers={"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"},
            follow_redirects=False,
        )
        assert r_ok.status_code == 303
        assert r_ok.headers["location"] == "/"
        assert client.get("/api/health").status_code == 200

    # Refuses --no-token when container bridge mode is active
    monkeypatch.setenv("ARRIETTY_ALLOW_CONTAINER_BRIDGE", "1")
    monkeypatch.setattr(server_security, "_container_bridge_enabled", lambda: True)
    with pytest.raises(SystemExit, match="Refusing --no-token"):
        cli_module.serve_command("0.0.0.0", 8765, no_token=True)
