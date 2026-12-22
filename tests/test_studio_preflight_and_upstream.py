"""Acceptance tests for Unified Run Preflight, UpstreamPin, GPL isolation, and HF token safety."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.backend_manifest import UpstreamPin
from arrietty.config_base import ConfigError
from arrietty.contracts import discover_project_paths
from arrietty.studio_preflight import evaluate_studio_preflight, redact_secret_text
from arrietty.upstream_prepare import (
    is_copyleft_license,
    prepare_pinned_upstream,
    resolve_upstream_pin,
    validate_commit_sha,
    validate_project_contained_path,
    validate_repo_url,
)


def test_upstream_pin_validation_and_gpl_isolation() -> None:
    valid_sha = "a" * 40
    pin = UpstreamPin(
        repo_url="https://github.com/example/repo.git",
        commit_sha=valid_sha,
        spdx_license="Apache-2.0",
        isolation_policy="isolated_uv_subprocess",
        weight_access="public_hf",
        allow_auto_fetch=True,
    )
    assert pin.commit_sha == valid_sha

    # Reject branches, tags, short SHA, uppercase SHA
    for bad_sha in ("main", "v1.0.0", "a" * 39, "A" * 40, "g" * 40, f"{valid_sha}\n"):
        with pytest.raises((ValueError, ConfigError)):
            validate_commit_sha(bad_sha)
        with pytest.raises((ValueError, ConfigError)):
            UpstreamPin(repo_url="https://github.com/example/repo.git", commit_sha=bad_sha, spdx_license="MIT")

    # Reject non-https, embedded credentials, whitespace
    for bad_url in (
        "http://github.com/example/repo.git",
        "file:///tmp/repo",
        "https://user:secret@github.com/example/repo.git",
        "https://github.com/example/repo.git;rm -rf /",
    ):
        with pytest.raises((ValueError, ConfigError)):
            validate_repo_url(bad_url)

    # GPL license MUST refuse core_safe
    assert is_copyleft_license("GPL-3.0-only") is True
    assert is_copyleft_license("AGPL-3.0") is True
    with pytest.raises((ValueError, ConfigError)):
        UpstreamPin(
            repo_url="https://github.com/example/gpl.git",
            commit_sha=valid_sha,
            spdx_license="GPL-3.0-only",
            isolation_policy="core_safe",
        )


def test_path_containment_blocks_escape_unc_and_device_paths(tmp_path: Path) -> None:
    good = validate_project_contained_path("subdir/file.wav", tmp_path)
    assert good.is_relative_to(tmp_path.resolve())

    for bad in (
        "../outside.wav",
        r"\\server\share\file.wav",
        "//server/share/file.wav",
        r"\\?\C:\Windows\System32\cmd.exe",
        "subdir/CON",
        "subdir/bad\x00name.wav",
    ):
        with pytest.raises((ValueError, ConfigError)):
            validate_project_contained_path(bad, tmp_path)


def test_prepare_pinned_upstream_dual_auth_and_dry_run_zero_mutation(tmp_path: Path) -> None:
    pin = resolve_upstream_pin("acestep")
    assert pin is not None
    assert len(pin.commit_sha) == 40

    target = tmp_path / "vendor_out" / "acestep"
    # Dry-run MUST perform zero filesystem mutations
    res = prepare_pinned_upstream("acestep", target, project_root=tmp_path, confirmed=False, dry_run=True)
    assert res.dry_run is True
    assert not target.exists()
    assert not target.parent.exists()

    # Without explicit confirmation -> denied
    with pytest.raises((PermissionError, ConfigError)):
        prepare_pinned_upstream("acestep", target, project_root=tmp_path, confirmed=False, dry_run=False)


def test_studio_preflight_plan_digest_stale_rejection_and_hf_token_redaction(tmp_path: Path) -> None:
    sentinel = "hf_SENTINEL_TEST_TOKEN_999"
    assert sentinel not in redact_secret_text(f"Download failed with token {sentinel}!", sentinel)

    paths = discover_project_paths(tmp_path)
    report = evaluate_studio_preflight(paths, backend_id="acestep", vram_gb=24.0)
    assert report["backend_id"] == "acestep"
    assert report["plan_digest"]
    assert len(report["plan_digest"]) == 64
    assert report["status"] in ("ready", "needs_prepare", "needs_hf_token", "needs_manual_weights", "graph_error")

    app = create_app(project_root=tmp_path, trusted_test_client=True)
    with TestClient(app) as client:
        pf = client.post("/api/studio/preflight", json={"backend_id": "acestep", "vram_gb": 24})
        assert pf.status_code == 200
        pf_body = pf.json()
        digest = pf_body["plan_digest"]

        # Unconfirmed request rejected with 400
        unconf = client.post(
            "/api/studio/prepare-and-run",
            json={"backend_id": "acestep", "plan_digest": digest, "confirmed": False},
        )
        assert unconf.status_code == 400

        # Stale/mismatched plan_digest rejected with 409
        stale = client.post(
            "/api/studio/prepare-and-run",
            json={"backend_id": "acestep", "plan_digest": "0" * 64, "confirmed": True},
        )
        assert stale.status_code == 409

        # Dry-run with valid digest succeeds without mutating anything or leaking sentinel token
        dry = client.post(
            "/api/studio/prepare-and-run",
            json={
                "backend_id": "acestep",
                "plan_digest": digest,
                "confirmed": True,
                "dry_run": True,
                "hf_token": sentinel,
            },
        )
        assert dry.status_code == 200
        assert sentinel not in dry.text

        # Failure path with sentinel token MUST NOT leak token in error payload
        with patch("arrietty.api_studio_environments.prepare_pinned_upstream", side_effect=RuntimeError(f"boom {sentinel}")):
            err = client.post(
                "/api/studio/prepare-and-run",
                json={
                    "backend_id": "acestep",
                    "plan_digest": digest,
                    "confirmed": True,
                    "dry_run": False,
                    "hf_token": sentinel,
                },
            )
            assert sentinel not in err.text


def test_studio_preflight_validates_live_workflow_graph_without_import_error() -> None:
    from arrietty.graph import graph_catalog

    paths = discover_project_paths()
    catalog = graph_catalog(paths.root)
    acemusic_tpl = next(
        item["graph"]
        for item in catalog["templates"]
        if item["name"] == "ACE Music V1 Flash Inference"
    )
    report = evaluate_studio_preflight(paths, graph=acemusic_tpl, vram_gb=24.0)
    assert report["backend_id"] == "acemusic_flash"
    graph_check = next(check for check in report["checks"] if check["id"] == "graph")
    assert graph_check["state"] == "ready", graph_check
    assert report["status"] != "graph_error", report

    bad_report = evaluate_studio_preflight(
        paths,
        backend_id="acemusic_flash",
        graph={"name": "Broken", "nodes": [{"id": "n1", "type": "nonexistent_node_type"}], "edges": []},
    )
    bad_graph_check = next(check for check in bad_report["checks"] if check["id"] == "graph")
    assert bad_graph_check["state"] == "error"
    assert bad_report["status"] == "graph_error"
