from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from arrietty.training.artifact_index import write_artifact_index
from arrietty.training.review_store import ReviewStore
from arrietty.training.run_store import RunStore


def _environment(tmp_path: Path, monkeypatch):
    import arrietty.api as api
    import arrietty.contracts as contracts

    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "missing-prefix"))
    registry = RunStore(tmp_path)
    refs = []
    outputs = []
    for number, workflow in enumerate(("Mix:rock", "Mix:jazz", "Mix:rock"), 1):
        output = tmp_path / "output" / f"run-{number}"
        sample = output / "samples" / f"secret-model-{number}.wav"
        sample.parent.mkdir(parents=True)
        sample.write_bytes(f"RIFF-{number}".encode())
        index = write_artifact_index(output)
        artifact = next(item for item in index["artifacts"] if item["name"] == sample.name)
        run_id = f"run-{number}"
        registry.upsert({"run_id": run_id, "project_name": "demo", "workflow_name": workflow,
                         "output_dir": str(output), "status": "completed", "stage": "completed",
                         "started_at": "2026-01-01T00:00:00Z"})
        refs.append({"run_id": run_id, "artifact_id": artifact["artifact_id"]})
        outputs.append(output)
    monkeypatch.setattr(api, "get_trainer_manager", lambda root: SimpleNamespace(get_run=RunStore(root).get))
    return lambda: api.create_app(tmp_path, trusted_test_client=True), refs, outputs


def test_two_clients_and_reopened_app_restore_ratings_and_colon_scopes(tmp_path: Path, monkeypatch) -> None:
    app, refs, _ = _environment(tmp_path, monkeypatch)
    with TestClient(app(), base_url="http://127.0.0.1") as first, TestClient(app(), base_url="http://127.0.0.1") as second:
        initial = first.post("/api/reviews/query", json={"refs": refs[:2]})
        assert initial.status_code == 200
        assert {item["workflow"] for item in initial.json()["bests"]} == {"Mix:rock", "Mix:jazz"}
        assert all(item["version"] == 0 for item in initial.json()["ratings"])
        saved = first.put("/api/reviews/rating", json={**refs[0], "value": 5, "expected_version": 0})
        assert saved.status_code == 200 and saved.json()["version"] == 1
        conflict = second.put("/api/reviews/rating", json={**refs[0], "value": 2, "expected_version": 0})
        assert conflict.status_code == 409
        conflict_body = conflict.json()
        assert set(conflict_body) == {"code", "message", "hint", "current_version"}
        assert conflict_body["code"] == "review_conflict"
        assert isinstance(conflict_body["message"], str) and conflict_body["message"]
        assert conflict_body["hint"] == "Reload the review and retry."
        assert conflict_body["current_version"] == 1
        assert first.put("/api/reviews/best", json={**refs[0], "selected": True, "expected_version": 0}).status_code == 200
        assert second.put("/api/reviews/best", json={**refs[1], "selected": True, "expected_version": 0}).status_code == 200
        assert first.put("/api/reviews/best", json={**refs[0], "selected": False, "expected_version": 1}).status_code == 200
        assert first.put("/api/reviews/rating", json={**refs[0], "value": None, "expected_version": 1}).json()["version"] == 2
    with TestClient(app(), base_url="http://127.0.0.1") as restored:
        result = restored.post("/api/reviews/query", json={"refs": refs[:2]}).json()
        assert result["scope"] == "project-local"
        assert result["ratings"][0]["version"] == 2 and result["ratings"][0]["value"] is None
        bests = {item["workflow"]: item for item in result["bests"]}
        assert bests["Mix:rock"]["run_id"] is None and bests["Mix:rock"]["version"] == 2
        assert bests["Mix:jazz"]["run_id"] == refs[1]["run_id"]


def test_blind_public_alias_decision_reveal_and_restart(tmp_path: Path, monkeypatch) -> None:
    app, refs, _ = _environment(tmp_path, monkeypatch)
    with TestClient(app(), base_url="http://127.0.0.1") as first:
        response = first.post("/api/reviews/blind", json={"candidates": refs[:2]})
        assert response.status_code == 200
        assignment = response.json()
        identifier = assignment["assignment_id"]
        public_text = json.dumps(assignment)
        assert "run-1" not in public_text and "artifact_id" not in public_text and "secret-model" not in public_text
        assert "mapping" not in assignment and assignment["version"] == 1
        contents = {}
        for item in assignment["labels"]:
            response = first.get(item["content_url"])
            assert response.status_code == 200
            assert "blind.wav" in response.headers["content-disposition"]
            assert "secret-model" not in response.headers["content-disposition"]
            contents[item["label"]] = response.content
        assert set(contents.values()) == {b"RIFF-1", b"RIFF-2"}
        repeated = first.post("/api/reviews/blind", json={"assignment_id": identifier, "candidates": list(reversed(refs[:2]))})
        assert repeated.json() == assignment
        assert first.post("/api/reviews/blind", json={"assignment_id": identifier, "candidates": [refs[0], refs[2]]}).status_code == 409
        label = assignment["labels"][0]["label"]
        choice = first.post(f"/api/reviews/blind/{identifier}/decision", json={"label": label, "expected_version": 1})
        assert choice.status_code == 200 and choice.json()["choice_version"] == 2
        history = first.get(f"/api/reviews/blind/{identifier}/history").json()
        assert "run-1" not in json.dumps(history)
        assert [(event["event_type"], event["mapping_version"]) for event in history["events"]] == [("created", 1), ("decision", 1)]
        assert first.post(f"/api/reviews/blind/{identifier}/reveal", json={"expected_version": 1}).status_code == 409
        revealed = first.post(f"/api/reviews/blind/{identifier}/reveal", json={"expected_version": 2}).json()
        assert revealed["revealed"] and revealed["choice_label"] == label and revealed["choice_version"] == 2
        assert {item["run_id"] for item in revealed["mapping"]} == {"run-1", "run-2"}
    with TestClient(app(), base_url="http://127.0.0.1") as restored:
        again = restored.get(f"/api/reviews/blind/{identifier}").json()
        assert again == revealed
        for item in again["labels"]:
            assert restored.get(item["content_url"]).content == contents[item["label"]]
        assert restored.get(again["labels"][0]["content_url"], headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_guards_and_missing_or_malformed_refs_never_save(tmp_path: Path, monkeypatch) -> None:
    app, refs, _ = _environment(tmp_path, monkeypatch)
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        assert client.post("/api/reviews/query", json={"refs": [{**refs[0], "path": "/etc/passwd"}]}).status_code == 400
        assert client.post("/api/reviews/query", json={"refs": [{"run_id": "missing", "artifact_id": "a"}]}).status_code == 404
        assert client.put("/api/reviews/rating", json={"run_id": refs[0]["run_id"], "artifact_id": "../escape", "value": 5, "expected_version": 0}).status_code == 400
        assert client.put("/api/reviews/rating", json={**refs[0], "value": True, "expected_version": 0}).status_code == 400
        assert client.put("/api/reviews/rating", json={**refs[0], "value": 6, "expected_version": 0}).status_code == 400
        assert client.post("/api/reviews/blind", json={"candidates": [refs[0], {"run_id": "missing", "artifact_id": "x"}]}).status_code == 404
        assert client.post("/api/reviews/query", content="{}", headers={"Content-Type": "text/plain"}).status_code == 415
        assert client.post("/api/reviews/query", content="[]", headers={"Content-Type": "application/json"}).status_code == 400
        assert client.post("/api/reviews/query", content="x" * (256 * 1024 + 1), headers={"Content-Type": "application/json"}).status_code == 413
        assert client.post("/api/reviews/query", json={"refs": [refs[0]]}, headers={"Origin": "https://evil.example"}).status_code == 403
        assert client.put("/api/reviews/rating", json={**refs[0], "value": 5, "expected_version": 0}, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert client.post("/api/reviews/query", json={"refs": [refs[0]]}, headers={"Host": "evil.example"}).status_code == 403
        assert client.post("/api/reviews/query", json={"refs": [refs[0]]}).json()["ratings"][0]["version"] == 0


def test_indexed_symlink_escape_and_external_run_are_rejected(tmp_path: Path, monkeypatch) -> None:
    app, refs, outputs = _environment(tmp_path, monkeypatch)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.wav"
    outside.write_bytes(b"outside")
    link = outputs[0] / "samples" / "escape.wav"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks unavailable")
    index = write_artifact_index(outputs[0])
    escaped = next(item for item in index["artifacts"] if item["name"] == "escape.wav")
    registry = RunStore(tmp_path)
    registry.upsert({"run_id": "outside", "project_name": "demo", "workflow_name": "Mix:rock",
                     "output_dir": str(outside.parent), "status": "completed", "stage": "completed",
                     "started_at": "2026-01-01T00:00:00Z"})
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        assert client.post("/api/reviews/query", json={"refs": [{"run_id": refs[0]["run_id"], "artifact_id": escaped["artifact_id"]}]}).status_code == 404
        assert client.put("/api/reviews/rating", json={"run_id": "outside", "artifact_id": "anything", "value": 5, "expected_version": 0}).status_code == 403


def test_future_review_schema_returns_error_without_deleting_data(tmp_path: Path, monkeypatch) -> None:
    app, refs, _ = _environment(tmp_path, monkeypatch)
    store = ReviewStore(tmp_path)
    store.rate(refs[0]["run_id"], refs[0]["artifact_id"], "Mix:rock", 3, 0)
    with sqlite3.connect(store.path) as db:
        db.execute("PRAGMA user_version = 2")
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        assert client.post("/api/reviews/query", json={"refs": [refs[0]]}).status_code == 503
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT value FROM rating_events").fetchone()[0] == 3
