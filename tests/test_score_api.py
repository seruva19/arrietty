from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

from starlette.testclient import TestClient

from arrietty.score_formats import score_from_midi
from arrietty.score_model import Note, Score, Track, serialize_score


def _app(tmp_path: Path, monkeypatch):
    import arrietty.api as api_module
    import arrietty.contracts as contracts

    (tmp_path / "web").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _name: str(tmp_path / "missing-prefix"))
    monkeypatch.setattr(api_module, "get_trainer_manager", lambda _root: SimpleNamespace())
    return api_module.create_app(tmp_path, trusted_test_client=True)


SCORE = serialize_score(Score(title="My Song!", tracks=(Track("Lead", notes=(Note(60, 0, 480), Note(62, 480, 480))),)))


def test_validate_reports_checks(tmp_path: Path, monkeypatch) -> None:
    with TestClient(_app(tmp_path, monkeypatch), base_url="http://127.0.0.1") as client:
        response = client.post("/api/scores/validate", json={"score": SCORE, "target": "midi"})
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] and body["format"] == "midi" and body["summary"]["notes"] == 2
        assert client.post("/api/scores/validate", json={"score": SCORE, "target": "nope"}).status_code == 400
        failed = client.post("/api/scores/validate", json={"score": "{", "target": "midi"}).json()
        assert failed["ok"] is False


def test_export_returns_file_content(tmp_path: Path, monkeypatch) -> None:
    with TestClient(_app(tmp_path, monkeypatch), base_url="http://127.0.0.1") as client:
        midi = client.post("/api/scores/export", json={"score": SCORE, "format": "midi"}).json()
        assert midi["filename"] == "My-Song.mid" and midi["encoding"] == "base64"
        score, _ = score_from_midi(base64.b64decode(midi["content"]))
        assert score.note_count == 2
        abc = client.post("/api/scores/export", json={"score": SCORE, "format": "yue2_abc"}).json()
        assert abc["filename"] == "My-Song-yue2.abc" and abc["content"].startswith("X:1\nT:\n")
        assert client.post("/api/scores/export", json={"score": "{", "format": "midi"}).status_code == 400
        assert client.post("/api/scores/export", json={"score": SCORE, "format": "wav"}).status_code == 400


def test_score_routes_keep_the_json_and_origin_guards(tmp_path: Path, monkeypatch) -> None:
    with TestClient(_app(tmp_path, monkeypatch), base_url="http://127.0.0.1") as client:
        assert client.post("/api/scores/validate", content="{}", headers={"Content-Type": "text/plain"}).status_code == 415
        cross = client.post("/api/scores/export", json={"score": SCORE}, headers={"Origin": "https://evil.example"})
        assert cross.status_code == 403
