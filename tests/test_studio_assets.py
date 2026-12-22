import io
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from arrietty import api_studio_environments as environments
from arrietty import api_studio_media as media


@pytest.fixture
def media_client(tmp_path):
    with TestClient(Starlette(routes=media.build_studio_media_routes(tmp_path))) as client:
        yield client


def test_upload_and_audition_project_audio(media_client, tmp_path):
    audio = io.BytesIO()
    with wave.open(audio, "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        file.writeframes(b"\x00\x00" * 8)
    response = media_client.post("/api/files/upload", params={"name": "take.WAV"}, content=audio.getvalue())
    assert response.status_code == 201
    path = Path(response.json()["path"])
    assert path.parent == tmp_path / "studio_uploads"
    response = media_client.get("/api/files/audition", params={"path": str(path)}, headers={"Range": "bytes=0-3"})
    assert response.status_code == 206
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == b"RIFF"


@pytest.mark.parametrize("name", ["../take.wav", r"..\take.mid", "bad:take.mp3", "take.html"])
def test_upload_rejects_untrusted_names(media_client, tmp_path, name):
    assert media_client.post("/api/files/upload", params={"name": name}, content=b"test").status_code == 400
    assert not (tmp_path / "studio_uploads").exists()


def test_upload_size_and_containment(media_client, tmp_path, monkeypatch):
    monkeypatch.setattr(media, "MAX_UPLOAD_BYTES", 4)
    assert media_client.post("/api/files/upload?name=x.mp3", content=b"12345").status_code == 413
    assert media_client.post("/api/files/upload?name=x.mid", content=iter([b"123", b"45"])).status_code == 413
    assert not list((tmp_path / "studio_uploads").iterdir())
    assert media_client.get("/api/files/audition", params={"path": "../audio.wav"}).status_code == 403


def test_environment_status_and_prepare_are_local_and_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(environments, "default_environment_root", lambda: tmp_path)
    monkeypatch.setattr(environments, "get_token", lambda: "private-token")
    monkeypatch.setattr(environments, "list_config_payloads", lambda _, *, backend: [
        {"path": "inference.yaml", "model_variant": "small", "missing_checkpoints": ["weights.bin"]},
    ] if backend == "musicgen" else [])
    installed = SimpleNamespace(valid=True, root=tmp_path / "musicgen", error=None)
    calls = []

    def prepare(backend, *, installer):
        calls.append((backend, installer))
        installed.root.mkdir()
        (installed.root / "artifact").write_bytes(b"abc")
        return installed

    monkeypatch.setattr(environments, "ensure_backend_environment", prepare)
    monkeypatch.setattr(environments, "backend_environment", lambda *args, **kwargs: installed if calls else None)
    with TestClient(Starlette(routes=environments.build_studio_environment_routes(tmp_path))) as client:
        url = "/api/environments/musicgen"
        initial = client.get(url)
        assert initial.status_code == 200 and initial.json()["install_status"] == "missing"
        assert initial.json()["hf_token_present"] and "private-token" not in initial.text
        assert initial.json()["weight_checks"][0]["missing"] == ["weights.bin"]
        assert calls == []
        assert client.post("/api/environments/unknown/prepare").status_code == 404
        assert client.post(f"{url}/prepare").json() == {"install_status": "installed"}
        assert calls == [("musicgen", "uv")]
        assert client.get(url).json()["environment_bytes"] == 3
