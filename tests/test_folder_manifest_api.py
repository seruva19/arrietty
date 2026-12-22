from __future__ import annotations

import csv
import errno
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.data import folder_manifest
from arrietty.data.folder_manifest import build_manifest_from_folder
from arrietty.data.manifest import validate_manifest


def _error_body(response):
    body = response.json()
    assert set(body) == {"code", "message", "hint"}
    assert isinstance(body["code"], str) and body["code"]
    assert isinstance(body["message"], str) and body["message"]
    assert body["hint"] is None or isinstance(body["hint"], str)
    return body


def write_wav(path: Path, frames: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(bytes([1, 0]) * frames)


@pytest.fixture
def client(tmp_path: Path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    app = create_app(tmp_path, trusted_test_client=True)
    with TestClient(app, base_url="http://127.0.0.1") as test_client:
        yield test_client


def request(source: str, *, recursive: bool = False, instrumental: bool = False) -> dict:
    return {"source_dir": source, "recursive": recursive, "instrumental": instrumental}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_real_preview_and_unique_save_preserve_sources_and_old_csv(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "Artist - First.wav")
    write_wav(music / "Second.wav")
    (music / "Artist - First.caption.json").write_text(json.dumps({"text": "A bright song"}), encoding="utf-8")
    (music / "Artist - First.txt").write_text("First lyrics", encoding="utf-8")
    (music / "Second.txt").write_text("Second lyrics", encoding="utf-8")
    (music / "README.txt").write_text("Dataset notes", encoding="utf-8")
    (music / "bad.caption.json").write_text("{not-json", encoding="utf-8")
    before = {path: path.read_bytes() for path in music.iterdir()}
    old = tmp_path / "output" / "dataset-manifests" / "old" / "manifest.csv"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"user,csv\nold,content\n")
    jobs_before = client.get("/api/runs").json()
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["can_save"] and preview["counts"] == {"audio_files": 2, "errors": 0, "warnings": 2}
    warnings = {item["path"]: item for item in preview["diagnostics"]}
    assert set(warnings) == {"README.txt", "bad.caption.json"}
    assert all(item["severity"] == "warning" and item["code"] == "orphan_sidecar" for item in warnings.values())
    assert all("ignored" in item["message"].lower() for item in warnings.values())
    assert "invalid" in warnings["bad.caption.json"]["message"].lower()
    assert preview["rows"][0]["caption"] == "A bright song"
    assert preview["rows"][0]["lyrics_path"] == str(music / "Artist - First.txt")
    assert old.read_bytes() == b"user,csv\nold,content\n"
    create_body = {**body, "source_digest": preview["source_digest"]}
    first = client.post("/api/dataset-folder/create", json=create_body)
    second = client.post("/api/dataset-folder/create", json=create_body)
    assert first.status_code == second.status_code == 201, (first.text, second.text)
    result = first.json()
    manifest = Path(result["manifest_path"])
    assert manifest != Path(second.json()["manifest_path"])
    assert manifest.parent.parent == tmp_path / "output" / "dataset-manifests"
    assert result["count"] == 2 and result["source_digest"] == preview["source_digest"]
    assert result["provenance"]["source_dir"] == str(music)
    assert len(result["manifest_digest"]) == 64
    saved_rows = rows(manifest)
    assert len(saved_rows) == 2
    assert {Path(row["audio_path"]).name for row in saved_rows} == {"Artist - First.wav", "Second.wav"}
    assert saved_rows[0]["caption"] == "A bright song"
    assert saved_rows[0]["lyrics_path"] == str(music / "Artist - First.txt")
    assert saved_rows[1]["lyrics_path"] == str(music / "Second.txt")
    assert validate_manifest(manifest).summary.total_examples == 2
    assert old.read_bytes() == b"user,csv\nold,content\n"
    assert {path: path.read_bytes() for path in music.iterdir()} == before
    assert client.get("/api/runs").json() == jobs_before


def test_instrumental_and_cli_share_metadata_and_recursive_ids(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    for folder in ("a", "b"):
        write_wav(music / folder / "Same.wav")
        (music / folder / "Same.txt").write_text(f"{folder} caption", encoding="utf-8")
    body = request("music", recursive=True, instrumental=True)
    result = client.post("/api/dataset-folder/preview", json=body).json()
    assert result["can_save"] and len({row["id"] for row in result["rows"]}) == 2
    assert [row["caption"] for row in result["rows"]] == ["a caption", "b caption"]
    assert all(row["task"] == "instrumental" and not row["lyrics_path"] for row in result["rows"])
    assert client.post("/api/dataset-folder/preview", json=body).json()["source_digest"] == result["source_digest"]
    destination = tmp_path / "cli.csv"
    report = build_manifest_from_folder(music, destination, recursive=True, instrumental=True)
    assert report["samples"] == 2
    assert [row["id"] for row in rows(destination)] == [row["id"] for row in result["rows"]]
    created = client.post("/api/dataset-folder/create", json={**body, "source_digest": result["source_digest"]})
    assert created.status_code == 201, created.text
    assert all(row["task"] == "instrumental" for row in rows(Path(created.json()["manifest_path"])))


def test_errors_are_visible_before_save_and_never_start_jobs(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "good.wav")
    (music / "good.caption.json").write_text("{broken", encoding="utf-8")
    (music / "bad.wav").write_bytes(b"not a wave file")
    write_wav(music / "zero.wav", frames=0)
    (music / "unknown.aac").write_bytes(b"unsupported")
    jobs_before = client.get("/api/runs").json()
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200
    preview = response.json()
    assert not preview["can_save"]
    errors = {item["path"] for item in preview["diagnostics"] if item["severity"] == "error"}
    assert {"good.caption.json", "bad.wav", "zero.wav"} <= errors
    assert "unknown.aac" not in errors
    ignored = next(item for item in preview["diagnostics"] if item["path"] == "unknown.aac")
    assert ignored["severity"] == "warning" and ignored["code"] == "extension"
    assert "ignored" in ignored["message"].lower()
    saved = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert saved.status_code == 400
    assert not (tmp_path / "output" / "dataset-manifests").exists()
    assert client.get("/api/runs").json() == jobs_before


def test_changed_content_or_policy_requires_rescan(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "one.wav")
    caption = music / "one.caption.txt"
    caption.write_text("before", encoding="utf-8")
    body = request("music")
    preview = client.post("/api/dataset-folder/preview", json=body).json()
    changed_policy = client.post("/api/dataset-folder/create", json={**body, "instrumental": True, "source_digest": preview["source_digest"]})
    assert changed_policy.status_code == 409
    caption.write_text("after!", encoding="utf-8")
    changed_content = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert changed_content.status_code == 409
    error = _error_body(changed_content)
    assert error["code"] == "folder_conflict"
    assert "Rescan" in error["message"]
    assert not (tmp_path / "output" / "dataset-manifests").exists()


def test_traversal_symlinks_control_files_and_output_injection_are_rejected(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "one.wav")
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    write_wav(outside / "outside.wav")
    (tmp_path / "linked").symlink_to(outside, target_is_directory=True)
    for source in (str(outside), "../" + outside.name, "music/../music", "linked"):
        assert client.post("/api/dataset-folder/preview", json=request(source)).status_code == 400
    (music / "escape.wav").symlink_to(outside / "outside.wav")
    (outside / "notes.txt").write_text("outside notes", encoding="utf-8")
    (music / "orphan.txt").symlink_to(outside / "notes.txt")
    (music / "unrecognized.bin").symlink_to(outside / "notes.txt")
    (music / ".env").write_text("secret", encoding="utf-8")
    bad = client.post("/api/dataset-folder/preview", json=request("music")).json()
    assert not bad["can_save"]
    assert {"escape.wav", ".env", "orphan.txt", "unrecognized.bin"} <= {item["path"] for item in bad["diagnostics"] if item["severity"] == "error"}
    assert any(item["path"] == "orphan.txt" and item["code"] == "symlink" and item["severity"] == "error" for item in bad["diagnostics"])
    assert any(item["path"] == "unrecognized.bin" and item["code"] == "symlink" and item["severity"] == "error" for item in bad["diagnostics"])
    (music / "escape.wav").unlink()
    (music / "orphan.txt").unlink()
    (music / "unrecognized.bin").unlink()
    (music / ".env").unlink()
    assert (outside / "notes.txt").read_text(encoding="utf-8") == "outside notes"
    body = request("music")
    good = client.post("/api/dataset-folder/preview", json=body).json()
    injected = client.post("/api/dataset-folder/create", json={**body, "source_digest": good["source_digest"], "output_path": str(outside / "manifest.csv")})
    assert injected.status_code == 400
    (tmp_path / "output").symlink_to(outside, target_is_directory=True)
    unsafe_output = client.post("/api/dataset-folder/create", json={**body, "source_digest": good["source_digest"]})
    assert unsafe_output.status_code == 400
    assert not (outside / "dataset-manifests").exists()
    assert not (outside / "manifest.csv").exists()


def test_orphan_content_and_new_association_require_rescan(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "one.wav")
    bad = music / "other.caption.json"
    bad.write_bytes(b"{bad-a")
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    first = response.json()
    assert first["can_save"]
    assert any(item["path"] == bad.name and item["severity"] == "warning" for item in first["diagnostics"])
    bad.write_bytes(b"{bad-b")
    stale = client.post("/api/dataset-folder/create", json={**body, "source_digest": first["source_digest"]})
    assert stale.status_code == 409, stale.text
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    second = response.json()
    assert second["can_save"] and second["source_digest"] != first["source_digest"]
    write_wav(music / "other.wav")
    stale = client.post("/api/dataset-folder/create", json={**body, "source_digest": second["source_digest"]})
    assert stale.status_code == 409, stale.text
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    blocked = response.json()
    issues = [item for item in blocked["diagnostics"] if item["path"] == bad.name]
    assert not blocked["can_save"] and blocked["counts"]["errors"] == 1
    assert len(issues) == 1 and issues[0]["severity"] == "error" and issues[0]["code"] == "sidecar"
    saved = client.post("/api/dataset-folder/create", json={**body, "source_digest": blocked["source_digest"]})
    assert saved.status_code == 400, saved.text
    assert not (tmp_path / "output" / "dataset-manifests").exists()


def test_orphan_association_uses_the_full_relative_path(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "a" / "song.wav")
    (music / "b").mkdir()
    (music / "b" / "song.caption.json").write_bytes(b"{bad")
    response = client.post("/api/dataset-folder/preview", json=request("music", recursive=True))
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["can_save"] and preview["rows"][0]["caption"] == "song"
    assert preview["counts"] == {"audio_files": 1, "errors": 0, "warnings": 1}
    assert preview["diagnostics"][0]["path"] == "b/song.caption.json"
    assert preview["diagnostics"][0]["severity"] == "warning"


def test_bad_audio_still_blocks_with_unrelated_notes(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "good.wav")
    (music / "bad.wav").write_bytes(b"not a wave file")
    (music / "README.txt").write_text("notes", encoding="utf-8")
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    preview = response.json()
    issue = next(item for item in preview["diagnostics"] if item["path"] == "bad.wav")
    assert not preview["can_save"] and issue["severity"] == "error" and issue["code"] == "audio"
    assert any(item["path"] == "README.txt" and item["severity"] == "warning" for item in preview["diagnostics"])
    saved = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert saved.status_code == 400, saved.text


@pytest.mark.parametrize("sidecar", ["song.txt", "song.caption.txt", "song.caption.json"])
def test_invalid_matching_text_blocks_and_invalid_orphan_warns(client, tmp_path: Path, sidecar: str) -> None:
    music = tmp_path / "music"
    write_wav(music / "song.wav")
    (music / sidecar).write_bytes(b"\xff")
    (music / "notes.txt").write_bytes(b"\xff")
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    preview = response.json()
    diagnostics = {item["path"]: item for item in preview["diagnostics"]}
    assert not preview["can_save"] and preview["counts"] == {"audio_files": 1, "errors": 1, "warnings": 1}
    assert diagnostics[sidecar]["severity"] == "error" and diagnostics[sidecar]["code"] == "sidecar"
    assert diagnostics["notes.txt"]["severity"] == "warning" and diagnostics["notes.txt"]["code"] == "orphan_sidecar"
    assert "invalid" in diagnostics["notes.txt"]["message"].lower()
    saved = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert saved.status_code == 400, saved.text


@pytest.mark.parametrize("read_errno", [errno.EACCES, errno.EIO])
def test_stable_unreadable_orphan_warning_still_binds_source(
    client, tmp_path: Path, monkeypatch, read_errno: int,
) -> None:
    music = tmp_path / "music"
    write_wav(music / "one.wav")
    orphan = music / "unused.caption.txt"
    orphan.write_bytes(b"old content")
    old_stat = orphan.stat()
    original_read = folder_manifest._read_input

    def denied(directory_fd, name, listed, *, audio, state):
        if name == orphan.name:
            raise OSError(read_errno, "simulated unreadable sidecar")
        return original_read(directory_fd, name, listed, audio=audio, state=state)

    monkeypatch.setattr(folder_manifest, "_read_input", denied)
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    preview = response.json()
    issue = next(item for item in preview["diagnostics"] if item["path"] == orphan.name)
    assert preview["can_save"] and issue["severity"] == "warning" and issue["code"] == "orphan_sidecar"
    saved = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert saved.status_code == 201, saved.text
    orphan.write_bytes(b"new content")
    assert orphan.stat().st_size == old_stat.st_size
    os.utime(orphan, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000_000))
    stale = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert stale.status_code == 409, stale.text
    write_wav(music / "unused.wav")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    blocked = response.json()
    issue = next(item for item in blocked["diagnostics"] if item["path"] == orphan.name)
    assert not blocked["can_save"] and issue["severity"] == "error" and issue["code"] == "read"
    saved = client.post("/api/dataset-folder/create", json={**body, "source_digest": blocked["source_digest"]})
    assert saved.status_code == 400, saved.text


@pytest.mark.parametrize("failure", ["loop", "changed"])
def test_unsafe_orphan_read_failures_remain_blocking(client, tmp_path: Path, monkeypatch, failure: str) -> None:
    music = tmp_path / "music"
    write_wav(music / "one.wav")
    (music / "orphan.txt").write_text("notes", encoding="utf-8")
    original_read = folder_manifest._read_input

    def fail(directory_fd, name, listed, *, audio, state):
        if name == "orphan.txt":
            if failure == "loop":
                raise OSError(errno.ELOOP, "simulated no-follow failure")
            raise folder_manifest.FolderManifestError("File changed while scanning; rescan it.")
        return original_read(directory_fd, name, listed, audio=audio, state=state)

    monkeypatch.setattr(folder_manifest, "_read_input", fail)
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert not preview["can_save"]
    assert any(item["path"] == "orphan.txt" and item["severity"] == "error" for item in preview["diagnostics"])
    saved = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert saved.status_code == 400, saved.text


def test_json_and_origin_policies_apply(client) -> None:
    assert client.post("/api/dataset-folder/preview", content="{}", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/api/dataset-folder/preview", json=request("music"), headers={"Origin": "https://example.invalid"}).status_code == 403


def test_entry_and_depth_limits_have_enforced_boundaries(client, tmp_path: Path, monkeypatch) -> None:
    music = tmp_path / "music"
    write_wav(music / "one.wav")
    (music / "README.txt").write_text("notes", encoding="utf-8")
    original_limit = folder_manifest._MAX_ENTRIES
    monkeypatch.setattr(folder_manifest, "_MAX_ENTRIES", 2)
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200 and response.json()["can_save"], response.text
    (music / "notes.txt").write_text("more notes", encoding="utf-8")
    overflow = client.post("/api/dataset-folder/preview", json=body)
    assert overflow.status_code == 400, overflow.text
    error = _error_body(overflow)
    assert error["code"] == "invalid_request"
    assert "2" in error["message"] and "entry" in error["message"].lower()
    monkeypatch.setattr(folder_manifest, "_MAX_ENTRIES", original_limit)
    leaf = music
    for level in range(16):
        leaf /= f"level{level:02d}"
    write_wav(leaf / "deep.wav")
    recursive_body = request("music", recursive=True)
    response = client.post("/api/dataset-folder/preview", json=recursive_body)
    assert response.status_code == 200, response.text
    within = response.json()
    assert within["can_save"] and within["counts"]["audio_files"] == 2
    beyond = leaf / "beyond"
    beyond.mkdir()
    response = client.post("/api/dataset-folder/preview", json=recursive_body)
    assert response.status_code == 200, response.text
    blocked = response.json()
    issue = next(item for item in blocked["diagnostics"] if item["code"] == "depth_limit")
    assert not blocked["can_save"] and issue["severity"] == "error"
    assert issue["path"] == beyond.relative_to(music).as_posix()
    assert "16" in issue["message"] and "depth" in issue["message"].lower()
    stale = client.post("/api/dataset-folder/create", json={**recursive_body, "source_digest": within["source_digest"]})
    assert stale.status_code == 409, stale.text


def test_file_and_total_limits_have_enforced_boundaries(client, tmp_path: Path, monkeypatch) -> None:
    music = tmp_path / "music"
    write_wav(music / "a.wav")
    write_wav(music / "b.wav")
    body = request("music")

    def scan() -> dict:
        response = client.post("/api/dataset-folder/preview", json=body)
        assert response.status_code == 200, response.text
        return response.json()

    baseline = scan()
    assert baseline["can_save"]
    assert baseline["policy"]["limits"] == {
        "entries": 4096, "depth": 16, "audio_bytes": 512 * 1024 ** 2,
        "text_bytes": 1024 ** 2, "total_bytes": 2 * 1024 ** 3,
    }
    audio_size = (music / "a.wav").stat().st_size
    assert (music / "b.wav").stat().st_size == audio_size
    default_total = folder_manifest._MAX_TOTAL_BYTES
    monkeypatch.setattr(folder_manifest, "_MAX_AUDIO_BYTES", audio_size - 1)
    over = scan()
    issue = next(item for item in over["diagnostics"] if item["path"] == "a.wav")
    assert not over["can_save"] and issue["severity"] == "error"
    assert "audio" in issue["message"].lower() and f"{audio_size - 1} bytes" in issue["message"]
    monkeypatch.setattr(folder_manifest, "_MAX_AUDIO_BYTES", audio_size)
    total = 2 * audio_size
    monkeypatch.setattr(folder_manifest, "_MAX_TOTAL_BYTES", total)
    within = scan()
    assert within["can_save"]
    monkeypatch.setattr(folder_manifest, "_MAX_TOTAL_BYTES", total - 1)
    over = scan()
    issue = next(item for item in over["diagnostics"] if item["path"] == "b.wav")
    assert not over["can_save"] and issue["severity"] == "error"
    assert "total" in issue["message"].lower() and f"{total - 1} bytes" in issue["message"]
    stale = client.post("/api/dataset-folder/create", json={**body, "source_digest": within["source_digest"]})
    assert stale.status_code == 409, stale.text
    monkeypatch.setattr(folder_manifest, "_MAX_TOTAL_BYTES", default_total)
    monkeypatch.setattr(folder_manifest, "_MAX_TEXT_BYTES", 4)
    sidecar = music / "a.caption.txt"
    sidecar.write_bytes(b"four")
    assert scan()["can_save"]
    sidecar.write_bytes(b"five!")
    over = scan()
    issue = next(item for item in over["diagnostics"] if item["path"] == sidecar.name)
    assert not over["can_save"] and issue["severity"] == "error"
    assert "text" in issue["message"].lower() and "4 bytes" in issue["message"]


def test_default_audio_limit_diagnostic_without_reading_large_file(client, tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "ok.wav")
    with (music / "large.wav").open("wb") as handle:
        handle.truncate(512 * 1024 ** 2 + 1)
    response = client.post("/api/dataset-folder/preview", json=request("music"))
    assert response.status_code == 200, response.text
    preview = response.json()
    issue = next(item for item in preview["diagnostics"] if item["path"] == "large.wav")
    assert not preview["can_save"] and issue["severity"] == "error" and issue["code"] == "read"
    assert "512 MiB" in issue["message"] and "audio" in issue["message"].lower()


def test_default_total_limit_diagnostic_without_large_input(tmp_path: Path) -> None:
    music = tmp_path / "music"
    write_wav(music / "one.wav")
    descriptor = os.open(music, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        listed = os.stat("one.wav", dir_fd=descriptor, follow_symlinks=False)
        with pytest.raises(folder_manifest.FolderManifestError) as raised:
            folder_manifest._read_input(
                descriptor, "one.wav", listed, audio=True, state={"bytes": 2 * 1024 ** 3},
            )
    finally:
        os.close(descriptor)
    assert "2 GiB" in str(raised.value) and "total" in str(raised.value).lower()


def test_actual_app_and_folder_routes_do_not_import_torch(tmp_path: Path) -> None:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<div></div>", encoding="utf-8")
    write_wav(tmp_path / "music" / "one.wav")
    script = """import importlib.abc, sys
from pathlib import Path
attempts = []
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'torchaudio'):
            attempts.append(fullname)
            raise ImportError('Torch is unavailable')
sys.meta_path.insert(0, BlockTorch())
from arrietty.api import create_app
from starlette.testclient import TestClient
root = Path(sys.argv[1])
with TestClient(create_app(root, trusted_test_client=True), base_url='http://127.0.0.1') as client:
    assert client.get('/api/health').status_code == 200
    body = {'source_dir': 'music', 'recursive': False, 'instrumental': False}
    preview = client.post('/api/dataset-folder/preview', json=body)
    assert preview.status_code == 200 and preview.json()['can_save'], preview.text
    created = client.post('/api/dataset-folder/create', json={**body, 'source_digest': preview.json()['source_digest']})
    assert created.status_code == 201, created.text
    assert client.get('/api/runs').json() == []
assert not attempts, attempts
assert not any(name.split('.')[0] in ('torch', 'torchaudio') for name in sys.modules)
"""
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=source + os.pathsep + os.environ.get("PYTHONPATH", ""))
    completed = subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_unsupported_regular_files_warn_and_bad_audio_still_blocks(client, tmp_path: Path, monkeypatch) -> None:
    music = tmp_path / "music"
    write_wav(music / "First.wav")
    write_wav(music / "Second.wav")
    (music / "First.caption.json").write_text(json.dumps({"text": "First caption"}), encoding="utf-8")
    (music / "First.txt").write_text("First lyrics", encoding="utf-8")
    (music / "Second.caption.txt").write_text("Second caption", encoding="utf-8")
    (music / "album.jpg").write_bytes(b"\xff\xd8cover")
    (music / "README.md").write_text("Music folder notes", encoding="utf-8")
    (music / "notes.bin").write_bytes(b"\x00\xffnotes")
    before = {path: path.read_bytes() for path in music.iterdir()}

    ignored_names = {"album.jpg", "README.md", "notes.bin"}
    original_read = folder_manifest._read_input

    def fail_if_ignored_is_read(directory_fd, name, listed, *, audio, state):
        assert name not in ignored_names
        return original_read(directory_fd, name, listed, audio=audio, state=state)

    monkeypatch.setattr(folder_manifest, "_read_input", fail_if_ignored_is_read)
    body = request("music")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["can_save"]
    assert preview["counts"] == {"audio_files": 2, "errors": 0, "warnings": 3}
    assert preview["policy"]["unsupported_regular_files"] == "warn_ignore"
    diagnostics = {item["path"]: item for item in preview["diagnostics"]}
    assert set(diagnostics) == {"album.jpg", "README.md", "notes.bin"}
    assert all(item["severity"] == "warning" and item["code"] == "extension" for item in diagnostics.values())
    assert all("ignored" in item["message"].lower() for item in diagnostics.values())
    assert [row["caption"] for row in preview["rows"]] == ["First caption", "Second caption"]

    created = client.post("/api/dataset-folder/create", json={**body, "source_digest": preview["source_digest"]})
    assert created.status_code == 201, created.text
    result = created.json()
    manifest = Path(result["manifest_path"])
    saved_rows = rows(manifest)
    assert result["count"] == 2 and len(saved_rows) == 2
    assert [Path(row["audio_path"]).name for row in saved_rows] == ["First.wav", "Second.wav"]
    assert [row["caption"] for row in saved_rows] == ["First caption", "Second caption"]
    assert {path: path.read_bytes() for path in music.iterdir()} == before

    bad_audio = music / "bad.wav"
    bad_audio.write_bytes(b"not a wave file")
    response = client.post("/api/dataset-folder/preview", json=body)
    assert response.status_code == 200, response.text
    blocked = response.json()
    issue = next(item for item in blocked["diagnostics"] if item["path"] == "bad.wav")
    assert not blocked["can_save"]
    assert blocked["counts"] == {"audio_files": 3, "errors": 1, "warnings": 3}
    assert issue["severity"] == "error" and issue["code"] == "audio"
    rejected = client.post("/api/dataset-folder/create", json={**body, "source_digest": blocked["source_digest"]})
    assert rejected.status_code == 400, rejected.text
    assert len(rows(manifest)) == 2
    assert {path: path.read_bytes() for path in music.iterdir() if path != bad_audio} == before
    assert bad_audio.read_bytes() == b"not a wave file"


def test_stdlib_fallback_probes_non_wav_formats_when_soundfile_missing(monkeypatch, tmp_path: Path) -> None:
    import builtins
    import struct

    real_import = builtins.__import__

    def block_soundfile(name, *args, **kwargs):
        if name == "soundfile":
            raise ImportError("No module named 'soundfile'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_soundfile)

    # Valid 2-frame MPEG1 Layer III 128kbps 44100Hz (frame_size = 417 bytes) with empty ID3v2 header
    mp3_hdr = bytes([0xFF, 0xFB, 0x90, 0x00])
    mp3_frame = mp3_hdr + b"\x00" * (417 - 4)
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00" + mp3_frame * 2
    mp3_path = tmp_path / "track.mp3"
    mp3_path.write_bytes(mp3_bytes)
    with mp3_path.open("rb") as h:
        dur = folder_manifest._probe_audio(h, ".mp3")
    assert 0.04 < dur < 0.06

    # Valid minimal FLAC STREAMINFO (44100 Hz, 2 ch, 16 bps, 88200 samples -> 2.0s)
    packed = (44100 << 44) | (1 << 41) | (15 << 36) | 88200
    flac_bytes = b"fLaC" + bytes([0x80, 0x00, 0x00, 34]) + b"\x00" * 10 + packed.to_bytes(8, "big") + b"\x00" * 16
    flac_path = tmp_path / "track.flac"
    flac_path.write_bytes(flac_bytes)
    with flac_path.open("rb") as h:
        assert folder_manifest._probe_audio(h, ".flac") == pytest.approx(2.0)

    # Valid minimal Ogg Opus (pre_skip=312, granule=96312 -> 2.0s at 48kHz)
    opus_head = b"OpusHead\x01\x02" + struct.pack("<HIHB", 312, 48000, 0, 0)
    page1 = b"OggS\x00\x02" + struct.pack("<qIIIBB", 0, 1, 0, 0, 1, len(opus_head)) + opus_head
    page2 = b"OggS\x00\x04" + struct.pack("<qIIIBB", 96312, 1, 1, 0, 1, 4) + b"\x00\x00\x00\x00"
    opus_path = tmp_path / "track.opus"
    opus_path.write_bytes(page1 + page2)
    with opus_path.open("rb") as h:
        assert folder_manifest._probe_audio(h, ".opus") == pytest.approx(2.0)

    # Valid minimal M4A (ftyp + moov/mvhd v0: timescale=1000, duration=3500 -> 3.5s)
    ftyp = struct.pack(">I4s4sI", 16, b"ftyp", b"M4A ", 0)
    mvhd_body = b"\x00" * 12 + struct.pack(">II", 1000, 3500) + b"\x00" * 80
    mvhd = struct.pack(">I4s", 8 + len(mvhd_body), b"mvhd") + mvhd_body
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    m4a_path = tmp_path / "track.m4a"
    m4a_path.write_bytes(ftyp + moov)
    with m4a_path.open("rb") as h:
        assert folder_manifest._probe_audio(h, ".m4a") == pytest.approx(3.5)

    # Corrupt / mismatched files must still fail cleanly
    for ext in (".mp3", ".flac", ".ogg", ".opus", ".m4a"):
        bad = tmp_path / f"corrupt{ext}"
        bad.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt not actually " + ext.encode())
        with bad.open("rb") as h:
            with pytest.raises(folder_manifest._ProbeError):
                folder_manifest._probe_audio(h, ext)


def test_external_folder_requires_allow_external_output_and_still_rejects_symlinks(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "web").mkdir(parents=True)
    external = tmp_path / "external_music"
    write_wav(external / "Outside - Track.wav")
    (external / "Outside - Track.txt").write_text("ambient synth", encoding="utf-8")

    # Default app blocks external source folders.
    with TestClient(create_app(project, trusted_test_client=True), base_url="http://127.0.0.1") as restricted:
        blocked = restricted.post("/api/dataset-folder/preview", json=request(str(external), instrumental=True))
        assert blocked.status_code == 400
        assert "inside the project" in blocked.json()["message"].lower()

    # Local server with allow_external_output=True permits scanning an external folder
    # while saving the manifest inside project/output and still rejecting symlinks.
    with TestClient(
        create_app(project, trusted_test_client=True, allow_external_output=True),
        base_url="http://127.0.0.1",
    ) as allowed:
        body = request(str(external), instrumental=True)
        preview_resp = allowed.post("/api/dataset-folder/preview", json=body)
        assert preview_resp.status_code == 200, preview_resp.text
        preview = preview_resp.json()
        assert preview["can_save"] and preview["counts"] == {"audio_files": 1, "errors": 0, "warnings": 0}
        assert preview["rows"][0]["caption"] == "ambient synth"

        created_resp = allowed.post(
            "/api/dataset-folder/create",
            json={**body, "source_digest": preview["source_digest"]},
        )
        assert created_resp.status_code == 201, created_resp.text
        manifest_path = Path(created_resp.json()["manifest_path"])
        assert manifest_path.is_file()
        assert manifest_path.resolve().is_relative_to((project / "output" / "dataset-manifests").resolve())

        link = tmp_path / "symlink_music"
        link.symlink_to(external, target_is_directory=True)
        sym_resp = allowed.post("/api/dataset-folder/preview", json=request(str(link), instrumental=True))
        assert sym_resp.status_code == 400
