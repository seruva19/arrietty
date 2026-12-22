from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from arrietty import midi_llm_assets as assets


def _identity(payload: bytes) -> tuple[int, str]:
    return len(payload), hashlib.sha256(payload).hexdigest()


def _tiny_release(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    release = tmp_path / "release"
    release.mkdir()
    payloads = {name: f"released:{name}".encode() for name in assets.FILES}
    monkeypatch.setattr(assets, "FILES", {name: _identity(payload) for name, payload in payloads.items()})
    for name, payload in payloads.items():
        (release / name).write_bytes(payload)
    monkeypatch.setattr(assets, "snapshot_download", lambda **_: str(release))
    return release


def test_provision_publishes_verified_release_atomically(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_release(monkeypatch, tmp_path)
    root = tmp_path / "assets"
    result = assets.download_midi_llm_checkpoints(root, "midi-llm-1b")
    target = root / "midi-llm-1b"
    assert result["variant_dir"] == str(target)
    assert assets.missing_midi_llm_checkpoints(root, "midi-llm-1b") == []
    provenance = assets.verify_midi_llm_assets(root, "midi-llm-1b")
    assert provenance["repo_id"] == assets.REPO_ID and provenance["revision"] == assets.REVISION
    assert set(target.iterdir()) == {target / name for name in (*assets.FILES, assets.PROVENANCE)}
    assert not list(root.glob(".*.stage-*"))


def test_corrupt_published_file_is_reported_and_preserved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_release(monkeypatch, tmp_path)
    root = tmp_path / "assets"
    assets.download_midi_llm_checkpoints(root, "midi-llm-1b")
    corrupt = root / "midi-llm-1b" / "config.json"
    corrupt.write_bytes(b"foreign-corruption")
    assert assets.missing_midi_llm_checkpoints(root, "midi-llm-1b")
    with pytest.raises(RuntimeError, match="identity validation"):
        assets.download_midi_llm_checkpoints(root, "midi-llm-1b")
    assert corrupt.read_bytes() == b"foreign-corruption"


def test_foreign_destination_is_never_replaced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_release(monkeypatch, tmp_path)
    target = tmp_path / "assets" / "midi-llm-1b"
    target.mkdir(parents=True)
    marker = target / "user-file"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="inventory differs"):
        assets.download_midi_llm_checkpoints(tmp_path / "assets", "midi-llm-1b")
    assert marker.read_text(encoding="utf-8") == "keep"


def test_failed_download_removes_only_owned_stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_release(monkeypatch, tmp_path)
    foreign = tmp_path / "assets" / ".foreign.stage-keep"
    foreign.mkdir(parents=True)
    monkeypatch.setattr(assets, "snapshot_download", lambda **_: (_ for _ in ()).throw(RuntimeError("network")))
    with pytest.raises(RuntimeError, match="network"):
        assets.download_midi_llm_checkpoints(tmp_path / "assets", "midi-llm-1b")
    assert foreign.is_dir()
    assert not list((tmp_path / "assets").glob(".midi-llm-1b.stage-*"))


def test_symlink_destination_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_release(monkeypatch, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "assets"
    root.mkdir()
    try:
        (root / "midi-llm-1b").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    with pytest.raises(RuntimeError, match="missing or unsafe"):
        assets.download_midi_llm_checkpoints(root, "midi-llm-1b")
    assert not list(outside.iterdir())


def test_hugging_face_snapshot_blob_links_are_copied_as_regular_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    release = _tiny_release(monkeypatch, tmp_path)
    blob = tmp_path / "blob"
    source = release / "config.json"
    blob.write_bytes(source.read_bytes())
    source.unlink()
    try:
        source.symlink_to(blob)
    except OSError:
        pytest.skip("file symlinks are unavailable")
    root = tmp_path / "assets"
    assets.download_midi_llm_checkpoints(root, "midi-llm-1b")
    published = root / "midi-llm-1b" / "config.json"
    assert published.is_file() and not published.is_symlink()
    assert published.read_bytes() == blob.read_bytes()


def test_dangling_snapshot_link_is_rejected_and_stage_is_cleaned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    release = _tiny_release(monkeypatch, tmp_path)
    source = release / "config.json"
    source.unlink()
    try:
        source.symlink_to(tmp_path / "missing-blob")
    except OSError:
        pytest.skip("file symlinks are unavailable")
    root = tmp_path / "assets"
    with pytest.raises(RuntimeError, match="readable file"):
        assets.download_midi_llm_checkpoints(root, "midi-llm-1b")
    assert not list(root.glob(".midi-llm-1b.stage-*"))
