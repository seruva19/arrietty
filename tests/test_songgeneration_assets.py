from __future__ import annotations

import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from arrietty import songgeneration_assets as assets


def _pin(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _mock_git_lfs_io(
    monkeypatch: pytest.MonkeyPatch, response: io.BytesIO,
) -> io.BytesIO:
    held = io.BytesIO()

    def open_response(request: object) -> io.BytesIO:
        assert getattr(request, "full_url") == assets.AUTO_PROMPT_SOURCE["url"]
        assert request.get_header("User-agent") == "arrietty-songgeneration-assets/1"
        return response

    def temporary_file(*, mode: str) -> io.BytesIO:
        assert mode == "w+b"
        return held

    monkeypatch.setattr(assets.urllib.request, "urlopen", open_response)
    monkeypatch.setattr(assets.tempfile, "TemporaryFile", temporary_file)
    return held


def _fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[tuple[str, str], bytes]:
    bodies = {
        ("variant-repo", "config.yaml"): b"variant-config",
        ("variant-repo", "model.pt"): b"variant-weights",
        ("runtime-repo", "nested/tokenizer.json"): b"tokenizer",
        ("runtime-repo", "nested/runtime.bin"): b"runtime-weights",
        ("git-lfs", "tools/new_auto_prompt.pt"): b"auto-prompt-table",
    }
    monkeypatch.setattr(assets, "INVENTORIES", {
        "songgeneration_base": {
            "repo_id": "variant-repo", "revision": "a" * 40,
            "files": {name: _pin(data) for (repo, name), data in bodies.items() if repo == "variant-repo"},
        },
        "songgeneration_runtime": {
            "repo_id": "runtime-repo", "revision": "b" * 40,
            "files": {
                **{name: _pin(data) for (repo, name), data in bodies.items() if repo == "runtime-repo"},
                "tools/new_auto_prompt.pt": _pin(bodies[("git-lfs", "tools/new_auto_prompt.pt")]),
            },
        },
    })
    monkeypatch.setattr(assets, "VARIANT_KEYS", frozenset({"songgeneration_base"}))
    hub = pytest.importorskip("huggingface_hub")
    cache = tmp_path / "hub-cache"

    def download(*, repo_id: str, revision: str, filename: str, repo_type: str) -> str:
        assert revision == ("a" * 40 if repo_id == "variant-repo" else "b" * 40)
        assert repo_type == "model"
        path = cache / repo_id / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(bodies[(repo_id, filename)])
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", download)

    @contextmanager
    def git_lfs_download(url: str, name: str, size: int, digest: str):
        assert url == assets.AUTO_PROMPT_SOURCE["url"]
        body = bodies[("git-lfs", name)]
        assert _pin(body) == (size, digest)
        yield io.BytesIO(body)

    monkeypatch.setattr(assets, "_verified_git_lfs_download", git_lfs_download)
    return bodies


def test_exact_variant_and_runtime_are_published_and_reused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    result = assets.publish_songgeneration_assets(tmp_path / "checkpoints", "songgeneration_base")
    variant = Path(result["variant"]); runtime = Path(result["runtime"])
    assert assets.verify_songgeneration_inventory(variant, "songgeneration_base")["revision"] == "a" * 40
    assert assets.verify_songgeneration_inventory(runtime, "songgeneration_runtime")["revision"] == "b" * 40
    record = json.loads((variant / assets.PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert record["weight_license"] == "unknown"
    assert set(record["files"]) == {"config.yaml", "model.pt"}
    runtime_record = json.loads((runtime / assets.PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert (runtime / "tools/new_auto_prompt.pt").read_bytes() == b"auto-prompt-table"
    assert runtime_record["external_sources"] == {
        "tools/new_auto_prompt.pt": assets.AUTO_PROMPT_SOURCE,
    }
    monkeypatch.setattr(assets, "_verified_download", lambda *_: pytest.fail("verified assets must be reused"))
    monkeypatch.setattr(
        assets, "_verified_git_lfs_download",
        lambda *_: pytest.fail("verified Git LFS asset must be reused"),
    )
    assert assets.publish_songgeneration_assets(tmp_path / "checkpoints", "songgeneration_base") == result


def test_production_inventory_adds_only_pinned_git_lfs_table() -> None:
    assert sum(len(inventory["files"]) for inventory in assets.INVENTORIES.values()) == 43
    runtime = assets.INVENTORIES[assets.RUNTIME_KEY]
    assert len(runtime["files"]) == 23
    assert runtime["files"]["tools/new_auto_prompt.pt"] == (
        14959842,
        "616dbe27c99ac8ce7447423b6baa102f8c19d35e35d9020f32ad27e9a52134e7",
    )
    assert assets.AUTO_PROMPT_SOURCE == {
        "kind": "git_lfs",
        "repository": "https://github.com/syang1993/SongGeneration",
        "revision": "b1b03ec93a38ae4a566ad8a22010f51dd49cb803",
        "path": "tools/new_auto_prompt.pt",
        "url": (
            "https://media.githubusercontent.com/media/syang1993/SongGeneration/"
            "b1b03ec93a38ae4a566ad8a22010f51dd49cb803/tools/new_auto_prompt.pt"
        ),
    }
    assert assets.EXTERNAL_FILE_SOURCES == {
        (assets.RUNTIME_KEY, "tools/new_auto_prompt.pt"): assets.AUTO_PROMPT_SOURCE,
    }


def test_git_lfs_downloader_yields_held_rewound_verified_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = b"verified auto-prompt table"
    response = io.BytesIO(body)
    held = _mock_git_lfs_io(monkeypatch, response)

    with assets._verified_git_lfs_download(
        assets.AUTO_PROMPT_SOURCE["url"], "tools/new_auto_prompt.pt", *_pin(body),
    ) as stream:
        assert stream is held
        assert stream is not response
        assert stream.tell() == 0
        assert stream.read() == body
        assert not stream.closed
        assert not response.closed

    assert response.closed
    assert held.closed


@pytest.mark.parametrize(
    ("body", "size", "digest", "message"),
    [
        (b"oversized", 3, hashlib.sha256(b"oversized").hexdigest(), "size differs"),
        (b"short", 8, hashlib.sha256(b"short").hexdigest(), "size differs"),
        (b"same-size", 9, hashlib.sha256(b"wrongbody").hexdigest(), "digest differs"),
    ],
    ids=["oversized", "short-body", "same-size-wrong-sha"],
)
def test_git_lfs_downloader_rejects_invalid_response_and_closes_resources(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
    size: int,
    digest: str,
    message: str,
) -> None:
    response = io.BytesIO(body)
    held = _mock_git_lfs_io(monkeypatch, response)

    with pytest.raises(RuntimeError, match=message):
        with assets._verified_git_lfs_download(
            assets.AUTO_PROMPT_SOURCE["url"], "tools/new_auto_prompt.pt", size, digest,
        ):
            pytest.fail("invalid Git LFS bytes were yielded")

    assert response.closed
    assert held.closed


def test_git_lfs_downloader_propagates_cancellation_and_closes_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InterruptingResponse(io.BytesIO):
        reads = 0

        def read(self, size: int = -1) -> bytes:
            self.reads += 1
            if self.reads > 1:
                raise KeyboardInterrupt
            return super().read(size)

    body = b"partial before cancellation"
    response = InterruptingResponse(body)
    held = _mock_git_lfs_io(monkeypatch, response)

    with pytest.raises(KeyboardInterrupt):
        with assets._verified_git_lfs_download(
            assets.AUTO_PROMPT_SOURCE["url"], "tools/new_auto_prompt.pt", *_pin(body),
        ):
            pytest.fail("cancelled Git LFS bytes were yielded")

    assert response.reads == 2
    assert response.closed
    assert held.closed


def test_git_lfs_failure_cleans_only_owned_runtime_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)

    @contextmanager
    def failed(*_args):
        raise RuntimeError("Git LFS digest differs")
        yield  # pragma: no cover

    monkeypatch.setattr(assets, "_verified_git_lfs_download", failed)
    with pytest.raises(RuntimeError, match="Git LFS digest differs"):
        assets.publish_songgeneration_assets(tmp_path / "checkpoints", "songgeneration_base")
    assert (tmp_path / "checkpoints/songgeneration_base").is_dir()
    assert not (tmp_path / "checkpoints/songgeneration_runtime").exists()
    assert not list((tmp_path / "checkpoints").glob(".songgeneration_runtime.songgeneration-*"))


def test_download_digest_failure_cleans_owned_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    assets.INVENTORIES["songgeneration_base"]["files"]["model.pt"] = (15, "0" * 64)
    with pytest.raises(RuntimeError, match="digest differs"):
        assets.publish_songgeneration_inventory(tmp_path / "checkpoints/songgeneration_base", "songgeneration_base")
    assert not list((tmp_path / "checkpoints").glob(".songgeneration_base.songgeneration-*"))


def test_existing_foreign_target_is_preserved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    target = tmp_path / "checkpoints/songgeneration_base"
    target.mkdir(parents=True); (target / "foreign").write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact inventory differs"):
        assets.publish_songgeneration_inventory(target, "songgeneration_base")
    assert (target / "foreign").read_text(encoding="utf-8") == "keep"


def test_concurrent_foreign_winner_is_preserved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    target = tmp_path / "checkpoints/songgeneration_base"

    def race(_parent_fd: int, _stage: Path, destination: Path) -> None:
        destination.mkdir(); (destination / "foreign").write_text("keep", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(assets, "_rename_noreplace", race)
    with pytest.raises(RuntimeError, match="exact inventory differs"):
        assets.publish_songgeneration_inventory(target, "songgeneration_base")
    assert (target / "foreign").read_text(encoding="utf-8") == "keep"


def test_substituted_stage_with_copied_nonce_is_preserved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    original = assets._verified_download
    displaced: list[Path] = []

    class Substitute:
        def __enter__(self):
            stage = next((tmp_path / "checkpoints").glob(".songgeneration_base.songgeneration-*"))
            marker = (stage / ".songgeneration-stage.json").read_bytes()
            moved = tmp_path / "displaced-stage"; stage.rename(moved); stage.mkdir();
            (stage / ".songgeneration-stage.json").write_bytes(marker)
            (stage / "foreign").write_text("keep", encoding="utf-8")
            displaced.append(stage)
            raise RuntimeError("substituted")
        def __exit__(self, *_args): return False

    monkeypatch.setattr(assets, "_verified_download", lambda *_: Substitute())
    with pytest.raises(RuntimeError, match="unowned SongGeneration staging"):
        assets.publish_songgeneration_inventory(
            tmp_path / "checkpoints/songgeneration_base", "songgeneration_base",
        )
    assert displaced and (displaced[0] / "foreign").read_text(encoding="utf-8") == "keep"
    monkeypatch.setattr(assets, "_verified_download", original)


def test_parent_substitution_is_detected_before_nested_file_creation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    bodies = _fixture(monkeypatch, tmp_path)
    replacements: list[Path] = []

    @contextmanager
    def substitute(repo_id: str, _revision: str, name: str, _size: int, _digest: str):
        stage = next((tmp_path / "checkpoints").glob(".songgeneration_base.songgeneration-*"))
        marker = (stage / ".songgeneration-stage.json").read_bytes()
        displaced = tmp_path / "original-stage"
        stage.rename(displaced); stage.mkdir(); (stage / ".songgeneration-stage.json").write_bytes(marker)
        (stage / "foreign").write_text("keep", encoding="utf-8")
        replacements.append(stage)
        yield io.BytesIO(bodies[(repo_id, name)])

    monkeypatch.setattr(assets, "_verified_download", substitute)
    with pytest.raises(RuntimeError, match="unowned SongGeneration staging"):
        assets.publish_songgeneration_inventory(
            tmp_path / "checkpoints/songgeneration_base", "songgeneration_base",
        )
    assert replacements and (replacements[0] / "foreign").read_text(encoding="utf-8") == "keep"
    assert not (replacements[0] / "config.yaml").exists()


def test_cancellation_removes_only_owned_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(assets, "_verified_download", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        assets.publish_songgeneration_inventory(
            tmp_path / "checkpoints/songgeneration_base", "songgeneration_base",
        )
    assert not list((tmp_path / "checkpoints").glob(".songgeneration_base.songgeneration-*"))


def test_published_extra_and_linked_entries_are_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    target = tmp_path / "checkpoints/songgeneration_base"
    assets.publish_songgeneration_inventory(target, "songgeneration_base")
    (target / "extra.py").write_text("pass", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact inventory differs"):
        assets.verify_songgeneration_inventory(target, "songgeneration_base")
    (target / "extra.py").unlink()
    foreign = tmp_path / "foreign"; foreign.write_bytes((target / "config.yaml").read_bytes())
    (target / "config.yaml").unlink()
    try:
        (target / "config.yaml").symlink_to(foreign)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(RuntimeError, match="non-regular"):
        assets.verify_songgeneration_inventory(target, "songgeneration_base")


def test_linked_publication_ancestor_is_rejected_before_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _fixture(monkeypatch, tmp_path)
    real = tmp_path / "real"; real.mkdir(); linked = tmp_path / "linked"
    try:
        linked.symlink_to(real, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    monkeypatch.setattr(assets, "_verified_download", lambda *_: pytest.fail("linked destination was used"))
    with pytest.raises(RuntimeError, match="link or reparse"):
        assets.publish_songgeneration_inventory(linked / "songgeneration_base", "songgeneration_base")
