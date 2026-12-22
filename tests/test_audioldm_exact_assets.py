from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import arrietty.audioldm_assets as assets


def _pin(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _tiny_publisher(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, str]]:
    content = {"README.md": b"terms", "model_index.json": b"{}", "unet/config.json": b"{}"}
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, value in content.items():
        path = cache / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    monkeypatch.setattr(assets, "VARIANTS", {"small": {
        "repo_id": "official/repo", "revision": "a" * 40,
        "terms": "cc-by-nc-sa-4.0", "use_safetensors": True,
        "files": {name: _pin(value) for name, value in content.items()},
    }})
    calls: list[dict[str, str]] = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(cache / kwargs["filename"])

    monkeypatch.setattr(assets, "hf_hub_download", download)
    return calls


def test_released_variants_pin_only_the_required_native_formats() -> None:
    assert set(assets.VARIANTS) == {
        "audioldm-s-full-v2", "audioldm-m-full", "audioldm-l-full",
    }
    for variant, spec in assets.VARIANTS.items():
        files = spec["files"]
        assert len(files) == 17
        assert spec["terms"] == "cc-by-nc-sa-4.0"
        assert "convert_original_audioldm_to_diffusers.py" not in files
        assert "run_conversion.sh" not in files
        suffix = ".safetensors" if spec["use_safetensors"] else ".bin"
        assert sum(name.endswith(suffix) for name in files) == 4
        assert all(size > 0 and len(digest) == 64 for size, digest in files.values())


def test_exact_snapshot_publishes_with_pinned_repo_revision_and_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls = _tiny_publisher(monkeypatch, tmp_path)
    target = tmp_path / "checkpoints"
    result = assets.download_audioldm_assets(target, "small")
    published = target / "small"
    assets.verify_audioldm_assets(published, "small")
    assert result["repo_id"] == "official/repo" and result["revision"] == "a" * 40
    assert {call["filename"] for call in calls} == {"README.md", "model_index.json", "unet/config.json"}
    assert all(call["repo_id"] == "official/repo" and call["revision"] == "a" * 40 for call in calls)
    proof = json.loads((published / assets.PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert proof["terms"] == "cc-by-nc-sa-4.0" and proof["use_safetensors"] is True


def test_invalid_cache_never_publishes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_publisher(monkeypatch, tmp_path)
    (tmp_path / "cache" / "README.md").write_bytes(b"wrong")
    target = tmp_path / "checkpoints"
    with pytest.raises(RuntimeError, match="download mismatch"):
        assets.download_audioldm_assets(target, "small")
    assert not (target / "small").exists()
    assert not list(target.glob("*.partial"))


def test_concurrent_foreign_winner_is_not_replaced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_publisher(monkeypatch, tmp_path)
    target = tmp_path / "checkpoints" / "small"

    def collide(_source: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "foreign").write_text("keep", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(assets, "_rename_noreplace", collide)
    with pytest.raises(FileExistsError):
        assets.download_audioldm_assets(target.parent, "small")
    assert (target / "foreign").read_text(encoding="utf-8") == "keep"


def test_linked_higher_ancestor_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_publisher(monkeypatch, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    linked = tmp_path / "linked"
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory links unavailable: {exc}")
    with pytest.raises(RuntimeError, match="linked"):
        assets.download_audioldm_assets(linked, "small")
    assert not list(outside.iterdir())


def test_standard_huggingface_cache_symlinks_publish_regular_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls = _tiny_publisher(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    links = tmp_path / "snapshot"
    links.mkdir()
    for name in ("README.md", "model_index.json", "unet/config.json"):
        link = links / name
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to((cache / name).resolve())
        except OSError as exc:
            pytest.skip(f"file symlinks unavailable: {exc}")
    monkeypatch.setattr(assets, "hf_hub_download", lambda **kwargs: str(links / kwargs["filename"]))
    target = tmp_path / "published"
    assets.download_audioldm_assets(target, "small")
    assert calls == []
    assert all((target / "small" / name).is_file() and not (target / "small" / name).is_symlink()
               for name in ("README.md", "model_index.json", "unet/config.json"))


def test_linked_component_directory_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tiny_publisher(monkeypatch, tmp_path)
    root = tmp_path / "checkpoints" / "small"
    root.mkdir(parents=True)
    outside = tmp_path / "outside-component"
    outside.mkdir()
    try:
        (root / "unet").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory links unavailable: {exc}")
    assert assets.missing_audioldm_assets(root.parent, "small")
    with pytest.raises(RuntimeError, match="linked"):
        assets.download_audioldm_assets(root.parent, "small")
