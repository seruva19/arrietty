from __future__ import annotations
import hashlib
from pathlib import Path
import pytest
from arrietty import checkpoints
import arrietty.musicgen_assets as assets
from arrietty.checkpoint_catalog import MUSICGEN_REPOS, MUSICGEN_REVISIONS

VARIANTS=("musicgen-small","musicgen-medium","musicgen-large","musicgen-melody","musicgen-melody-large","musicgen-stereo-small")

def test_every_declared_musicgen_variant_has_an_immutable_exact_inventory() -> None:
    assert set(MUSICGEN_REPOS)==set(MUSICGEN_REVISIONS)==set(assets.MUSICGEN_FILE_PINS)==set(VARIANTS)
    for variant in VARIANTS:
        assert len(MUSICGEN_REVISIONS[variant])==40
        assert "config.json" in assets.MUSICGEN_FILE_PINS[variant]
        assert any(name.endswith((".safetensors",".bin")) for name in assets.MUSICGEN_FILE_PINS[variant])

@pytest.mark.parametrize("variant",VARIANTS[:-1])
def test_download_is_revision_pinned_filtered_and_exact(tmp_path:Path,monkeypatch:pytest.MonkeyPatch,variant:str)->None:
    files={"config.json":b"config","model.safetensors":b"weights"}
    monkeypatch.setitem(assets.MUSICGEN_FILE_PINS,variant,{name:(len(data),hashlib.sha256(data).hexdigest()) for name,data in files.items()})
    calls=[]
    def download(**kwargs):
        calls.append(kwargs); root=Path(kwargs["local_dir"])
        for name,data in files.items(): (root/name).write_bytes(data)
    monkeypatch.setattr(assets,"snapshot_download",download)
    assert checkpoints.missing_checkpoints(tmp_path,variant,backend="musicgen")
    assert checkpoints.download_required_checkpoints(tmp_path,variant,backend="musicgen")=={"variant":str(tmp_path/variant)}
    assert calls==[{"repo_id":MUSICGEN_REPOS[variant],"revision":MUSICGEN_REVISIONS[variant],"repo_type":"model","local_dir":str(tmp_path/variant),"allow_patterns":list(files)}]
    assert checkpoints.download_required_checkpoints(tmp_path,variant,backend="musicgen")=={}

def test_existing_same_size_corruption_is_refused(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->None:
    variant="musicgen-small"; root=tmp_path/variant; root.mkdir(); good=b"good"; (root/"config.json").write_bytes(b"evil")
    monkeypatch.setitem(assets.MUSICGEN_FILE_PINS,variant,{"config.json":(len(good),hashlib.sha256(good).hexdigest())})
    monkeypatch.setattr(assets,"snapshot_download",lambda **_kwargs:pytest.fail("must not download"))
    with pytest.raises(RuntimeError,match="Refusing to replace invalid MusicGen"):
        checkpoints.download_required_checkpoints(tmp_path,variant,backend="musicgen")
    with pytest.raises(RuntimeError,match="incomplete or invalid"):
        checkpoints.verify_musicgen_stereo_checkpoint(root,variant)


def _tiny_stereo_publisher(monkeypatch: pytest.MonkeyPatch):
    import arrietty.musicgen_stereo_assets as stereo

    files = {"README.md": b"license: cc-by-nc-4.0", "config.json": b"{}", "model.safetensors": b"weights"}
    pins = {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items()}
    monkeypatch.setattr(stereo, "FILE_PINS", pins)
    monkeypatch.setattr(stereo, "README_SHA256", pins["README.md"][1])
    return stereo, files


def test_stereo_download_uses_exact_revision_and_accepts_legitimate_cache_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, files = _tiny_stereo_publisher(monkeypatch)
    cache = tmp_path / "cache"
    blobs = cache / "blobs"
    pointers = cache / "snapshots"
    blobs.mkdir(parents=True)
    pointers.mkdir()
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        blob = blobs / kwargs["filename"]
        blob.write_bytes(files[kwargs["filename"]])
        pointer = pointers / kwargs["filename"]
        pointer.symlink_to(blob)
        return str(pointer)

    monkeypatch.setattr(stereo, "hf_hub_download", download)
    root = tmp_path / "published"
    result = stereo.download_musicgen_stereo_assets(root)
    assert result == {"variant": str(root.absolute()), "repo_id": stereo.REPO_ID, "revision": stereo.REVISION}
    assert calls == [
        {"repo_id": stereo.REPO_ID, "revision": stereo.REVISION, "filename": name, "repo_type": "model"}
        for name in files
    ]
    stereo.verify_musicgen_stereo_assets(root)


def test_stereo_rejects_bad_cache_bytes_and_cleans_owned_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, _files = _tiny_stereo_publisher(monkeypatch)
    bad = tmp_path / "bad"
    bad.write_bytes(b"wrong")
    monkeypatch.setattr(stereo, "hf_hub_download", lambda **_kwargs: str(bad))
    with pytest.raises(RuntimeError, match="download mismatch"):
        stereo.download_musicgen_stereo_assets(tmp_path / "published")
    assert not list(tmp_path.glob(".published.*.partial"))


def test_stereo_no_replace_collision_preserves_foreign_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, files = _tiny_stereo_publisher(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in files.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(stereo, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))
    root = tmp_path / "published"

    def collide(_source: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "foreign.txt").write_text("foreign", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(stereo, "_rename_noreplace", collide)
    with pytest.raises(FileExistsError):
        stereo.download_musicgen_stereo_assets(root)
    assert (root / "foreign.txt").read_text(encoding="utf-8") == "foreign"
    assert not list(tmp_path.glob(".published.*.partial"))


def test_stereo_initial_marker_failure_cleans_only_created_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, _files = _tiny_stereo_publisher(monkeypatch)
    original = Path.write_text

    def fail_marker(path: Path, *args, **kwargs):
        if path.name == stereo.PROVENANCE_FILE:
            path.write_bytes(b"partial")
            raise OSError("injected marker failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_marker)
    with pytest.raises(OSError, match="marker failure"):
        stereo.download_musicgen_stereo_assets(tmp_path / "published")
    assert not list(tmp_path.glob(".published.*.partial"))


def test_stereo_rejects_linked_ancestor_and_preserves_invalid_foreign_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, _files = _tiny_stereo_publisher(monkeypatch)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    linked = tmp_path / "linked"
    try:
        linked.symlink_to(foreign, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    with pytest.raises(RuntimeError, match="path is linked"):
        stereo.download_musicgen_stereo_assets(linked / "published")
    root = tmp_path / "invalid"
    root.mkdir()
    marker = root / "foreign.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        stereo.download_musicgen_stereo_assets(root)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_stereo_generic_router_uses_dedicated_exact_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arrietty.musicgen_stereo_assets as stereo

    calls = []
    monkeypatch.setattr(stereo, "missing_musicgen_stereo_assets", lambda root: calls.append(("missing", root)) or [])
    monkeypatch.setattr(stereo, "verify_musicgen_stereo_assets", lambda root: calls.append(("verify", root)))
    monkeypatch.setattr(stereo, "download_musicgen_stereo_assets", lambda root: calls.append(("download", root)) or {"variant": str(root)})
    root = tmp_path / "stereo"
    assert assets.missing_musicgen_snapshot(root, stereo.VARIANT) == []
    assets.verify_musicgen_snapshot(root, stereo.VARIANT)
    assert assets.download_musicgen_snapshot(root, stereo.VARIANT, stereo.REPO_ID) == {"variant": str(root)}
    assert calls == [("missing", root), ("verify", root), ("download", root)]


def test_stereo_substituted_staging_directory_is_preserved_as_foreign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, files = _tiny_stereo_publisher(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in files.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(stereo, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))
    displaced = tmp_path / "displaced"

    def substitute(source: Path, _destination: Path) -> None:
        source.rename(displaced)
        source.mkdir()
        (source / stereo.PROVENANCE_FILE).write_bytes((displaced / stereo.PROVENANCE_FILE).read_bytes())
        (source / "foreign.txt").write_text("preserve", encoding="utf-8")
        raise FileExistsError("injected replacement")

    monkeypatch.setattr(stereo, "_rename_noreplace", substitute)
    with pytest.raises(RuntimeError, match="Refusing to remove unowned"):
        stereo.download_musicgen_stereo_assets(tmp_path / "published")
    substituted = next(tmp_path.glob(".published.*.partial"))
    assert (substituted / "foreign.txt").read_text(encoding="utf-8") == "preserve"


def test_stereo_rejects_linked_provenance_and_alternate_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, files = _tiny_stereo_publisher(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in files.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(stereo, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))
    root = tmp_path / "published"
    stereo.download_musicgen_stereo_assets(root)
    marker = root / stereo.PROVENANCE_FILE
    marker_bytes = marker.read_bytes()
    marker.unlink()
    outside = tmp_path / "outside-provenance.json"
    outside.write_bytes(marker_bytes)
    try:
        marker.symlink_to(outside)
    except OSError:
        pytest.skip("file symlinks are unavailable")
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        stereo.verify_musicgen_stereo_assets(root)
    marker.unlink()
    marker.write_bytes(marker_bytes)
    (root / "pytorch_model.bin").write_bytes(b"foreign alternate")
    with pytest.raises(RuntimeError, match="pytorch_model.bin"):
        stereo.verify_musicgen_stereo_assets(root)


def test_stereo_valid_reuse_performs_no_download_and_corrupt_reuse_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stereo, files = _tiny_stereo_publisher(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in files.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(stereo, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))
    root = tmp_path / "published"
    expected = stereo.download_musicgen_stereo_assets(root)
    monkeypatch.setattr(stereo, "hf_hub_download", lambda **_kwargs: pytest.fail("valid reuse must not download"))
    assert stereo.download_musicgen_stereo_assets(root) == expected
    (root / "config.json").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        stereo.download_musicgen_stereo_assets(root)
    assert (root / "config.json").read_bytes() == b"corrupt"
