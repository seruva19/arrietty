from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from arrietty import audioldm2_assets


def _pin(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _tiny_spec(monkeypatch: pytest.MonkeyPatch) -> tuple[str, dict[str, bytes]]:
    variant = "audioldm2-test"
    payloads = {"README.md": b"license: cc-by-nc-sa-4.0\n", "model_index.json": b"{}\n"}
    monkeypatch.setattr(audioldm2_assets, "_COMPONENT_DIRS", ())
    monkeypatch.setattr(audioldm2_assets, "VARIANTS", {
        variant: {
            "repo_id": "owner/repo", "revision": "a" * 40,
            "terms": "cc-by-nc-sa-4.0", "use_safetensors": True,
            "files": {name: _pin(data) for name, data in payloads.items()},
        }
    })
    return variant, payloads


def test_audioldm2_download_is_exact_revision_bound_and_reusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    variant, payloads = _tiny_spec(monkeypatch)
    cache = tmp_path / "cache"
    calls: list[dict[str, str]] = []

    def download(**kwargs: str) -> str:
        calls.append(kwargs)
        path = cache / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(audioldm2_assets, "hf_hub_download", download)
    root = tmp_path / "published"
    result = audioldm2_assets.download_audioldm2_assets(root, variant)
    audioldm2_assets.verify_audioldm2_assets(root / variant, variant)
    assert result["repo_id"] == "owner/repo" and result["revision"] == "a" * 40
    assert calls == [
        {"repo_id": "owner/repo", "revision": "a" * 40, "filename": name, "repo_type": "model"}
        for name in payloads
    ]
    audioldm2_assets.download_audioldm2_assets(root, variant)
    assert len(calls) == 2


def test_audioldm2_bad_cache_bytes_never_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    variant, _ = _tiny_spec(monkeypatch)
    bad = tmp_path / "bad"
    bad.write_bytes(b"wrong")
    monkeypatch.setattr(audioldm2_assets, "hf_hub_download", lambda **_: str(bad))
    root = tmp_path / "published"
    with pytest.raises(RuntimeError, match="download mismatch"):
        audioldm2_assets.download_audioldm2_assets(root, variant)
    assert not (root / variant).exists()


def test_audioldm2_accepts_legitimate_huggingface_cache_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    variant, payloads = _tiny_spec(monkeypatch)
    blobs = tmp_path / "hub/blobs"
    snapshots = tmp_path / "hub/snapshots/revision"
    calls = 0

    def download(**kwargs: str) -> str:
        nonlocal calls
        calls += 1
        name = kwargs["filename"]
        blob = blobs / hashlib.sha256(name.encode()).hexdigest()
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(payloads[name])
        link = snapshots / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(blob)
        return str(link)

    monkeypatch.setattr(audioldm2_assets, "hf_hub_download", download)
    root = tmp_path / "published"
    audioldm2_assets.download_audioldm2_assets(root, variant)
    audioldm2_assets.verify_audioldm2_assets(root / variant, variant)
    assert calls == len(payloads)
    assert all(not path.is_symlink() for path in (root / variant).rglob("*"))


def test_audioldm2_foreign_target_and_linked_ancestor_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    variant, _ = _tiny_spec(monkeypatch)
    foreign = tmp_path / "foreign" / variant
    foreign.mkdir(parents=True)
    (foreign / "owner.txt").write_text("foreign", encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        audioldm2_assets.download_audioldm2_assets(tmp_path / "foreign", variant)
    assert (foreign / "owner.txt").read_text(encoding="utf-8") == "foreign"

    target = tmp_path / "real"
    target.mkdir()
    linked = tmp_path / "linked"
    try:
        linked.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    with pytest.raises(RuntimeError, match="linked|reparse"):
        audioldm2_assets.download_audioldm2_assets(linked, variant)


def test_audioldm2_inventory_has_three_exact_safetensors_variants() -> None:
    assert set(audioldm2_assets.VARIANTS) == {
        "audioldm2-full", "audioldm2-music-665k", "audioldm2-full-large-1150k",
    }
    for spec in audioldm2_assets.VARIANTS.values():
        assert len(spec["revision"]) == 40
        assert spec["terms"] == "cc-by-nc-sa-4.0"
        assert spec["use_safetensors"] is True
        files = spec["files"]
        assert "README.md" in files and "model_index.json" in files
        assert "language_model/model.safetensors" in files
        assert "text_encoder_2/model.safetensors" in files
        assert all(not name.endswith(".bin") for name in files)


def test_shared_audio_diffusion_dispatch_uses_exact_audioldm2_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty import audio_diffusion_assets

    calls: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        audio_diffusion_assets,
        "download_audioldm2_assets",
        lambda root, variant: calls.append((root, variant)) or {"variant": variant},
    )
    result = audio_diffusion_assets.download_audio_diffusion_checkpoints(tmp_path, "audioldm2-full")
    assert result == {"variant": "audioldm2-full"}
    assert calls == [(tmp_path, "audioldm2-full")]
