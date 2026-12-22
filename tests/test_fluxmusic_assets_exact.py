from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import arrietty.fluxmusic_assets as assets
from arrietty.config import ConfigError


def _pin(data: bytes, *, role: str, filename: str) -> dict[str, object]:
    return {"repo": f"example/{role}", "revision": f"{role}-revision", "filename": filename,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "role": role}


def _fixture(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, bytes], dict[str, dict[str, object]]]:
    blobs = {
        "musicflow_s.pt": b"model", "audioldm2/vae/config.json": b"vae-config",
        "audioldm2/vae/diffusion_pytorch_model.safetensors": b"vae",
        "audioldm2/vocoder/config.json": b"voc-config",
        "audioldm2/vocoder/model.safetensors": b"vocoder",
        "t5-v1_1-xxl/config.json": b"t5-config", "t5-v1_1-xxl/pytorch_model.bin": b"t5",
        "t5-v1_1-xxl/spiece.model": b"spiece", "t5-v1_1-xxl/tokenizer_config.json": b"tc",
        "t5-v1_1-xxl/special_tokens_map.json": b"special",
        "clap/config.json": b"clap-config", "clap/pytorch_model.bin": b"clap-model",
        "clap/tokenizer_config.json": b"ctc", "clap/tokenizer.json": b"ct",
        "clap/vocab.json": b"vocab", "clap/merges.txt": b"merges", "clap/special_tokens_map.json": b"cspecial",
    }
    pins = {}
    for relative, data in blobs.items():
        role = "model" if relative.startswith("musicflow_") else "audioldm2" if relative.startswith("audioldm2/") else relative.split("/", 1)[0].split("-", 1)[0]
        filename = relative if role == "model" else relative.split("/", 1)[1]
        pins[relative] = _pin(data, role=role, filename=filename)
    monkeypatch.setattr(assets, "FILE_PINS", pins)
    monkeypatch.setattr(assets, "WEIGHTS", {"small": "musicflow_s.pt"})
    return blobs, pins


def _downloader(blobs: dict[str, bytes], pins: dict[str, dict[str, object]], *, corrupt: str | None = None):
    by_key = {(p["repo"], p["revision"], p["filename"]): (name, blobs[name]) for name, p in pins.items()}
    def fake(*, repo_id: str, revision: str, filename: str, local_dir: str):
        name, data = by_key[(repo_id, revision, filename)]
        target = Path(local_dir) / filename; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((b"X" * len(data)) if name == corrupt else data)
        return str(target)
    return fake


def test_exact_manifest_covers_released_variants_and_bounded_components() -> None:
    assert assets.WEIGHTS == {
        "small": "musicflow_s.pt", "base": "musicflow_b.pt",
        "large": "musicflow_l.pt", "giant_full": "musicflow_g_full.pt",
    }
    assert {p["role"] for p in assets.FILE_PINS.values()} == {"model", "audioldm2", "t5", "clap"}
    assert len([p for p in assets.FILE_PINS.values() if p["role"] == "clap"]) == 7
    assert assets.FILE_PINS["t5-v1_1-xxl/pytorch_model.bin"]["bytes"] == 44_541_587_809
    assert assets.FILE_PINS["t5-v1_1-xxl/pytorch_model.bin"]["sha256"] == "c8407a9ae21075667be98f84f4c93e8a7bfc772a352cd2e6998f5916f7181db8"


@pytest.mark.parametrize("operation", [assets.missing_fluxmusic_checkpoints, assets.download_fluxmusic_checkpoints])
def test_biggiant_rejected_before_filesystem_or_network(operation, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_: pytest.fail("download reached"))
    monkeypatch.setattr(assets, "_assert_unlinked_ancestors", lambda _: pytest.fail("filesystem reached"))
    root = tmp_path / "unavailable"
    with pytest.raises(ConfigError, match="biggiant is unavailable.*different Giant architecture"):
        operation(root, "biggiant")
    assert not root.exists()


@pytest.mark.parametrize("variant", ["small", "base", "large", "giant_full"])
def test_released_variant_closure_selects_only_its_checkpoint(variant: str) -> None:
    required = assets._required(variant)
    assert {name for name in required if name.startswith("musicflow_")} == {assets.WEIGHTS[variant]}
    assert "musicflow_g.pt" not in required


def test_download_verifies_complete_closure_before_atomic_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs, pins = _fixture(monkeypatch); root = tmp_path / "assets"
    monkeypatch.setattr(assets, "hf_hub_download", _downloader(blobs, pins))
    result = assets.download_fluxmusic_checkpoints(root, "small")
    assert set(result) == {"model", "audioldm2", "t5", "clap"}
    assert all((root / name).read_bytes() == data and not (root / name).is_symlink() for name, data in blobs.items())
    assert assets.missing_fluxmusic_checkpoints(root, "small") == []
    assert not list(tmp_path.glob(".assets.fluxmusic-*.partial"))


@pytest.mark.parametrize("relative", ["musicflow_s.pt", "audioldm2/vae/config.json", "audioldm2/vocoder/model.safetensors", "t5-v1_1-xxl/pytorch_model.bin", "clap/pytorch_model.bin"])
def test_corrupt_download_never_publishes_any_final_file(relative: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs, pins = _fixture(monkeypatch); root = tmp_path / "assets"
    monkeypatch.setattr(assets, "hf_hub_download", _downloader(blobs, pins, corrupt=relative))
    with pytest.raises(RuntimeError, match="size/sha256"):
        assets.download_fluxmusic_checkpoints(root, "small")
    assert not root.exists() or not any(path.is_file() for path in root.rglob("*"))
    assert not list(tmp_path.glob(".assets.fluxmusic-*.partial"))


def test_wrong_size_existing_file_is_reported_and_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs, _pins = _fixture(monkeypatch); root = tmp_path / "assets"; target = root / "musicflow_s.pt"
    target.parent.mkdir(); target.write_bytes(b"wrong-size"); before = target.read_bytes()
    assert "musicflow_s.pt" in assets.missing_fluxmusic_checkpoints(root, "small")
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        assets.download_fluxmusic_checkpoints(root, "small")
    assert target.read_bytes() == before


def test_same_size_wrong_digest_existing_file_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs, _pins = _fixture(monkeypatch); root = tmp_path / "assets"; target = root / "musicflow_s.pt"
    target.parent.mkdir(); target.write_bytes(b"X" * len(blobs["musicflow_s.pt"])); before = target.read_bytes()
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        assets.download_fluxmusic_checkpoints(root, "small")
    assert target.read_bytes() == before


def test_existing_valid_files_are_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs, pins = _fixture(monkeypatch); root = tmp_path / "assets"; existing = root / "musicflow_s.pt"
    existing.parent.mkdir(); existing.write_bytes(blobs["musicflow_s.pt"]); identity = existing.stat().st_ino
    monkeypatch.setattr(assets, "hf_hub_download", _downloader(blobs, pins))
    assets.download_fluxmusic_checkpoints(root, "small")
    assert existing.stat().st_ino == identity


def test_linked_root_or_ancestor_is_rejected_before_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs, pins = _fixture(monkeypatch); foreign = tmp_path / "foreign"; foreign.mkdir(); linked = tmp_path / "linked"
    try: linked.symlink_to(foreign, target_is_directory=True)
    except OSError: pytest.skip("platform cannot create directory symlinks")
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_: pytest.fail("download reached"))
    with pytest.raises(RuntimeError, match="link or reparse"):
        assets.download_fluxmusic_checkpoints(linked / "assets", "small")


def test_staging_failure_preserves_valid_existing_files_and_cleans_owned_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs, pins = _fixture(monkeypatch); root = tmp_path / "assets"; existing = root / "musicflow_s.pt"
    existing.parent.mkdir(); existing.write_bytes(blobs["musicflow_s.pt"])
    calls = 0; good = _downloader(blobs, pins)
    def fail_later(**kwargs):
        nonlocal calls; calls += 1
        if calls == 3: raise OSError("network stopped")
        return good(**kwargs)
    monkeypatch.setattr(assets, "hf_hub_download", fail_later)
    with pytest.raises(OSError, match="network stopped"):
        assets.download_fluxmusic_checkpoints(root, "small")
    assert existing.read_bytes() == blobs["musicflow_s.pt"]
    assert not list(tmp_path.glob(".assets.fluxmusic-*.partial"))
