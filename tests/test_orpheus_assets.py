from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import pytest

from arrietty import orpheus_assets as assets


VARIANT = "orpheus-medium"
ROOT = Path(__file__).resolve().parents[1]


def _pin(monkeypatch: pytest.MonkeyPatch, payload: bytes = b"released-checkpoint") -> tuple[str, bytes]:
    filename = "model.pth"
    monkeypatch.setitem(
        assets.CHECKPOINTS,
        VARIANT,
        (filename, len(payload), hashlib.sha256(payload).hexdigest()),
    )
    return filename, payload


def _download(monkeypatch: pytest.MonkeyPatch, cache: Path) -> None:
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: str(cache))


def test_terms_evidence_matches_bundled_notice_and_licenses() -> None:
    vendor = ROOT / "vendor" / "Orpheus"
    expected = {
        "upstream_notice_sha256": "UPSTREAM_NOTICE.md",
        "tmidix_license_sha256": "LICENSE",
        "x_transformers_license_sha256": "LICENSE-x-transformers",
    }
    assert {
        key: hashlib.sha256((vendor / filename).read_bytes()).hexdigest()
        for key, filename in expected.items()
    } == assets.TERMS_EVIDENCE


def test_download_publishes_exact_checkpoint_and_strict_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename, payload = _pin(monkeypatch)
    cache = tmp_path / "cache" / filename
    cache.parent.mkdir()
    cache.write_bytes(payload)
    _download(monkeypatch, cache)

    result = assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    target = Path(result["variant_dir"])
    checkpoint = assets.verify_orpheus_checkpoint(tmp_path / "assets", VARIANT)
    assert checkpoint.read_bytes() == payload and not checkpoint.is_symlink()
    provenance = json.loads((target / assets.PROVENANCE_FILE).read_text())
    assert provenance == assets._expected_provenance(VARIANT, provenance["publication_nonce"])
    assert assets.missing_orpheus_checkpoints(tmp_path / "assets", VARIANT) == []
    assert not list(target.parent.glob(f".{VARIANT}.*.partial"))


def test_cache_symlink_is_copied_to_regular_published_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename, payload = _pin(monkeypatch)
    blob = tmp_path / "blob"
    blob.write_bytes(payload)
    cache = tmp_path / "cache"
    cache.symlink_to(blob)
    _download(monkeypatch, cache)
    checkpoint = Path(assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)["variant_dir"]) / filename
    assert checkpoint.read_bytes() == payload and not checkpoint.is_symlink()


@pytest.mark.parametrize("mutation", ["checkpoint", "provenance", "extra"])
def test_corrupt_or_foreign_existing_target_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    filename, payload = _pin(monkeypatch)
    target = tmp_path / "assets" / VARIANT
    target.mkdir(parents=True)
    (target / filename).write_bytes(payload if mutation != "checkpoint" else b"corrupt")
    nonce = "1" * 32
    provenance = assets._expected_provenance(VARIANT, nonce)
    if mutation == "provenance": provenance["revision"] = "foreign"
    (target / assets.PROVENANCE_FILE).write_text(json.dumps(provenance))
    if mutation == "extra": (target / "foreign.txt").write_text("keep")

    with pytest.raises(RuntimeError):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    assert target.exists()
    if mutation == "extra": assert (target / "foreign.txt").read_text() == "keep"


def test_concurrent_foreign_destination_is_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename, payload = _pin(monkeypatch)
    cache = tmp_path / "cache"
    cache.write_bytes(payload)
    _download(monkeypatch, cache)
    original = assets._rename_noreplace

    def collide(stage: Path, target: Path) -> None:
        target.mkdir()
        (target / "foreign.txt").write_text("keep")
        original(stage, target)

    monkeypatch.setattr(assets, "_rename_noreplace", collide)
    with pytest.raises((FileExistsError, OSError)):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    target = tmp_path / "assets" / VARIANT
    assert (target / "foreign.txt").read_text() == "keep"
    assert not list(target.parent.glob(f".{VARIANT}.*.partial"))


def test_copy_failure_cleans_only_owned_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename, payload = _pin(monkeypatch)
    cache = tmp_path / "cache"
    cache.write_bytes(payload)
    _download(monkeypatch, cache)
    monkeypatch.setattr(
        assets.shutil,
        "copyfileobj",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("copy failed")),
    )
    with pytest.raises(OSError, match="copy failed"):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    assert not (tmp_path / "assets" / VARIANT).exists()
    assert not list((tmp_path / "assets").glob(f".{VARIANT}.*.partial"))


def test_initial_marker_failure_removes_only_owned_empty_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin(monkeypatch)
    original = Path.write_text

    def fail_marker(path: Path, *args, **kwargs):
        if path.name == assets.PROVENANCE_FILE:
            raise OSError("marker failed")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_marker)
    with pytest.raises(OSError, match="marker failed"):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    assert not list((tmp_path / "assets").glob(f".{VARIANT}.*.partial"))


def test_replaced_stage_with_same_nonce_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename, payload = _pin(monkeypatch)
    cache = tmp_path / "cache"
    cache.write_bytes(payload)
    _download(monkeypatch, cache)
    original = assets._read_provenance
    replaced: list[Path] = []

    def replace_before_publish(marker: Path):
        data = original(marker)
        if data.get("format") == assets.PROVENANCE_FORMAT and not replaced:
            stage = marker.parent
            original_stage = stage.with_name(stage.name + ".original")
            stage.rename(original_stage)
            stage.mkdir()
            marker.write_text(json.dumps(data), encoding="utf-8")
            (stage / "foreign.txt").write_text("keep", encoding="utf-8")
            replaced.append(stage)
        return original(marker)

    monkeypatch.setattr(assets, "_read_provenance", replace_before_publish)
    with pytest.raises(RuntimeError, match="replaced before publication"):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    assert len(replaced) == 1 and (replaced[0] / "foreign.txt").read_text() == "keep"


def test_deleted_and_recreated_stage_is_preserved_even_if_inode_might_recur(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        pytest.skip("directory descriptors are unavailable on this platform")
    filename, payload = _pin(monkeypatch)
    cache = tmp_path / "cache"
    cache.write_bytes(payload)
    _download(monkeypatch, cache)
    original = assets._read_provenance
    replaced: list[Path] = []

    def replace_before_publish(marker: Path):
        data = original(marker)
        if data.get("format") == assets.PROVENANCE_FORMAT and not replaced:
            stage = marker.parent
            shutil.rmtree(stage)
            stage.mkdir()
            marker.write_text(json.dumps(data), encoding="utf-8")
            (stage / "foreign.txt").write_text("keep", encoding="utf-8")
            replaced.append(stage)
        return original(marker)

    monkeypatch.setattr(assets, "_read_provenance", replace_before_publish)
    with pytest.raises(RuntimeError, match="replaced before publication"):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    assert len(replaced) == 1 and (replaced[0] / "foreign.txt").read_text() == "keep"


def test_linked_provenance_is_rejected_without_touching_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename, payload = _pin(monkeypatch)
    target = tmp_path / "assets" / VARIANT
    target.mkdir(parents=True)
    (target / filename).write_bytes(payload)
    foreign = tmp_path / "foreign.json"
    foreign.write_text("{}", encoding="utf-8")
    (target / assets.PROVENANCE_FILE).symlink_to(foreign)
    with pytest.raises(RuntimeError, match="missing or linked"):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    assert foreign.read_text(encoding="utf-8") == "{}"


def test_cleanup_identity_error_preserves_active_failure_and_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename, payload = _pin(monkeypatch)
    cache = tmp_path / "cache"
    cache.write_bytes(payload)
    _download(monkeypatch, cache)
    monkeypatch.setattr(
        assets.shutil,
        "copyfileobj",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("copy failed")),
    )
    monkeypatch.setattr(assets, "_same_stage", lambda *_args: False)
    with pytest.raises(OSError, match="copy failed"):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    stages = list((tmp_path / "assets").glob(f".{VARIANT}.*.partial"))
    assert len(stages) == 1


def test_unknown_variant_and_linked_destination_fail_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def download(**_kwargs):
        nonlocal called
        called = True
        raise AssertionError

    monkeypatch.setattr(assets, "hf_hub_download", download)
    with pytest.raises(ValueError, match="Unknown Orpheus variant"):
        assets.download_orpheus_checkpoints(tmp_path, "unknown")
    destination = tmp_path / "assets" / VARIANT
    destination.parent.mkdir()
    destination.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(RuntimeError, match="linked"):
        assets.download_orpheus_checkpoints(tmp_path / "assets", VARIANT)
    assert not called
