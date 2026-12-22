from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import arrietty.vampnet_assets as assets


VARIANT = "vampnet-base"


def test_release_identity_is_exact_and_terms_evidence_is_separate() -> None:
    assert assets.REPO_ID == "hugggof/vampnet"
    assert assets.REVISION == "69e9c7dba72b54a45f93122ef91aa738d2e803ba"
    assert assets.PINS == {
        "codec.pth": (600_996_465, "3db3fa43ab5d160439ddb81fc540b5573ad5ae962230de3fc5b47d218845b855"),
        "coarse.pth": (1_332_182_321, "78e4ad4f8398e8ec3651bc5e5c6ea2995e1080b6226be186723ccf4320c9756c"),
        "c2f.pth": (1_101_898_865, "b10ea2d45459d34edb773cbacd71f40f7baa1f4e75ac8bcd93b022ac69f8fa63"),
        "README.md": (33, "f35ac7b30195da3b9b01d156fe7f0626e0ae4ac7f6d5757eb0b6ee3b8f31dcab"),
    }
    assert "README.md" not in assets.FILES


def _pins(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    payloads = {
        "codec.pth": b"codec",
        "coarse.pth": b"coarse",
        "c2f.pth": b"fine",
        "README.md": b"---\nlicense: cc-by-sa-4.0\n---\n",
    }
    monkeypatch.setattr(
        assets, "PINS",
        {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()},
    )
    return payloads


def _published(root: Path, payloads: dict[str, bytes], nonce: str = "1" * 32) -> Path:
    target = root / VARIANT
    target.mkdir(parents=True)
    for name, data in payloads.items():
        (target / name).write_bytes(data)
    (target / assets.PROVENANCE_FILE).write_text(
        json.dumps(assets._expected_provenance(nonce)), encoding="utf-8"
    )
    return target


def test_exact_publication_and_runtime_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payloads = _pins(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in payloads.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(assets, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))

    result = assets.download_vampnet_checkpoints(tmp_path / "models", VARIANT)
    target = Path(result["variant_dir"])
    assert set(path.name for path in target.iterdir()) == set(payloads) | {assets.PROVENANCE_FILE}
    verified = assets.verify_vampnet_assets(tmp_path / "models", VARIANT)
    assert set(verified) == set(assets.FILES)
    record = json.loads((target / assets.PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert record["repo_id"] == assets.REPO_ID
    assert record["revision"] == assets.REVISION
    assert record["terms_evidence"]["sha256"] == assets.PINS["README.md"][1]


@pytest.mark.parametrize("name", ["codec.pth", "coarse.pth", "c2f.pth", "README.md"])
def test_same_size_tamper_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    payloads = _pins(monkeypatch)
    target = _published(tmp_path, payloads)
    data = bytearray((target / name).read_bytes())
    data[0] ^= 1
    (target / name).write_bytes(data)
    with pytest.raises(RuntimeError, match="pinned identity"):
        assets.verify_vampnet_assets(tmp_path, VARIANT)


def test_partial_extra_and_self_signed_roots_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = _pins(monkeypatch)
    target = _published(tmp_path, payloads)
    (target / "extra.py").write_text("pass\n", encoding="utf-8")
    assert assets.missing_vampnet_checkpoints(tmp_path, VARIANT)
    (target / "extra.py").unlink()
    record = json.loads((target / assets.PROVENANCE_FILE).read_text(encoding="utf-8"))
    record["revision"] = "0" * 40
    (target / assets.PROVENANCE_FILE).write_text(json.dumps(record), encoding="utf-8")
    assert assets.missing_vampnet_checkpoints(tmp_path, VARIANT)


def test_linked_asset_and_linked_ancestor_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = _pins(monkeypatch)
    target = _published(tmp_path / "direct", payloads)
    foreign = tmp_path / "foreign"
    foreign.write_bytes(payloads["codec.pth"])
    (target / "codec.pth").unlink()
    try:
        (target / "codec.pth").symlink_to(foreign)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(RuntimeError, match="pinned identity"):
        assets.verify_vampnet_assets(tmp_path / "direct", VARIANT)

    real = tmp_path / "real"
    _published(real, payloads)
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(RuntimeError, match="linked"):
        assets.verify_vampnet_assets(linked, VARIANT)


def test_cache_tamper_is_rejected_without_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = _pins(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in payloads.items():
        (cache / name).write_bytes(data)
    (cache / "coarse.pth").write_bytes(b"x" * len(payloads["coarse.pth"]))
    monkeypatch.setattr(assets, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))
    with pytest.raises(RuntimeError, match="download mismatch"):
        assets.download_vampnet_checkpoints(tmp_path / "models", VARIANT)
    assert not (tmp_path / "models" / VARIANT).exists()


def test_cancellation_removes_only_owned_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = _pins(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in payloads.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(assets, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))
    calls = 0

    def cancelled() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 3

    with pytest.raises(RuntimeError, match="cancelled"):
        assets.download_vampnet_checkpoints(
            tmp_path / "models", VARIANT, cancel_requested=cancelled,
        )
    parent = tmp_path / "models"
    assert not (parent / VARIANT).exists()
    assert not list(parent.glob(".*.partial"))


def test_existing_foreign_root_is_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pins(monkeypatch)
    target = tmp_path / VARIANT
    target.mkdir()
    foreign = target / "foreign.txt"
    foreign.write_text("owned elsewhere", encoding="utf-8")
    with pytest.raises(RuntimeError):
        assets.download_vampnet_checkpoints(tmp_path, VARIANT)
    assert foreign.read_text(encoding="utf-8") == "owned elsewhere"


def test_concurrent_exact_winner_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = _pins(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, data in payloads.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(assets, "hf_hub_download", lambda **kwargs: str(cache / kwargs["filename"]))

    def win(_stage: Path, target: Path) -> None:
        _published(target.parent, payloads, nonce="2" * 32)
        raise FileExistsError(target)

    monkeypatch.setattr(assets, "_rename_noreplace", win)
    result = assets.download_vampnet_checkpoints(tmp_path / "models", VARIANT)
    assert Path(result["variant_dir"]).is_dir()
    assert assets.verify_vampnet_assets(tmp_path / "models", VARIANT)
    assert not list((tmp_path / "models").glob(".*.partial"))


def test_training_base_directory_uses_exact_runtime_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arrietty.training.vampnet as runtime

    class Trainer:
        checkpoints_dir = tmp_path
        model_variant = VARIANT

    class Config:
        trainer = Trainer()

    called: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        runtime, "verify_vampnet_assets",
        lambda root, variant: called.append((root, variant)) or {},
    )
    assert runtime._base_dir(Config()) == tmp_path / VARIANT
    assert called == [(tmp_path, VARIANT)]


def test_stage_replacement_with_copied_nonce_is_rejected(tmp_path: Path) -> None:
    stage = tmp_path / "stage"; stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    handle = assets._open_stage_handle(stage)
    replacement = tmp_path / "replacement"; replacement.mkdir()
    (replacement / assets.PROVENANCE_FILE).write_text(
        json.dumps({"publication_nonce": "1" * 32, "state": "staging"}), encoding="utf-8",
    )
    stage.rename(tmp_path / "original")
    replacement.rename(stage)
    try:
        with pytest.raises(RuntimeError, match="replaced"):
            assets._open_stage_file(stage, "codec.pth", identity, handle, exclusive=True)
    finally:
        if handle is not None:
            assets.os.close(handle)


def test_nofollow_stage_write_rejects_linked_output(tmp_path: Path) -> None:
    stage = tmp_path / "stage"; stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    handle = assets._open_stage_handle(stage)
    foreign = tmp_path / "foreign"; foreign.write_bytes(b"foreign")
    try:
        (stage / "codec.pth").symlink_to(foreign)
    except OSError:
        if handle is not None:
            assets.os.close(handle)
        pytest.skip("symlinks unavailable")
    try:
        with pytest.raises(OSError):
            assets._open_stage_file(stage, "codec.pth", identity, handle, exclusive=False)
    finally:
        if handle is not None:
            assets.os.close(handle)
    assert foreign.read_bytes() == b"foreign"


def test_stage_overwrite_checks_opened_identity_before_truncating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = tmp_path / "stage"; stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    target = stage / assets.PROVENANCE_FILE
    target.write_bytes(b"owned provenance")
    foreign = tmp_path / "foreign"; foreign.write_bytes(b"foreign")
    original_open = assets.os.open
    opened: list[int] = []

    def raced_open(path, flags, mode=0o777):
        # Simulate a link followed during open and removed before the path
        # check. Only a descriptor/path identity comparison detects this.
        descriptor = original_open(foreign, flags, mode)
        opened.append(descriptor)
        return descriptor

    monkeypatch.delattr(assets.os, "O_NOFOLLOW", raising=False)
    monkeypatch.setattr(assets.os, "open", raced_open)
    with pytest.raises(OSError, match="linked or was replaced"):
        assets._open_stage_file(stage, target.name, identity, None, exclusive=False)
    assert foreign.read_bytes() == b"foreign"
    assert target.read_bytes() == b"owned provenance"
    with pytest.raises(OSError):
        assets.os.fstat(opened[0])


def test_stage_overwrite_does_not_create_missing_target(tmp_path: Path) -> None:
    stage = tmp_path / "stage"; stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    with pytest.raises(FileNotFoundError):
        assets._open_stage_file(stage, "missing", identity, None, exclusive=False)
    assert list(stage.iterdir()) == []


def test_stage_overwrite_rejects_hardlinked_output(tmp_path: Path) -> None:
    stage = tmp_path / "stage"; stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    foreign = tmp_path / "foreign"; foreign.write_bytes(b"foreign")
    target = stage / assets.PROVENANCE_FILE
    target.hardlink_to(foreign)
    with pytest.raises(OSError, match="linked or was replaced"):
        assets._open_stage_file(stage, target.name, identity, None, exclusive=False)
    assert foreign.read_bytes() == b"foreign"
