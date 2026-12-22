from __future__ import annotations

import json
from pathlib import Path

import arrietty.checkpoints as checkpoints


def _complete_snapshot(directory: Path, *, generation_assets: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"weights")
    if generation_assets:
        (directory / "generation_config.json").write_text("{}", encoding="utf-8")
        (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (directory / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_songgen_config_only_snapshots_are_incomplete(tmp_path: Path) -> None:
    for name in ("mixed_pro", "hubert_base_general_audio", "MERT-v1-330M"):
        directory = tmp_path / name
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "xcodec").mkdir()
    (tmp_path / "xcodec" / checkpoints.SONGGEN_XCODEC_FILE).write_bytes(b"codec")

    missing = checkpoints.missing_checkpoints(tmp_path, "mixed_pro", backend="songgen")

    assert "mixed_pro/model weights" in missing
    assert "hubert_base_general_audio/model weights" in missing
    assert "MERT-v1-330M/model weights" in missing


def test_songgen_missing_referenced_shard_is_incomplete(tmp_path: Path) -> None:
    base = tmp_path / "mixed_pro"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (base / "model-00001-of-00002.safetensors").write_bytes(b"keep-me")
    (base / "generation_config.json").write_text("{}", encoding="utf-8")
    (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    for name in ("hubert_base_general_audio", "MERT-v1-330M"):
        _complete_snapshot(tmp_path / name)
    (tmp_path / "xcodec").mkdir()
    (tmp_path / "xcodec" / checkpoints.SONGGEN_XCODEC_FILE).write_bytes(b"codec")

    assert checkpoints.missing_checkpoints(tmp_path, "mixed_pro", backend="songgen") == [
        "mixed_pro/model-00002-of-00002.safetensors"
    ]


def test_songgen_rejects_traversing_shard_reference(tmp_path: Path) -> None:
    base = tmp_path / "mixed_pro"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )

    missing = checkpoints.missing_checkpoints(tmp_path, "mixed_pro", backend="songgen")

    assert "mixed_pro/model.safetensors.index.json (invalid shard reference)" in missing


def test_songgen_zero_byte_single_and_sharded_weights_are_incomplete(tmp_path: Path) -> None:
    base = tmp_path / "mixed_pro"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"")
    assert "mixed_pro/model weights" in checkpoints.missing_checkpoints(
        tmp_path, "mixed_pro", backend="songgen"
    )

    (base / "model.safetensors").unlink()
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    (base / "model-00001-of-00001.safetensors").write_bytes(b"")
    assert "mixed_pro/model-00001-of-00001.safetensors" in checkpoints.missing_checkpoints(
        tmp_path, "mixed_pro", backend="songgen"
    )


def test_songgen_valid_safetensors_ignores_stale_bin_index(tmp_path: Path) -> None:
    base = tmp_path / "mixed_pro"
    _complete_snapshot(base, generation_assets=True)
    (base / "pytorch_model.bin.index.json").write_text("not json", encoding="utf-8")
    for name in ("hubert_base_general_audio", "MERT-v1-330M"):
        _complete_snapshot(tmp_path / name)
    (tmp_path / "xcodec").mkdir()
    (tmp_path / "xcodec" / checkpoints.SONGGEN_XCODEC_FILE).write_bytes(b"codec")

    assert checkpoints.missing_checkpoints(tmp_path, "mixed_pro", backend="songgen") == []


def test_songgen_variant_requires_generation_and_tokenizer_assets(tmp_path: Path) -> None:
    base = tmp_path / "mixed_pro"
    _complete_snapshot(base)
    for name in ("hubert_base_general_audio", "MERT-v1-330M"):
        _complete_snapshot(tmp_path / name)
    xcodec = tmp_path / "xcodec" / checkpoints.SONGGEN_XCODEC_FILE
    xcodec.parent.mkdir()
    xcodec.write_bytes(b"codec")

    missing = checkpoints.missing_checkpoints(tmp_path, "mixed_pro", backend="songgen")

    assert "mixed_pro/generation_config.json" in missing
    assert "mixed_pro/tokenizer_config.json" in missing
    assert "mixed_pro/tokenizer files" in missing


def test_songgen_downloader_retries_each_incomplete_snapshot_without_deleting_partials(
    tmp_path: Path, monkeypatch
) -> None:
    base = tmp_path / "mixed_pro"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    partial = base / "partial.download"
    partial.write_bytes(b"preserve")
    for name in ("hubert_base_general_audio", "MERT-v1-330M"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text("{}", encoding="utf-8")
    xcodec = tmp_path / "xcodec" / checkpoints.SONGGEN_XCODEC_FILE
    xcodec.parent.mkdir()
    xcodec.write_bytes(b"codec")
    calls: list[tuple[str, Path, str | None]] = []

    def snapshot_download(
        *, repo_id: str, repo_type: str, local_dir: str, revision: str | None = None
    ) -> None:
        directory = Path(local_dir)
        calls.append((repo_id, directory, revision))
        _complete_snapshot(directory, generation_assets=directory.name == "mixed_pro")

    monkeypatch.setattr(checkpoints, "snapshot_download", snapshot_download)
    result = checkpoints.download_required_checkpoints(tmp_path, "mixed_pro", backend="songgen")

    assert {name for name, _, _ in calls} == {
        checkpoints.SONGGEN_REPOS["mixed_pro"],
        checkpoints.SONGGEN_HUBERT_REPO,
        checkpoints.SONGGEN_MERT_REPO,
    }
    revisions = {name: revision for name, _, revision in calls}
    assert revisions[checkpoints.SONGGEN_MERT_REPO] == checkpoints.SONGGEN_MERT_REVISION
    assert revisions[checkpoints.SONGGEN_REPOS["mixed_pro"]] is None
    assert revisions[checkpoints.SONGGEN_HUBERT_REPO] is None
    assert set(result) == {"variant", "hubert_base_general_audio", "MERT-v1-330M"}
    assert partial.read_bytes() == b"preserve"
    assert checkpoints.missing_checkpoints(tmp_path, "mixed_pro", backend="songgen") == []
