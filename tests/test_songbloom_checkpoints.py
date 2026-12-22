from __future__ import annotations

from pathlib import Path
import hashlib

import pytest

import arrietty.checkpoint_songbloom as songbloom_assets
from arrietty import checkpoints
from arrietty.checkpoint_catalog import (
    SONGBLOOM_MIRROR_REPO,
    SONGBLOOM_MIRROR_REVISION,
    SONGBLOOM_SHARED_FILES,
    SONGBLOOM_VARIANT_REPOS,
)
from arrietty.config import ConfigError
import arrietty.songbloom_pos_assets as pos_assets


@pytest.fixture(autouse=True)
def synthetic_pos_asset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    payload = b"synthetic SongBloom POS asset"
    path = tmp_path / "synthetic-pos.pickle"
    path.write_bytes(payload)
    monkeypatch.setattr(pos_assets, "_BUNDLED_POS", path)
    monkeypatch.setattr(pos_assets, "POS_MODEL_SIZE", len(payload))
    monkeypatch.setattr(pos_assets, "POS_MODEL_SHA256", hashlib.sha256(payload).hexdigest())


def _fake_download(calls: list[dict[str, object]]):
    def download(**kwargs):
        calls.append(kwargs)
        target = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test asset")
        return str(target)

    return download


def test_songbloom_240s_missing_model_files_never_start_a_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []
    variant_dir = tmp_path / "songbloom_full_240s"
    monkeypatch.setattr(songbloom_assets, "hf_hub_download", _fake_download(calls))

    with pytest.raises(ConfigError) as exc_info:
        checkpoints.download_required_checkpoints(
            tmp_path, "songbloom_full_240s", backend="songbloom",
        )

    message = str(exc_info.value)
    assert calls == []
    assert not variant_dir.exists()
    assert "no authoritative immutable source" in message
    assert "songbloom_full_240s.yaml" in message
    assert "songbloom_full_240s.pt" in message
    assert str(variant_dir) in message
    assert "songbloom_full_150s" in message
    assert "songbloom_full_240s" not in SONGBLOOM_VARIANT_REPOS


@pytest.mark.parametrize("model_variant", ["songbloom_full_150s", "songbloom_full_150s_dpo"])
def test_songbloom_150s_downloads_are_immutable(
    model_variant: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(songbloom_assets, "hf_hub_download", _fake_download(calls))

    checkpoints.download_required_checkpoints(tmp_path, model_variant, backend="songbloom")

    assert len(calls) == 2 + len(SONGBLOOM_SHARED_FILES)
    assert SONGBLOOM_MIRROR_REPO == "rsxdalv/SongBloom"
    assert SONGBLOOM_MIRROR_REVISION == "093351709a0efa263569cc4b679429d38f4508ec"
    assert all(call["repo_id"] == "rsxdalv/SongBloom" for call in calls)
    assert all(
        call["revision"] == "093351709a0efa263569cc4b679429d38f4508ec"
        for call in calls
    )


def test_songbloom_240s_manual_model_files_can_reuse_pinned_shared_assets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []
    model_variant = "songbloom_full_240s"
    variant_dir = tmp_path / model_variant
    variant_dir.mkdir()
    (variant_dir / f"{model_variant}.yaml").write_text("model: manual", encoding="utf-8")
    (variant_dir / f"{model_variant}.pt").write_bytes(b"manually provisioned")
    monkeypatch.setattr(songbloom_assets, "hf_hub_download", _fake_download(calls))

    result = checkpoints.download_required_checkpoints(
        tmp_path, model_variant, backend="songbloom",
    )

    assert set(result) == set(SONGBLOOM_SHARED_FILES)
    assert [call["filename"] for call in calls] == SONGBLOOM_SHARED_FILES
    assert all(call["repo_id"] == "rsxdalv/SongBloom" for call in calls)
    assert all(
        call["revision"] == "093351709a0efa263569cc4b679429d38f4508ec"
        for call in calls
    )
    assert checkpoints.missing_checkpoints(tmp_path, model_variant, backend="songbloom") == []
