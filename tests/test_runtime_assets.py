from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


def test_yue_downloads_only_missing_codec_weights(tmp_path: Path, monkeypatch) -> None:
    from arrietty import runtime_assets

    target = tmp_path / "inference" / "xcodec_mini_infer"
    source = target / "models" / "soundstream_hubert_new.py"
    source.parent.mkdir(parents=True)
    source.write_text("# bundled source", encoding="utf-8")
    calls = []
    monkeypatch.setattr(runtime_assets, "snapshot_download", lambda **kwargs: calls.append(kwargs))
    config = SimpleNamespace(trainer=SimpleNamespace(backend="yue", vendor_repo=tmp_path))
    runtime_assets.download_runtime_assets(config)
    assert calls[0]["allow_patterns"] == list(runtime_assets.YUE_XCODEC_WEIGHTS)
    assert calls[0]["revision"] == runtime_assets.YUE_XCODEC_REVISION
    for name in runtime_assets.YUE_XCODEC_WEIGHTS:
        weight = target / name
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"weights")
    calls.clear()
    assert runtime_assets.download_runtime_assets(config) == {}
    assert calls == []


def test_yue_missing_source_never_downloads_code(tmp_path: Path, monkeypatch) -> None:
    from arrietty import runtime_assets

    def refuse(**kwargs):
        raise AssertionError("must not download missing application code")

    monkeypatch.setattr(runtime_assets, "snapshot_download", refuse)
    config = SimpleNamespace(trainer=SimpleNamespace(backend="yue", vendor_repo=tmp_path))
    with pytest.raises(RuntimeError, match="codec source is missing"):
        runtime_assets.download_runtime_assets(config)


def test_shao_generation_downloads_superresolution(tmp_path: Path, monkeypatch) -> None:
    from arrietty import runtime_assets

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(runtime_assets, "snapshot_download", lambda **kwargs: calls.append(kwargs))
    config = SimpleNamespace(
        run_mode="generate",
        trainer=SimpleNamespace(
            backend="shao",
            sample_every_n_epochs=0,
            checkpoints_dir=tmp_path,
            model_variant="shao_v1",
        ),
    )

    downloaded = runtime_assets.download_runtime_assets(config)

    assert calls and calls[0]["allow_patterns"] == ["superresolution/**"]
    assert downloaded["superresolution"] == str(tmp_path / "shao" / "superresolution")
