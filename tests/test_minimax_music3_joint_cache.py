from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

import torch

from arrietty.training import minimax_music3


def _adapter(root: Path, name: str, payload: bytes) -> Path:
    component = root / name
    component.mkdir(parents=True)
    (component / "adapter_model.safetensors").write_bytes(payload)
    (component / "adapter_config.json").write_text('{"format_version": 1}\n', encoding="utf-8")
    return component


def _bundle(root: Path) -> None:
    (root / "adapter_bundle.json").write_text(
        json.dumps({"backend": "minimax_music3", "components": ["ar", "depth"]}) + "\n",
        encoding="utf-8",
    )


def test_joint_cache_loads_trained_depth_adapter(monkeypatch, tmp_path: Path) -> None:
    ar_path = _adapter(tmp_path, "ar", b"ar")
    depth_path = _adapter(tmp_path, "depth", b"depth")
    _bundle(tmp_path)
    language_model, decoder, tokenizer = object(), object(), object()
    loaded: list[tuple[object, Path]] = []
    monkeypatch.setattr(
        minimax_music3, "load_conditioner",
        lambda *_args, **_kwargs: (language_model, decoder, tokenizer),
    )
    monkeypatch.setattr(minimax_music3, "load_adapter", lambda model, path: loaded.append((model, path)))
    music3 = SimpleNamespace(ar_model="base", ar_adapter_path=ar_path)

    result = minimax_music3._load_cache_conditioner(music3, device=torch.device("cpu"), dtype=torch.float32)

    assert result == (language_model, decoder, tokenizer)
    assert loaded == [(decoder, depth_path)]


def test_conditioning_cache_signature_changes_with_either_adapter(tmp_path: Path) -> None:
    ar_path = _adapter(tmp_path, "ar", b"ar-v1")
    depth_path = _adapter(tmp_path, "depth", b"depth-v1")
    _bundle(tmp_path)
    original = minimax_music3._conditioning_adapter_signatures(ar_path)

    (ar_path / "adapter_model.safetensors").write_bytes(b"ar-v2")
    changed_ar = minimax_music3._conditioning_adapter_signatures(ar_path)
    (depth_path / "adapter_model.safetensors").write_bytes(b"depth-v2")
    changed_depth = minimax_music3._conditioning_adapter_signatures(ar_path)

    assert changed_ar["ar"] != original["ar"]
    assert changed_ar["depth"] == original["depth"]
    assert changed_depth["depth"] != changed_ar["depth"]


def test_unbundled_ar_does_not_load_an_unrelated_depth_sibling(monkeypatch, tmp_path: Path) -> None:
    ar_path = _adapter(tmp_path, "ar", b"ar")
    _adapter(tmp_path, "depth", b"unrelated")
    loaded: list[Path] = []
    monkeypatch.setattr(minimax_music3, "load_conditioner", lambda *_args, **_kwargs: (object(), object(), object()))
    monkeypatch.setattr(minimax_music3, "load_adapter", lambda _model, path: loaded.append(path))

    minimax_music3._load_cache_conditioner(
        SimpleNamespace(ar_model="base", ar_adapter_path=ar_path),
        device=torch.device("cpu"), dtype=torch.float32,
    )

    assert loaded == []


def test_local_ar_model_signature_tracks_consumed_assets(tmp_path: Path) -> None:
    model = tmp_path / "model"
    weight = model / "language_model" / "model.safetensors"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"base-v1")
    original = minimax_music3._ar_model_signature(str(model))

    weight.write_bytes(b"base-v2")

    assert minimax_music3._ar_model_signature(str(model)) != original
