"""Focused contracts for the vendored CLAP audio demos."""

from __future__ import annotations

import ast
import builtins
import os
from pathlib import Path

import pytest
import arrietty


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(arrietty.__file__).resolve().parent


def _packaged_or_source(packaged: Path, source: Path) -> Path:
    return packaged if packaged.is_file() else source


DEMOS = (
    _packaged_or_source(
        PACKAGE_ROOT / "_vendor/Mustango/audioldm/clap/training/infer_demo.py",
        ROOT / "vendor/Mustango/audioldm/clap/training/infer_demo.py",
    ),
    _packaged_or_source(
        PACKAGE_ROOT / "_vendor/MusicLDM/interface/src/clap/training/infer_demo.py",
        ROOT / "vendor/MusicLDM/interface/src/clap/training/infer_demo.py",
    ),
)


class _Waveform:
    def float(self):
        return self


class _Embedding:
    shape = (1, 4)

    def size(self):
        return self.shape

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self


class _Model:
    def __init__(self, calls):
        self.calls = calls

    def eval(self):
        self.calls.append("eval")

    def get_audio_embedding(self, batch):
        self.calls.append(("embedding", batch))
        return _Embedding()


def _load_infer_audio(path: Path, calls):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "infer_audio"
    )

    class _Cuda:
        @staticmethod
        def is_available():
            return False

    class _Torch:
        cuda = _Cuda()

        @staticmethod
        def from_numpy(value):
            calls.append(("from_numpy", value))
            return _Waveform()

    class _Librosa:
        @staticmethod
        def load(path, sr):
            calls.append(("load", path, sr))
            return "samples", sr

    def create_model(*args, **kwargs):
        calls.append(("create_model", args, kwargs))
        return _Model(calls), {"audio_cfg": {"sample_rate": 48000}}

    def float32_to_int16(value):
        calls.append(("float32_to_int16", value))
        return "int16"

    def int16_to_float32(value):
        calls.append(("int16_to_float32", value))
        return "float32"

    def get_audio_features(target, waveform, max_len, **kwargs):
        calls.append(("features", waveform, max_len, kwargs))
        target["waveform"] = waveform
        return target

    namespace = {
        "os": os,
        "torch": _Torch(),
        "librosa": _Librosa(),
        "create_model": create_model,
        "float32_to_int16": float32_to_int16,
        "int16_to_float32": int16_to_float32,
        "get_audio_features": get_audio_features,
        "PRETRAINED_PATH": "fixture-clap-checkpoint.pt",
        "WAVE_48k_PATH": "fixture-audio.wav",
    }
    loaded_names = {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    local_names = {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param))
    }
    missing_globals = loaded_names - local_names - namespace.keys() - set(dir(builtins))
    assert not missing_globals, f"unprovided infer_audio globals: {sorted(missing_globals)}"
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["infer_audio"], tree


@pytest.mark.parametrize("demo", DEMOS, ids=("mustango", "musicldm"))
def test_infer_audio_reaches_embedding_without_interactive_debugger(demo: Path) -> None:
    calls = []
    infer_audio, tree = _load_infer_audio(demo, calls)

    infer_audio()

    assert any(call[0] == "features" for call in calls if isinstance(call, tuple))
    assert any(call[0] == "embedding" for call in calls if isinstance(call, tuple))
    assert not any(
        isinstance(node, ast.Import) and any(alias.name == "ipdb" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert not any(
        isinstance(node, ast.Attribute) and node.attr == "set_trace" for node in ast.walk(tree)
    )
