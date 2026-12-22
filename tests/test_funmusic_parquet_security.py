from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch


def _module():
    path = Path(__file__).parents[1] / "vendor/FunMusic/tools/make_parquet_list.py"
    spec = importlib.util.spec_from_file_location("funmusic_make_parquet_list", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_funmusic_token_loader_accepts_extractor_numpy_arrays(tmp_path: Path) -> None:
    path = tmp_path / "utt2semantic_token.pt"
    expected = np.arange(24, dtype=np.int16).reshape(1, 24)
    torch.save({"fixture": expected}, path)
    loaded = _module().load_token_map(path)
    np.testing.assert_array_equal(loaded["fixture"], expected)
    acoustic = np.arange(48, dtype=np.int16).reshape(1, 2, 24)
    torch.save({"fixture": acoustic}, path)
    np.testing.assert_array_equal(_module().load_token_map(path)["fixture"], acoustic)


def test_funmusic_token_loader_rejects_pickle_reducer(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"

    class Payload:
        def __reduce__(self):
            return exec, (f"from pathlib import Path; Path({str(marker)!r}).write_text('executed')",)

    path = tmp_path / "utt2acoustic_token.pt"
    torch.save({"fixture": Payload()}, path)
    with pytest.raises((RuntimeError, pickle.UnpicklingError)):
        _module().load_token_map(path)
    assert not marker.exists()
