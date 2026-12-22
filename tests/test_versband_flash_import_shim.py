from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

import pytest


def _require_no_flash_attention() -> None:
    if importlib.util.find_spec("flash_attn") is not None:
        pytest.skip("This regression exercises the no-flash-attn fallback")
    try:
        importlib.metadata.version("flash_attn")
    except importlib.metadata.PackageNotFoundError:
        return
    pytest.skip("An installed flash-attn distribution is outside the fallback case")


def test_flash_shim_has_discoverable_specs_and_context_cleanup(tmp_path: Path) -> None:
    _require_no_flash_attention()
    pytest.importorskip("scipy.signal")
    from arrietty.training.versband_runtime import source_context

    with pytest.raises(RuntimeError, match="context failure"):
        with source_context(tmp_path):
            package_spec = importlib.util.find_spec("flash_attn")
            padding_spec = importlib.util.find_spec("flash_attn.bert_padding")
            assert package_spec is not None
            assert package_spec.name == "flash_attn"
            assert package_spec.submodule_search_locations == []
            assert padding_spec is not None
            assert padding_spec.name == "flash_attn.bert_padding"
            package = importlib.import_module("flash_attn")
            padding = importlib.import_module("flash_attn.bert_padding")
            assert package.__spec__ is package_spec
            assert padding.__package__ == "flash_attn"
            assert not hasattr(package, "flash_attn_func")
            assert not hasattr(package, "__version__")
            with pytest.raises(RuntimeError, match="cannot execute optimized kernels"):
                package.flash_attn_varlen_func()
            with pytest.raises(RuntimeError, match="cannot execute optimized kernels"):
                padding.pad_input()
            raise RuntimeError("context failure")
    assert "flash_attn" not in sys.modules
    assert "flash_attn.bert_padding" not in sys.modules
    assert str(tmp_path.resolve()) not in sys.path
    assert importlib.util.find_spec("flash_attn") is None


def test_transformers_does_not_treat_flash_shim_as_installed(tmp_path: Path) -> None:
    _require_no_flash_attention()
    pytest.importorskip("scipy.signal")
    pytest.importorskip("transformers")
    from arrietty.training.versband_runtime import source_context

    with source_context(tmp_path):
        from transformers.utils.import_utils import _is_package_available

        # Probe the current module metadata rather than a cached prior result.
        if hasattr(_is_package_available, "cache_clear"):
            _is_package_available.cache_clear()
        available, _ = _is_package_available("flash_attn", return_version=True)
        assert available is False
        with pytest.raises(importlib.metadata.PackageNotFoundError):
            importlib.metadata.version("flash_attn")
        importlib.import_module("transformers.integrations.flash_attention")
    assert "flash_attn" not in sys.modules
    assert "flash_attn.bert_padding" not in sys.modules
