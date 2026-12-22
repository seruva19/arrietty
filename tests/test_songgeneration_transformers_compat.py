from __future__ import annotations

import ast
from pathlib import Path
import sys

import torch


def test_songgeneration_vendor_has_no_obsolete_transformers_version_gate() -> None:
    source = Path("vendor/SongGeneration/codeclm/models/levo.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert not any(
        isinstance(node, ast.Assert) and "transformers" in ast.unparse(node.test)
        for node in ast.walk(tree)
    )


def test_songgeneration_vendor_uses_the_current_flash_attention_probe() -> None:
    """The vendored model uses the `is_flash_attn_2_available` probe.

    See vendor/SongGeneration/UPSTREAM_NOTICE.md for source and modifications.
    """
    source = Path("vendor/SongGeneration/codeclm/models/llama/modeling_llama.py").read_text(
        encoding="utf-8"
    )

    assert "is_flash_attn_2_available" in source
    assert "is_flash_attn_available" not in source.replace("is_flash_attn_2_available", "")


def test_sequence_summary_compat_restores_removed_transformers_api() -> None:
    from transformers import modeling_utils, pytorch_utils
    from arrietty.transformers_compat import install_sequence_summary_compat

    if hasattr(modeling_utils, "SequenceSummary"):
        delattr(modeling_utils, "SequenceSummary")
    for name in ("find_pruneable_heads_and_indices", "prune_conv1d_layer"):
        if hasattr(pytorch_utils, name):
            delattr(pytorch_utils, name)
    sys.modules.pop("transformers.utils.model_parallel_utils", None)
    sys.modules.pop("transformers.onnx", None)
    install_sequence_summary_compat()
    config = type("Config", (), {"n_embd": 4, "summary_type": "last"})()
    summary = modeling_utils.SequenceSummary(config)

    output = summary(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4))
    assert output.shape == (2, 4)
    assert output[0].tolist() == [8.0, 9.0, 10.0, 11.0]
    assert hasattr(pytorch_utils, "find_pruneable_heads_and_indices")
    assert hasattr(pytorch_utils, "prune_conv1d_layer")
    from transformers.utils.model_parallel_utils import assert_device_map, get_device_map

    device_map = get_device_map(5, [0, 1])
    assert_device_map(device_map, 5)
    from transformers.onnx import OnnxConfig, OnnxConfigWithPast, PatchingSpec
    from transformers.configuration_utils import PretrainedConfig
    from transformers.modeling_utils import PreTrainedModel

    assert OnnxConfig is not None
    assert OnnxConfigWithPast is not None
    assert PatchingSpec is not None
    assert PretrainedConfig().add_cross_attention is False
    assert hasattr(PreTrainedModel, "get_head_mask")
