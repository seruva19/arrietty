from __future__ import annotations

"""Stable imports for Transformers APIs used by Arrietty trainers."""

import importlib
import sys
from types import ModuleType

import torch
from torch import nn

try:
    from transformers.optimization import Adafactor, get_scheduler
except ImportError:  # Compatibility with older Transformers releases.
    from transformers import Adafactor, get_scheduler


def install_sequence_summary_compat() -> None:
    """Restore the small legacy helper imported by SongGeneration's vendored GPT-2."""
    from transformers import modeling_utils
    from transformers.configuration_utils import PretrainedConfig

    if not hasattr(PretrainedConfig, "add_cross_attention"):
        PretrainedConfig.add_cross_attention = False

    if hasattr(modeling_utils, "SequenceSummary"):
        _install_head_mask_compat()
        _install_pruning_compat()
        _install_model_parallel_compat()
        _install_onnx_compat()
        return

    class SequenceSummary(nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            summary_type = getattr(config, "summary_type", "last")
            if summary_type == "attn":
                raise NotImplementedError("Legacy SequenceSummary attention pooling is unsupported.")
            self.summary_type = summary_type
            hidden_size = getattr(config, "hidden_size", getattr(config, "n_embd", 0))
            num_labels = getattr(config, "num_labels", 0)
            use_proj = getattr(config, "summary_use_proj", False)
            project_to_labels = getattr(config, "summary_proj_to_labels", True)
            output_size = num_labels if project_to_labels and num_labels > 0 else hidden_size
            self.summary = nn.Linear(hidden_size, output_size) if use_proj else nn.Identity()
            activation = getattr(config, "summary_activation", None)
            if activation:
                from transformers.activations import get_activation

                self.activation = get_activation(activation)
            else:
                self.activation = nn.Identity()
            self.first_dropout = nn.Dropout(getattr(config, "summary_first_dropout", 0.0))
            self.last_dropout = nn.Dropout(getattr(config, "summary_last_dropout", 0.0))

        def forward(self, hidden_states, cls_index=None):
            if self.summary_type == "last":
                output = hidden_states[..., -1, :]
            elif self.summary_type == "first":
                output = hidden_states[..., 0, :]
            elif self.summary_type == "mean":
                output = hidden_states.mean(dim=-2)
            elif self.summary_type == "cls_index":
                if cls_index is None:
                    cls_index = torch.full_like(hidden_states[..., :1, :], hidden_states.shape[-2] - 1, dtype=torch.long)
                else:
                    cls_index = cls_index.unsqueeze(-1).unsqueeze(-1).expand(*cls_index.shape, 1, hidden_states.shape[-1])
                output = hidden_states.gather(-2, cls_index).squeeze(-2)
            else:
                raise ValueError(f"Unsupported legacy summary_type: {self.summary_type}")
            return self.last_dropout(self.activation(self.summary(self.first_dropout(output))))

    modeling_utils.SequenceSummary = SequenceSummary
    _install_head_mask_compat()
    _install_pruning_compat()
    _install_model_parallel_compat()
    _install_onnx_compat()


def _install_head_mask_compat() -> None:
    """Restore head-mask helpers used by SongGeneration's vendored GPT-2 decoder."""
    from transformers.modeling_utils import PreTrainedModel

    if not hasattr(PreTrainedModel, "_convert_head_mask_to_5d"):
        def _convert_head_mask_to_5d(self, head_mask, num_hidden_layers):
            if head_mask.dim() == 1:
                head_mask = head_mask[None, None, :, None, None].expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask[:, None, :, None, None]
            if head_mask.dim() != 5:
                raise ValueError(f"head_mask must have dimension 1, 2, or 5; got {head_mask.dim()}")
            return head_mask.to(dtype=self.dtype)

        PreTrainedModel._convert_head_mask_to_5d = _convert_head_mask_to_5d

    if not hasattr(PreTrainedModel, "get_head_mask"):
        def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * num_hidden_layers
            converted = self._convert_head_mask_to_5d(head_mask, num_hidden_layers)
            if is_attention_chunked:
                converted = converted.unsqueeze(-1)
            return converted

        PreTrainedModel.get_head_mask = get_head_mask


def _install_pruning_compat() -> None:
    from transformers import pytorch_utils

    if not hasattr(pytorch_utils, "find_pruneable_heads_and_indices"):
        def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
            mask = torch.ones(n_heads, head_size)
            heads = set(heads) - already_pruned_heads
            for head in heads:
                shifted = head - sum(1 for pruned in already_pruned_heads if pruned < head)
                mask[shifted] = 0
            mask = mask.view(-1).contiguous().eq(1)
            index = torch.arange(len(mask))[mask].long()
            return heads, index

        pytorch_utils.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices

    if not hasattr(pytorch_utils, "prune_conv1d_layer"):
        def prune_conv1d_layer(layer, index, dim=1):
            index = index.to(layer.weight.device)
            weight = layer.weight.index_select(dim, index).clone().detach()
            bias = layer.bias.clone().detach() if dim == 0 else layer.bias[index].clone().detach()
            size = list(layer.weight.size())
            size[dim] = len(index)
            replacement = pytorch_utils.Conv1D(size[1], size[0]).to(layer.weight.device)
            replacement.weight.requires_grad_(False)
            replacement.weight.copy_(weight)
            replacement.weight.requires_grad_(True)
            replacement.bias.requires_grad_(False)
            replacement.bias.copy_(bias)
            replacement.bias.requires_grad_(True)
            return replacement

        pytorch_utils.prune_conv1d_layer = prune_conv1d_layer


def _install_model_parallel_compat() -> None:
    module_name = "transformers.utils.model_parallel_utils"
    if module_name in sys.modules:
        return
    compat = ModuleType(module_name)

    def get_device_map(n_layers, devices):
        devices = list(devices)
        if not devices:
            return {}
        layers_per_device = (n_layers + len(devices) - 1) // len(devices)
        return {
            device: list(range(index * layers_per_device, min((index + 1) * layers_per_device, n_layers)))
            for index, device in enumerate(devices)
        }

    def assert_device_map(device_map, num_blocks):
        blocks = [block for values in device_map.values() for block in values]
        duplicates = sorted({block for block in blocks if blocks.count(block) > 1})
        missing = sorted(set(range(num_blocks)) - set(blocks))
        extra = sorted(set(blocks) - set(range(num_blocks)))
        if duplicates or missing or extra:
            raise ValueError(
                f"Invalid device map; duplicates={duplicates}, missing={missing}, extra={extra}"
            )

    compat.get_device_map = get_device_map
    compat.assert_device_map = assert_device_map
    sys.modules[module_name] = compat


def _install_onnx_compat() -> None:
    module_name = "transformers.onnx"
    if module_name in sys.modules:
        return
    try:
        importlib.import_module(module_name)
        return
    except ImportError:
        pass
    compat = ModuleType(module_name)

    class PatchingSpec:
        def __init__(self, *args, **kwargs) -> None:
            self.args = args
            self.kwargs = kwargs

    class OnnxConfig:
        def __init__(self, config, task="default", patching_specs=None, use_past=False) -> None:
            self._config = config
            self.task = task
            self.patching_specs = patching_specs or []
            self.use_past = use_past

        def generate_dummy_inputs(self, *args, **kwargs):
            raise NotImplementedError("ONNX export is not used by the SongGeneration runtime.")

    class OnnxConfigWithPast(OnnxConfig):

        @staticmethod
        def fill_with_past_key_values_(inputs_or_outputs, direction="inputs", inverted_values_shape=False):
            return inputs_or_outputs

    compat.PatchingSpec = PatchingSpec
    compat.OnnxConfig = OnnxConfig
    compat.OnnxConfigWithPast = OnnxConfigWithPast
    sys.modules[module_name] = compat


def install_wav2vec2_conformer_compat() -> None:
    """Ensure Wav2Vec2ConformerEncoder works with EasyDict configs and Transformers 5 hidden_states."""
    try:
        from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
            Wav2Vec2ConformerEncoder,
        )
    except ImportError:
        return
    orig_init = Wav2Vec2ConformerEncoder.__init__
    if not getattr(orig_init, "_arrietty_attn_compat", False):
        def compatible_init(self, cfg, *args, **kwargs):
            if not hasattr(cfg, "_attn_implementation"):
                setattr(cfg, "_attn_implementation", "eager")
            return orig_init(self, cfg, *args, **kwargs)
        compatible_init._arrietty_attn_compat = True
        Wav2Vec2ConformerEncoder.__init__ = compatible_init

    orig_forward = Wav2Vec2ConformerEncoder.forward
    if not getattr(orig_forward, "_arrietty_hidden_states_compat", False):
        def compatible_conformer_forward(self, *args, **kwargs):
            want_hidden = bool(kwargs.get("output_hidden_states", False))
            captured: list[torch.Tensor] = []
            handles = []
            if want_hidden and hasattr(self, "layers"):
                def _capture(_mod, _inp, output):
                    tensor = output[0] if isinstance(output, tuple) else output
                    captured.append(tensor)
                for layer in self.layers:
                    handles.append(layer.register_forward_hook(_capture))
            try:
                out = orig_forward(self, *args, **kwargs)
            finally:
                for h in handles:
                    h.remove()
            if want_hidden and hasattr(out, "__getitem__"):
                try:
                    has_hs = out["hidden_states"] is not None
                except KeyError:
                    has_hs = False
                if not has_hs and captured:
                    first_inp = args[0] if args else kwargs.get("hidden_states")
                    states = (first_inp, *captured) if first_inp is not None else tuple(captured)
                    out["hidden_states"] = states
            return out

        compatible_conformer_forward._arrietty_hidden_states_compat = True
        Wav2Vec2ConformerEncoder.forward = compatible_conformer_forward


def install_songgeneration_llama_compat() -> None:
    """Preserve the vendor LlamaConfig's pre-Transformers-5 RoPE default."""
    from codeclm.models.llama.configuration_llama import LlamaConfig

    original = LlamaConfig.__init__
    if not getattr(original, "_arrietty_rope_compat", False):
        def compatible_init(self, *args, **kwargs):
            rope_scaling = kwargs.get("rope_scaling")
            original(self, *args, **kwargs)
            if rope_scaling is None:
                self.rope_scaling = None

        compatible_init._arrietty_rope_compat = True
        LlamaConfig.__init__ = compatible_init

    install_wav2vec2_conformer_compat()


__all__ = [
    "Adafactor",
    "get_scheduler",
    "install_sequence_summary_compat",
    "install_songgeneration_llama_compat",
    "install_wav2vec2_conformer_compat",
]
