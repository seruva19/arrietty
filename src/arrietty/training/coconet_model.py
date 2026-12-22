"""Coconet in PyTorch, following Magenta's released architecture and configuration.

The installed :mod:`arrietty.coconet_port` module converts the TensorFlow checkpoint
to the runtime's PyTorch files.

The model is a stack of 2D convolutions over a `(time, pitch)` image with one channel
per voice. It predicts a distribution over **pitch** for every `(time, voice)` slot,
which is what makes it a counterpoint model rather than a general pianoroll one: each
voice sings exactly one note at a time.

Three translation details define checkpoint compatibility:

* **TensorFlow's `SAME` padding is asymmetric for even kernels.** A 3x3 kernel pads
  one row and column on each side; the two 2x2 layers pad nothing before and one after.
  This keeps the output width equal to the 46-pitch checkpoint contract.
* **The mask channel means "known", not "unknown"**. The checkpoint was
  configured with `mask_indicates_context: true`. The flip happens once in `forward`,
  so callers pass the public mask representation directly.
* **Batch norm's `variance_epsilon: 1e-07`** is retained from the checkpoint contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# The released 64-layer, 128-filter checkpoint.
NUM_LAYERS = 64
NUM_FILTERS = 128
NUM_INSTRUMENTS = 4
NUM_PITCHES = 46
MIN_PITCH = 36
MAX_PITCH = 81
CROP_PIECE_LEN = 64
# Sixteenth notes at the released quantization level.
QUANTIZATION_LEVEL = 0.125
BATCH_NORM_EPSILON = 1e-07
# Upstream's `residual_period`.
RESIDUAL_PERIOD = 2


def straight_layers(
    num_layers: int = NUM_LAYERS,
    num_filters: int = NUM_FILTERS,
    input_depth: int = 2 * NUM_INSTRUMENTS,
    output_depth: int = NUM_INSTRUMENTS,
) -> list[tuple[int, int, int, int]]:
    """Upstream's `Straight` architecture: 3x3 entry, 3x3 body, then two 2x2 layers."""
    layers = [(3, 3, input_depth, num_filters)]
    layers += [(3, 3, num_filters, num_filters)] * (num_layers - 3)
    layers.append((2, 2, num_filters, num_filters))
    layers.append((2, 2, num_filters, output_depth))
    return layers


_CONV_BLOCK_CLASS = None


def _build_block(kernel: int, fan_in: int, fan_out: int):
    import torch.nn as nn

    global _CONV_BLOCK_CLASS
    if _CONV_BLOCK_CLASS is None:
        class ConvBlock(nn.Module):
            def __init__(self, kernel_size: int, in_channels: int, out_channels: int):
                super().__init__()
                self.kernel_size = kernel_size
                # Padding is applied by hand because TensorFlow's SAME is asymmetric
                # for even kernels and `nn.Conv2d` cannot express that.
                self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=0, bias=False)
                self.norm = nn.BatchNorm2d(out_channels, eps=BATCH_NORM_EPSILON, momentum=0.01)

            def forward(self, features):
                import torch.nn.functional as functional

                features = functional.pad(features, same_padding(self.kernel_size))
                return self.norm(self.conv(features))

        _CONV_BLOCK_CLASS = ConvBlock
    return _CONV_BLOCK_CLASS(kernel, fan_in, fan_out)


def same_padding(kernel: int) -> tuple[int, int, int, int]:
    """TensorFlow's `SAME` for stride 1, as (left, right, top, bottom).

    Total padding is `kernel - 1`, split with the smaller half first. For an odd kernel
    that is symmetric; for an even one the extra row and column go after.
    """
    total = kernel - 1
    before = total // 2
    after = total - before
    return (before, after, before, after)


class Coconet:
    """The ported network. Instantiated through `load`, never constructed empty."""

    def __init__(self, module: Any, settings: dict[str, Any]) -> None:
        self.module = module
        self.settings = settings

    @classmethod
    def load(cls, directory: Path, *, device: Any = "cpu") -> "Coconet":
        import torch.nn as nn
        from safetensors.torch import load_file

        settings_path = directory / "config.json"
        if not settings_path.is_file():
            raise FileNotFoundError(
                f"Coconet needs a ported checkpoint at {directory}. Convert one with "
                f"python -m arrietty.coconet_port; the runtime cannot read the TensorFlow "
                f"original."
            )
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        specification = straight_layers(
            settings["num_layers"], settings["num_filters"],
            input_depth=2 * settings["num_instruments"],
            output_depth=settings["num_instruments"],
        )
        module = nn.Module()
        module.layers = nn.ModuleList(
            _build_block(kernel, fan_in, fan_out)
            for kernel, _kw, fan_in, fan_out in specification
        )
        module.kernels = [kernel for kernel, _kw, _i, _o in specification]

        state = load_file(str(directory / "model.safetensors"))
        missing, unexpected = module.load_state_dict(state, strict=False)
        # Both directions, as in the exporter: a partial fill would run and be wrong.
        real_missing = [name for name in missing if "num_batches_tracked" not in name]
        if real_missing or unexpected:
            raise ValueError(
                f"the ported Coconet weights do not fit this module: "
                f"{len(real_missing)} missing, {len(unexpected)} unexpected"
            )
        module.eval().to(device)
        return cls(module, settings)

    def parameters(self):
        return self.module.parameters()

    def to(self, device: Any) -> "Coconet":
        self.module.to(device)
        return self

    def __call__(self, pianorolls: Any, masks: Any) -> Any:
        return self.forward(pianorolls, masks)

    def forward(self, pianorolls: Any, masks: Any) -> Any:
        """`(B, I, T, P)` pianorolls and masks -> `(B, I, T, P)` logits over pitch.

        `masks` is 1 where a value is UNKNOWN, matching upstream's inputs; the flip to
        "known" happens here, once, so callers never have to remember it.
        """
        import torch
        import torch.nn.functional as functional

        known = pianorolls * (1.0 - masks)
        context = 1.0 - masks
        features = torch.cat([known, context], dim=1)

        saved = None
        layers = self.module.layers
        last = len(layers) - 1
        for position, block in enumerate(layers):
            if position % RESIDUAL_PERIOD == 1:
                saved = features
            features = block(features)
            if (
                saved is not None
                and position % RESIDUAL_PERIOD == 0
                and position not in (0, last)
                and saved.shape[1] == features.shape[1]
            ):
                features = features + saved
            if position != last:
                features = functional.relu(features)
        return features


def masked_nll(logits: Any, pianorolls: Any, masks: Any, *, rescale: bool = True) -> Any:
    """Upstream's `loss_total`, which is not the obvious thing.

    It sums the negative log-likelihood over **every** slot, masked and unmasked, then
    rescales each example by `T * I / masked_slots`. It does not restrict the sum to the
    masked slots - that is `loss_mask`, which upstream computes but only optimises when
    `optimize_mask_only` is set, and the released config does not set it.
    """
    import torch.nn.functional as functional

    # The distribution is over PITCH, so log_softmax runs along that axis.
    log_probabilities = functional.log_softmax(logits, dim=-1)
    unreduced = -(log_probabilities * pianorolls)

    batch, instruments, steps, _pitches = pianorolls.shape
    slots = float(steps * instruments)
    if rescale:
        # The mask is constant across pitch, so counting it on one pitch slice gives
        # the number of (time, voice) slots that are unknown.
        masked_slots = masks[:, :, :, 0].sum(dim=(1, 2)).clamp(min=1.0)
        unreduced = unreduced * (slots / masked_slots).view(batch, 1, 1, 1)
    return unreduced.sum() / (batch * slots)
