"""Optional approximate audio-to-token bridge for HeartLib.

The default ``official_encoder`` path uses the released HeartCodec encoder. When
``heartlib.token_source=bridge_experimental`` is selected, this module maps public MuQ-large
features at 25 Hz into the frozen HeartCodec RVQ space: 512 dimensions at 12.5 Hz with
8 codebooks of 8192 entries from ``flow_matching.vq_embed``. The resulting HeartLib-native
tokens approximate rather than reproduce the official encoder's targets. This optional path
requires a separately supplied compatible bridge checkpoint.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from arrietty.config import ConfigError

MUQ_REPO = "OpenMuQ/MuQ-large-msd-iter"
MUQ_SAMPLE_RATE = 24000


class Bridge(nn.Module):
    """MuQ-1024 @ 25 Hz -> 512 @ 12.5 Hz. Layout must stay state_dict-compatible with the
    compatible bridge checkpoints (inp/enc/out/onorm)."""

    def __init__(self, in_dim: int = 1024, dim: int = 512, layers: int = 4, heads: int = 8) -> None:
        super().__init__()
        self.inp = nn.Linear(in_dim, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            dim, heads, dim_feedforward=dim * 4, dropout=0.0,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.enc = nn.TransformerEncoder(encoder_layer, layers)
        self.out = nn.Linear(dim, dim)
        self.onorm = nn.LayerNorm(dim)

    def forward(self, feat25: torch.Tensor) -> torch.Tensor:  # [b, T25, 1024]
        x = self.inp(feat25)
        x = F.avg_pool1d(x.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
        x = self.enc(x)
        return self.onorm(self.out(x))  # [b, T12.5, 512]


def check_bridge_checkpoint(bridge_path: Path, *, device: str = "meta") -> Bridge:
    message = (
        "heartlib.token_source=bridge_experimental requires a compatible bridge checkpoint. "
        f"Set heartlib.bridge_path to a valid Bridge state dict (checked {bridge_path})."
    )
    if not bridge_path.is_file():
        raise ConfigError(message)
    try:
        with torch.device("meta"):
            bridge = Bridge()
        state = torch.load(str(bridge_path), map_location=device, weights_only=True)
        if any(not isinstance(value, torch.Tensor) or not value.is_floating_point()
               for value in state.values()):
            raise ValueError("Bridge tensors must be floating point")
        bridge.load_state_dict(state, strict=True, assign=True)
    except Exception as error:
        raise ConfigError(message) from error
    return bridge.eval()


class BridgeEncoder:
    """audio waveform -> heartlib codec tokens [T, num_codebooks] via MuQ + Bridge + the
    checkpoint's frozen `vq_embed`."""

    def __init__(self, *, bridge_path: Path, codec: Any, device: str) -> None:
        self.bridge = check_bridge_checkpoint(bridge_path, device=device)
        try:
            from muq import MuQ
        except ImportError as error:
            raise ConfigError(
                "The `muq` package is required for the optional "
                "heartlib.token_source=bridge_experimental audio path. Prepare the managed "
                "HeartLib environment before using this path."
            ) from error
        self.device = device
        # Only the quantizer is needed for training targets. The remaining
        # HeartCodec modules can stay on CPU during language-model training.
        self.vq = codec.flow_matching.vq_embed.to(device)
        self.vq.eval()
        for param in self.vq.parameters():
            param.requires_grad = False
        self.muq = MuQ.from_pretrained(MUQ_REPO).eval().to(device)
        for param in self.muq.parameters():
            param.requires_grad = False
        for param in self.bridge.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """waveform [C, T] at sample_rate -> LongTensor [T12.5, num_codebooks]."""
        mono = waveform.mean(0, keepdim=True)
        if sample_rate != MUQ_SAMPLE_RATE:
            mono = torchaudio.functional.resample(mono, sample_rate, MUQ_SAMPLE_RATE)
        mono = mono.to(self.device, dtype=torch.float32)
        feat = self.muq(mono, output_hidden_states=True).last_hidden_state  # [1, T25, 1024]
        frames = feat.shape[1]
        feat = feat[:, : frames - frames % 2]  # even length so the x2 downsample is exact
        z512 = self.bridge(feat)
        vq_dtype = next(self.vq.parameters()).dtype
        _, indices, _ = self.vq(z512.to(vq_dtype))  # [1, T12.5, num_codebooks]
        if indices.ndim != 3:
            raise ConfigError(f"Unexpected heartlib vq_embed index shape: {tuple(indices.shape)}")
        return indices[0].long()
