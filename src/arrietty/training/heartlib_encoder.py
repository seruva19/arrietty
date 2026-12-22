"""Official HeartCodec waveform-to-token adapter used by HeartMuLa training."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from arrietty.config import ConfigError
from arrietty.training.heartlib_objective import HEARTLIB_MAX_CODE


class OfficialHeartCodecEncoder:
    """Load the pinned split encoder/decoder and return `[frames, codebooks]` targets."""

    def __init__(
        self, *, codec_class: Any, decoder_dir: Path, encoder_dir: Path,
        device: str, codebooks: int,
    ) -> None:
        required = (encoder_dir / "encoder.safetensors", encoder_dir / "encoder_config.json")
        if not all(path.is_file() and not path.is_symlink() for path in required):
            raise ConfigError(f"HeartCodec encoder checkpoint is incomplete: {encoder_dir}")
        from arrietty.transformers_compat import install_wav2vec2_conformer_compat

        install_wav2vec2_conformer_compat()
        try:
            codec = codec_class.from_encoder_decoder_pretrained(
                str(decoder_dir), str(encoder_dir), dtype=torch.float32,
                local_files_only=True,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise ConfigError(f"HeartCodec encoder could not be loaded: {error}") from error
        self.codec = codec.to(device).eval()
        self.codebooks = codebooks
        for parameter in self.codec.parameters():
            parameter.requires_grad = False

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        codes = self.codec.tokenize(waveform, sample_rate, batch_size=1)
        if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
            raise ConfigError("HeartCodec encoder must return one rank-2 token tensor")
        if codes.shape[0] != self.codebooks:
            raise ConfigError(
                f"HeartCodec encoder must return [{self.codebooks}, frames], got {tuple(codes.shape)}"
            )
        if codes.shape[1] < 2 or codes.dtype != torch.int64:
            raise ConfigError("HeartCodec encoder returned invalid token frames or dtype")
        codes = codes.transpose(0, 1).detach().cpu().contiguous().clone()
        if codes.amin() < 0 or codes.amax() > HEARTLIB_MAX_CODE:
            raise ConfigError(f"HeartCodec encoder tokens must be in [0, {HEARTLIB_MAX_CODE}]")
        return codes

