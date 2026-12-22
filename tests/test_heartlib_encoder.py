from __future__ import annotations

from pathlib import Path

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training.heartlib_encoder import OfficialHeartCodecEncoder


class _Codec(torch.nn.Module):
    def __init__(self, tokens: torch.Tensor) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.tokens = tokens
        self.call = None

    def tokenize(self, waveform, sample_rate, *, batch_size):
        self.call = (tuple(waveform.shape), sample_rate, batch_size)
        return self.tokens


class _CodecClass:
    tokens = torch.arange(24, dtype=torch.int64).reshape(8, 3)
    loaded = None

    @classmethod
    def from_encoder_decoder_pretrained(cls, decoder, encoder, **kwargs):
        cls.loaded = (decoder, encoder, kwargs)
        return _Codec(cls.tokens)


def _dirs(tmp_path: Path) -> tuple[Path, Path]:
    decoder, encoder = tmp_path / "decoder", tmp_path / "encoder"
    decoder.mkdir()
    encoder.mkdir()
    (encoder / "encoder.safetensors").write_bytes(b"weights")
    (encoder / "encoder_config.json").write_text("{}", encoding="utf-8")
    return decoder, encoder


def test_official_encoder_loads_local_split_checkpoint_and_transposes(tmp_path):
    decoder, encoder = _dirs(tmp_path)
    wrapper = OfficialHeartCodecEncoder(
        codec_class=_CodecClass, decoder_dir=decoder, encoder_dir=encoder,
        device="cpu", codebooks=8,
    )
    waveform = torch.zeros(2, 2400)
    actual = wrapper.encode(waveform, 24000)
    assert torch.equal(actual, _CodecClass.tokens.transpose(0, 1))
    assert wrapper.codec.call == ((2, 2400), 24000, 1)
    assert _CodecClass.loaded == (
        str(decoder), str(encoder),
        {"dtype": torch.float32, "local_files_only": True},
    )
    assert not any(parameter.requires_grad for parameter in wrapper.codec.parameters())


@pytest.mark.parametrize(
    "tokens, message",
    [
        (torch.zeros(7, 3, dtype=torch.int64), r"return \[8, frames\]"),
        (torch.zeros(8, 1, dtype=torch.int64), "invalid token frames or dtype"),
        (torch.zeros(8, 3, dtype=torch.float32), "invalid token frames or dtype"),
        (torch.full((8, 3), 8193, dtype=torch.int64), "tokens must be in"),
    ],
)
def test_official_encoder_rejects_invalid_targets(tmp_path, tokens, message):
    decoder, encoder = _dirs(tmp_path)
    _CodecClass.tokens = tokens
    wrapper = OfficialHeartCodecEncoder(
        codec_class=_CodecClass, decoder_dir=decoder, encoder_dir=encoder,
        device="cpu", codebooks=8,
    )
    with pytest.raises(ConfigError, match=message):
        wrapper.encode(torch.zeros(1, 2400), 24000)


def test_official_encoder_requires_nonlink_checkpoint_files(tmp_path):
    decoder, encoder = _dirs(tmp_path)
    (encoder / "encoder.safetensors").unlink()
    with pytest.raises(ConfigError, match="incomplete"):
        OfficialHeartCodecEncoder(
            codec_class=_CodecClass, decoder_dir=decoder, encoder_dir=encoder,
            device="cpu", codebooks=8,
        )
