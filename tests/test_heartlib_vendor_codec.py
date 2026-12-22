from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import sys

import pytest
import torch

# This module imports the redistributed native HeartCodec stack, whose real
# runtime dependency set includes torchtune.  The broad repository test
# environment intentionally does not install every backend extra; run these
# compatibility checks in the HeartLib managed environment when it is present.
pytest.importorskip("torchtune", reason="HeartLib native compatibility requires the heartlib extra")

VENDOR_SOURCE = Path(__file__).resolve().parents[1] / "vendor" / "heartlib" / "src"
sys.path.insert(0, str(VENDOR_SOURCE))
from heartlib.heartcodec import modeling_heartcodec as codec_module  # noqa: E402


class _Encoder(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.loaded = None

    def load_state_dict(self, state, strict=True):
        self.loaded = (state, strict)
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])


class _DecoderModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.weight = torch.nn.Parameter(torch.zeros(1))
        self.decoder.flow_matching = torch.nn.Module()
        self.decoder.flow_matching.vq_embed = torch.nn.Module()
        self.decoder.flow_matching.vq_embed.layers = torch.nn.ModuleList()
        for _index in range(8):
            layer = torch.nn.Module()
            layer._codebook = torch.nn.Module()
            layer._codebook.register_buffer("initted", torch.tensor(False))
            self.decoder.flow_matching.vq_embed.layers.append(layer)
        self.encoder = None
        self.config = SimpleNamespace(encoder_config=None)


def _patch_loader(monkeypatch, info):
    model = _DecoderModel()

    def load(_cls, *_args, **kwargs):
        assert kwargs["ignore_mismatched_sizes"] is True
        assert kwargs["output_loading_info"] is True
        return model, info

    monkeypatch.setattr(codec_module.HeartCodec, "from_pretrained", classmethod(load))
    monkeypatch.setattr(
        codec_module,
        "_released_rvq_initted_shapes",
        lambda *_args, **_kwargs: (
            {key: (1,) for key in codec_module._LEGACY_RVQ_INITTED_KEYS},
            {key: () for key in codec_module._LEGACY_RVQ_INITTED_KEYS},
        ),
    )
    monkeypatch.setattr(codec_module, "HeartCodecEncoder", _Encoder)
    monkeypatch.setattr(codec_module, "load_file", lambda *_args, **_kwargs: {"encoder.weight": torch.ones(1)})
    return model


def test_split_loader_accepts_only_legacy_rvq_flag_shape(monkeypatch, tmp_path):
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "encoder_config.json").write_text('{"version":"vqv12"}', encoding="utf-8")
    (encoder / "encoder.safetensors").write_bytes(b"safe")
    info = {
        "missing_keys": [], "unexpected_keys": [], "error_msgs": [],
        "mismatched_keys": [
            f"decoder.flow_matching.vq_embed.layers.{index}._codebook.initted"
            for index in range(8)
        ],
    }
    model = _patch_loader(monkeypatch, info)
    loaded = codec_module.HeartCodec.from_encoder_decoder_pretrained(tmp_path / "decoder", encoder)
    assert loaded is model
    assert all(
        layer._codebook.initted.item() is True
        for layer in model.decoder.flow_matching.vq_embed.layers
    )
    assert model.encoder.loaded == ({"weight": torch.ones(1)}, True)


def test_split_loader_accepts_shaped_reports_for_exact_released_flags(monkeypatch, tmp_path):
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "encoder_config.json").write_text('{"version":"vqv12"}', encoding="utf-8")
    (encoder / "encoder.safetensors").write_bytes(b"safe")
    info = {
        "missing_keys": [], "unexpected_keys": [], "error_msgs": [],
        "mismatched_keys": [
            (f"decoder.flow_matching.vq_embed.layers.{index}._codebook.initted", (1,), ())
            for index in range(8)
        ],
    }
    model = _patch_loader(monkeypatch, info)
    assert codec_module.HeartCodec.from_encoder_decoder_pretrained(tmp_path / "decoder", encoder) is model


def test_split_loader_rejects_incomplete_legacy_flag_set(monkeypatch, tmp_path):
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "encoder_config.json").write_text('{"version":"vqv12"}', encoding="utf-8")
    (encoder / "encoder.safetensors").write_bytes(b"safe")
    info = {
        "missing_keys": [], "unexpected_keys": [], "error_msgs": [],
        "mismatched_keys": ["decoder.flow_matching.vq_embed.layers.0._codebook.initted"],
    }
    _patch_loader(monkeypatch, info)
    with pytest.raises(ValueError, match="did not load strictly"):
        codec_module.HeartCodec.from_encoder_decoder_pretrained(tmp_path / "decoder", encoder)


def test_split_loader_rejects_released_keys_with_unverified_shapes(monkeypatch, tmp_path):
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "encoder_config.json").write_text('{"version":"vqv12"}', encoding="utf-8")
    (encoder / "encoder.safetensors").write_bytes(b"safe")
    info = {
        "missing_keys": [], "unexpected_keys": [], "error_msgs": [],
        "mismatched_keys": sorted(codec_module._LEGACY_RVQ_INITTED_KEYS),
    }
    _patch_loader(monkeypatch, info)
    monkeypatch.setattr(
        codec_module,
        "_released_rvq_initted_shapes",
        lambda *_args, **_kwargs: (
            {key: (2,) for key in codec_module._LEGACY_RVQ_INITTED_KEYS},
            {key: () for key in codec_module._LEGACY_RVQ_INITTED_KEYS},
        ),
    )
    with pytest.raises(ValueError, match="did not load strictly"):
        codec_module.HeartCodec.from_encoder_decoder_pretrained(tmp_path / "decoder", encoder)


def test_split_loader_rejects_every_other_decoder_mismatch(monkeypatch, tmp_path):
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "encoder_config.json").write_text('{"version":"vqv12"}', encoding="utf-8")
    (encoder / "encoder.safetensors").write_bytes(b"safe")
    info = {
        "missing_keys": [], "unexpected_keys": [], "error_msgs": [],
        "mismatched_keys": [("decoder.scalar_model.weight", (1,), ())],
    }
    _patch_loader(monkeypatch, info)
    with pytest.raises(ValueError, match="did not load strictly"):
        codec_module.HeartCodec.from_encoder_decoder_pretrained(tmp_path / "decoder", encoder)
