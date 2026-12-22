from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training.musicgen import _audio_labels, _disable_frozen_stereo_dropout, _load_audio
from arrietty.training.musicgen import _repair_legacy_special_tokens, _save_adapter_metadata
from arrietty.training.musicgen import _validate_adapter_metadata
from arrietty.training.musicgen import _validate_stereo_contract


@pytest.mark.parametrize("with_adapter", [False, True])
def test_musicgen_generation_uses_base_or_selected_adapter(monkeypatch, tmp_path: Path,
                                                           with_adapter: bool) -> None:
    from arrietty.training import musicgen

    calls = []

    class Model:
        decoder = object()
        audio_encoder = SimpleNamespace(config=SimpleNamespace(sampling_rate=8000, frame_rate=50))

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls.append(("generate", kwargs["max_new_tokens"]))
            return torch.ones(1, 1, 800)

    model = Model()
    processor = lambda **kwargs: {"input_ids": torch.ones(1, 2, dtype=torch.long)}
    from arrietty.training import runtime_io

    monkeypatch.setattr(musicgen, "_load_base", lambda config: (model, processor, False))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runtime_io, "save_audio_tensor", lambda *args, **_kw: calls.append(("save", args[0])))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(
        from_pretrained=lambda decoder, path: calls.append(("adapter", path)) or object(),
    )))
    adapter = tmp_path / "adapter" if with_adapter else None
    config = SimpleNamespace(
        trainer=SimpleNamespace(device="cpu", model_variant="musicgen-small"),
        eval=SimpleNamespace(adapter_path=adapter, seed=1, style_prompt="piano",
                             audio_output=tmp_path / "result.wav"),
        musicgen=SimpleNamespace(temperature=1.0, top_k=250, guidance_scale=3.0,
                                 duration_seconds=0.5),
    )
    musicgen.generate_musicgen(config, run_dir=tmp_path, log_event=lambda *args: None,
                               update_metrics=lambda *args: None)
    assert [(kind, value) for kind, value in calls if kind == "adapter"] == (
        [("adapter", adapter)] if with_adapter else []
    )
    assert ("generate", 25) in calls
    assert ("save", tmp_path / "result.wav") in calls


def test_musicgen_stereo_adapter_rejects_missing_or_wrong_base_metadata(tmp_path: Path) -> None:
    stereo = SimpleNamespace(trainer=SimpleNamespace(model_variant="musicgen-stereo-small"))
    mono = SimpleNamespace(trainer=SimpleNamespace(model_variant="musicgen-small"))
    with pytest.raises(ConfigError, match="requires Arrietty base-model metadata"):
        _validate_adapter_metadata(stereo, tmp_path)
    _validate_adapter_metadata(mono, tmp_path)  # Existing mono adapters remain compatible.
    _save_adapter_metadata(stereo, tmp_path)
    _validate_adapter_metadata(stereo, tmp_path)
    with pytest.raises(ConfigError, match="does not match"):
        _validate_adapter_metadata(mono, tmp_path)


class _Encoder:
    def encode(self, audio: torch.Tensor) -> SimpleNamespace:
        batch = audio.shape[0]
        codes = torch.arange(12).reshape(1, 1, 3, 4).repeat(1, batch, 1, 1)
        return SimpleNamespace(audio_codes=codes)


def test_audio_labels_have_batch_time_codebook_layout() -> None:
    model = SimpleNamespace(
        audio_encoder=_Encoder(),
        decoder=SimpleNamespace(config=SimpleNamespace(audio_channels=1)),
    )
    labels = _audio_labels(model, torch.zeros(2, 1, 320))
    assert labels.shape == (2, 4, 3)
    assert labels[0, :, 0].tolist() == [0, 1, 2, 3]


def test_stereo_audio_labels_interleave_left_and_right_codebooks() -> None:
    class Encoder:
        def encode(self, channel: torch.Tensor) -> SimpleNamespace:
            side = int(channel[0, 0, 0].item())
            codes = torch.arange(4).reshape(1, 1, 4, 1).repeat(1, channel.shape[0], 1, 3) + side * 10
            return SimpleNamespace(audio_codes=codes)

    model = SimpleNamespace(
        audio_encoder=Encoder(),
        decoder=SimpleNamespace(config=SimpleNamespace(audio_channels=2)),
    )
    audio = torch.stack([torch.ones(320), torch.full((320,), 2.0)]).unsqueeze(0)
    labels = _audio_labels(model, audio)
    assert labels.shape == (1, 3, 8)
    assert labels[0, 0].tolist() == [10, 20, 11, 21, 12, 22, 13, 23]


@pytest.mark.parametrize("channels,codebooks", [(1, 4), (2, 4), (1, 8)])
def test_stereo_checkpoint_requires_interleaved_eight_codebooks(channels: int, codebooks: int) -> None:
    model = SimpleNamespace(decoder=SimpleNamespace(config=SimpleNamespace(
        audio_channels=channels, num_codebooks=codebooks,
    )))
    with pytest.raises(ConfigError, match="two audio channels and eight"):
        _validate_stereo_contract(model)


def test_stereo_frozen_dropout_is_disabled_without_muting_lora_dropout() -> None:
    from transformers import MusicgenDecoderConfig, MusicgenForCausalLM
    from peft import LoraConfig, get_peft_model
    import peft.tuners.lora.model as lora_model

    config = MusicgenDecoderConfig(
        vocab_size=32, hidden_size=16, ffn_dim=32, num_hidden_layers=1,
        num_attention_heads=2, num_codebooks=8, audio_channels=2, dropout=0.1,
    )
    original = lora_model.dispatch_awq
    lora_model.dispatch_awq = lambda *args, **kwargs: None
    try:
        decoder = get_peft_model(MusicgenForCausalLM(config), LoraConfig(
            r=2, lora_alpha=4, target_modules=["q_proj"], lora_dropout=0.3,
        ))
    finally:
        lora_model.dispatch_awq = original
    _disable_frozen_stereo_dropout(decoder)
    base_dropouts = [module.dropout for module in decoder.modules()
                     if type(module).__module__.startswith("transformers.models.musicgen.modeling_musicgen")
                     and isinstance(getattr(module, "dropout", None), float)]
    lora_dropouts = [module.p for name, module in decoder.named_modules()
                     if "lora_dropout" in name and isinstance(module, torch.nn.Dropout)]
    assert base_dropouts and all(value == 0 for value in base_dropouts)
    assert lora_dropouts and all(value == 0.3 for value in lora_dropouts)


@pytest.mark.parametrize("precision,expected_dtype", [("fp32", torch.float32), ("bf16", "auto")])
def test_musicgen_loader_honors_fp32_policy(monkeypatch, tmp_path: Path, precision, expected_dtype) -> None:
    from arrietty.training import musicgen

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    calls = []
    model = SimpleNamespace(decoder=SimpleNamespace(config=SimpleNamespace(
        decoder_start_token_id=1, audio_channels=2, num_codebooks=8,
    )))
    fake_model = SimpleNamespace(from_pretrained=lambda root, **kwargs:
                                 calls.append(kwargs["torch_dtype"]) or model)
    fake_processor = SimpleNamespace(from_pretrained=lambda root: object())
    monkeypatch.setattr(musicgen, "_model_classes", lambda melody: (fake_model, fake_processor))
    monkeypatch.setattr(musicgen, "expected_variant_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(musicgen, "verify_musicgen_stereo_checkpoint", lambda *args: None)
    config = SimpleNamespace(trainer=SimpleNamespace(model_variant="musicgen-stereo-small",
                                                     checkpoints_dir=tmp_path, precision=precision))
    musicgen._load_base(config)
    assert calls == [expected_dtype]


def test_audio_loader_resamples_and_enforces_channels(tmp_path: Path) -> None:
    import torchaudio

    source = tmp_path / "source.wav"
    torchaudio.save(source, torch.ones(1, 8000), 8000)
    loaded = _load_audio(source, sample_rate=16000, channels=2, seconds=0.25)
    assert loaded.shape == (2, 4000)


@pytest.mark.parametrize("channels,codebooks", [(1, 2), (2, 8)])
def test_tiny_musicgen_decoder_peft_forward_backward(monkeypatch, channels: int, codebooks: int) -> None:
    from peft import LoraConfig, get_peft_model
    import peft.tuners.lora.model as lora_model
    from transformers import MusicgenDecoderConfig, MusicgenForCausalLM

    # An unrelated, globally installed AutoAWQ may be incompatible with the
    # active Transformers version. This model is not quantized, so its PEFT
    # dispatcher must not import AutoAWQ while exercising the regular Linear path.
    monkeypatch.setattr(lora_model, "dispatch_awq", lambda *args, **kwargs: None)

    config = MusicgenDecoderConfig(
        vocab_size=32,
        max_position_embeddings=32,
        num_hidden_layers=1,
        ffn_dim=32,
        num_attention_heads=2,
        hidden_size=16,
        num_codebooks=codebooks,
        audio_channels=channels,
        pad_token_id=32,
        bos_token_id=32,
        decoder_start_token_id=32,
    )
    decoder = MusicgenForCausalLM(config)
    decoder = get_peft_model(
        decoder,
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]),
    )
    device = torch.device("cpu")
    decoder.to(device)
    labels = torch.randint(0, 32, (1, 6, codebooks), device=device)
    input_ids = torch.full((codebooks, 6), 32, dtype=torch.long, device=device)
    input_ids[:, 1:] = labels[:, :-1].transpose(1, 2).reshape(codebooks, 5)
    output = decoder(
        input_ids=input_ids,
        encoder_hidden_states=torch.randn(1, 3, 16, device=device),
        encoder_attention_mask=torch.ones(1, 3, dtype=torch.long, device=device),
        labels=labels,
    )
    assert output.loss.isfinite()
    output.loss.backward()
    lora_gradients = [parameter.grad for name, parameter in decoder.named_parameters() if "lora_" in name]
    assert lora_gradients and any(gradient is not None and gradient.abs().sum() > 0 for gradient in lora_gradients)


def test_repair_legacy_musicgen_decoder_start_token() -> None:
    from types import SimpleNamespace

    decoder_config = SimpleNamespace(decoder_start_token_id=None, bos_token_id=2048)
    model = SimpleNamespace(
        decoder=SimpleNamespace(config=decoder_config),
        generation_config=SimpleNamespace(decoder_start_token_id=2048),
    )

    _repair_legacy_special_tokens(model)

    assert decoder_config.decoder_start_token_id == 2048


def test_real_encodec_produces_musicgen_label_contract() -> None:
    from transformers import EncodecConfig, EncodecModel

    config = EncodecConfig(
        audio_channels=1,
        sampling_rate=8000,
        hidden_size=16,
        num_filters=4,
        num_residual_layers=1,
        upsampling_ratios=[8, 5, 4, 2],
        codebook_size=32,
        codebook_dim=16,
        num_lstm_layers=1,
        target_bandwidths=[1.5],
        chunk_length_s=None,
    )
    encoder = EncodecModel(config).eval()
    model = SimpleNamespace(
        audio_encoder=encoder,
        decoder=SimpleNamespace(config=SimpleNamespace(audio_channels=1)),
    )
    labels = _audio_labels(model, torch.randn(1, 1, 8000))
    assert labels.ndim == 3
    assert labels.shape[0] == 1
    assert labels.shape[2] > 0
    assert labels.min() >= 0 and labels.max() < config.codebook_size
