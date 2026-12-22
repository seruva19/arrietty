"""Focused TRIA numerical and adapter contracts without model downloads."""

from __future__ import annotations

from types import SimpleNamespace
import hashlib
import sys
import json

import pytest
from arrietty.config_base import ConfigError
from arrietty.config_tria import (TriaConfig, validate_tria_config, NON_FSL_VARIANT,
    NON_FSL_MODEL_VARIANT, DISTILLED_VARIANT, DISTILLED_MODEL_VARIANT)
from arrietty.training import tria as runtime
from arrietty.training.tria import _cfg_feature_mask, attach_lora, masked_codebook_loss

torch = pytest.importorskip("torch")


def test_training_state_audit_covers_trainable_model_and_frozen_dac() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.BatchNorm1d(2))
    tokenizer = torch.nn.Linear(2, 2)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model[0].weight.requires_grad_(True)
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    trainable, frozen = runtime._training_state_audit(model, tokenizer)
    assert set(trainable) == {"0.weight"}
    assert {"model:0.bias", "model:1.running_mean", "tokenizer:weight", "tokenizer:bias"} <= set(frozen)
    before = runtime._records_digest(frozen)
    with torch.no_grad():
        tokenizer.bias.add_(1)
    assert runtime._records_digest(runtime._training_state_audit(model, tokenizer)[1]) != before


def test_saved_adapter_binding_rejects_live_tensor_mismatch(tmp_path) -> None:
    from safetensors.torch import save_file
    directory = tmp_path / "adapter"; directory.mkdir()
    save_file({"layer.up.weight": torch.ones(2, 2)}, str(directory / "adapter.safetensors"))
    expected = {"layer.up.weight": runtime._tensor_record(torch.ones(2, 2))}
    count, digest = runtime._validate_saved_adapter(directory, expected)
    assert count == 1 and len(digest) == 64
    expected["layer.up.weight"] = runtime._tensor_record(torch.zeros(2, 2))
    with pytest.raises(ConfigError, match="live post-step"):
        runtime._validate_saved_adapter(directory, expected)


def test_masked_ce_uses_full_tensor_denominator() -> None:
    logits = torch.tensor([[[[0.0, 2.0], [2.0, 0.0]],
                            [[1.0, 0.0], [0.0, 1.0]]]])
    tokens = torch.tensor([[[1, 0], [0, 1]]])
    selected = torch.tensor([0])
    kept = torch.tensor([[[False, True], [False, False]]])
    lengths = torch.tensor([2])
    expected = torch.nn.functional.cross_entropy(logits[0, 0, 0][None], tokens[0, 0, 0][None],
                                                  label_smoothing=0.1) / 4
    assert torch.allclose(masked_codebook_loss(logits, tokens, selected, kept, lengths), expected)


def test_masked_ce_respects_lengths() -> None:
    logits = torch.zeros(1, 2, 2, 3)
    tokens = torch.zeros(1, 2, 2, dtype=torch.long)
    kept = torch.zeros_like(tokens, dtype=torch.bool)
    result = masked_codebook_loss(logits, tokens, torch.tensor([1]), kept, torch.tensor([1]))
    assert torch.allclose(result, torch.log(torch.tensor(3.0)) / 4)


def test_config_rejects_unsupported_variant(tmp_path) -> None:
    section = TriaConfig.from_dict({"variant": "other", "source_dir": ".", "checkpoint_path": "a",
                                    "dac_path": "b"}, base_dir=tmp_path)
    trainer = SimpleNamespace(model_variant="tria-fsl", auto_download_checkpoints=False,
                              quantization_mode="none", block_swap_count=0, phase_offload_mode="none")
    config = SimpleNamespace(tria=section, trainer=trainer, run_mode="train",
                             dataset=SimpleNamespace(manifest_csv=tmp_path / "pairs.csv"))
    with pytest.raises(ConfigError, match="matching pinned"):
        validate_tria_config(config)


def test_non_fsl_release_requires_matching_model_selection(tmp_path) -> None:
    section = TriaConfig.from_dict({"variant": NON_FSL_VARIANT, "source_dir": ".",
                                    "checkpoint_path": "a", "dac_path": "b"}, base_dir=tmp_path)
    trainer = SimpleNamespace(model_variant=NON_FSL_MODEL_VARIANT, auto_download_checkpoints=False,
                              quantization_mode="none", block_swap_count=0, phase_offload_mode="none")
    config = SimpleNamespace(tria=section, trainer=trainer, run_mode="train",
                             dataset=SimpleNamespace(manifest_csv=tmp_path / "pairs.csv"))
    validate_tria_config(config)
    trainer.model_variant = "tria-fsl"
    with pytest.raises(ConfigError, match="matching pinned"):
        validate_tria_config(config)


def test_distilled_release_requires_matching_model_selection(tmp_path) -> None:
    section = TriaConfig(source_dir=tmp_path, checkpoint_path=tmp_path / "model.pt",
                         dac_path=tmp_path / "dac.pt", variant=DISTILLED_VARIANT)
    trainer = SimpleNamespace(model_variant=DISTILLED_MODEL_VARIANT, auto_download_checkpoints=False,
                              quantization_mode="none", block_swap_count=0, phase_offload_mode="none")
    config = SimpleNamespace(tria=section, trainer=trainer, run_mode="train",
                             dataset=SimpleNamespace(manifest_csv=tmp_path / "pairs.csv"))
    validate_tria_config(config)
    trainer.model_variant = NON_FSL_MODEL_VARIANT
    with pytest.raises(ConfigError, match="matching pinned"):
        validate_tria_config(config)


def test_adapter_cannot_cross_release(tmp_path) -> None:
    from arrietty.config_tria import MODEL_SHA256, DAC_SHA256, SOURCE_COMMIT
    (tmp_path / "tria.json").write_text(json.dumps({
        "format": "arrietty-tria-lora-v1", "source_commit": SOURCE_COMMIT,
        "variant": "small_musdb_moises_fsl_2b", "model_sha256": MODEL_SHA256,
        "dac_sha256": DAC_SHA256, "rank": 8, "alpha": 16,
    }), encoding="utf-8")
    with pytest.raises(ConfigError, match="provenance"):
        runtime._load_adapter(object(), tmp_path, NON_FSL_VARIANT)
    with pytest.raises(ConfigError, match="provenance"):
        runtime._load_adapter(object(), tmp_path, DISTILLED_VARIANT)


def test_cfg_feature_dropout_is_whole_example_and_seed_decided() -> None:
    visible = torch.tensor([[True, False, True]])
    assert torch.equal(_cfg_feature_mask(visible, 0.21, 0.2), visible)
    assert not bool(_cfg_feature_mask(visible, 0.19, 0.2).any())
    assert not bool(_cfg_feature_mask(visible, 0.0, 0.0).any())


def test_sampling_defaults_and_invalid_ranges(tmp_path) -> None:
    section = TriaConfig.from_dict({"source_dir": ".", "checkpoint_path": "a", "dac_path": "b"}, base_dir=tmp_path)
    assert (section.top_p, section.top_k, section.temperature, section.mask_temperature) == (0.85, None, 1.0, 10.5)
    assert (section.guidance_scale, section.causal_bias, section.prefix_duration_seconds,
            section.buffer_duration_seconds, section.cfg_dropout) == (2.0, 1.0, 1.0, 7.0, 0.2)
    trainer = SimpleNamespace(model_variant="tria-fsl", auto_download_checkpoints=False,
                              quantization_mode="none", block_swap_count=0, phase_offload_mode="none")
    config = SimpleNamespace(tria=section, trainer=trainer, run_mode="train",
                             dataset=SimpleNamespace(manifest_csv=tmp_path / "pairs.csv"))
    validate_tria_config(config)
    for name, invalid in (("top_p", 0), ("top_k", -1), ("temperature", 0),
                          ("mask_temperature", -1), ("guidance_scale", -1),
                          ("causal_bias", -1), ("prefix_duration_seconds", 0),
                          ("buffer_duration_seconds", 8), ("cfg_dropout", 1.1)):
        setattr(section, name, invalid)
        with pytest.raises(ConfigError):
            validate_tria_config(config)
        setattr(section, name, getattr(TriaConfig(), name))


@pytest.mark.parametrize("layers", (6, 12))
def test_lora_only_updates_projection_parameters(layers) -> None:
    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self.self_attn, name, torch.nn.Linear(4, 4))
            self.mlp = torch.nn.Module()
            self.mlp.mlp = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.GELU(),
                                                torch.nn.Linear(8, 4))

    model = torch.nn.Module()
    model.backbone = torch.nn.Module()
    model.backbone.layers = torch.nn.ModuleList(Block() for _ in range(layers))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    targets = attach_lora(model, 2, 4)
    assert len(targets) == 6 * layers
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert len(trainable) == 12 * layers
    assert all(".down.weight" in name or ".up.weight" in name for name in trainable)
    x = torch.randn(2, 4)
    out = model.backbone.layers[0].self_attn.q_proj(x).sum()
    out.backward()
    assert model.backbone.layers[0].self_attn.q_proj.up.weight.grad.abs().sum() > 0
    assert model.backbone.layers[0].self_attn.q_proj.base.weight.grad is None


def test_nondefault_controls_reach_native_inference(monkeypatch, tmp_path) -> None:
    calls = {}
    emitted = []

    class Signal:
        def to(self, _device):
            return self

    class Model:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def inference(self, tokens, feats, tokens_mask, feats_mask, **kwargs):
            calls["kwargs"] = kwargs
            calls["shape"] = (tokens.shape, feats.shape, tokens_mask.shape, feats_mask.shape)
            return tokens

    class Tokenizer:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def encode(self, signal):
            length = 12 if signal is rhythm else 4
            return SimpleNamespace(tokens=torch.zeros(1, 9, length, dtype=torch.long),
                                   extras={"signal_length": 4096, "sample_rate": 44100,
                                           "n_channels": 1, "loudness": torch.tensor([-16.0])})

        def decode(self, sequence):
            return SimpleNamespace(audio_data=torch.ones(1, 1, 4096) * 0.1)

    rhythm, timbre = Signal(), Signal()
    def fake_read(path, *, samples=runtime.MAX_SAMPLES):
        calls[str(path)] = samples
        return rhythm if path.name == "rhythm.wav" else timbre

    monkeypatch.setattr(runtime, "_base", lambda _section: (Model(), Tokenizer(),
        lambda **values: SimpleNamespace(**values), lambda _signal: torch.ones(1, 2, 8), None))
    monkeypatch.setattr(runtime, "_read_wav", fake_read)
    monkeypatch.setattr(runtime, "_features", lambda _signal, _fn: torch.ones(1, 2, 8))
    monkeypatch.setattr(runtime, "_load_adapter", lambda *_args: None)
    monkeypatch.setitem(sys.modules, "torchaudio", SimpleNamespace(save=lambda *_args: None))
    adapter = tmp_path / "adapter"; adapter.mkdir()
    (adapter / "adapter.safetensors").write_bytes(b"adapter")
    section = TriaConfig(rhythm_wav=tmp_path / "rhythm.wav", timbre_wav=tmp_path / "timbre.wav",
        output_wav=tmp_path / "out.wav", top_p=0.9, top_k=32, temperature=0.8,
        mask_temperature=7.5, guidance_scale=1.25, causal_bias=0.4,
        prefix_duration_seconds=0.5, buffer_duration_seconds=1.5, sampling_steps=3, seed=17,
        adapter_path=adapter)
    config = SimpleNamespace(tria=section, trainer=SimpleNamespace(device="cpu"))
    def strict_event(level, kind, message, payload=None):
        assert level == "info" and isinstance(kind, str) and isinstance(message, str)
        assert payload is None or isinstance(payload, dict)
        emitted.append((kind, payload))
    runtime.generate_tria(config, run_dir=tmp_path, log_event=strict_event,
                          update_metrics=lambda *_: None)
    assert calls["kwargs"] == {"top_p": 0.9, "top_k": 32, "temp": 0.8,
        "mask_temp": 7.5, "iterations": 3, "guidance_scale": 1.25,
        "causal_bias": 0.4, "seed": 17}
    assert calls[str(section.timbre_wav)] == 22050
    assert calls[str(section.rhythm_wav)] == 44100
    assert calls["shape"] == ((1, 9, 16), (1, 2, 16), (1, 9, 16), (1, 16))
    assert [kind for kind, _ in emitted] == ["tria_adapter_loaded", "tria_generate_complete"]
    assert emitted[0][1]["adapter_path"] == str(adapter)
    assert emitted[0][1]["adapter_sha256"] == hashlib.sha256(b"adapter").hexdigest()
