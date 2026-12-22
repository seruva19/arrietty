"""Focused MIDI-GPT adapter contracts without downloading restricted weights."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from arrietty.config_base import ConfigError
from arrietty.config_midigpt import MEDIUM_MODEL_VARIANT, MidiGPTConfig
from arrietty.training.midigpt import (
    _attach_lora,
    _load_adapter,
    _new_bar_note_count,
    _optimizer_step,
    _token_count_in_window,
    _preserve_context,
    _save_adapter,
    _saved_adapter_binding,
    _training_state_audit,
)
from scripts.provision_midigpt import CHECKPOINTS, verify_checkpoint


class FakeConv1D(torch.nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(inputs, outputs))
        self.bias = torch.nn.Parameter(torch.randn(outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        attention = torch.nn.Module()
        attention.c_attn = FakeConv1D(4, 12)
        attention.c_proj = FakeConv1D(4, 4)
        mlp = torch.nn.Module()
        mlp.c_fc = FakeConv1D(4, 16)
        mlp.c_proj = FakeConv1D(16, 4)
        block = torch.nn.Module()
        block.attn, block.mlp = attention, mlp
        self.transformer = torch.nn.Module()
        self.transformer.h = torch.nn.ModuleList([block])
        self.cfg = SimpleNamespace(n_layer=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        block = self.transformer.h[0]
        qkv = block.attn.c_attn(x)
        hidden = block.attn.c_proj(qkv[..., :4])
        return block.mlp.c_proj(block.mlp.c_fc(hidden))


@pytest.fixture
def fake_upstream(monkeypatch):
    module = types.ModuleType("midigpt.inference.model.gpt2")
    module.Conv1D = FakeConv1D
    monkeypatch.setitem(sys.modules, "midigpt", types.ModuleType("midigpt"))
    monkeypatch.setitem(sys.modules, "midigpt.inference", types.ModuleType("midigpt.inference"))
    monkeypatch.setitem(sys.modules, "midigpt.inference.model", types.ModuleType("midigpt.inference.model"))
    monkeypatch.setitem(sys.modules, "midigpt.inference.model.gpt2", module)


def test_lora_changes_logits_but_not_base_and_roundtrips(fake_upstream, tmp_path: Path):
    torch.manual_seed(3)
    model = TinyModel()
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    _attach_lora(model, rank=2, alpha=4)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 8
    x = torch.randn(1, 2, 4)
    before = model(x).detach().clone()
    optimizer = torch.optim.SGD((p for _, p in trainable), lr=0.1)
    model(x).square().mean().backward()
    optimizer.step()
    after = model(x).detach()
    assert not torch.allclose(before, after)
    for key, value in initial.items():
        prefix, _, suffix = key.rpartition(".")
        assert torch.equal(model.state_dict()[f"{prefix}.base.{suffix}"], value)
    section = MidiGPTConfig(rank=2, alpha=4)
    path = tmp_path / "adapter"
    _save_adapter(model, section, path)
    recovered = TinyModel()
    recovered.load_state_dict(initial)
    _load_adapter(recovered, path)
    assert torch.allclose(recovered(x), after)
    meta = json.loads((path / "midigpt.json").read_text())
    meta["base_sha256"] = "wrong"
    (path / "midigpt.json").write_text(json.dumps(meta))
    with pytest.raises(ConfigError, match="identity"):
        _load_adapter(TinyModel(), path)


def test_training_audit_binds_custom_lora_and_frozen_state(fake_upstream, tmp_path: Path):
    torch.manual_seed(9)
    model = TinyModel()
    _attach_lora(model, rank=2, alpha=4)
    trainable = [value for value in model.parameters() if value.requires_grad]
    before = _training_state_audit(model)
    optimizer = torch.optim.AdamW(trainable, lr=0.05, weight_decay=0.0)
    loss = model(torch.ones(1, 2, 4)).square().mean()
    loss.backward()
    grad_norm, learning_rate = _optimizer_step(optimizer, trainable, 1.0)
    optimizer.zero_grad(set_to_none=True)
    after = _training_state_audit(model)

    assert math.isfinite(grad_norm) and grad_norm > 0
    assert learning_rate == 0.05
    assert before["frozen_sha256"] == after["frozen_sha256"]
    changed = {
        name for name, record in after["trainable"].items()
        if before["trainable"][name] != record
    }
    assert changed and any(name.endswith(".b") for name in changed)

    path = tmp_path / "adapter"
    _save_adapter(model, MidiGPTConfig(rank=2, alpha=4), path)
    binding = _saved_adapter_binding(path, after["trainable"])
    assert len(binding["sha256"]) == 64
    assert binding["tensors"] == after["trainable"]

    from safetensors.torch import load, save_file
    saved = load((path / "adapter.safetensors").read_bytes())
    name = next(iter(saved))
    saved[name] = saved[name].clone()
    saved[name].view(-1)[0] += 1
    save_file(saved, str(path / "adapter.safetensors"))
    with pytest.raises(ConfigError, match="differ from live"):
        _saved_adapter_binding(path, after["trainable"])


def test_training_audit_includes_frozen_buffers(fake_upstream):
    model = TinyModel()
    model.register_buffer("identity_marker", torch.arange(3))
    _attach_lora(model, rank=2, alpha=4)
    before = _training_state_audit(model)
    model.identity_marker[0] = 9
    after = _training_state_audit(model)

    assert before["frozen_sha256"] != after["frozen_sha256"]


def test_optimizer_step_rejects_zero_gradient_before_mutation():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    (parameter.sum() * 0).backward()

    with pytest.raises(ConfigError, match="gradient norm must be finite and positive"):
        _optimizer_step(optimizer, [parameter], 1.0)
    assert torch.equal(parameter, torch.ones(2))


def test_medium_adapter_identity_does_not_cross_load(fake_upstream, tmp_path: Path):
    model = TinyModel()
    _attach_lora(model, rank=2, alpha=4)
    path = tmp_path / "adapter"
    _save_adapter(model, MidiGPTConfig(rank=2, alpha=4), path, MEDIUM_MODEL_VARIANT)
    with pytest.raises(ConfigError, match="identity"):
        _load_adapter(TinyModel(), path)
    _load_adapter(TinyModel(), path, MEDIUM_MODEL_VARIANT)


def test_medium_provisioner_pin_rejects_small_checkpoint(tmp_path: Path):
    medium_name, medium_bytes, medium_sha = CHECKPOINTS[MEDIUM_MODEL_VARIANT]
    assert (medium_name, medium_bytes, medium_sha) == (
        "yellow_medium-final.safetensors", 350508072,
        "acd856168e87c640868ac20cf7523e5912e5171506101fbaebd8eea49a7c4f7c",
    )
    wrong = tmp_path / "yellow_small-final.safetensors"
    wrong.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="filename"):
        verify_checkpoint(wrong, MEDIUM_MODEL_VARIANT)


def test_config_rejects_unknown_generic_field(tmp_path: Path):
    with pytest.raises(ConfigError, match="Unknown midigpt fields"):
        MidiGPTConfig.from_dict({"prompt": "not symbolic MIDI"}, base_dir=tmp_path)


def test_continuation_restores_exact_context_and_rejects_incomplete_output():
    source = SimpleNamespace(tracks=[SimpleNamespace(bars=[[60], [62], []])],
                             resample=lambda resolution: source)
    generated = SimpleNamespace(tracks=[SimpleNamespace(bars=[[60, 64], [62, 65], [67]])], resolution=480)
    _preserve_context(source, generated, 2, 1)
    assert generated.tracks[0].bars == [[60], [62], [67]]
    source.tracks[0].bars[0].append(70)
    assert generated.tracks[0].bars[0] == [60]
    with pytest.raises(ConfigError, match="incomplete score"):
        _preserve_context(source, SimpleNamespace(tracks=[], resolution=480), 2, 1)


def test_new_bar_note_count_excludes_preserved_context():
    bar = lambda notes: SimpleNamespace(notes=list(range(notes)))
    output = SimpleNamespace(tracks=[
        SimpleNamespace(bars=[bar(4), bar(3), bar(2)]),
        SimpleNamespace(bars=[bar(1), bar(5), bar(7)]),
    ])

    assert _new_bar_note_count(output, 2, 1) == 9


def test_token_count_pads_five_bar_continuation_to_shared_supported_window(monkeypatch):
    class Bar:
        def __init__(self, *, ts_numerator=4, ts_denominator=4, beat_length=480):
            self.ts_numerator = ts_numerator
            self.ts_denominator = ts_denominator
            self.beat_length = beat_length
            self.notes = []

    types_module = types.ModuleType("midigpt._types")
    types_module.Bar = Bar
    monkeypatch.setitem(sys.modules, "midigpt", types.ModuleType("midigpt"))
    monkeypatch.setitem(sys.modules, "midigpt._types", types_module)

    def score(bar_counts):
        tracks = []
        for counts in bar_counts:
            bars = []
            for count in counts:
                bar = Bar()
                bar.notes = list(range(count))
                bars.append(bar)
            tracks.append(SimpleNamespace(bars=bars))
        return SimpleNamespace(tracks=tracks)

    class Tokenizer:
        def encode(self, value):
            widths = {len(track.bars) for track in value.tracks}
            if widths not in ({4}, {8}):
                raise ValueError(f"unsupported window: {widths}")
            return [0] * (8 * len(value.tracks) + sum(
                len(bar.notes) for track in value.tracks for bar in track.bars
            ))

    original = score([[1, 1, 1, 1], [1, 1, 1, 1]])
    continued = score([[1, 1, 1, 1, 2], [1, 1, 1, 1, 3]])
    before = [len(track.bars) for track in original.tracks]
    input_tokens = _token_count_in_window(original, Tokenizer(), 8)
    output_tokens = _token_count_in_window(continued, Tokenizer(), 8)

    assert output_tokens - input_tokens == 5
    assert [len(track.bars) for track in original.tracks] == before
    assert [len(track.bars) for track in continued.tracks] == [5, 5]
