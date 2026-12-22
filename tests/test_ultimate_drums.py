"""Focused runtime-proof contracts for Ultimate Drums."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.training import ultimate_drums as runtime


def test_audit_records_cover_frozen_parameters_buffers_and_trainable_changes():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
            self.trainable = torch.nn.Parameter(torch.tensor([2.0]))
            self.register_buffer("running", torch.tensor([3.0]))

    model = Tiny()
    before_trainable, before_frozen, parameters, buffers = runtime._model_audit_records(model)
    assert parameters == buffers == 1
    assert set(before_frozen) == {"parameter:frozen", "buffer:running"}
    with torch.no_grad():
        model.trainable.add_(1)
    after_trainable, after_frozen, _, _ = runtime._model_audit_records(model)
    assert before_frozen == after_frozen
    assert before_trainable != after_trainable


def test_saved_adapter_must_match_every_live_tensor(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    adapter = tmp_path / "adapter"; adapter.mkdir()
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    safetensors.save_file({"layer.lora_B.weight": tensor}, adapter / "adapter_model.safetensors")
    live = {"layer.lora_B.default.weight": runtime._tensor_record(tensor)}
    count, digest = runtime._validate_saved_adapter(adapter, live)
    assert count == 1 and digest == hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    tampered = tensor.clone(); tampered[0, 0] += 1
    safetensors.save_file({"layer.lora_B.weight": tampered}, adapter / "adapter_model.safetensors")
    with pytest.raises(ConfigError, match="does not match live"):
        runtime._validate_saved_adapter(adapter, live)


def test_adapter_load_uses_fresh_peft_path_and_checks_base_identity(monkeypatch, tmp_path):
    adapter = tmp_path / "adapter"; adapter.mkdir()
    (adapter / "ultimate_drums.json").write_text(json.dumps({
        "base_sha256": runtime.CHECKPOINT_SHA256, "source_commit": runtime.SOURCE_REVISION,
    }))
    calls = []
    fake = ModuleType("peft")
    fake.LoraConfig = object
    fake.get_peft_model = object
    fake.PeftModel = SimpleNamespace(from_pretrained=lambda model, path: calls.append((model, path)) or "loaded")
    monkeypatch.setitem(sys.modules, "peft", fake)
    model = object()
    assert runtime._adapter(SimpleNamespace(adapter_path=adapter), model, load=True) == "loaded"
    assert calls == [(model, str(adapter))]
    (adapter / "ultimate_drums.json").write_text(json.dumps({"base_sha256": "0" * 64,
                                                               "source_commit": runtime.SOURCE_REVISION}))
    with pytest.raises(ConfigError, match="base identity"):
        runtime._adapter(SimpleNamespace(adapter_path=adapter), model, load=True)


def test_generation_event_binds_fresh_adapter_and_condition(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")

    class Model:
        def to(self, _device): return self
        def eval(self): return self
        def net(self, _context): return torch.zeros(1, 1, 394)

    class Midi:
        @staticmethod
        def Tegridy_ms_SONG_to_MIDI_Converter(_notes, **kwargs):
            Path(kwargs["output_file_name"] + ".mid").write_bytes(b"midi")

    adapter = tmp_path / "adapter"; adapter.mkdir()
    weights = adapter / "adapter_model.safetensors"; weights.write_bytes(b"adapter")
    condition = tmp_path / "condition.mid"; condition.write_bytes(b"condition")
    monkeypatch.setattr(runtime, "_base", lambda _section: (Model(), Midi))
    monkeypatch.setattr(runtime, "_adapter", lambda _section, model, load=False: model)
    monkeypatch.setattr(runtime, "_notes", lambda _midi, _path: [
        ["note", 0, 4, 0, 60, 90, 0], ["note", 4, 4, 0, 64, 90, 0]])
    sequence = iter((129, 294, 390))
    monkeypatch.setattr(torch, "multinomial", lambda *_args: torch.tensor([next(sequence)]))
    output = tmp_path / "beat.mid"
    section = SimpleNamespace(adapter_path=adapter, condition_midi=condition, max_new_tokens=3,
                              temperature=1.0, top_k=0, output_midi=output, num_outputs=1)
    config = SimpleNamespace(ultimate_drums=section, trainer=SimpleNamespace(device="cpu"),
                             eval=SimpleNamespace(seed=9))
    events = []
    runtime.generate_ultimate_drums(config, run_dir=tmp_path,
        log_event=lambda *args: events.append(args), update_metrics=lambda *_args: None)
    payload = events[0][3]
    assert payload["adapter"] == {"path": str(adapter.resolve()),
        "sha256": hashlib.sha256(b"adapter").hexdigest()}
    assert payload["condition_sha256"] == hashlib.sha256(b"condition").hexdigest()
    assert payload["drums"] == 1 and Path(payload["midi"]) == output
