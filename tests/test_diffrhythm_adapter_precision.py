"""Adapter reload must avoid the upstream checkpoint loader's FP16 intermediate."""
from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_reload_preserves_adapter_values_before_generation_cast(tmp_path, monkeypatch, precision):
    import torch
    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model
    from safetensors.torch import load_file

    from arrietty.training import diffrhythm_runtime as runtime

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[precision]

    class DiT(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.q_proj = torch.nn.Linear(2, 2)

    class CFM(torch.nn.Module):
        def __init__(self, transformer, **kwargs):
            super().__init__()
            self.transformer = transformer

    trained = DiT().to(dtype=dtype)
    peft = LoraConfig(r=1, lora_alpha=1, target_modules=["q_proj"])
    inject_adapter_in_model(peft, trained)
    # This BF16-representable value changes when copied through FP16.
    value = torch.tensor(-3.844499588012695e-6, dtype=dtype)
    assert value.item() != value.half().to(dtype).item()
    with torch.no_grad():
        for name, parameter in trained.named_parameters():
            if "lora_" in name:
                parameter.fill_(value.item())
    adapter = tmp_path / "adapter"
    runtime.save_adapter(SimpleNamespace(trainer=SimpleNamespace(model_variant="diffrhythm-1_2")),
                         trained, peft, adapter)
    saved = load_file(str(adapter / "adapter_model.safetensors"))

    vendor = tmp_path / "vendor"
    (vendor / "model").mkdir(parents=True)
    (vendor / "config").mkdir()
    (vendor / "model/cfm.py").write_text("", encoding="utf-8")
    (vendor / "config/diffrhythm-1b.json").write_text(
        json.dumps({"model": {"mel_dim": 2}}), encoding="utf-8")
    modules = {
        "model.cfm": {"CFM": CFM},
        "model.dit": {"DiT": DiT},
        "infer.infer_utils": {"CNENTokenizer": lambda: object(),
                              "load_checkpoint": lambda model, *args, **kwargs: model.half()},
        "muq": {"MuQMuLan": object},
    }
    for name in ("model", "infer"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, "source_context", lambda *args: nullcontext())
    monkeypatch.setattr(runtime, "_g2p_onnx_redirect", lambda *args: nullcontext())
    monkeypatch.setattr(runtime, "_patch_llama_decoder_compat", lambda: None)
    monkeypatch.setattr(runtime, "_ensure_diffrhythm_assets", lambda config: tmp_path)
    monkeypatch.setattr(runtime, "_valid_g2p_model", lambda path: True)
    monkeypatch.setattr(runtime, "_load_local_muq", lambda *args: torch.nn.Identity())
    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr("arrietty.diffrhythm_dependencies.prepare_diffrhythm_lyric_dependencies", lambda: None)
    config = SimpleNamespace(trainer=SimpleNamespace(
        vendor_repo=vendor, model_variant="diffrhythm-1_2", precision=precision))

    cfm, *_ = runtime.load_diffrhythm(config, adapter)
    loaded = get_peft_model_state_dict(cfm.transformer)
    assert loaded.keys() == saved.keys()
    for name, tensor in loaded.items():
        assert tensor.dtype == saved[name].dtype == dtype
        assert torch.equal(tensor, saved[name]), name
