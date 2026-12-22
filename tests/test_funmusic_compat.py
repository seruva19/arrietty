from __future__ import annotations


def test_funmusic_optimizes_nested_peft_model_after_ddp_setup(monkeypatch) -> None:
    import sys
    import types
    import torch
    from arrietty.training import funmusic_train

    events = []
    inner = torch.nn.Linear(2, 2)
    outer = torch.nn.Module()
    outer.llm = torch.nn.Module()
    outer.llm.model = inner
    peft = types.SimpleNamespace(get_peft_model=lambda *_args, **_kwargs: inner)
    monkeypatch.setitem(sys.modules, "peft", peft)

    class DDP:
        def __init__(self, _model, *_args, **_kwargs):
            events.append("ddp")

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", DDP)
    def optimize(model, config, **kwargs):
        assert model is inner and events == ["ddp"]
        assert config.trainer.gradient_checkpointing and kwargs["device"].type == "cpu"
        events.append("session")
        return types.SimpleNamespace(close=lambda: events.append("close"))

    monkeypatch.setattr(funmusic_train, "optimize_loaded_model", optimize)
    sessions = funmusic_train.install_peft_quantization("convrot8", True, True,
        defer_until_ddp=True, gradient_checkpointing=True)
    assert peft.get_peft_model() is inner
    assert events == []
    torch.nn.parallel.DistributedDataParallel(outer)
    assert events == ["ddp", "session"]
    assert not hasattr(inner, "_funmusic_quantize_after_ddp")
    for session in sessions:
        session.close()
    assert events == ["ddp", "session", "close"]

import sys
from types import ModuleType

from arrietty.training import funmusic_compat
from arrietty.training.funmusic_compat import compatible_attention_kwargs


def test_falls_back_to_sdpa_when_flash_attention_is_unavailable() -> None:
    kwargs = {"attn_implementation": "flash_attention_2", "torch_dtype": "bf16"}

    result = compatible_attention_kwargs(kwargs, flash_attention_available=False)

    assert result == {"attn_implementation": "sdpa", "torch_dtype": "bf16"}
    assert kwargs["attn_implementation"] == "flash_attention_2"


def test_preserves_flash_attention_when_available() -> None:
    result = compatible_attention_kwargs(
        {"attn_implementation": "flash_attention_2"},
        flash_attention_available=True,
    )

    assert result["attn_implementation"] == "flash_attention_2"


def test_installer_patches_pretrained_and_config_construction(monkeypatch) -> None:
    calls = []

    class Qwen2ForCausalLM:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            calls.append(("pretrained", args, kwargs))
            return "pretrained"

        @classmethod
        def _from_config(cls, *args, **kwargs):
            calls.append(("config", args, kwargs))
            return "config"

    transformers = ModuleType("transformers")
    transformers.Qwen2ForCausalLM = Qwen2ForCausalLM
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(funmusic_compat, "find_spec", lambda _name: None)

    assert funmusic_compat.install_attention_compat() is True
    assert Qwen2ForCausalLM.from_pretrained(
        "local", attn_implementation="flash_attention_2", torch_dtype="bf16"
    ) == "pretrained"
    assert Qwen2ForCausalLM._from_config(
        "config", attn_implementation="flash_attention_2", torch_dtype="bf16"
    ) == "config"
    assert calls == [
        (
            "pretrained",
            ("local",),
            {"attn_implementation": "sdpa", "torch_dtype": "bf16"},
        ),
        (
            "config",
            ("config",),
            {"attn_implementation": "sdpa", "torch_dtype": "bf16"},
        ),
    ]
