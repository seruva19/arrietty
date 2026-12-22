from __future__ import annotations

import sys
from types import ModuleType

import pytest


def _install_peft_stub(monkeypatch: pytest.MonkeyPatch, awq: ModuleType, inject) -> None:
    peft = ModuleType("peft")
    peft.__path__ = []
    tuners = ModuleType("peft.tuners")
    tuners.__path__ = []
    lora = ModuleType("peft.tuners.lora")
    lora.__path__ = []
    peft.inject_adapter_in_model = inject
    peft.tuners = tuners
    tuners.lora = lora
    lora.awq = awq
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "peft.tuners", tuners)
    monkeypatch.setitem(sys.modules, "peft.tuners.lora", lora)
    monkeypatch.setitem(sys.modules, "peft.tuners.lora.awq", awq)


def test_lora_injection_suppresses_and_restores_legacy_awq_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.training.lada_band_runtime import _inject_lora_without_optional_awq

    awq = ModuleType("peft.tuners.lora.awq")
    original_probe = lambda: True
    awq.is_auto_awq_available = original_probe
    calls = []

    def inject(peft_config, model):
        assert awq.is_auto_awq_available() is False
        calls.append((peft_config, model))

    _install_peft_stub(monkeypatch, awq, inject)
    peft_config, model = object(), object()
    _inject_lora_without_optional_awq(peft_config, model)

    assert calls == [(peft_config, model)]
    assert awq.is_auto_awq_available is original_probe


def test_lora_injection_uses_public_path_when_legacy_awq_probe_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.training.lada_band_runtime import _inject_lora_without_optional_awq

    awq = ModuleType("peft.tuners.lora.awq")
    gptq_probe = lambda: True
    awq.is_gptqmodel_available = gptq_probe
    calls = []

    def inject(peft_config, model):
        assert not hasattr(awq, "is_auto_awq_available")
        assert awq.is_gptqmodel_available is gptq_probe
        calls.append((peft_config, model))

    _install_peft_stub(monkeypatch, awq, inject)
    peft_config, model = object(), object()
    _inject_lora_without_optional_awq(peft_config, model)

    assert calls == [(peft_config, model)]
    assert not hasattr(awq, "is_auto_awq_available")
    assert awq.is_gptqmodel_available is gptq_probe


def test_lora_injection_restores_legacy_awq_probe_after_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.training.lada_band_runtime import _inject_lora_without_optional_awq

    awq = ModuleType("peft.tuners.lora.awq")
    original_probe = lambda: True

    def inject(_peft_config, _model):
        assert awq.is_auto_awq_available() is False
        raise RuntimeError("injected failure")

    awq.is_auto_awq_available = original_probe
    _install_peft_stub(monkeypatch, awq, inject)

    with pytest.raises(RuntimeError, match="injected failure"):
        _inject_lora_without_optional_awq(object(), object())

    assert awq.is_auto_awq_available is original_probe
