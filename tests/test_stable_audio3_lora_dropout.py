"""Actual training factories honor requested adapter dropout in both layer kinds."""
import ast
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("requested", [None, 0.0, 0.1, 0.27])
def test_training_linear_and_conv_factories_forward_dropout(requested: float | None) -> None:
    vendor = Path(os.environ.get("ARRIETTY_TEST_SA3_VENDOR", Path(__file__).resolve().parents[1] / "vendor/stable-audio-3"))
    source = vendor / "stable_audio_3/training/diffusion.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DiffusionCondTrainingWrapper")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assignment = next(n for n in ast.walk(init) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "lora_config" for t in n.targets))
    linear, conv = object(), object()

    def factory(layer, **kwargs):
        return layer, kwargs

    config = {} if requested is None else {"dropout": requested}
    scope = {"torch": SimpleNamespace(nn=SimpleNamespace(Linear=linear, Conv1d=conv)),
             "LoRAParametrization": SimpleNamespace(from_linear=factory, from_conv1d=factory),
             "self": SimpleNamespace(lora_config=config), "partial": partial,
             "rank": 16, "lora_alpha": 32, "adapter_type": "dora-rows"}
    # Execute only the unchanged actual source dictionary expression, not the
    # training wrapper or a model. Factory spies check the values it forwards.
    exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment], type_ignores=[])), str(source), "exec"), scope)
    for kind in (linear, conv):
        layer, kwargs = scope["lora_config"][kind]["weight"]("tiny-layer")
        assert layer == "tiny-layer"
        assert kwargs == {"rank": 16, "lora_alpha": 32, "adapter_type": "dora-rows",
                          "lora_dropout_p": 0.0 if requested is None else requested}
