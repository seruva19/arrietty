"""Exercise the actual callback guard without importing model dependencies."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _callback_guard():
    vendor = Path(os.environ.get("ARRIETTY_TEST_SA3_VENDOR", Path(__file__).resolve().parents[1] / "vendor/stable-audio-3"))
    source = vendor / "stable_audio_3/training/diffusion.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "DiffusionCondInpaintDemoCallback")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == "on_train_batch_end")
    # Keep the actual source guards; the first post-guard expression is replaced
    # by a sentinel so this test never runs demo/model operations.
    guards = []
    for node in method.body:
        if not isinstance(node, ast.If):
            break
        guards.append(node)
    assert len(guards) == 2
    method.decorator_list = []
    for arg in method.args.args:
        arg.annotation = None
    method.returns = None
    method.body = [*guards, ast.Return(value=ast.Constant(value="demo-reached"))]
    scope = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), "exec"), scope)
    return scope[method.name]


@pytest.mark.parametrize("interval", [0, -1])
def test_nonpositive_demo_interval_returns_before_modulo(interval: int) -> None:
    callback = SimpleNamespace(demo_every=interval, last_demo_step=-1)
    assert _callback_guard()(callback, SimpleNamespace(global_step=1), None, None, None, 0) is None


@pytest.mark.parametrize("step,last,expected", [(1, -1, "demo-reached"), (2, -1, None),
                                               (2001, -1, "demo-reached"), (1, 1, None)])
def test_positive_demo_schedule_is_preserved(step: int, last: int, expected: str | None) -> None:
    callback = SimpleNamespace(demo_every=2000, last_demo_step=last)
    assert _callback_guard()(callback, SimpleNamespace(global_step=step), None, None, None, 0) == expected
