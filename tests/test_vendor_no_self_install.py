"""No vendored CLAP copy may install packages during a run.

Upstream CLAP's `save_p` shells out to `pip` behind a bare `except:` when the optional
DeepDiff package is missing. Three of the four vendored copies sit under licenses that
permit modification, so the call is removed at the source. TANGO is user-provisioned
under CC BY-NC-ND 4.0; its source remains untouched and the call is neutralised in
memory by the registered `clap.save_p` runtime patch instead.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

# Copies Arrietty may edit on disk.
EDITABLE_CLAP_UTILS = (
    "vendor/Mustango/audioldm/clap/open_clip/utils.py",
    "vendor/OpenMusic/audioldm_train/modules/clap/open_clip/utils.py",
    "vendor/MusicLDM/interface/src/clap/clap_module/utils.py",
)

def _pip_install_calls(source: str, filename: str) -> list[ast.Call]:
    tree = ast.parse(source, filename=filename)
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "os"
        and node.func.attr == "system"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and "pip install" in str(node.args[0].value)
    ]


def test_editable_clap_copies_never_install_packages_at_runtime() -> None:
    for relative in EDITABLE_CLAP_UTILS:
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert not _pip_install_calls(source, relative), relative
        assert "except ImportError as exc:" in source, relative


def test_tango_registers_the_required_runtime_install_guard() -> None:
    """The user-provisioned no-derivatives source is guarded without editing it."""
    from arrietty.training.tango_patches import TANGO_PATCHES

    guard = next((patch for patch in TANGO_PATCHES if patch.patch_id == "clap.save_p"), None)
    assert guard is not None, "clap.save_p runtime patch is not registered"
    assert guard.required, "the save_p guard must never be silently skipped"


def test_save_p_guard_raises_instead_of_installing(monkeypatch: pytest.MonkeyPatch) -> None:
    """With DeepDiff absent, the guard raises before the pip branch can run."""
    from arrietty.training.tango_patches import _guard_save_p

    class _BlockDeepDiff:
        def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
            if fullname == "deepdiff" or fullname.startswith("deepdiff."):
                raise ImportError("blocked by the test")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BlockDeepDiff(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, "deepdiff", raising=False)

    class _Module:
        """The upstream shape: a bare except that falls through to pip."""

        pip_branch_ran = False

        @staticmethod
        def save_p(obj: object, filename: object) -> str:
            try:
                from deepdiff import DeepDiff  # noqa: F401
            except:  # noqa: E722 - mirrors the upstream source exactly
                _Module.pip_branch_ran = True
                from deepdiff import DeepDiff  # noqa: F401
            return "ran"

    module = _Module()
    _guard_save_p(module)

    with pytest.raises(ImportError, match="deepdiff"):
        module.save_p(None, None)
    assert not _Module.pip_branch_ran, "the pip branch must be unreachable"


def test_guarding_twice_does_not_stack_wrappers() -> None:
    from arrietty.training.tango_patches import _guard_save_p

    class _Module:
        @staticmethod
        def save_p(obj: object, filename: object) -> str:
            return "ran"

    module = _Module()
    _guard_save_p(module)
    once = module.save_p
    _guard_save_p(module)
    assert module.save_p is once
