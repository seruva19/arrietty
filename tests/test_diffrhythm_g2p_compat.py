from __future__ import annotations

import ast
from pathlib import Path

import pytest


FILES = (
    Path("vendor/DiffRhythm/thirdparty/LangSegment/LangSegment.py"),
    Path("vendor/DiffRhythm2/g2p/language_segmentation/LangSegment.py"),
)


def _load_factory(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(
        item
        for item in tree.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and item.name == "_load_language_identifier"
    )
    module = ast.Module(body=[node], type_ignores=[])
    namespace: dict[str, object] = {}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["_load_language_identifier"], namespace


@pytest.mark.parametrize("path", FILES)
def test_g2p_language_identifier_uses_legacy_model_loader_when_available(path):
    calls = []

    class Identifier:
        @classmethod
        def from_pickled_model(cls, model, **kwargs):
            calls.append(("pickle", model, kwargs))
            return "legacy"

        @classmethod
        def from_model_file(cls, model, **kwargs):
            calls.append(("model-file", model, kwargs))
            return "modern"

    factory, namespace = _load_factory(path)
    namespace.update(LanguageIdentifier=Identifier, MODEL_FILE="language-model")

    assert factory() == "legacy"
    assert calls == [("pickle", "language-model", {"norm_probs": True})]


@pytest.mark.parametrize("path", FILES)
def test_g2p_language_identifier_supports_current_py3langid_loader(path):
    calls = []

    class Identifier:
        @classmethod
        def from_model_file(cls, model, **kwargs):
            calls.append((model, kwargs))
            return "modern"

    factory, namespace = _load_factory(path)
    namespace.update(LanguageIdentifier=Identifier, MODEL_FILE="language-model")

    assert factory() == "modern"
    assert calls == [("language-model", {"norm_probs": True})]
