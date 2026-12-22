"""Load SongBloom's pinned legacy POS model without general pickle execution."""

from __future__ import annotations

import hashlib
import pickle
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from nltk.tag.perceptron import PerceptronTagger


_MODEL_SHA256 = "25a5a19c7ced7b2bac3831da5bc0afcc2c34e5dd01cd4f361bb799949a696238"
_MODEL_PATH = (
    Path(__file__).parent
    / "nltk_data"
    / "taggers"
    / "averaged_perceptron_tagger"
    / "averaged_perceptron_tagger.pickle"
)


class _LegacyTaggerUnpickler(pickle.Unpickler):
    """Permit only the set constructor used by the pinned primitive tuple."""

    def find_class(self, module: str, name: str):
        if module in {"__builtin__", "builtins"} and name == "set":
            return set
        raise pickle.UnpicklingError(f"POS model references forbidden global {module}.{name}")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("persistent pickle references are not allowed")


def _validate_legacy_model(value):
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError("POS model must contain weights, tag dictionary, and classes")
    weights, tagdict, classes = value
    if not isinstance(weights, dict) or not isinstance(tagdict, dict) or not isinstance(classes, set):
        raise ValueError("POS model has an invalid top-level schema")
    if not all(isinstance(tag, str) for tag in classes):
        raise ValueError("POS model classes must be strings")
    if not all(isinstance(word, str) and isinstance(tag, str) for word, tag in tagdict.items()):
        raise ValueError("POS model tag dictionary must map strings to strings")
    for feature, outcomes in weights.items():
        if not isinstance(feature, str) or not isinstance(outcomes, dict):
            raise ValueError("POS model weights must map feature strings to dictionaries")
        if not all(
            isinstance(tag, str) and isinstance(score, (int, float)) and not isinstance(score, bool)
            for tag, score in outcomes.items()
        ):
            raise ValueError("POS model outcome weights must be finite numeric scalars")
        if any(score != score or score in {float("inf"), float("-inf")} for score in outcomes.values()):
            raise ValueError("POS model outcome weights must be finite numeric scalars")
    return weights, tagdict, classes


def _load_legacy_model(path: Path, expected_sha256: str):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("POS model digest does not match the pinned SongBloom asset")
    from io import BytesIO

    stream = BytesIO(payload)
    value = _LegacyTaggerUnpickler(stream).load()
    if stream.read(1):
        raise pickle.UnpicklingError("trailing POS model pickle data is not allowed")
    return _validate_legacy_model(value)


def _build_tagger(path: Path = _MODEL_PATH, expected_sha256: str = _MODEL_SHA256):
    weights, tagdict, classes = _load_legacy_model(path, expected_sha256)
    tagger = PerceptronTagger(load=False)
    tagger.model.weights = weights
    tagger.tagdict = tagdict
    tagger.classes = classes
    tagger.model.classes = classes
    return tagger


class SongBloomPOSAssetError(RuntimeError):
    """The required, pinned English POS asset is missing or invalid."""


_POS_PATH: ContextVar[Path | None] = ContextVar("songbloom_pos_path", default=None)
_TAGGER: ContextVar[object | None] = ContextVar("songbloom_pos_tagger", default=None)


@contextmanager
def pos_model_context(path: Path):
    path_token = _POS_PATH.set(Path(path))
    tagger_token = _TAGGER.set(None)
    try:
        yield
    finally:
        _TAGGER.reset(tagger_token)
        _POS_PATH.reset(path_token)


def pos_tag(words):
    tagger = _TAGGER.get()
    if tagger is None:
        try:
            tagger = _build_tagger(_POS_PATH.get() or _MODEL_PATH)
        except (OSError, ValueError, pickle.UnpicklingError) as exc:
            raise SongBloomPOSAssetError("SongBloom English POS model is missing or invalid") from exc
        _TAGGER.set(tagger)
    return tagger.tag(words)

