"""Prepare the eager DiffRhythm lyric front end before downloading model assets."""
from __future__ import annotations

import importlib

from arrietty.config_base import ConfigError
from arrietty.packaged_espeak import configure_packaged_espeak


LYRIC_IMPORTS = ("jieba", "cn2an", "pypinyin", "onnxruntime", "phonemizer", "inflect", "py3langid")
LYRIC_LANGUAGES = ("cmn", "en-us", "fr-fr", "ko", "de")


def prepare_diffrhythm_lyric_dependencies() -> dict[str, object]:
    """Load declared Python dependencies and the packaged eSpeak NG library/data."""
    try:
        for name in LYRIC_IMPORTS:
            importlib.import_module(name)
        paths = configure_packaged_espeak()
        backend = importlib.import_module("phonemizer.backend").EspeakBackend
        english = None
        for language in LYRIC_LANGUAGES:
            instance = backend(language)
            if language == "en-us":
                english = instance
        assert english is not None
        phones = english.phonemize(["la"], njobs=1)
        if not phones or not phones[0].strip():
            raise RuntimeError("Packaged eSpeak NG returned no English phonemes")
    except Exception as exc:
        raise ConfigError(
            "DiffRhythm lyric dependencies are unavailable; install the declared "
            "arrietty[diffrhythm] environment with phonemizer>=3.4 and espeakng-loader. "
            f"No model asset download was attempted: {type(exc).__name__}: {exc}"
        ) from exc
    return {**paths, "languages": list(LYRIC_LANGUAGES)}
