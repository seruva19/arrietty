"""Check YingMusic-Singer V1's eager eSpeak phonemizer profiles."""
from __future__ import annotations

import importlib

from arrietty.config_base import ConfigError
from arrietty.packaged_espeak import configure_packaged_espeak

LANGUAGE_SAMPLES = {"cmn": "你好", "en-us": "hello", "ja": "こんにちは", "ko": "안녕", "fr-fr": "bonjour", "de": "hallo"}


def prepare_yingmusic_singer_v1_espeak() -> dict[str, object]:
    """Exercise V1's shipped locales before checkpoint acquisition or vendor import."""
    try:
        paths = configure_packaged_espeak()
        backend = importlib.import_module("phonemizer.backend").EspeakBackend
        separator = importlib.import_module("phonemizer.separator").Separator
        profiles = (
            ({"preserve_punctuation": False, "with_stress": False, "language_switch": "remove-flags"},
             separator(word=" _ ", syllable="|", phone=" ")),
            ({"preserve_punctuation": True, "with_stress": False, "tie": False,
              "language_switch": "remove-flags", "words_mismatch": "ignore", "punctuation_marks": ",.?!;:'…"},
             separator(word="|_|", syllable="-", phone="|")),
        )
        for options, phone_separator in profiles:
            for language, text in LANGUAGE_SAMPLES.items():
                instance = backend(language, **options)
                phones = instance.phonemize([text], separator=phone_separator, strip=True, njobs=1)
                if not phones or not phones[0].strip():
                    raise RuntimeError(f"Packaged eSpeak NG returned no {language} phonemes")
    except Exception as exc:
        raise ConfigError(
            "YingMusic-Singer V1's packaged lyric phonemizer is unavailable; "
            "install the declared arrietty[yingmusic-singer-v1] environment. "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return {**paths, "languages": list(LANGUAGE_SAMPLES), "profiles_checked": len(profiles)}
