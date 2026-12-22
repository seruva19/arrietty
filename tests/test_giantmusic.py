"""Tests for the Giant Music Transformer backend.

Its token stream differs from Orpheus's in note grouping, patch multiplier and opening
sequence, and its two medium checkpoints differ from each other only in note order - so the
tests pin each of those rather than the model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_giantmusic import (
    DRUMS_ABSENT,
    DRUMS_PRESENT,
    END_TOKEN,
    FIRST_PATCH_BASE,
    INTRO_TOKEN,
    MAX_PRIME_TOKENS,
    OUTRO_TOKEN,
    PAD_TOKEN,
    TOKEN_ORDER_SWAPPED,
    VOCAB_SIZE,
    GiantMusicConfig,
    validate_giantmusic_config,
)
from arrietty.model_backends import giantmusic as backend
from arrietty.training.giantmusic_tokens import decode_tokens, strip_aux

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "GiantMusicTransformer"


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "giantmusic" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.giantmusic, key, value)
    return config


def _note(delta: int, patch: int, pitch: int, duration: int, level: int, *, swapped: bool = False) -> list[int]:
    dv, pp = 8 * duration + level + 256, 129 * patch + pitch + 2304
    return [delta, pp, dv] if swapped else [delta, dv, pp]


def test_the_special_tokens_and_vocabulary() -> None:
    assert (OUTRO_TOKEN, DRUMS_ABSENT, DRUMS_PRESENT, FIRST_PATCH_BASE) == (18945, 19330, 19331, 19332)
    assert (INTRO_TOKEN, END_TOKEN, PAD_TOKEN, VOCAB_SIZE) == (19461, 19462, 19463, 19464)


def test_the_patch_multiplier_is_129_not_128() -> None:
    """Orpheus multiplies by 128. Here the patch-pitch range holds 129 x 129 slots and ends
    exactly at the outro token, so drums at the top pitch stay inside it."""
    assert 2304 + 129 * 129 == OUTRO_TOKEN
    notes, _ = decode_tokens([0, 8 * 4 + 5 + 256, 129 * 128 + 127 + 2304])
    assert (notes[0][4], notes[0][6]) == (127, 128)


def test_each_note_carries_its_own_delta() -> None:
    tokens = [INTRO_TOKEN, DRUMS_ABSENT, FIRST_PATCH_BASE, *_note(0, 0, 60, 8, 5), *_note(0, 0, 64, 8, 5), *_note(10, 0, 67, 8, 5)]
    notes, _ = decode_tokens(tokens)
    assert [n[1] for n in notes] == [0, 0, 160]
    assert notes[0] == ["note", 0, 128, 0, 60, 90, 0]


def test_the_swapped_order_decodes_the_same_music() -> None:
    plain = [*_note(0, 0, 60, 8, 5), *_note(4, 33, 40, 16, 7)]
    swapped = [*_note(0, 0, 60, 8, 5, swapped=True), *_note(4, 33, 40, 16, 7, swapped=True)]
    assert decode_tokens(plain)[0] == decode_tokens(swapped, swapped=True)[0]


def test_reading_one_order_as_the_other_gets_the_music_wrong() -> None:
    """Why the variant has to fix the order: the stream decodes without error either way."""
    plain = [*_note(0, 0, 60, 8, 5), *_note(4, 33, 40, 16, 7)]
    assert decode_tokens(plain)[0] != decode_tokens(plain, swapped=True)[0]


def test_drums_are_channel_nine() -> None:
    notes, _ = decode_tokens(_note(0, 128, 36, 4, 7))
    assert notes[0][3] == 9 and notes[0][6] == 128


def test_the_aux_range_is_stripped() -> None:
    assert strip_aux([INTRO_TOKEN, 5, OUTRO_TOKEN, 19000, DRUMS_ABSENT, END_TOKEN]) == [INTRO_TOKEN, 5, DRUMS_ABSENT, END_TOKEN]


def test_the_variants_fix_the_order() -> None:
    assert TOKEN_ORDER_SWAPPED == {"giantmusic-medium": False, "giantmusic-medium-swapped": True}


def test_an_empty_prime_is_the_intro_token() -> None:
    from arrietty.training.giantmusic import build_prime

    assert build_prime(None, GiantMusicConfig(), swapped=False) == [INTRO_TOKEN]
    assert build_prime(None, GiantMusicConfig(add_outro=True), swapped=False) == [INTRO_TOKEN, OUTRO_TOKEN]


def test_the_example_config_validates() -> None:
    validate_giantmusic_config(_config())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"prime_tokens": MAX_PRIME_TOKENS + 1}, "prime_tokens"), ({"train_window": 8}, "train_window"),
     ({"temperature": 0.0}, "temperature"), ({"top_p": 0.0}, "top_p")],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_giantmusic_config(_config(**overrides))


def test_the_config_survives_being_written_back_out() -> None:
    from arrietty.config_io import dump_run_config

    text = dump_run_config(_config(prime_midi=Path("/tmp/seed.mid")))
    assert "seed.mid" in text and "PosixPath" not in text and "WindowsPath" not in text


def test_both_checkpoints_are_pinned_by_digest() -> None:
    from arrietty.giantmusic_assets import CHECKPOINTS, REVISION

    assert len(REVISION) == 40 and set(CHECKPOINTS) == set(TOKEN_ORDER_SWAPPED)
    for filename, size, sha in CHECKPOINTS.values():
        assert filename.endswith(".pth") and size > 1_000_000_000 and len(sha) == 64


def test_the_vendored_tree_carries_both_licences() -> None:
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    assert "Apache License" in (VENDOR / "LICENSE").read_text(encoding="utf-8")[:200]
    assert "MIT License" in (VENDOR / "LICENSE-x-transformers").read_text(encoding="utf-8")[:50]
    for name in VENDOR_CONTRACTS["giantmusic"].required_files:
        assert (VENDOR / name).is_file()


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.ADAPTER_TARGETS == "to_q,to_k,to_v,to_out"
    assert backend_attribute("giantmusic", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/giantmusic.py", "src/arrietty/configs/giantmusic.py",
                 "src/arrietty/assets/giantmusic.py", "src/arrietty/training/giantmusic.py",
                 "src/arrietty/training/giantmusic_data.py", "src/arrietty/training/giantmusic_runtime.py",
                 "src/arrietty/training/giantmusic_tokens.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
