"""Tests for the Orpheus Music Transformer backend.

The token map is the contract, and every piece of it is read out of upstream's dataset
maker: instrument-and-pitch before duration-and-velocity, a 16 ms grid that truncates,
clipping at 255 units, eight velocity levels, drums on patch 128.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_orpheus import (
    END_TOKEN,
    MAX_PRIME_TOKENS,
    OUTRO_TOKEN,
    PAD_TOKEN,
    SEQ_LEN,
    START_TOKEN,
    VOCAB_SIZE,
    OrpheusConfig,
    validate_orpheus_config,
)
from arrietty.model_backends import orpheus as backend
from arrietty.training.orpheus_tokens import decode_tokens, sanitize_tokens

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "Orpheus"


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "orpheus" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.orpheus, key, value)
    return config


def _note(patch: int, pitch: int, duration: int, level: int) -> list[int]:
    return [128 * patch + pitch + 256, 8 * duration + level + 16768]


# --- the token map ---


def test_the_special_tokens_sit_above_the_note_ranges() -> None:
    assert (START_TOKEN, OUTRO_TOKEN, END_TOKEN, PAD_TOKEN) == (18816, 18817, 18818, 18819)
    assert VOCAB_SIZE == 18820
    # the largest note token: drums (patch 128) at pitch 127, duration 255, level 7
    assert _note(128, 127, 255, 7) == [16767, 18815]


def test_a_note_decodes_on_the_16_millisecond_grid() -> None:
    notes = decode_tokens([START_TOKEN, 10, *_note(0, 60, 20, 5)])
    assert notes == [["note", 160, 320, 0, 60, 90, 0]]


def test_deltas_accumulate_and_chords_share_an_onset() -> None:
    tokens = [START_TOKEN, 0, *_note(0, 60, 8, 3), *_note(0, 64, 8, 3), 16, *_note(0, 67, 8, 3)]
    onsets = [note[1] for note in decode_tokens(tokens)]
    assert onsets == [0, 0, 256]


def test_drums_are_patch_128_on_channel_nine() -> None:
    notes = decode_tokens([START_TOKEN, 0, *_note(128, 36, 4, 7)])
    assert notes[0][3] == 9 and notes[0][6] == 128


def test_each_new_instrument_takes_the_next_free_channel() -> None:
    tokens = [START_TOKEN, 0, *_note(0, 60, 4, 4), *_note(33, 40, 4, 4), *_note(0, 62, 4, 4)]
    channels = [note[3] for note in decode_tokens(tokens)]
    assert channels == [0, 1, 0]


def test_velocity_has_eight_levels() -> None:
    """`round(v / 15) - 1`, decoded as `(level + 1) * 15`."""
    levels = sorted({round(max(8, min(127, v)) / 15) - 1 for v in range(0, 128)})
    assert levels == list(range(8))
    assert [decode_tokens([0, *_note(0, 60, 1, level)])[0][5] for level in (0, 7)] == [15, 120]


# --- the sanitiser ---


def test_a_repeated_pitch_inside_a_chord_is_dropped() -> None:
    tokens = [0, *_note(0, 60, 8, 3), *_note(0, 60, 16, 5), *_note(0, 64, 8, 3)]
    assert sanitize_tokens(tokens) == [0, *_note(0, 60, 8, 3), *_note(0, 64, 8, 3)]


def test_a_pitch_without_its_duration_is_dropped() -> None:
    tokens = [0, *_note(0, 60, 8, 3), 128 * 0 + 64 + 256]
    assert sanitize_tokens(tokens) == [0, *_note(0, 60, 8, 3)]


def test_special_tokens_survive_sanitising() -> None:
    tokens = [START_TOKEN, 0, *_note(0, 60, 8, 3), OUTRO_TOKEN, 4, *_note(0, 62, 8, 3), END_TOKEN]
    cleaned = sanitize_tokens(tokens)
    assert START_TOKEN in cleaned and OUTRO_TOKEN in cleaned and END_TOKEN in cleaned


# --- the encoder, through the vendored TMIDIX ---


def _tmidix():
    pytest.importorskip("matplotlib")
    pytest.importorskip("tqdm")
    import os
    import sys

    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(VENDOR))
    try:
        import TMIDIX
    finally:
        sys.path.remove(str(VENDOR))
    return TMIDIX


def _write_midi(path: Path, notes: list[tuple[int, float, float, int, int]]) -> Path:
    pretty_midi = pytest.importorskip("pretty_midi")
    midi = pretty_midi.PrettyMIDI()
    by_program: dict[int, object] = {}
    for program, start, end, pitch, velocity in notes:
        is_drum = program == 128
        key = program
        if key not in by_program:
            instrument = pretty_midi.Instrument(program=0 if is_drum else program, is_drum=is_drum)
            midi.instruments.append(instrument)
            by_program[key] = instrument
        by_program[key].notes.append(
            pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)
        )
    midi.write(str(path))
    return path


def test_an_encoded_piece_starts_and_ends_like_the_training_data(tmp_path: Path) -> None:
    from arrietty.training.orpheus_tokens import encode_midi

    TMIDIX = _tmidix()
    midi = _write_midi(tmp_path / "a.mid", [(0, 0.0, 0.5, 60, 100), (0, 0.5, 1.0, 64, 100)])
    tokens = encode_midi(TMIDIX, midi)
    assert tokens[0] == START_TOKEN
    assert tokens[-1] == END_TOKEN
    assert all(0 <= token < PAD_TOKEN for token in tokens)


def test_a_long_rest_is_clipped_to_four_seconds(tmp_path: Path) -> None:
    """Deltas are clipped at 255 grid units. A ten-second rest becomes 4.08 seconds,
    silently."""
    from arrietty.training.orpheus_tokens import encode_midi

    TMIDIX = _tmidix()
    midi = _write_midi(tmp_path / "gap.mid", [(0, 0.0, 0.5, 60, 100), (0, 10.5, 11.0, 62, 100)])
    tokens = encode_midi(TMIDIX, midi)
    deltas = [token for token in tokens if token < 256]
    assert 255 in deltas
    onsets = [note[1] for note in decode_tokens(tokens)]
    assert onsets[-1] - onsets[0] == 255 * 16


# --- the prime ---


def test_an_empty_prime_is_the_start_token_and_a_zero_delta() -> None:
    from arrietty.training.orpheus import build_prime

    assert build_prime(None, OrpheusConfig()) == [START_TOKEN, 0]
    assert build_prime(None, OrpheusConfig(add_outro=True)) == [START_TOKEN, 0, OUTRO_TOKEN]


# --- config ---


def test_the_example_config_validates() -> None:
    validate_orpheus_config(_config())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"prime_tokens": 0}, "prime_tokens"),
        ({"prime_tokens": MAX_PRIME_TOKENS + 1}, "prime_tokens"),
        ({"generate_tokens": SEQ_LEN + 1}, "generate_tokens"),
        ({"temperature": 0.0}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_orpheus_config(_config(**overrides))


def test_a_missing_prime_is_refused() -> None:
    with pytest.raises(ConfigError, match="Prime MIDI does not exist"):
        validate_orpheus_config(_config(prime_midi=Path("nowhere.mid")))


def test_the_config_survives_being_written_back_out() -> None:
    from arrietty.config_io import dump_run_config

    text = dump_run_config(_config(prime_midi=Path("/tmp/seed.mid")))
    assert "seed.mid" in text and "PosixPath" not in text and "WindowsPath" not in text


# --- provisioning and vendoring ---


def test_both_checkpoints_are_pinned_by_digest() -> None:
    from arrietty.orpheus_assets import CHECKPOINTS, REVISION

    assert len(REVISION) == 40
    for filename, size, sha in CHECKPOINTS.values():
        assert filename.endswith(".pth") and size > 1_000_000_000 and len(sha) == 64


def test_the_vendored_tree_carries_both_licences() -> None:
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    assert "Apache License" in (VENDOR / "LICENSE").read_text(encoding="utf-8")[:200]
    assert "MIT License" in (VENDOR / "LICENSE-x-transformers").read_text(encoding="utf-8")[:50]
    for name in VENDOR_CONTRACTS["orpheus"].required_files:
        assert (VENDOR / name).is_file()


# --- the backend module ---


def test_the_adapter_targets_x_transformers_naming() -> None:
    assert backend.ADAPTER_TARGETS == "to_q,to_k,to_v,to_out"


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert backend_attribute("orpheus", "READINESS") is backend.READINESS


def test_the_prime_is_an_inference_control_only() -> None:
    assert "prime" not in {edge["source"] for edge in backend.build_template_extra_edges()}
    assert "prime" in {edge["source"] for edge in backend.build_inference_extra_edges()}


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/orpheus.py",
        "src/arrietty/configs/orpheus.py",
        "src/arrietty/assets/orpheus.py",
        "src/arrietty/training/orpheus.py",
        "src/arrietty/training/orpheus_data.py",
        "src/arrietty/training/orpheus_runtime.py",
        "src/arrietty/training/orpheus_tokens.py",
    ):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
