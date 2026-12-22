"""Contracts for the MIDI-LLM backend.

The released checkpoint is a stock Llama with a widened embedding table, so the
parts worth pinning are the vocabulary arithmetic and the sequence shape: a wrong
offset or a partial event triple corrupts every note that follows rather than one.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from arrietty.config import RunConfig
from arrietty.config_midi_llm import DEFAULT_SYSTEM_PROMPT, MidiLlmConfig
from arrietty.config_base import ConfigError
from arrietty.training.midi_llm_data import (
    EVENT_WIDTH,
    LLAMA_VOCAB_SIZE,
    MIDI_BOS_ID,
    MIDI_BOS_TOKEN,
    caption_prefix,
    collate_midi_llm,
    has_excessive_notes,
    trim_to_events,
)


ROOT = Path(__file__).resolve().parents[1]


class _Tokenizer:
    """Minimal stand-in: one row per word, offset away from the MIDI range."""

    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True, **_kwargs):
        return {"input_ids": [1 + index for index, _ in enumerate(text.split())]}


def _config(tmp_path: Path, rows: list[dict[str, str]], **section) -> RunConfig:
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption", "midi_path"])
        writer.writeheader()
        writer.writerows(rows)
    config = RunConfig.from_dict(
        {
            "project_name": "midi-llm-test",
            "output_dir": str(tmp_path / "runs"),
            "run_mode": "train",
            "dataset": {"manifest_csv": str(manifest)},
            "trainer": {
                "backend": "midi_llm",
                "model_variant": "midi-llm-1b",
                "checkpoints_dir": str(tmp_path / "checkpoints"),
            },
            "midi_llm": section,
        },
        base_dir=tmp_path,
    )
    return config


def test_midi_bos_sits_immediately_above_the_llama_vocabulary() -> None:
    assert MIDI_BOS_TOKEN == LLAMA_VOCAB_SIZE + MIDI_BOS_ID
    assert LLAMA_VOCAB_SIZE == 128256 and MIDI_BOS_ID == 55026


def test_trim_stops_at_the_first_row_outside_the_midi_range() -> None:
    tokens = [1, 2, 3, 4, 5, 6, MIDI_BOS_ID, 7, 8, 9]
    assert trim_to_events(tokens) == [1, 2, 3, 4, 5, 6]


def test_trim_discards_a_partial_event_triple() -> None:
    assert trim_to_events([1, 2, 3, 4, 5]) == [1, 2, 3]
    assert len(trim_to_events([1, 2, 3, 4])) % EVENT_WIDTH == 0


def test_trim_rejects_negative_rows_left_by_text_tokens() -> None:
    # A text-vocabulary row becomes negative after the offset is subtracted.
    assert trim_to_events([1, 2, 3, -5, 6, 7]) == [1, 2, 3]


def test_excessive_notes_guard_counts_events_per_onset() -> None:
    stacked = [7, 1, 60] * 5
    assert has_excessive_notes(stacked, limit=4)
    assert not has_excessive_notes(stacked, limit=5)
    spread = [1, 1, 60, 2, 1, 62, 3, 1, 64]
    assert not has_excessive_notes(spread, limit=1)


def test_caption_prefix_matches_the_released_prompt_shape(tmp_path: Path) -> None:
    config = _config(tmp_path, [{"caption": "a", "midi_path": "a.mid"}])
    rendered = caption_prefix(config, "  bright piano  ")
    assert rendered == f"{DEFAULT_SYSTEM_PROMPT}bright piano "
    assert rendered.endswith(" "), "training used a trailing space before the MIDI BOS row"


def test_dataset_masks_caption_tokens_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import arrietty.training.midi_llm_data as data_module

    monkeypatch.setattr(data_module, "midi_to_tokens", lambda _path: [10, 11, 12])
    midi = tmp_path / "song.mid"
    midi.write_bytes(b"stub")
    config = _config(tmp_path, [{"caption": "two words", "midi_path": "song.mid"}])
    dataset = data_module.MidiLlmManifestDataset(config, _Tokenizer())

    input_ids, labels = dataset[0]
    text_length = len(_Tokenizer()(caption_prefix(config, "two words"))["input_ids"])
    assert input_ids.tolist()[text_length] == MIDI_BOS_TOKEN
    assert input_ids.tolist()[text_length + 1 :] == [10 + LLAMA_VOCAB_SIZE, 11 + LLAMA_VOCAB_SIZE, 12 + LLAMA_VOCAB_SIZE]
    assert labels.tolist()[:text_length] == [-100] * text_length
    assert labels.tolist()[text_length] == MIDI_BOS_TOKEN, "the BOS row stays supervised"


def test_dataset_can_train_on_caption_tokens_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import arrietty.training.midi_llm_data as data_module

    monkeypatch.setattr(data_module, "midi_to_tokens", lambda _path: [10, 11, 12])
    (tmp_path / "song.mid").write_bytes(b"stub")
    config = _config(tmp_path, [{"caption": "two words", "midi_path": "song.mid"}], loss_on_text=True)
    _, labels = data_module.MidiLlmManifestDataset(config, _Tokenizer())[0]
    assert -100 not in labels.tolist()


def test_dataset_rejects_a_context_window_with_no_room_for_midi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import arrietty.training.midi_llm_data as data_module

    monkeypatch.setattr(data_module, "midi_to_tokens", lambda _path: [10, 11, 12])
    (tmp_path / "song.mid").write_bytes(b"stub")
    config = _config(tmp_path, [{"caption": "two words", "midi_path": "song.mid"}], context_length=64)
    config.midi_llm.context_length = 3  # below validation, exercised directly
    with pytest.raises(ConfigError, match="no room for MIDI"):
        data_module.MidiLlmManifestDataset(config, _Tokenizer())[0]


def test_dataset_reports_a_missing_column_rather_than_a_key_error(tmp_path: Path) -> None:
    import arrietty.training.midi_llm_data as data_module

    config = _config(tmp_path, [{"caption": "a", "midi_path": "a.mid"}])
    # Point the run at a manifest that lost the MIDI column.
    reduced = tmp_path / "reduced.csv"
    reduced.write_text("caption\nonly a caption\n", encoding="utf-8")
    config.dataset.manifest_csv = reduced
    with pytest.raises(ConfigError, match="required columns"):
        data_module.MidiLlmManifestDataset(config, _Tokenizer())


def test_collate_masks_padding_in_both_labels_and_attention() -> None:
    import torch

    items = [
        (torch.tensor([5, 6, 7]), torch.tensor([-100, 6, 7])),
        (torch.tensor([8]), torch.tensor([8])),
    ]
    inputs, labels, attention = collate_midi_llm(items, pad_token_id=99)
    assert inputs.tolist() == [[5, 6, 7], [8, 99, 99]]
    assert labels.tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert attention.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_config_validation_rejects_impossible_sampling(tmp_path: Path) -> None:
    from arrietty.config_midi_llm import validate_midi_llm_config

    config = _config(tmp_path, [{"caption": "a", "midi_path": "a.mid"}])
    validate_midi_llm_config(config)
    config.midi_llm.top_p = 1.5
    with pytest.raises(ConfigError, match="sampling controls"):
        validate_midi_llm_config(config)


def test_example_config_parses_and_declares_the_backend() -> None:
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "midi_llm" / "example.yaml")
    assert config.trainer.backend == "midi_llm"
    assert config.midi_llm.caption_column == "caption"
    assert config.eval.style_prompt


def test_defaults_round_trip_through_the_config_section(tmp_path: Path) -> None:
    section = MidiLlmConfig.from_dict({}, base_dir=tmp_path)
    assert section.system_prompt == DEFAULT_SYSTEM_PROMPT
    assert section.context_length == 2048 and not section.loss_on_text


def test_tokens_to_midi_separates_events_from_notes(tmp_path: Path) -> None:
    """The decoder can drop events, so the two counts must not be conflated."""
    from arrietty.training.midi_llm_data import midi_to_tokens, tokens_to_midi

    pretty_midi = pytest.importorskip("pretty_midi")
    pytest.importorskip("anticipation")

    source = tmp_path / "source.mid"
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    instrument = pretty_midi.Instrument(program=0)
    for step, pitch in enumerate([60, 62, 64, 65]):
        instrument.notes.append(
            pretty_midi.Note(velocity=90, pitch=pitch, start=step * 0.5, end=step * 0.5 + 0.4)
        )
    midi.instruments.append(instrument)
    midi.write(str(source))

    tokens = midi_to_tokens(source)
    events, note_events = tokens_to_midi(tokens, tmp_path / "out.mid")
    assert events == len(tokens) // EVENT_WIDTH
    assert note_events > 0
    assert (tmp_path / "out.mid").is_file()

    # Every note-on must be matched, or the file would be malformed.
    mido = pytest.importorskip("mido")
    written = mido.MidiFile(str(tmp_path / "out.mid"))
    ons = [m for t in written.tracks for m in t if m.type == "note_on" and m.velocity > 0]
    offs = [m for t in written.tracks for m in t if m.type == "note_off"]
    assert len(ons) == note_events == len(offs)


def test_generation_passes_an_explicit_attention_mask() -> None:
    """pad_token falls back to EOS, so the mask cannot be inferred and must be sent."""
    source = Path("src/arrietty/training/midi_llm.py").read_text(encoding="utf-8")
    assert "attention_mask=attention_mask" in source
    assert "torch.ones_like(input_ids)" in source
