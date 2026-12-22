"""Tests for the Pop2Piano backend.

The centrepiece is the label encoder. The released forward tokenizer writes TOKEN_TIME
as an absolute index while the decoder accumulates it as a delta, so labels built the
obvious way would train the model on a time encoding it never emits - with no error
anywhere. These tests pin the delta encoding and the chunk geometry against a fake
tokenizer, so they run without the weights.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arrietty.config import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_pop2piano import (
    COMPOSER_COUNT,
    EXAMPLE_SOURCE,
    Pop2PianoConfig,
    valid_composer,
    validate_pop2piano_config,
)
from arrietty.model_backends import pop2piano as backend
from arrietty.training.pop2piano_tokens import (
    BEATS_PER_CHUNK,
    CUTOFF_TIME_IDX,
    beat_indices,
    encode_chunk,
    notes_to_chunks,
)

ROOT = Path(__file__).resolve().parent.parent


class FakeTokenizer:
    """The released id layout: specials, then note, velocity and time ranges.

    Only the mapping matters for these tests, so this replaces the real tokenizer
    without downloading the model.
    """

    eos_token = 1
    _BASE = {"TOKEN_SPECIAL": 0, "TOKEN_NOTE": 4, "TOKEN_VELOCITY": 132, "TOKEN_TIME": 134}

    def _convert_token_to_id(self, number: int, kind: str) -> int:
        return self._BASE[kind] + int(number)


@pytest.fixture
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


class Note:
    def __init__(self, start: float, end: float, pitch: int, velocity: int = 77) -> None:
        self.start, self.end, self.pitch, self.velocity = start, end, pitch, velocity


# --- beat lookup ---


def test_beat_indices_pick_the_nearest_grid_point() -> None:
    grid = np.arange(0.0, 5.0, 0.5)
    found = beat_indices(np.array([0.0, 0.24, 0.26, 1.0, 4.9]), grid)
    assert found.tolist() == [0, 0, 1, 2, 9]


def test_beat_indices_stay_inside_the_grid() -> None:
    grid = np.arange(0.0, 2.0, 0.5)
    found = beat_indices(np.array([-1.0, 99.0]), grid)
    assert found.min() >= 0 and found.max() <= len(grid) - 1


# --- chunking ---


def test_a_note_belongs_to_the_chunk_its_onset_falls_in() -> None:
    grid = np.arange(0.0, 40.0) * 0.5
    # Onsets at beats 0, 7, 8 and 20 -> chunks 0, 0, 1 and 2 at 8 beats per chunk.
    notes = [Note(b * 0.5, (b + 1) * 0.5, 60 + i) for i, b in enumerate((0, 7, 8, 20))]
    chunks = notes_to_chunks(notes, grid, chunks=3)
    assert [len(c) for c in chunks] == [2, 1, 1]
    assert chunks[0][0][0] == 0 and chunks[0][1][0] == 7
    # The third note starts a new chunk, so its relative onset is 0, not 8.
    assert chunks[1][0][0] == 0
    assert chunks[2][0][0] == 20 - 2 * BEATS_PER_CHUNK


def test_an_offset_is_clamped_to_the_cutoff() -> None:
    """The decoder bounds a note that outlives its chunk; the encoder must match."""
    grid = np.arange(0.0, 60.0) * 0.5
    chunks = notes_to_chunks([Note(0.0, 20.0, 60)], grid, chunks=1)
    assert chunks[0][0][1] == CUTOFF_TIME_IDX


def test_a_zero_length_note_still_gets_an_offset() -> None:
    """An onset the decoder never closes would leak into the next note."""
    grid = np.arange(0.0, 20.0) * 0.5
    chunks = notes_to_chunks([Note(1.0, 1.0, 60)], grid, chunks=1)
    onset, offset, _pitch = chunks[0][0]
    assert offset > onset


def test_notes_outside_the_kept_chunks_are_dropped() -> None:
    grid = np.arange(0.0, 40.0) * 0.5
    chunks = notes_to_chunks([Note(19.0, 19.5, 60)], grid, chunks=1)
    assert chunks == [[]]


def test_no_notes_still_yields_one_sequence_per_chunk() -> None:
    assert notes_to_chunks([], np.arange(0.0, 4.0), chunks=3) == [[], [], []]


# --- the encoding itself ---


def _times(tokens: list[int]) -> list[int]:
    return [token - FakeTokenizer._BASE["TOKEN_TIME"] for token in tokens if token >= 134]


def test_token_time_is_a_delta_not_an_absolute_index(tokenizer) -> None:
    """The whole reason this module exists.

    `Pop2PianoTokenizer.encode_plus` emits absolute indices; `token_time_to_note` in
    the decoder does `current_idx += number`. Onsets at beats 0, 1, 2, 3 must therefore
    be written 0, 1, 1, 1 - not 0, 1, 2, 3.
    """
    triples = [(beat, beat + 1, 60 + beat) for beat in range(4)]
    tokens = encode_chunk(triples, tokenizer)
    assert _times(tokens) == [0, 1, 1, 1, 1], "absolute indices would read 0, 1, 2, 3"


def test_the_stream_ends_with_eos(tokenizer) -> None:
    tokens = encode_chunk([(0, 1, 60)], tokenizer)
    assert tokens[-1] == FakeTokenizer.eos_token


def test_an_empty_chunk_is_just_eos(tokenizer) -> None:
    assert encode_chunk([], tokenizer) == [FakeTokenizer.eos_token]


def test_velocity_is_binary_and_only_emitted_on_change(tokenizer) -> None:
    """1 opens a note and 0 closes it; the decoder restores a fixed velocity."""
    tokens = encode_chunk([(0, 2, 60), (0, 2, 64)], tokenizer)
    velocities = [t - 132 for t in tokens if 132 <= t < 134]
    assert velocities == [1, 0], "two notes opening together need one velocity token"


def test_every_pitch_is_opened_and_closed(tokenizer) -> None:
    triples = [(0, 3, 60), (1, 4, 67)]
    tokens = encode_chunk(triples, tokenizer)
    notes = [t - 4 for t in tokens if 4 <= t < 132]
    assert sorted(notes) == [60, 60, 67, 67]


# --- config ---


def _config(**overrides):
    config = load_run_config(ROOT / "configs" / "pop2piano" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.pop2piano, key, value)
    return config


def test_the_example_config_validates() -> None:
    validate_pop2piano_config(_config())


def test_composer_names_are_checked() -> None:
    assert valid_composer("composer1") and valid_composer(f"composer{COMPOSER_COUNT}")
    assert not valid_composer(f"composer{COMPOSER_COUNT + 1}")
    assert not valid_composer("composer0")
    assert not valid_composer("bach")
    with pytest.raises(ConfigError, match="composer1"):
        validate_pop2piano_config(_config(composer="bach"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_chunks": 0}, "max_chunks"),
        ({"max_label_length": 4}, "too small"),
        ({"num_beams": 0}, "num_beams"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_pop2piano_config(_config(**overrides))


# --- the backend module ---


def test_lora_targets_use_the_t5_naming() -> None:
    assert backend.ADAPTER_TARGETS == "q,k,v,o"
    assert "q_proj" not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("pop2piano", "READINESS") is backend.READINESS


def test_the_node_surface_describes_a_paired_audio_to_score_model() -> None:
    definitions = backend.build_node_definitions(ROOT, {"pop2piano_checkpoints": "checkpoints"})
    pairing = {field["key"] for field in definitions["pop2piano_pairing"]["fields"]}
    assert {"source_audio", "audio_column", "midi_column"} <= pairing, "the dataset is paired"

    style = definitions["pop2piano_style"]["fields"]
    composer = next(field for field in style if field["key"] == "composer")
    assert len(composer["options"]) == COMPOSER_COUNT
    assert "top_p" not in {field["key"] for field in style}


def test_inference_node_binds_the_pinned_example_recording() -> None:
    definitions = backend.build_node_definitions(ROOT, {"pop2piano_checkpoints": "checkpoints"})
    source = next(
        field for field in definitions["pop2piano_pairing"]["fields"]
        if field["key"] == "source_audio"
    )
    assert source["default"] == EXAMPLE_SOURCE


def test_packaged_example_recording_is_used_when_checkout_asset_is_absent(tmp_path: Path, monkeypatch) -> None:
    import arrietty.config_pop2piano as config_pop2piano

    bundled = tmp_path / "site-packages" / "arrietty" / "_vendor" / "ArriettyExamples"
    sample = bundled / "synthetic_phrase.wav"
    sample.parent.mkdir(parents=True)
    sample.write_bytes((ROOT / EXAMPLE_SOURCE).read_bytes())
    monkeypatch.setattr(config_pop2piano, "bundled_auxiliary_source", lambda _directory: bundled)

    config = Pop2PianoConfig.from_dict({"source_audio": EXAMPLE_SOURCE}, base_dir=tmp_path / "project")
    assert config.source_audio == sample


def test_custom_source_audio_is_not_rewritten_or_hash_restricted(tmp_path: Path) -> None:
    custom = tmp_path / "my-own.wav"
    custom.write_bytes(b"user-controlled recording")
    config = Pop2PianoConfig.from_dict({"source_audio": "my-own.wav"}, base_dir=tmp_path)
    assert config.source_audio == custom


def test_changed_canonical_example_is_rejected(tmp_path: Path) -> None:
    changed = tmp_path / EXAMPLE_SOURCE
    changed.parent.mkdir(parents=True)
    changed.write_bytes(b"changed audio")
    with pytest.raises(ConfigError, match="Pinned Pop2Piano example recording changed"):
        Pop2PianoConfig.from_dict({"source_audio": EXAMPLE_SOURCE}, base_dir=tmp_path)


def test_inference_graph_compiles_with_bound_example_and_no_manifest(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(ROOT, "pop2piano")
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=ROOT).config

    assert config.run_mode == "generate"
    assert config.dataset.manifest_csv is None
    assert config.pop2piano.source_audio == ROOT / EXAMPLE_SOURCE


def test_explicit_source_is_preflighted_before_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.pop2piano as runtime

    source = tmp_path / "source.wav"
    source.touch()
    config = _config(source_audio=source)
    config.dataset.manifest_csv = tmp_path / "does-not-exist.csv"
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(device=lambda value: value, manual_seed=lambda _value: None)
    )
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=object))
    monkeypatch.setattr(
        runtime, "_load",
        lambda _config: (_ for _ in ()).throw(RuntimeError("model-load boundary reached")),
    )
    with pytest.raises(RuntimeError, match="model-load boundary reached"):
        runtime.generate_pop2piano(
            config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None
        )


def test_training_still_requires_a_paired_manifest(tmp_path: Path) -> None:
    config = _config(source_audio=tmp_path / "source.wav")
    config.dataset.manifest_csv = None
    config.run_mode = "train"
    with pytest.raises(ConfigError, match=r"requires dataset\.manifest_csv"):
        validate_pop2piano_config(config)


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/pop2piano.py",
        "src/arrietty/configs/pop2piano.py",
        "src/arrietty/assets/pop2piano.py",
        "src/arrietty/training/pop2piano.py",
        "src/arrietty/training/pop2piano_data.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.pop2piano_assets import REPOS

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40


# --- the dataset ---


def test_the_dataset_requires_both_columns(tmp_path: Path) -> None:
    from arrietty.training.pop2piano_data import Pop2PianoManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path"])
        writer.writeheader()
        writer.writerow({"audio_path": "a.wav"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="paired audio and piano MIDI"):
        Pop2PianoManifestDataset(config, processor=None)


def test_generation_reports_the_selected_missing_file_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.pop2piano as backend

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,midi_path\nmissing.wav,missing.mid\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "_load", lambda _config: pytest.fail("weights loaded"))
    with pytest.raises(ConfigError, match=r"row 2 audio file is missing: .*missing\.wav"):
        backend.generate_pop2piano(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


def test_a_valid_minimal_row_routes_both_relative_paths(tmp_path: Path) -> None:
    from arrietty.training.pop2piano_data import Pop2PianoManifestDataset

    (tmp_path / "source.wav").touch()
    (tmp_path / "score.mid").touch()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,midi_path\nsource.wav,score.mid\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = Pop2PianoManifestDataset(config, processor=None)
    assert dataset.audio_path(0) == tmp_path / "source.wav"
    assert dataset.midi_path(0) == tmp_path / "score.mid"


def test_generation_accepts_audio_only_manifest_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.pop2piano as backend

    source = tmp_path / "source.wav"
    source.touch()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path\nsource.wav\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(
        backend, "_load",
        lambda _config: (_ for _ in ()).throw(RuntimeError("model-load boundary reached")),
    )
    with pytest.raises(RuntimeError, match="model-load boundary reached"):
        backend.generate_pop2piano(
            config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None
        )


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (None, "Pop2Piano manifest is missing"),
        ("midi_path\nscore.mid\n", "generation needs audio"),
        ("audio_path\n\n", "Pop2Piano manifest is empty"),
        ("audio_path,midi_path\n,score.mid\n", "row 2 has no audio path"),
    ],
)
def test_generation_manifest_errors_are_clear(tmp_path: Path, contents: str | None, message: str) -> None:
    from arrietty.training.pop2piano_data import Pop2PianoManifestDataset

    manifest = tmp_path / "manifest.csv"
    if contents is not None:
        manifest.write_text(contents, encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match=message):
        dataset = Pop2PianoManifestDataset(config, processor=None, require_midi=False)
        dataset.audio_path(0)
