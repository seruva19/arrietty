"""Tests for the Anticipatory Music Transformer backend.

These tests cover infill controls, control extraction, and event-triple arithmetic.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_anticipatory import (
    CONTROL_MODES,
    TRAIN_CONTROL_MODES,
    validate_anticipatory_config,
)
from arrietty.model_backends import anticipatory as backend
from arrietty.training.anticipatory_data import EVENT_SIZE

ROOT = Path(__file__).resolve().parent.parent


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "anticipatory" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.anticipatory, key, value)
    return config


# --- config ---


def test_the_example_config_validates() -> None:
    validate_anticipatory_config(_config())


def test_the_context_must_hold_whole_events() -> None:
    """A window that cuts a triple shifts the role of every field after it."""
    with pytest.raises(ConfigError, match="multiple of 3"):
        validate_anticipatory_config(_config(context_length=1024))
    validate_anticipatory_config(_config(context_length=1023))


def test_the_context_cannot_exceed_the_released_positions() -> None:
    with pytest.raises(ConfigError, match="1024 positions"):
        validate_anticipatory_config(_config(context_length=2046))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"control_ratio": 1.0}, "control_ratio"),
        ({"control_ratio": -0.1}, "control_ratio"),
        ({"train_control_mode": "magic"}, "train_control_mode"),
        ({"infill_end": 1.0}, "infill_end must be after"),
        ({"infill_start": -1.0}, "cannot be negative"),
        ({"control_mode": "magic"}, "control_mode"),
        ({"top_p": 0.0}, "top_p"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_anticipatory_config(_config(**overrides))


def test_instrument_control_needs_instruments() -> None:
    """Which instrument becomes the control is the whole conditioning signal."""
    with pytest.raises(ConfigError, match="needs control_instruments"):
        validate_anticipatory_config(_config(train_control_mode="instruments"))
    validate_anticipatory_config(
        _config(train_control_mode="instruments", control_instruments=(0,))
    )


def test_control_instruments_are_midi_programs() -> None:
    with pytest.raises(ConfigError, match="MIDI programs"):
        validate_anticipatory_config(
            _config(train_control_mode="instruments", control_instruments=(200,))
        )


# --- the backend module ---


def test_lora_targets_use_the_gpt2_naming() -> None:
    assert backend.ADAPTER_TARGETS == "c_attn,c_proj"
    assert "q_proj" not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "Apache-2.0" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("anticipatory", "READINESS") is backend.READINESS


def test_the_controls_node_is_required_not_optional() -> None:
    """Without controls the run trains a plain LM that cannot infill, so the workflow
    should not let the node be left off."""
    definitions = backend.build_node_definitions(ROOT, {"anticipatory_checkpoints": "checkpoints"})
    trainer = definitions[backend.TRAINER_NODE_TYPE]
    conditioning = next(
        port for port in trainer["inputs"] if port["key"] == "conditioning"
    )
    assert conditioning["required"] is True


def test_the_node_surface_exposes_infilling() -> None:
    definitions = backend.build_node_definitions(ROOT, {"anticipatory_checkpoints": "checkpoints"})
    infill = {field["key"] for field in definitions["anticipatory_infill"]["fields"]}
    assert {"infill_start", "infill_end", "control_mode", "source_midi_path"} <= infill

    controls = definitions["anticipatory_controls"]["fields"]
    mode = next(field for field in controls if field["key"] == "train_control_mode")
    assert set(mode["options"]) == set(TRAIN_CONTROL_MODES)

    surrounding = next(
        field for field in definitions["anticipatory_infill"]["fields"]
        if field["key"] == "control_mode"
    )
    assert set(surrounding["options"]) == set(CONTROL_MODES)


def test_all_four_released_sizes_are_offered() -> None:
    from arrietty.anticipatory_assets import REPOS
    from arrietty.config_anticipatory import VARIANTS

    definitions = backend.build_node_definitions(ROOT, {"anticipatory_checkpoints": "checkpoints"})
    options = next(
        field for field in definitions[backend.MODEL_NODE_TYPE]["fields"]
        if field["key"] == "model_variant"
    )["options"]
    assert set(options) == set(VARIANTS) == set(REPOS)


def test_the_weights_revisions_are_pinned() -> None:
    from arrietty.anticipatory_assets import REPOS

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40, "a moving branch makes a run unreproducible"
        assert all(character in "0123456789abcdef" for character in revision)


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/anticipatory.py",
        "src/arrietty/configs/anticipatory.py",
        "src/arrietty/assets/anticipatory.py",
        "src/arrietty/training/anticipatory.py",
        "src/arrietty/training/anticipatory_data.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


def test_anticipatory_training_evidence_uses_real_optimizer_boundary() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.anticipatory import _optimizer_step, _training_state_audit

    class TinyAnticipatory(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Linear(3, 2)
            self.base.requires_grad_(False)
            self.lora_A = torch.nn.Parameter(torch.ones(2, 2))
            self.lora_B = torch.nn.Parameter(torch.zeros(2, 2))
            self.register_buffer("fixed", torch.tensor(1.0))

        def forward(self, value):
            return self.base(value) + value[:, :2] @ self.lora_A @ self.lora_B

    model = TinyAnticipatory()
    trainable = [value for value in model.parameters() if value.requires_grad]
    before = _training_state_audit(model)
    optimizer = torch.optim.AdamW(trainable, lr=0.05, weight_decay=0.0)
    model(torch.ones(1, 3)).square().mean().backward()
    norm, learning_rate = _optimizer_step(optimizer, trainable, 1.0)
    after = _training_state_audit(model)
    assert math.isfinite(norm) and norm > 0 and learning_rate == 0.05
    assert before["frozen_sha256"] == after["frozen_sha256"]
    assert before["trainable"]["lora_B"] != after["trainable"]["lora_B"]


def test_anticipatory_optimizer_rejects_zero_gradient_before_update() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.anticipatory import _optimizer_step

    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    (parameter.sum() * 0).backward()
    with pytest.raises(ConfigError, match="gradient norm must be finite and positive"):
        _optimizer_step(optimizer, [parameter], 1.0)
    assert torch.equal(parameter, torch.ones(2))


# --- the data path ---


def test_control_extraction_preserves_every_event() -> None:
    """Extraction splits the stream; it must not drop or duplicate an event."""
    pytest.importorskip("anticipation")
    from arrietty.training.anticipatory_data import extract_controls

    # A plausible stream: 12 events of (time, duration, note) in the released offsets.
    events = []
    for index in range(12):
        events.extend([index * 25, 10024, 11060 + index])

    for mode, rate in (("random", 0.5), ("spans", 0.5)):
        kept, controls = extract_controls(events, mode, rate, [])
        assert len(kept) % EVENT_SIZE == 0 and len(controls) % EVENT_SIZE == 0
        assert (len(kept) + len(controls)) == len(events), mode


def test_a_zero_ratio_extracts_no_controls() -> None:
    pytest.importorskip("anticipation")
    from arrietty.training.anticipatory_data import extract_controls

    events = [0, 10024, 11060, 25, 10024, 11062]
    kept, controls = extract_controls(events, "random", 0.0, [])
    assert kept == events and controls == []


def test_an_unknown_extraction_mode_is_refused() -> None:
    pytest.importorskip("anticipation")
    from arrietty.training.anticipatory_data import extract_controls

    with pytest.raises(ConfigError, match="Unknown anticipatory control mode"):
        extract_controls([0, 10024, 11060], "magic", 0.5, [])


def test_the_dataset_reports_a_missing_column(tmp_path: Path) -> None:
    from arrietty.training.anticipatory_data import AnticipatoryManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["wrong"])
        writer.writeheader()
        writer.writerow({"wrong": "a.mid"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="no 'midi_path' column"):
        AnticipatoryManifestDataset(config)


def test_a_missing_midi_file_is_named(tmp_path: Path) -> None:
    from arrietty.training.anticipatory_data import load_events

    with pytest.raises(ConfigError, match="is missing"):
        load_events(tmp_path / "absent.mid")


def test_manifest_first_row_routes_relative_midi_and_rejects_blank(tmp_path: Path) -> None:
    from arrietty.training.anticipatory_data import AnticipatoryManifestDataset

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path\npieces/song.mid\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    assert AnticipatoryManifestDataset(config).midi_path(0) == (tmp_path / "pieces/song.mid").resolve()

    manifest.write_text("midi_path\n\"\"\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="row 2 has no MIDI path"):
        AnticipatoryManifestDataset(config).midi_path(0)


def test_explicit_generation_source_bypasses_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty.training import anticipatory as training

    source = tmp_path / "explicit.mid"
    config = _config(source_midi_path=source)
    config.dataset.manifest_csv = tmp_path / "missing.csv"
    monkeypatch.setattr(
        training, "AnticipatoryManifestDataset",
        lambda *_args, **_kwargs: pytest.fail("explicit source must bypass the manifest"),
    )
    assert training._generation_source_path(config) == source


def test_saved_inference_workflow_binds_the_pinned_licensed_score() -> None:
    from arrietty.config_anticipatory import EXAMPLE_SOURCE, EXAMPLE_SOURCE_SHA256
    from arrietty.graph_compile import compile_graph_spec

    graph = json.loads(
        (ROOT / "configs/anticipatory/workflow-inference.json").read_text(encoding="utf-8")
    )
    infill = next(node for node in graph["nodes"] if node["id"] == "infill")
    assert infill["params"]["source_midi_path"] == EXAMPLE_SOURCE
    assert infill["params"]["score"] == ""
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert config.dataset.manifest_csv is None
    assert config.anticipatory.source_midi_path == ROOT / EXAMPLE_SOURCE
    assert hashlib.sha256(config.anticipatory.source_midi_path.read_bytes()).hexdigest() == EXAMPLE_SOURCE_SHA256


def test_packaged_example_score_is_used_when_checkout_asset_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty import config_anticipatory
    from arrietty.config_anticipatory import EXAMPLE_SOURCE

    bundled = tmp_path / "site-packages/arrietty/_vendor/MIDIDDSP"
    sample = bundled / "midi_example/ode_to_joy.mid"
    sample.parent.mkdir(parents=True)
    sample.write_bytes((ROOT / EXAMPLE_SOURCE).read_bytes())
    monkeypatch.setattr(config_anticipatory, "bundled_auxiliary_source", lambda _directory: bundled)
    config = config_anticipatory.AnticipatoryConfig.from_dict(
        {"source_midi_path": EXAMPLE_SOURCE}, base_dir=tmp_path
    )
    assert config.source_midi_path == sample


def test_source_checkout_example_is_used_from_another_project_root(tmp_path: Path) -> None:
    # Exercise the checkout feature in a child that imports the actual checkout.
    # The installed-suite parent keeps its installed module origins unchanged.
    code = r'''
from pathlib import Path
import sys

root, project = map(Path, sys.argv[1:])
sys.path.insert(0, str(root / "src"))
from arrietty import config_anticipatory
assert Path(config_anticipatory.__file__).resolve() == root / "src/arrietty/configs/anticipatory.py"
config_anticipatory.bundled_auxiliary_source = lambda _directory: project / "missing-installed-vendor"
config = config_anticipatory.AnticipatoryConfig.from_dict(
    {"source_midi_path": config_anticipatory.EXAMPLE_SOURCE}, base_dir=project,
)
assert config.source_midi_path == root / config_anticipatory.EXAMPLE_SOURCE
'''
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT), str(tmp_path)],
        cwd=tmp_path, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_custom_source_midi_is_not_hash_restricted(tmp_path: Path) -> None:
    from arrietty.config_anticipatory import AnticipatoryConfig

    custom = tmp_path / "my-score.mid"
    custom.write_bytes(b"user controlled")
    config = AnticipatoryConfig.from_dict(
        {"source_midi_path": custom.name}, base_dir=tmp_path
    )
    assert config.source_midi_path == custom


@pytest.mark.parametrize("control_mode", ["anticipate", "continue", "autoregress"])
def test_generated_span_merge_preserves_raw_source_events(
    tmp_path: Path, control_mode: str,
) -> None:
    """Every sampler mode uses the same merge: onset membership alone selects notes."""
    mido = pytest.importorskip("mido")
    from arrietty.training.anticipatory import _merge_generated_span

    source = mido.MidiFile(type=1, ticks_per_beat=480)
    metadata = mido.MidiTrack()
    metadata.extend([
        mido.MetaMessage("track_name", name="source metadata", time=0),
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        mido.MetaMessage("time_signature", numerator=7, denominator=8, time=0),
        mido.MetaMessage("marker", text="keep me", time=960),
    ])
    source.tracks.append(metadata)
    music = mido.MidiTrack()
    music.extend([
        mido.Message("program_change", channel=0, program=5, time=0),
        mido.Message("control_change", channel=0, control=1, value=73, time=0),
        mido.Message("note_on", channel=0, note=55, velocity=31, time=0),
        mido.Message("note_off", channel=0, note=55, velocity=0, time=240),
        # Onset before the one-second boundary, release inside the gap: preserve both.
        mido.Message("note_on", channel=0, note=57, velocity=47, time=480),
        mido.Message("note_off", channel=0, note=57, velocity=0, time=480),
        # Onset inside [1, 2): remove this pair only.
        mido.Message("note_on", channel=0, note=60, velocity=76, time=240),
        mido.Message("note_off", channel=0, note=60, velocity=0, time=240),
        mido.Message("note_on", channel=0, note=62, velocity=88, time=480),
        mido.Message("note_off", channel=0, note=62, velocity=0, time=240),
    ])
    source.tracks.append(music)
    drums = mido.MidiTrack()
    drums.extend([
        mido.Message("note_on", channel=9, note=36, velocity=109, time=0),
        mido.Message("note_off", channel=9, note=36, velocity=0, time=120),
    ])
    source.tracks.append(drums)
    source_path = tmp_path / f"source-{control_mode}.mid"
    source.save(source_path)

    decoded = mido.MidiFile(type=1, ticks_per_beat=480)
    decoded_track = mido.MidiTrack()
    decoded_track.extend([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        mido.Message("program_change", channel=2, program=40, time=0),
        mido.Message("note_on", channel=2, note=72, velocity=99, time=1200),
        mido.Message("note_off", channel=2, note=72, velocity=0, time=240),
        # A decoded onset outside the requested span must not enter the result.
        mido.Message("note_on", channel=2, note=74, velocity=100, time=960),
        mido.Message("note_off", channel=2, note=74, velocity=0, time=240),
    ])
    decoded.tracks.append(decoded_track)

    output = tmp_path / f"output-{control_mode}.mid"
    assert _merge_generated_span(source_path, decoded, output, start=1.0, end=2.0) == 1
    result = mido.MidiFile(output)

    meta = [(message.type, getattr(message, "text", None), message.time)
            for message in result.tracks[0] if message.is_meta]
    assert ("marker", "keep me", 960) in meta
    assert any(message.type == "time_signature" and message.numerator == 7 and message.denominator == 8
               for message in result.tracks[0])
    assert any(message.type == "control_change" and message.control == 1 and message.value == 73
               for track in result.tracks for message in track)

    notes = []
    programs = {channel: 0 for channel in range(16)}
    for track in result.tracks:
        tick = 0
        active = {}
        for message in track:
            tick += message.time
            if message.type == "program_change":
                programs[message.channel] = message.program
            elif message.type == "note_on" and message.velocity:
                active[(message.channel, message.note)] = (tick, message.velocity, programs[message.channel])
            elif message.type == "note_off" or (message.type == "note_on" and not message.velocity):
                item = active.pop((message.channel, message.note), None)
                if item:
                    notes.append((message.note, *item, tick, message.channel == 9))
    assert (55, 0, 31, 5, 240, False) in notes
    assert (57, 720, 47, 5, 1200, False) in notes  # boundary-crossing duration unchanged
    assert (62, 2160, 88, 5, 2400, False) in notes
    assert (36, 0, 109, 0, 120, True) in notes
    assert not any(note[0] == 60 for note in notes)
    assert any(note[0] == 72 and note[2] == 99 and note[3] == 40 and note[1] == 1200 for note in notes)
    assert not any(note[0] == 74 for note in notes)


def test_generation_sample_event_binds_resolved_adapter() -> None:
    from arrietty.training.anticipatory import _sample_payload

    payload = _sample_payload(
        midi_path=Path("result.mid"), wav_path=Path("result.wav"), notes=9,
        adapter=Path("relative-adapter"), span=(1.0, 2.0), mode="anticipate",
        generated_events=4, generated_notes=2, source_events=12, source_path=Path("source.mid"),
    )
    assert Path(payload["adapter"]).is_absolute()
    assert payload["mode"] == "anticipate" and payload["span_seconds"] == [1.0, 2.0]
    assert payload["generated_events"] == 4 and payload["generated_notes"] == 2


def test_generated_drums_reject_crossing_source_drum_collision(tmp_path: Path) -> None:
    mido = pytest.importorskip("mido")
    from arrietty.training.anticipatory import _merge_generated_span

    source = mido.MidiFile(type=1, ticks_per_beat=480)
    source.tracks.append(mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        # Starts before the one-second gap and remains active across the decoded onset.
        mido.Message("note_on", channel=9, note=38, velocity=81, time=720),
        mido.Message("note_off", channel=9, note=38, velocity=0, time=720),
    ]))
    source_path = tmp_path / "crossing-drum.mid"
    source.save(source_path)
    decoded = mido.MidiFile(type=1, ticks_per_beat=480)
    decoded.tracks.append(mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        mido.Message("note_on", channel=9, note=38, velocity=101, time=1080),
        mido.Message("note_off", channel=9, note=38, velocity=0, time=240),
    ]))
    with pytest.raises(ConfigError, match="overlap preserved source drums"):
        _merge_generated_span(source_path, decoded, tmp_path / "unsafe.mid", start=1.0, end=2.0)


def test_generated_drums_preserve_nonoverlapping_decoded_kit_programs(tmp_path: Path) -> None:
    mido = pytest.importorskip("mido")
    from arrietty.training.anticipatory import _merge_generated_span

    source = mido.MidiFile(type=1, ticks_per_beat=480)
    source.tracks.append(mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        mido.Message("program_change", channel=9, program=3, time=0),
    ]))
    source_path = tmp_path / "drum-kits.mid"
    source.save(source_path)
    decoded = mido.MidiFile(type=1, ticks_per_beat=480)
    decoded.tracks.append(mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        mido.Message("program_change", channel=9, program=0, time=0),
        mido.Message("note_on", channel=9, note=36, velocity=91, time=1056),
        mido.Message("note_off", channel=9, note=36, velocity=0, time=120),
        # A new kit starts at the exact tick the previous drum ends.
        mido.Message("program_change", channel=9, program=8, time=0),
        mido.Message("note_on", channel=9, note=42, velocity=103, time=0),
        mido.Message("note_off", channel=9, note=42, velocity=0, time=120),
    ]))
    output = tmp_path / "drum-kits-output.mid"
    assert _merge_generated_span(source_path, decoded, output, start=1.0, end=2.0) == 2

    result = mido.MidiFile(output)
    observed = []
    for track in result.tracks:
        program = 0
        for message in track:
            if getattr(message, "channel", None) != 9:
                continue
            if message.type == "program_change":
                program = message.program
            elif message.type == "note_on" and message.velocity:
                observed.append((message.note, message.velocity, program))
    assert observed == [(36, 91, 0), (42, 103, 8)]
    drum_programs = [message.program for track in result.tracks for message in track
                     if message.type == "program_change" and message.channel == 9]
    assert drum_programs[-1] == 3  # restore the preserved source kit after generation


def test_generated_drums_reject_persistent_source_channel_state(tmp_path: Path) -> None:
    mido = pytest.importorskip("mido")
    from arrietty.training.anticipatory import _merge_generated_span

    source = mido.MidiFile(type=1, ticks_per_beat=480)
    source.tracks.append(mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        # Channel-wide state set before the span would also affect generated drums.
        mido.Message("control_change", channel=9, control=64, value=127, time=240),
    ]))
    source_path = tmp_path / "drum-controller.mid"
    source.save(source_path)
    decoded = mido.MidiFile(type=1, ticks_per_beat=480)
    decoded.tracks.append(mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        mido.Message("note_on", channel=9, note=36, velocity=72, time=1056),
        mido.Message("note_off", channel=9, note=36, velocity=0, time=120),
    ]))
    with pytest.raises(ConfigError, match="persistent source channel-9 controller state"):
        _merge_generated_span(source_path, decoded, tmp_path / "unsafe-controller.mid", start=1.0, end=2.0)
