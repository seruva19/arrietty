"""Tests for the Coconet backend.

The suite covers architecture details, the categorical pitch axis, and the loss:

* the asymmetric `SAME` padding of the two 2x2 layers,
* the pitch axis as the categorical one,
* upstream's loss, which is not the masked-only one it looks like.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import types
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_coconet import (
    COMPLETION_MODES,
    EXAMPLE_SOURCE,
    EXAMPLE_SOURCE_SHA256,
    CoconetConfig,
    validate_coconet_config,
)
from arrietty.model_backends import coconet as backend
from arrietty.training import coconet_model as model_module

ROOT = Path(__file__).resolve().parent.parent
torch = pytest.importorskip("torch")


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "coconet" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.coconet, key, value)
    return config


# --- the port's geometry ---


def test_the_released_geometry_is_fixed() -> None:
    """None of this is configurable: the model cannot represent anything else."""
    assert (model_module.NUM_LAYERS, model_module.NUM_FILTERS) == (64, 128)
    assert model_module.NUM_INSTRUMENTS == 4
    assert model_module.NUM_PITCHES == 46
    assert (model_module.MIN_PITCH, model_module.MAX_PITCH) == (36, 81)
    assert model_module.MAX_PITCH - model_module.MIN_PITCH + 1 == model_module.NUM_PITCHES


def test_the_architecture_matches_upstreams_straight() -> None:
    layers = model_module.straight_layers()
    assert len(layers) == model_module.NUM_LAYERS
    assert layers[0] == (3, 3, 2 * model_module.NUM_INSTRUMENTS, model_module.NUM_FILTERS)
    # Entry plus body plus the two 2x2 layers.
    assert all(kernel == 3 for kernel, _kw, _i, _o in layers[:-2])
    assert all(kernel == 2 for kernel, _kw, _i, _o in layers[-2:])
    assert layers[-1][3] == model_module.NUM_INSTRUMENTS


def test_same_padding_is_asymmetric_for_even_kernels() -> None:
    """The decisive port detail. Symmetric padding on the 2x2 layers does not drift -
    it changes the output width from 46 to 47 and fails outright."""
    assert model_module.same_padding(3) == (1, 1, 1, 1)
    assert model_module.same_padding(2) == (0, 1, 0, 1)
    assert model_module.same_padding(1) == (0, 0, 0, 0)


def test_the_input_depth_is_pianoroll_plus_mask() -> None:
    """Eight channels: four voices of pitch, four of context."""
    assert model_module.straight_layers()[0][2] == 2 * model_module.NUM_INSTRUMENTS


# --- the objective ---


def test_the_loss_is_upstreams_total_not_the_masked_only_one() -> None:
    """Upstream sums over every slot and rescales by the masked fraction. It computes a
    masked-only version too, but only optimises it when `optimize_mask_only` is set,
    and the released config does not set it."""
    batch, voices, steps, pitches = 1, 4, 8, model_module.NUM_PITCHES
    rolls = torch.zeros(batch, voices, steps, pitches)
    rolls[..., 0] = 1.0
    # A confident, correct prediction everywhere: the NLL per slot is ~0.
    logits = torch.full((batch, voices, steps, pitches), -20.0)
    logits[..., 0] = 20.0
    masks = torch.zeros_like(rolls)
    masks[:, :, : steps // 2, :] = 1.0

    loss = float(model_module.masked_nll(logits, rolls, masks))
    assert loss == pytest.approx(0.0, abs=1e-4)

    # Wrong everywhere: the loss must reflect the rescale, which is T*I/masked_slots.
    wrong = torch.full((batch, voices, steps, pitches), -20.0)
    wrong[..., 1] = 20.0
    rescaled = float(model_module.masked_nll(wrong, rolls, masks, rescale=True))
    plain = float(model_module.masked_nll(wrong, rolls, masks, rescale=False))
    masked_slots = float(masks[:, :, :, 0].sum())
    assert rescaled == pytest.approx(plain * (steps * voices) / masked_slots, rel=1e-4)


def test_the_categorical_axis_is_pitch() -> None:
    """One pitch per voice per step. A softmax over time or voice would be a different
    model entirely, and would still train."""
    batch, voices, steps, pitches = 1, 4, 4, model_module.NUM_PITCHES
    rolls = torch.zeros(batch, voices, steps, pitches)
    rolls[..., 3] = 1.0
    masks = torch.ones_like(rolls)
    # Uniform logits: the NLL per slot must be ln(num_pitches), not ln(steps) or ln(4).
    logits = torch.zeros(batch, voices, steps, pitches)
    loss = float(model_module.masked_nll(logits, rolls, masks, rescale=False))
    assert loss == pytest.approx(math.log(pitches), rel=1e-4)


def test_an_empty_mask_does_not_divide_by_zero() -> None:
    rolls = torch.zeros(1, 4, 4, model_module.NUM_PITCHES)
    rolls[..., 0] = 1.0
    logits = torch.zeros_like(rolls)
    loss = float(model_module.masked_nll(logits, rolls, torch.zeros_like(rolls)))
    assert math.isfinite(loss)


# --- the masks, which are the capability ---


def test_a_mask_is_constant_across_pitch() -> None:
    """A slot is one categorical variable: hiding some of a voice's pitches at one
    timestep would pose a puzzle the representation cannot express."""
    from arrietty.training.coconet import random_masks

    torch.manual_seed(0)
    masks = random_masks((2, 4, 16, model_module.NUM_PITCHES), 0.5, "cpu")
    assert masks.shape == (2, 4, 16, model_module.NUM_PITCHES)
    first = masks[..., :1]
    assert torch.equal(masks, first.expand_as(masks))


def test_harmonize_keeps_the_soprano_and_frees_the_rest() -> None:
    from arrietty.training.coconet import outer_mask

    mask = outer_mask((1, 4, 16, 46), _config(completion_mode="harmonize").coconet, "cpu")
    assert float(mask[:, 0].sum()) == 0.0, "voice 0 is the given soprano"
    assert float(mask[:, 1:].sum()) == 3 * 16 * 46


def test_inpaint_frees_a_span_across_all_voices() -> None:
    from arrietty.training.coconet import outer_mask

    section = _config(completion_mode="inpaint", inpaint_start=4, inpaint_end=8).coconet
    mask = outer_mask((1, 4, 16, 46), section, "cpu")
    assert float(mask[:, :, :4].sum()) == 0.0
    assert float(mask[:, :, 4:8].sum()) == 4 * 4 * 46
    assert float(mask[:, :, 8:].sum()) == 0.0


def test_the_gibbs_schedule_anneals_downwards() -> None:
    from arrietty.training.coconet import yao_schedule

    section = _config().coconet
    values = [yao_schedule(step, 20, section) for step in range(20)]
    assert values[0] == pytest.approx(section.schedule_pmax)
    assert values[-1] == pytest.approx(section.schedule_pmin)
    assert all(later <= earlier + 1e-9 for earlier, later in zip(values, values[1:]))


def test_saved_inference_workflow_compiles_with_pinned_soprano() -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = json.loads(
        (ROOT / "configs/coconet/workflow-inference.json").read_text(encoding="utf-8")
    )
    completion = next(node for node in graph["nodes"] if node["id"] == "completion")
    assert completion["params"]["midi_source"] == EXAMPLE_SOURCE
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert config.dataset.manifest_csv is None
    assert config.coconet.midi_source == ROOT / EXAMPLE_SOURCE
    assert hashlib.sha256(config.coconet.midi_source.read_bytes()).hexdigest() == EXAMPLE_SOURCE_SHA256


def test_packaged_example_score_is_used_when_checkout_asset_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty import config_coconet

    bundled = tmp_path / "site-packages/arrietty/_vendor/ArriettyExamples"
    sample = bundled / "synthetic_phrase.mid"
    sample.parent.mkdir(parents=True)
    sample.write_bytes((ROOT / EXAMPLE_SOURCE).read_bytes())
    monkeypatch.setattr(config_coconet, "bundled_auxiliary_source", lambda _directory: bundled)
    config = CoconetConfig.from_dict({"midi_source": EXAMPLE_SOURCE}, base_dir=tmp_path)
    assert config.midi_source == sample


def test_custom_score_is_not_rewritten_or_hash_restricted(tmp_path: Path) -> None:
    custom = tmp_path / "my-score.mid"
    custom.write_bytes(b"user controlled")
    config = CoconetConfig.from_dict({"midi_source": custom.name}, base_dir=tmp_path)
    assert config.midi_source == custom


# --- config ---


def test_the_example_config_validates() -> None:
    validate_coconet_config(_config())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"corrupt_ratio": 0.0}, "nothing to predict"),
        ({"corrupt_ratio": 1.0}, "no context"),
        ({"crop_steps": 0}, "crop_steps"),
        ({"completion_mode": "improvise"}, "completion_mode"),
        ({"gibbs_steps": -1}, "cannot be negative"),
        ({"schedule_pmin": 0.95}, "pmin <= schedule_pmax"),
        ({"schedule_alpha": 0.0}, "schedule_alpha"),
        ({"temperature": 0.0}, "temperature"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_coconet_config(_config(**overrides))


def test_an_inpaint_span_past_the_crop_is_refused() -> None:
    with pytest.raises(ConfigError, match="past the end"):
        validate_coconet_config(
            _config(completion_mode="inpaint", inpaint_start=64, inpaint_end=80)
        )


# --- the backend module ---


def test_the_adapter_targets_a_convolution() -> None:
    """There is no attention in this model; it is 64 convolutions."""
    assert backend.ADAPTER_TARGETS == "conv"
    for spelling in ("q_proj", "to_q", "w_qs", "c_attn"):
        assert spelling not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "Apache-2.0" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("coconet", "READINESS") is backend.READINESS


def test_the_readiness_note_says_it_is_ported() -> None:
    """A user choosing this backend needs to know the weights are a conversion, because
    provisioning it takes a step the others do not."""
    note = backend.READINESS["note"].lower()
    assert "port" in note
    assert "tensorflow" in note


def test_the_node_surface_exposes_the_completion_modes() -> None:
    definitions = backend.build_node_definitions(ROOT, {"coconet_checkpoints": "checkpoints"})
    mode = next(
        field for field in definitions["coconet_completion"]["fields"]
        if field["key"] == "completion_mode"
    )
    assert set(mode["options"]) == set(COMPLETION_MODES)


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/coconet.py",
        "src/arrietty/configs/coconet.py",
        "src/arrietty/assets/coconet.py",
        "src/arrietty/training/coconet.py",
        "src/arrietty/training/coconet_data.py",
        "src/arrietty/training/coconet_model.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


# --- provisioning, which is two steps for a port ---


def test_the_missing_report_names_the_installed_conversion_command(tmp_path: Path, monkeypatch) -> None:
    from arrietty.coconet_assets import (
        CHECKPOINT_NAME,
        TENSORFLOW_FILES,
        missing_coconet_checkpoints,
        tensorflow_dir,
    )

    # Nothing at all: the report is the list of converted artefacts.
    assert missing_coconet_checkpoints(tmp_path, CHECKPOINT_NAME)

    # The TensorFlow release present but unconverted: the report is the command.
    source = tensorflow_dir(tmp_path, CHECKPOINT_NAME)
    source.mkdir(parents=True)
    for name in TENSORFLOW_FILES:
        (source / name).write_bytes(b"x")
    monkeypatch.setattr("arrietty.coconet_assets._verified_tensorflow_files", lambda _source: True)
    report = missing_coconet_checkpoints(tmp_path, CHECKPOINT_NAME)
    assert len(report) == 1
    assert "python -m arrietty.coconet_port" in report[0]
    assert "tensorflow-cpu" in report[0]


def test_the_port_module_is_installed_but_imports_tensorflow_only_inside_conversion_helper() -> None:
    import ast

    assert (ROOT / "scripts" / "port_coconet.py").is_file()
    module_path = ROOT / "src" / "arrietty" / "coconet_port.py"
    assert module_path.is_file()
    text = module_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    top_level_imports = [
        alias.name
        for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ]
    assert "tensorflow" not in top_level_imports
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_export_to_staging")
    helper_imports = [alias.name for node in ast.walk(helper) if isinstance(node, ast.Import) for alias in node.names]
    assert "tensorflow" in helper_imports
    assert "from arrietty.coconet_port import main" in (ROOT / "scripts" / "port_coconet.py").read_text(encoding="utf-8")

    # TensorFlow download identifiers and helper names are not runtime imports.
    for name in ("training/coconet.py", "training/coconet_model.py", "assets/coconet.py"):
        runtime = (ROOT / "src" / "arrietty" / name).read_text(encoding="utf-8")
        for statement in ("import tensorflow", "from tensorflow", "as tf"):
            assert statement not in runtime, (
                f"{name} has `{statement.strip()}`; the runtime is PyTorch only"
            )


def test_the_port_module_pins_the_released_hyperparameters() -> None:
    from arrietty import coconet_port as module
    assert module.RELEASED_HPARAMS["num_layers"] == model_module.NUM_LAYERS
    assert module.RELEASED_HPARAMS["num_filters"] == model_module.NUM_FILTERS
    assert module.RELEASED_HPARAMS["num_pitches"] == model_module.NUM_PITCHES
    # The exporter and the runtime must agree on the architecture, or the conversion
    # produces weights the module cannot load.
    assert module.straight_layers(
        model_module.NUM_LAYERS, model_module.NUM_FILTERS,
        2 * model_module.NUM_INSTRUMENTS, model_module.NUM_INSTRUMENTS,
    ) == model_module.straight_layers()


def test_official_checkpoint_and_conversion_inputs_have_immutable_pins() -> None:
    from arrietty.coconet_assets import (
        CONVERTED_FILE_PINS, CONVERTED_LOGICAL_SHA256, CONVERTED_PARAMETER_COUNT,
        CONVERTED_TENSOR_COUNT, CONVERSION_DEPENDENCIES, SOURCE_BYTES, SOURCE_REPO,
        SOURCE_SHA256, SOURCE_URL, TENSORFLOW_FILE_PINS, conversion_command,
    )

    assert SOURCE_URL == "https://storage.googleapis.com/download.magenta.tensorflow.org/models/coconet/checkpoint.zip"
    assert SOURCE_BYTES == 93_122_683
    assert SOURCE_SHA256 == "d5099d35a1fa44a51c62f504158285ad67d73d72e863403aef4d660c1d7c41a3"
    assert SOURCE_REPO == ("magenta/magenta", "c15687ebd1c1cc12658cd468c737d3c24c02b918")
    assert set(TENSORFLOW_FILE_PINS) == {
        "best_model.ckpt.index", "best_model.ckpt.data-00000-of-00001", "config"
    }
    assert all(size > 0 and len(sha) == 64 for size, sha in TENSORFLOW_FILE_PINS.values())
    assert CONVERSION_DEPENDENCIES == (
        "tensorflow-cpu==2.20.0", "numpy==2.2.6", "safetensors==0.8.0", "PyYAML==6.0.3",
    )
    assert CONVERTED_LOGICAL_SHA256 == "0af5eeb2a268f63f1550887294316671130dd1745871e5d5da0145cbfd38b45f"
    assert CONVERTED_FILE_PINS == {
        "model.safetensors": (36_444_864, "ec5920edb6ecf53e1d776e55903c7dcbbedeb930ba128b90b262dfd9feb2942c"),
        "config.json": (397, "d571fbe0cfffece1b94132cf84c1518a0fd94707f60d4e3cb09f564bf59142f8"),
    }
    assert (CONVERTED_TENSOR_COUNT, CONVERTED_PARAMETER_COUNT) == (320, 9_103_888)
    command = conversion_command(Path("checkpoints"), "coconet-64layers-128filters")
    assert "python -m arrietty.coconet_port" in command
    assert all(requirement in command for requirement in CONVERSION_DEPENDENCIES)


def _ported_fixture(target: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from arrietty import coconet_assets
    from arrietty.coconet_assets import (
        SOURCE_BYTES, SOURCE_REPO, SOURCE_SHA256, SOURCE_URL, TENSORFLOW_FILE_PINS,
    )

    target.mkdir(exist_ok=True)
    model, config = b"safe tensors placeholder", b'{"num_layers": 64, "num_filters": 128}'
    (target / "model.safetensors").write_bytes(model)
    (target / "config.json").write_bytes(config)
    file_pins = {
        "model.safetensors": (len(model), hashlib.sha256(model).hexdigest()),
        "config.json": (len(config), hashlib.sha256(config).hexdigest()),
    }
    monkeypatch.setattr(coconet_assets, "CONVERTED_FILE_PINS", file_pins)
    monkeypatch.setattr(coconet_assets, "CONVERTED_LOGICAL_SHA256", "1" * 64)
    monkeypatch.setattr(coconet_assets, "CONVERTED_TENSOR_COUNT", 1)
    monkeypatch.setattr(coconet_assets, "CONVERTED_PARAMETER_COUNT", 1)
    provenance = {
        "ported_from": "TensorFlow", "source_url": SOURCE_URL,
        "source_archive_bytes": SOURCE_BYTES, "source_archive_sha256": SOURCE_SHA256,
        "upstream_revision": SOURCE_REPO[1],
        "source_files": {name: {"bytes": size, "sha256": sha} for name, (size, sha) in TENSORFLOW_FILE_PINS.items()},
        "sha256": "1" * 64, "tensor_count": 1, "parameter_count": 1,
        "tensorflow_version": "2.20.0", "numpy_version": "2.2.6",
        "model_safetensors_bytes": len(model),
        "model_safetensors_sha256": hashlib.sha256(model).hexdigest(),
        "config_json_bytes": len(config), "config_json_sha256": hashlib.sha256(config).hexdigest(),
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance), encoding="utf-8")


def test_ported_readiness_binds_provenance_to_reviewed_output(tmp_path: Path, monkeypatch) -> None:
    from arrietty.coconet_assets import validated_ported_provenance

    target = tmp_path / "conversion"
    _ported_fixture(target, monkeypatch)
    assert validated_ported_provenance(target)
    original = (target / "model.safetensors").read_bytes()
    (target / "model.safetensors").write_bytes(bytes([original[0] ^ 1]) + original[1:])
    assert validated_ported_provenance(target) == {}


def test_ported_readiness_rejects_unreviewed_logical_tensor_identity(tmp_path: Path, monkeypatch) -> None:
    from arrietty.coconet_assets import validated_ported_provenance

    target = tmp_path / "conversion"
    _ported_fixture(target, monkeypatch)
    provenance = json.loads((target / "PROVENANCE.json").read_text(encoding="utf-8"))
    provenance["sha256"] = "2" * 64
    (target / "PROVENANCE.json").write_text(json.dumps(provenance), encoding="utf-8")
    assert validated_ported_provenance(target) == {}


def test_converter_refuses_existing_target_before_loading_ml(tmp_path: Path) -> None:
    from arrietty.coconet_port import export

    target = tmp_path / "conversion"
    target.mkdir()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        export(tmp_path / "source", target)


def test_converter_cleans_failed_staging_directory(tmp_path: Path, monkeypatch) -> None:
    from arrietty import coconet_port

    def fail(_checkpoint, staging):
        (staging / "partial").write_bytes(b"partial")
        raise RuntimeError("conversion interrupted")

    monkeypatch.setattr(coconet_port, "_export_to_staging", fail)
    target = tmp_path / "conversion"
    with pytest.raises(RuntimeError, match="interrupted"):
        coconet_port.export(tmp_path / "source", target)
    assert not target.exists()
    assert not list(tmp_path.glob(".conversion.staging-*"))


def test_converter_atomically_publishes_complete_validated_directory(tmp_path: Path, monkeypatch) -> None:
    from arrietty import coconet_port

    def create(_checkpoint, staging):
        _ported_fixture(staging, monkeypatch)
        return {"published": True}

    monkeypatch.setattr(coconet_port, "_export_to_staging", create)
    target = tmp_path / "conversion"
    assert coconet_port.export(tmp_path / "source", target) == {"published": True}
    assert sorted(path.name for path in target.iterdir()) == ["PROVENANCE.json", "config.json", "model.safetensors"]


# --- the dataset ---


def test_a_file_outside_the_pitch_range_is_refused_by_name(tmp_path: Path) -> None:
    """Transposing would change the music and dropping would change the voice, so the
    file is rejected and the offending pitch named."""
    pretty_midi = pytest.importorskip("pretty_midi")
    from arrietty.training.coconet_data import pianoroll_from_midi

    midi = pretty_midi.PrettyMIDI(initial_tempo=60.0)
    voice = pretty_midi.Instrument(program=52)
    voice.notes.append(pretty_midi.Note(velocity=80, pitch=100, start=0.0, end=0.125))
    midi.instruments.append(voice)
    path = tmp_path / "too_high.mid"
    midi.write(str(path))

    with pytest.raises(ConfigError, match="pitch 100"):
        pianoroll_from_midi(path, steps=8)


def test_more_than_four_voices_is_refused_rather_than_mixed_down(tmp_path: Path) -> None:
    pretty_midi = pytest.importorskip("pretty_midi")
    from arrietty.training.coconet_data import pianoroll_from_midi

    midi = pretty_midi.PrettyMIDI(initial_tempo=60.0)
    for index in range(5):
        voice = pretty_midi.Instrument(program=52)
        voice.notes.append(
            pretty_midi.Note(velocity=80, pitch=60 + index, start=0.0, end=0.125)
        )
        midi.instruments.append(voice)
    path = tmp_path / "five.mid"
    midi.write(str(path))

    with pytest.raises(ConfigError, match="5 voices"):
        pianoroll_from_midi(path, steps=8)


def test_a_pianoroll_round_trips_through_midi(tmp_path: Path) -> None:
    pytest.importorskip("pretty_midi")
    from arrietty.training.coconet_data import pianoroll_from_midi, pianoroll_to_midi

    rolls = torch.zeros(4, 16, model_module.NUM_PITCHES)
    pitches = [67, 64, 60, 48]
    for voice, pitch in enumerate(pitches):
        rolls[voice, :, pitch - model_module.MIN_PITCH] = 1.0

    path = tmp_path / "round.mid"
    notes = pianoroll_to_midi(rolls, path)
    assert notes == 4, "a held pitch should merge into one note per voice"

    again = pianoroll_from_midi(path, steps=16)
    assert torch.equal(again, rolls)


def test_the_manifest_needs_a_midi_column(tmp_path: Path) -> None:
    from arrietty.training.coconet_data import CoconetManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path"])
        writer.writeheader()
        writer.writerow({"audio_path": "a.wav"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="no 'midi_path' column"):
        CoconetManifestDataset(config)


def test_manifest_first_row_routes_relative_midi_and_rejects_blank(tmp_path: Path) -> None:
    from arrietty.training.coconet_data import CoconetManifestDataset

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path\npieces/song.mid\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    assert CoconetManifestDataset(config).midi_path(0) == (tmp_path / "pieces/song.mid").resolve()

    manifest.write_text("midi_path\n\"\"\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="row 2 has no MIDI path"):
        CoconetManifestDataset(config).midi_path(0)


def test_generation_preflights_selected_row_before_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty.training import coconet as training

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path\npieces/source.mid\n", encoding="utf-8")
    config = _config()
    config.trainer.device = "cpu"
    config.dataset.manifest_csv = manifest
    config.eval.adapter_path = tmp_path / "adapter"
    config.eval.audio_output = tmp_path / "preview.wav"

    calls: list[object] = []
    roll = torch.zeros(4, config.coconet.crop_steps, model_module.NUM_PITCHES)

    def read_source(path: Path, *, steps: int):
        calls.append(("source", path, steps))
        return roll

    class Wrapped:
        def merge_and_unload(self):
            return self

        def to(self, _device):
            return self

        def eval(self):
            return self

    class PeftModel:
        @staticmethod
        def from_pretrained(_module, _path):
            return Wrapped()

    model = types.SimpleNamespace(module=object())
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=PeftModel))
    monkeypatch.setattr(training, "pianoroll_from_midi", read_source)
    monkeypatch.setattr(training, "_base_dir", lambda _config: calls.append("base") or tmp_path)
    monkeypatch.setattr(training.Coconet, "load", lambda _base, device: model)
    monkeypatch.setattr(training, "_adapter_dir", lambda path: path)
    monkeypatch.setattr(training, "outer_mask", lambda shape, section, device: torch.zeros(shape))
    monkeypatch.setattr(training, "gibbs_complete", lambda model, rolls, free, section, device: rolls)
    monkeypatch.setattr(training, "pianoroll_to_midi", lambda roll, path: 1)
    monkeypatch.setattr(training, "_render", lambda config, midi, wav: 1)

    events: list[dict] = []
    training.generate_coconet(
        config,
        run_dir=tmp_path,
        log_event=lambda _level, _kind, _message, payload: events.append(payload),
        update_metrics=lambda *_args: None,
    )

    expected = (tmp_path / "pieces/source.mid").resolve()
    assert calls[:2] == [("source", expected, config.coconet.crop_steps), "base"]
    assert events[0]["source"] == str(expected)
    assert events[0]["adapter"] == str((tmp_path / "adapter").resolve())


def test_training_state_evidence_distinguishes_trainable_frozen_and_batch_norm() -> None:
    from arrietty.training.coconet import _changed_state, _training_state_snapshot

    module = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3))
    module[0].bias.requires_grad_(False)
    trainable_before, frozen_before, batch_norm_before = _training_state_snapshot(module)
    with torch.no_grad():
        module[0].weight.add_(1)
        module[0].bias.add_(1)
        module[1].running_mean.add_(1)
    trainable_after, frozen_after, batch_norm_after = _training_state_snapshot(module)

    assert _changed_state(trainable_before, trainable_after) == ["0.weight"]
    frozen_changed = _changed_state(frozen_before, frozen_after)
    assert "0.bias" in frozen_changed
    assert "buffer:1.running_mean" in frozen_changed
    assert _changed_state(batch_norm_before, batch_norm_after) == ["1.running_mean"]


def test_explicit_generation_source_bypasses_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty.training import coconet as training

    source = tmp_path / "explicit.mid"
    config = _config(midi_source=source)
    config.dataset.manifest_csv = tmp_path / "missing.csv"
    monkeypatch.setattr(
        training, "CoconetManifestDataset",
        lambda *_args, **_kwargs: pytest.fail("explicit source must bypass the manifest"),
    )
    assert training._generation_source_path(config) == source
