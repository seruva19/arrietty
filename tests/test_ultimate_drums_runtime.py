"""Bounded synthetic checks; no released checkpoint or GPU required."""

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.config_ultimate_drums import SOURCE_REVISION
from arrietty.training.ultimate_drums import (
    _learning_rate_scale, active_example, composition_tokens, encode_quantized_notes, generated_notes,
    original_notes_ms, padded_example, validate_state_dict,
)
from arrietty.ultimate_drums_assets import SOURCE_LICENSE_BYTES, SOURCE_LICENSE_SHA256


def test_token_ranges_and_pad_window():
    example = padded_example([1, 128, 257, 390, 256, 384])
    assert len(example) == 8193
    assert example[:6] == [1, 128, 257, 390, 256, 384]
    assert example[6] == example[-1] == 393
    with pytest.raises(ConfigError):
        padded_example([393])


def test_condition_requires_nonzero_melodic_delta():
    notes = [["note", 0, 4, 0, 60, 90, 0], ["note", 4, 4, 0, 64, 90, 0],
             ["note", 8, 4, 9, 38, 100, 128]]
    assert composition_tokens(notes) == [4]
    with pytest.raises(ConfigError):
        composition_tokens(notes[-1:])


def test_drum_decode_ignores_rest_and_pad():
    notes = generated_notes([4, 256, 384, 130, 294, 390, 393])
    assert notes == [["note", 64, 32, 9, 38, 90, 128]]


def test_decoder_keeps_composition_and_drum_offset_separate():
    assert generated_notes([2, 129, 294, 390, 3, 295, 390]) == [
        ["note", 32, 32, 9, 38, 90, 128],
        ["note", 64, 32, 9, 39, 90, 128],
    ]


def test_builder_mixed_chord_drum_chord_rest_trace():
    class FakeMidi:
        @staticmethod
        def chordify_score(score):
            assert score[0] == 1000
            groups = {}
            for note in score[1]:
                groups.setdefault(note[1], []).append(note)
            return [groups[key] for key in sorted(groups)]

    note = lambda t, ch, pitch: ["note", t, 4, ch, pitch, 90, 0]
    notes = [note(0, 0, 60), note(0, 9, 38), note(2, 9, 40),
             note(4, 0, 62), note(8, 0, 64)]
    assert encode_quantized_notes(FakeMidi, notes) == [294, 390, 4, 296, 390, 4, 256, 384]


def test_pinned_builder_function_parity_without_corpus_pickle():
    fixture = Path(__file__).parent / "fixtures/ultimate_drums"
    provenance = json.loads((fixture / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["revision"] == SOURCE_REVISION
    source = fixture / "tmidix_midi_processor.py.txt"
    source_bytes = source.read_bytes()
    assert hashlib.sha256(source_bytes).hexdigest() == provenance["excerpt_sha256"] == (
        "dca14dd47bdc8eb72a7f845f11735a5db7ad22529d5ffb9b8cf4c8886687402e"
    )
    license_bytes = (fixture / "LICENSE").read_bytes()
    assert len(license_bytes) == SOURCE_LICENSE_BYTES
    assert hashlib.sha256(license_bytes).hexdigest() == SOURCE_LICENSE_SHA256
    function = ast.parse(source_bytes.decode("utf-8")).body[0]
    assert isinstance(function, ast.FunctionDef)
    assert hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest() == (
        provenance["function_ast_sha256"]
    )

    class FakeMidi:
        @staticmethod
        def midi2single_track_ms_score(_path):
            return None

        @staticmethod
        def advanced_score_processor(_score, **_kwargs):
            return [[note.copy() for note in notes]]

        @staticmethod
        def augment_enhanced_score_notes(items, **_kwargs):
            return items

        @staticmethod
        def chordify_score(score):
            groups = {}
            for note in score[1]:
                groups.setdefault(note[1], []).append(note)
            return [groups[key] for key in sorted(groups)]

    note = lambda t, ch, pitch: ["note", t, 4, ch, pitch, 90, 0]
    notes = [note(0, 0, 60), note(0, 9, 38), note(2, 9, 40),
             note(4, 0, 62), note(8, 0, 64)]
    namespace = {"TMIDIX": FakeMidi, "os": __import__("os")}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    expected = namespace["TMIDIX_MIDI_Processor"]("synthetic.mid")
    assert expected == [294, 390, 4, 296, 390, 4, 256, 384]
    assert encode_quantized_notes(FakeMidi, [n.copy() for n in notes]) == expected


def test_state_dict_rejects_mismatch_and_nonfinite():
    torch = pytest.importorskip("torch")
    expected = {"net.token_emb.emb.weight": torch.zeros(2, 3)}
    validate_state_dict({"net.token_emb.emb.weight": expected["net.token_emb.emb.weight"].clone()}, expected)
    with pytest.raises(ConfigError):
        validate_state_dict({"wrong": torch.zeros(2, 3)}, expected)
    with pytest.raises(ConfigError):
        validate_state_dict({"net.token_emb.emb.weight": torch.full((2, 3), float("nan"))}, expected)


def test_active_window_same_nonpad_targets():
    tokens = [1, 294, 390, 2, 296, 391]
    padded = padded_example(tokens)
    assert active_example(padded) == tokens
    assert padded[1:len(tokens)] == active_example(padded)[1:]


def test_quantized_melody_restored_to_ms_for_midi_roundtrip():
    original = [["note", 1, 4, 0, 60, 90, 0],
                ["note", 5, 2, 0, 64, 95, 0]]
    exported = original_notes_ms(original)
    assert exported == [["note", 32, 128, 0, 60, 90, 0],
                        ["note", 160, 64, 0, 64, 95, 0]]
    assert [[n[1] // 32, n[2] // 32, n[4]] for n in exported] == [
        [1, 4, 60], [5, 2, 64]]
    assert original[0][1:3] == [1, 4]  # no mutation of the condition tokens


def test_learning_rate_warmup_linear_and_constant():
    section = SimpleNamespace(warmup_steps=2, max_steps=5, scheduler="linear")
    assert [_learning_rate_scale(i, section) for i in range(5)] == [0.5, 1.0, 1.0, 2 / 3, 1 / 3]
    section.scheduler = "constant"
    assert [_learning_rate_scale(i, section) for i in range(5)] == [0.5, 1.0, 1.0, 1.0, 1.0]
    section.warmup_steps = 0
    assert _learning_rate_scale(0, section) == 1.0


@pytest.mark.parametrize("count,names", [(1, ["beat.mid"]), (2, ["beat_001.mid", "beat_002.mid"])])
def test_generation_outputs_are_independent_and_preserve_melody(monkeypatch, tmp_path, count, names):
    torch = pytest.importorskip("torch")
    import arrietty.training.ultimate_drums as runtime

    class Model:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def net(self, _context):
            return torch.zeros(1, 1, 394)

    exported = []

    class Midi:
        @staticmethod
        def Tegridy_ms_SONG_to_MIDI_Converter(notes, **kwargs):
            exported.append((notes, kwargs["output_file_name"]))

    seeds = []
    def sample(_distribution, _count):
        position = len(seeds) % 3
        seeds.append(torch.initial_seed())
        return torch.tensor([128 + 1 if position == 0 else 294 if position == 1 else 390])

    monkeypatch.setattr(runtime, "_base", lambda _section: (Model(), Midi))
    monkeypatch.setattr(runtime, "_notes", lambda _midi, _path: [
        ["note", 0, 4, 0, 60, 90, 0], ["note", 4, 4, 0, 64, 90, 0]])
    monkeypatch.setattr(torch, "multinomial", sample)
    condition_bytes = bytes.fromhex(
        "4d54686400000006000000010060"
        "4d54726b0000001700c00000903c5a60803c000090405a6080400000ff2f00"
    )
    condition_path = tmp_path / "condition.mid"
    condition_path.write_bytes(condition_bytes)
    section = SimpleNamespace(adapter_path=None, condition_midi=condition_path, max_new_tokens=3,
                              temperature=1.0, top_k=0, output_midi=tmp_path / "beat.mid", num_outputs=count)
    config = SimpleNamespace(ultimate_drums=section, trainer=SimpleNamespace(device="cpu"),
                             eval=SimpleNamespace(seed=71))
    events, metrics = [], []
    runtime.generate_ultimate_drums(config, run_dir=tmp_path, log_event=lambda *args: events.append(args),
                                    update_metrics=lambda *args: metrics.append(args))
    assert [Path(path).name + ".mid" for _, path in exported] == names
    assert seeds == [seed for seed in range(71, 71 + count) for _ in range(3)]
    assert [notes[:2] for notes, _ in exported] == [[
        ["note", 0, 128, 0, 60, 90, 0], ["note", 128, 128, 0, 64, 90, 0]]] * count
    assert all(notes[2][3:5] == [9, 38] for notes, _ in exported)
    assert [item[:2] for item in metrics] == [(i, count) for i in range(1, count + 1)]
    assert [Path(event[3]["midi"]).name for event in events] == names
    expected_condition_sha256 = hashlib.sha256(condition_bytes).hexdigest()
    assert [event[3]["condition_sha256"] for event in events] == [expected_condition_sha256] * count
