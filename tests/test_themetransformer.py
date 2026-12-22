"""Tests for the Theme Transformer backend.

Three things carry the risk and none of them errors when it is wrong: the theme label
(a running count that upstream calls a binary mask), the decoder's gate pattern (a
positional argument that loads fine when wrong), and the decoding grammar (without
which the MIDI writer receives notes that have no durations).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_themetransformer import (
    D_MODEL,
    MAX_LENGTH,
    NUM_ENCODER_LAYERS,
    TEMPO_RANGE,
    XOR_PATTERN,
    ThemeTransformerConfig,
    validate_themetransformer_config,
)
from arrietty.model_backends import themetransformer as backend
from arrietty.training.themetransformer import GrammarGuard
from arrietty.training.themetransformer_data import theme_label

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "ThemeTransformer"


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "themetransformer" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.themetransformer, key, value)
    return config


class _FakeVocab:
    """Just the `id2token` mapping, which is all `theme_label` reads."""

    def __init__(self, names: list[str]) -> None:
        self.id2token = dict(enumerate(names))
        self.token2id = {name: index for index, name in self.id2token.items()}


# --- the theme label ---


def test_the_theme_label_counts_up_inside_a_region() -> None:
    """Upstream calls this a `theme_binary_msk` and it is not binary. Inside a theme
    region the value increments; outside it is 0. A boolean mask has the same shape,
    passes every assertion in the file, and removes the alignment the paper is about."""
    names = ["padding", "Bar", "Theme_Start", "Theme_End", "Note-On-MELODY_60"]
    vocab = _FakeVocab(names)
    sequence = [vocab.token2id[name] for name in [
        "Bar",                # outside
        "Theme_Start",        # opens the region, and is itself inside it
        "Note-On-MELODY_60",
        "Note-On-MELODY_60",
        "Theme_End",          # closes it, and is itself outside
        "Bar",
    ]]
    assert theme_label(vocab, sequence) == [0, 1, 2, 3, 0, 0]


def test_a_second_region_restarts_the_count() -> None:
    names = ["padding", "Bar", "Theme_Start", "Theme_End"]
    vocab = _FakeVocab(names)
    sequence = [vocab.token2id[name] for name in [
        "Theme_Start", "Bar", "Theme_End", "Bar", "Theme_Start", "Bar", "Theme_End",
    ]]
    assert theme_label(vocab, sequence) == [1, 2, 0, 0, 1, 2, 0]


def test_the_label_matches_the_vendored_preprocessing() -> None:
    """Apply upstream's preprocessing loops to the same theme sequence.

    The dependency is optional because `vocab.py` imports `miditoolkit` at module
    level."""
    pytest.importorskip("miditoolkit")
    import sys

    sys.path.insert(0, str(VENDOR))
    try:
        from vocab import Vocab

        vocab = Vocab()
        sequence = (
            [vocab.token2id["Bar"], vocab.token2id["Position_0"]]
            + [vocab.token2id["Theme_Start"], vocab.token2id["Bar"]]
            + [vocab.token2id["Note-On-MELODY_60"], vocab.token2id["Note-Duration-MELODY_4"]]
            + [vocab.token2id["Theme_End"], vocab.token2id["Bar"]]
            + [vocab.token2id["Theme_Start"], vocab.token2id["Bar"]]
            + [vocab.token2id["Theme_End"]]
        )
        sliced = vocab.preprocessREMI(sequence, max_seq_len=512, strict=True)
        # `preprocessREMI` returns the label alongside the slice it belongs to, so
        # compare on the source region - the part it computes independently.
        expected = sliced["src_theme_binary_msk"]
        assert theme_label(vocab, sliced["src"]) == list(expected)
        # And the whole sequence, through the same two loops written out by hand.
        assert theme_label(vocab, sequence)[:4] == [0, 0, 1, 2]
    finally:
        sys.path.remove(str(VENDOR))
        for name in list(sys.modules):
            if name.split(".")[0] in {"vocab", "mymodel", "myTransformer"}:
                sys.modules.pop(name, None)


def _load_vendor_vocab():
    pytest.importorskip("miditoolkit")
    import importlib.util

    spec = importlib.util.spec_from_file_location("themetransformer_vocab_test", VENDOR / "vocab.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Vocab()


def _write_midi(path: Path, tracks: list[tuple[str, int]]) -> None:
    miditoolkit = pytest.importorskip("miditoolkit")
    midi = miditoolkit.MidiFile(ticks_per_beat=480)
    for name, pitch in tracks:
        instrument = miditoolkit.Instrument(program=0, is_drum=False, name=name)
        if name == "theme info track":
            instrument.notes = [
                miditoolkit.Note(velocity=1, pitch=pitch, start=0, end=1920)
            ]
        else:
            instrument.notes = [
                miditoolkit.Note(velocity=80, pitch=pitch, start=0, end=480),
                miditoolkit.Note(velocity=80, pitch=pitch + 2, start=480, end=960),
                miditoolkit.Note(velocity=80, pitch=pitch + 4, start=1920, end=2400),
            ]
        midi.instruments.append(instrument)
    midi.tempo_changes = [miditoolkit.TempoChange(120, 0)]
    midi.dump(str(path))


def test_single_track_theme_is_encoded_as_melody(tmp_path: Path) -> None:
    theme = tmp_path / "single-track.mid"
    _write_midi(theme, [("", 60)])
    vocab = _load_vendor_vocab()

    names = [vocab.id2token[token] for token in vocab.midi2REMI(
        str(theme), theme_annotations=False
    )]

    assert "Note-On-MELODY_60" in names
    assert not any(name.startswith(("Note-On-BRIDGE", "Note-On-PIANO")) for name in names)


def test_four_track_theme_contract_keeps_all_music_tracks(tmp_path: Path) -> None:
    theme = tmp_path / "annotated.mid"
    _write_midi(
        theme,
        [("MELODY", 60), ("BRIDGE", 48), ("PIANO", 36), ("theme info track", 1)],
    )
    vocab = _load_vendor_vocab()

    names = [vocab.id2token[token] for token in vocab.midi2REMI(
        str(theme), theme_annotations=True, include_bridge=True
    )]

    assert {"Theme_Start", "Theme_End"} <= set(names)
    assert {"Note-On-MELODY_60", "Note-On-BRIDGE_48", "Note-On-PIANO_36"} <= set(names)


# --- the architecture that cannot fail loudly ---


def test_the_released_gate_pattern_is_pinned() -> None:
    """`myLM`'s own default is `[0,1]*3`, which is not the released model. `d_model`
    would fail with a shape error; the pattern would not - every decoder layer is built
    from the same class and the pattern only decides which of them gate exclusively, at
    forward time."""
    assert XOR_PATTERN == (0, 0, 0, 1, 1, 1)
    assert XOR_PATTERN != tuple([0, 1] * 3), "that is the module default, not the release"
    assert D_MODEL == 256 and NUM_ENCODER_LAYERS == 6


def test_the_loader_passes_the_pinned_pattern() -> None:
    source = (ROOT / "src" / "arrietty" / "training" / "themetransformer_loader.py").read_text(
        encoding="utf-8"
    )
    assert "xorpattern=list(XOR_PATTERN)" in source
    assert "d_model=D_MODEL" in source
    # Strict loading enforces the expected state-dict shape.
    assert "strict=True" in source


def test_optimizer_evidence_reports_preclip_norm_and_preserves_clip_bound() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import _optimizer_evidence

    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])
    optimizer = torch.optim.AdamW([parameter], lr=2e-4)
    norm, learning_rate = _optimizer_evidence([parameter], optimizer, 1.0)
    assert norm == pytest.approx(5.0)
    assert float(parameter.grad.norm()) == pytest.approx(1.0)
    assert learning_rate == pytest.approx(2e-4)


def test_optimizer_evidence_rejects_nonfinite_gradient_before_step() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import _optimizer_evidence

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    parameter.grad = torch.tensor([float("inf")])
    optimizer = torch.optim.AdamW([parameter], lr=2e-4)
    with pytest.raises(RuntimeError, match="non-finite"):
        _optimizer_evidence([parameter], optimizer, 1.0)
    assert not optimizer.state and float(parameter) == 1.0


def test_the_vendor_notice_records_the_trap() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "xorpattern" in notice
    assert "MIT" in notice
    assert (VENDOR / "LICENSE").is_file()


def test_the_vendored_files_are_the_ones_the_contract_names() -> None:
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    for name in VENDOR_CONTRACTS["themetransformer"].required_files:
        assert (VENDOR / name).is_file(), f"{name} is required but not vendored"


# --- the decoding grammar ---


def test_a_note_must_be_followed_by_its_duration_then_its_velocity() -> None:
    guard = GrammarGuard(None)
    guard.commit("Position_0")
    assert guard.accept("Note-On-MELODY_60", "Note-Duration-MELODY_4") is None
    assert guard.accept("Note-On-MELODY_60", "Bar") is not None
    assert guard.accept("Note-Duration-MELODY_4", "Note-Velocity-MELODY_80") is None
    assert guard.accept("Note-Duration-MELODY_4", "Note-On-MELODY_62") is not None


def test_a_note_may_not_change_track_mid_triple() -> None:
    """Track identity is part of the note triple consumed by the MIDI writer."""
    guard = GrammarGuard(None)
    guard.commit("Position_0")
    reason = guard.accept("Note-On-MELODY_60", "Note-Duration-PIANO_4")
    assert reason is not None and "different tracks" in reason


def test_nothing_sounds_before_a_position_is_set() -> None:
    guard = GrammarGuard(None)
    assert guard.accept("Bar", "Note-On-MELODY_60") is not None
    assert guard.accept("Bar", "Tempo_120") is not None
    assert guard.accept("Bar", "Position_0") is None
    guard.commit("Position_0")
    assert guard.accept("Position_0", "Note-On-MELODY_60") is None


def test_a_bar_resets_the_position_anchor() -> None:
    guard = GrammarGuard(None)
    guard.commit("Position_8")
    assert guard.accept("Bar", "Position_8") is not None, "the anchor has not been reset"
    guard.commit("Bar")
    assert guard.accept("Bar", "Position_8") is None


def test_a_theme_boundary_must_be_followed_by_a_bar() -> None:
    guard = GrammarGuard(None)
    assert guard.accept("Theme_Start", "Bar") is None
    assert guard.accept("Theme_Start", "Position_0") is not None
    assert guard.accept("Theme_End", "Note-On-MELODY_60") is not None


def test_theme_regions_may_not_nest() -> None:
    guard = GrammarGuard(None)
    assert guard.accept("Bar", "Theme_End") is not None, "not inside a region yet"
    guard.commit("Theme_Start")
    assert guard.accept("Bar", "Theme_Start") is not None, "already inside a region"
    assert guard.accept("Bar", "Theme_End") is None


def test_padding_is_never_accepted() -> None:
    assert GrammarGuard(None).accept("Bar", "padding") is not None


# --- the sampler ---


def test_the_nucleus_actually_truncates() -> None:
    """The sampler selects the first cumulative-probability threshold crossing."""
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import sample_token

    # After a softmax at temperature 1 these logits give roughly 0.64 / 0.24 / 0.09 /
    # 0.03, so a 0.85 nucleus admits the first two only.
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    generator = torch.Generator().manual_seed(0)
    drawn = {
        sample_token(logits, temperature=1.0, top_p=0.85, generator=generator)
        for _ in range(300)
    }
    assert drawn <= {0, 1}, f"the nucleus did not truncate: sampled {sorted(drawn)}"


def test_the_nucleus_is_never_empty() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import sample_token

    logits = torch.tensor([10.0, -10.0, -10.0])
    generator = torch.Generator().manual_seed(0)
    assert sample_token(logits, temperature=1.0, top_p=0.01, generator=generator) == 0


def test_grammar_is_applied_before_nucleus_truncation() -> None:
    """Grammar filtering keeps a required Bar reachable when invalid duration
    logits dominate the unfiltered nucleus."""
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import sample_grammar_token

    vocab = _FakeVocab([
        "padding", "Note-Duration-MELODY_2", "Position_0", "Bar",
    ])
    logits = torch.tensor([8.0, 10.0, 7.0, -10.0])
    picked = sample_grammar_token(
        logits, vocab, GrammarGuard(vocab), "Theme_Start",
        temperature=1.0, top_p=0.01, generator=torch.Generator().manual_seed(0),
    )
    assert vocab.id2token[picked] == "Bar"


def test_grammar_sampler_refuses_an_empty_finite_valid_support() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import sample_grammar_token

    vocab = _FakeVocab(["padding", "Note-Duration-MELODY_2", "Bar"])
    logits = torch.tensor([1.0, 2.0, float("nan")])
    with pytest.raises(ConfigError, match="no finite REMI-grammar-valid next token.*Theme_Start"):
        sample_grammar_token(
            logits, vocab, GrammarGuard(vocab), "Theme_Start",
            temperature=1.0, top_p=0.9, generator=torch.Generator().manual_seed(0),
        )


def test_grammar_sampler_preserves_valid_alternatives_and_state_transitions() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import sample_grammar_token

    vocab = _FakeVocab([
        "padding", "Note-Duration-MELODY_2", "Note-Duration-MELODY_4",
        "Note-Duration-PIANO_4", "Bar",
    ])
    guard = GrammarGuard(vocab)
    guard.commit("Position_0")
    logits = torch.tensor([20.0, 1.0, 1.0, 19.0, 18.0])
    generator = torch.Generator().manual_seed(0)
    drawn = {
        vocab.id2token[sample_grammar_token(
            logits, vocab, guard, "Note-On-MELODY_60",
            temperature=1.0, top_p=0.99, generator=generator,
        )]
        for _ in range(100)
    }
    assert drawn == {"Note-Duration-MELODY_2", "Note-Duration-MELODY_4"}
    assert guard.position_anchor == 0
    assert not guard.inside_theme


def _scripted_piece(sequence: list[str], *, bars: int, budget: int):
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training.themetransformer import write_piece

    vocab = _FakeVocab(["padding", "Tempo_120", "Theme_Start", "Bar", "Position_0", "Position_1"])
    vocab._tempo_bins = np.array([120])

    class FakeModel:
        def __init__(self):
            self.transformer_model = self
            self.calls = 0

        def generate_square_subsequent_mask(self, length):
            return torch.zeros((length, length))

        def __call__(self, *, src, tgt, tgt_label, tgt_mask):
            self.calls += 1
            assert self.calls <= len(sequence), "synthetic model call guard reached"
            logits = torch.full((len(tgt), 1, len(vocab.id2token)), -torch.inf)
            logits[-1, 0, vocab.token2id[sequence[self.calls - 1]]] = 0.0
            return logits

    model = FakeModel()
    section = SimpleNamespace(bars=bars, rejection_budget=budget, max_length=16, temperature=1.0, top_p=0.9)

    def run():
        return write_piece(model, vocab, [vocab.token2id["Tempo_120"]], section, tempo=120,
                           device=torch.device("cpu"), generator=torch.Generator().manual_seed(0))

    return model, vocab, run


def test_write_piece_stops_at_non_bar_budget() -> None:
    model, _vocab, run = _scripted_piece(["Bar", "Position_0", "Position_1", "Position_0"], bars=2, budget=3)
    with pytest.raises(ConfigError, match=r"3 consecutive non-Bar tokens.*1/2 bars reached.*rejection_budget"):
        run()
    assert model.calls == 4  # One Bar marker, then exactly three non-Bar tokens.


def test_write_piece_resets_budget_and_finishes_at_boundary() -> None:
    sequence = ["Bar", "Position_0", "Position_1", "Bar", "Position_0", "Position_1", "Bar"]
    model, vocab, run = _scripted_piece(sequence, bars=3, budget=3)
    tokens, statistics = run()
    assert [vocab.id2token[token] for token in tokens[2:]] == sequence
    assert statistics["bars"] == 3 and model.calls == len(sequence)


def test_write_piece_does_not_count_priming_tokens_toward_budget() -> None:
    model, _vocab, run = _scripted_piece(["Bar"], bars=1, budget=1)
    _tokens, statistics = run()
    assert statistics["bars"] == 1 and model.calls == 1


# --- the tempo lookup ---


def test_the_tempo_is_keyed_on_the_part_of_the_name_before_the_underscore(tmp_path: Path) -> None:
    """Upstream subscripts its table with that key and raises a bare `KeyError` for any
    other filename. `tempo_for` returns None instead, so the caller can explain."""
    import json

    from arrietty.themetransformer_assets import TEMPO_TABLE, tempo_for

    root = tmp_path / "checkpoints"
    variant = root / "themetransformer-ep2311"
    variant.mkdir(parents=True)
    (variant / TEMPO_TABLE).write_text(json.dumps({"874": 96.5}), encoding="utf-8")

    assert tempo_for(root, "themetransformer-ep2311", Path("874_theme.mid")) == 96
    assert tempo_for(root, "themetransformer-ep2311", Path("my-melody.mid")) is None


# --- config ---


def test_the_example_config_validates() -> None:
    validate_themetransformer_config(_config())


def test_generation_without_a_theme_is_refused() -> None:
    config = _config()
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="needs a theme"):
        validate_themetransformer_config(config)


def test_a_missing_theme_file_is_refused() -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        validate_themetransformer_config(_config(theme_midi=Path("nowhere/874_theme.mid")))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_length": 0}, "max_length"),
        ({"max_length": MAX_LENGTH + 1}, "window"),
        ({"bars": 0}, "bars"),
        ({"temperature": 0.0}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"rejection_budget": 0}, "rejection_budget"),
        ({"tempo": TEMPO_RANGE[1] + 1}, "tempo"),
        ({"tempo": 5}, "tempo"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_themetransformer_config(_config(**overrides))


def test_the_config_survives_being_written_back_out() -> None:
    """Path fields are serialized as strings in the resolved YAML configuration."""
    from arrietty.config_io import dump_run_config

    config = _config(theme_midi=Path("/tmp/874_theme.mid"))
    text = dump_run_config(config)
    assert "874_theme.mid" in text
    assert "PosixPath" not in text and "WindowsPath" not in text


def test_a_tempo_of_zero_means_look_it_up() -> None:
    validate_themetransformer_config(_config(tempo=0))


def test_the_theme_path_resolves_against_the_config(tmp_path: Path) -> None:
    theme = tmp_path / "874_theme.mid"
    theme.write_bytes(b"MThd")
    section = ThemeTransformerConfig.from_dict({"theme_midi": theme.name}, base_dir=tmp_path)
    assert section.theme_midi == theme.resolve()


# --- the data path ---


def test_the_manifest_needs_a_column_of_midi_paths(tmp_path: Path) -> None:
    from arrietty.training.themetransformer_data import ThemeTransformerManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption"])
        writer.writeheader()
        writer.writerow({"caption": "a pop song"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="column of MIDI paths"):
        ThemeTransformerManifestDataset(config, _FakeVocab(["padding"]))


def test_a_missing_corpus_file_is_named(tmp_path: Path) -> None:
    from arrietty.training.themetransformer_data import ThemeTransformerManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["midi_path"])
        writer.writeheader()
        writer.writerow({"midi_path": str(tmp_path / "absent.mid")})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="corpus file is missing"):
        ThemeTransformerManifestDataset(config, _FakeVocab(["padding"]))


# --- the backend module ---


def test_the_adapter_targets_the_fused_attention_module() -> None:
    """`nn.MultiheadAttention` keeps query, key and value in one `in_proj_weight`
    Parameter, so there is no `q_proj` to name and `out_proj` alone would leave the
    projection frozen. PEFT 0.18 wraps the module itself: targeting `self_attn`
    adapts the fused weight and its nested `out_proj`; `merge_and_unload` merges
    those adapter weights."""
    assert backend.ADAPTER_TARGETS == "self_attn,multihead_attn,linear1,linear2"
    for absent in ("q_proj", "c_attn", "to_q"):
        assert absent not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "MIT" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("themetransformer", "READINESS") is backend.READINESS


def test_the_theme_is_an_inference_control_only() -> None:
    """During training the theme regions are annotated inside the corpus MIDI, so a node
    feeding a theme to the trainer would condition on nothing."""
    trainer_sources = {edge["source"] for edge in backend.build_template_extra_edges()}
    assert "theme" not in trainer_sources
    inference_sources = {edge["source"] for edge in backend.build_inference_extra_edges()}
    assert "theme" in inference_sources


def test_the_model_node_exposes_the_vendored_tree() -> None:
    definitions = backend.build_node_definitions(
        ROOT,
        {
            "themetransformer_checkpoints": "checkpoints",
            "themetransformer_vendor": str(VENDOR),
        },
    )
    fields = {field["key"] for field in definitions[backend.MODEL_NODE_TYPE]["fields"]}
    assert "vendor_repo" in fields


def test_the_vendor_path_reaches_the_compiled_payload() -> None:
    """The compiled payload preserves the selected vendor path."""
    payload = {"lora": {}, "trainer": {}}
    backend.extend_compile_payload(
        payload,
        model_node={"params": {"vendor_repo": str(VENDOR)}},
        optional_inputs={},
        output_dir=ROOT,
    )
    assert payload["trainer"]["vendor_repo"] == str(VENDOR)


def test_the_theme_node_exposes_the_tempo_and_the_bar_count() -> None:
    definitions = backend.build_node_definitions(
        ROOT,
        {
            "themetransformer_checkpoints": "checkpoints",
            "themetransformer_vendor": str(VENDOR),
        },
    )
    fields = {field["key"] for field in definitions["themetransformer_theme"]["fields"]}
    assert {"theme_midi", "tempo", "bars"} <= fields


def test_sampler_budget_label_describes_non_bar_limit() -> None:
    definitions = backend.build_node_definitions(
        ROOT, {"themetransformer_checkpoints": "checkpoints", "themetransformer_vendor": str(VENDOR)},
    )
    fields = {field["key"]: field for field in definitions["themetransformer_sampling"]["fields"]}
    budget = fields["rejection_budget"]
    assert budget["label"] == "Tokens before next bar" and budget["default"] == 1024
    assert "consecutive non-Bar tokens" in budget["help"]


# --- provisioning ---


def test_the_weights_are_pinned_by_revision_and_digest() -> None:
    """There is no Hugging Face repository: the checkpoint is a file committed inside
    the MIT GitHub repo, fetched over a raw URL that carries no integrity metadata, so
    the digest here is the only check there is."""
    from arrietty.themetransformer_assets import CHECKPOINT_SHA256, UPSTREAM

    assert len(UPSTREAM[1]) == 40
    assert all(character in "0123456789abcdef" for character in UPSTREAM[1])
    assert len(CHECKPOINT_SHA256) == 64
    assert UPSTREAM[1] in next(
        url for url, name, _size, _what in _components() if name.endswith(".pt")
    )


def _components():
    from arrietty.themetransformer_assets import COMPONENTS

    return COMPONENTS


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/themetransformer.py",
        "src/arrietty/configs/themetransformer.py",
        "src/arrietty/assets/themetransformer.py",
        "src/arrietty/training/themetransformer.py",
        "src/arrietty/training/themetransformer_data.py",
        "src/arrietty/training/themetransformer_loader.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"
