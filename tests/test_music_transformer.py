"""Deterministic CPU tests for the Magenta score2perf Piano Transformer backend."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "MusicTransformer"


def _config(variant: str = "piano-transformer-unconditional", run_mode: str = "generate", **section):
    from arrietty.config_music_transformer import MusicTransformerConfig

    return SimpleNamespace(
        run_mode=run_mode,
        trainer=SimpleNamespace(model_variant=variant),
        dataset=SimpleNamespace(manifest_csv=None),
        music_transformer=MusicTransformerConfig(**section),
    )


def test_assets_and_provenance_are_pinned() -> None:
    from arrietty.music_transformer_assets import SOURCE_REPO, T2T_SOURCE, VARIANT_FILES

    assert len(SOURCE_REPO[1]) == 40 and T2T_SOURCE[1:] == ("v1.15.7", "15ea434070b341e36b356ff7224ba7d247cac8a4")
    assert set(VARIANT_FILES) == {"piano-transformer-unconditional", "piano-transformer-melody"}
    for files in VARIANT_FILES.values():
        assert {Path(name).suffix for name in files} == {".index", ".data-00000-of-00001"}
        for size, sha, md5 in files.values():
            assert size > 7_000 and len(sha) == 64 and md5.endswith("==")
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "score2perf Piano Transformer" in notice
    for name in (
        "LICENSE", "magenta/models/score2perf/music_encoders.py", "magenta/models/score2perf/score2perf.py",
        "tensor2tensor/models/transformer.py", "tensor2tensor/layers/common_attention.py",
        "tensor2tensor/utils/adafactor.py",
    ):
        digest = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
        assert f"| `{name}` | `{digest}` |" in notice


def test_config_parsing_and_validation(tmp_path: Path) -> None:
    from arrietty.config_music_transformer import MusicTransformerConfig, validate_music_transformer_config

    validate_music_transformer_config(_config())
    with pytest.raises(ConfigError, match="variant"):
        validate_music_transformer_config(_config(variant="relative-attention"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_music_transformer_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="melody_midi"):
        validate_music_transformer_config(_config(variant="piano-transformer-melody"))
    for values, message in [({"schedule_start_step": -2}, "schedule"), ({"top_k": 0}, "top_k"),
                            ({"max_target_length": 8}, "max_target"), ({"onset_grid_fps": 0.5}, "onset_grid")]:
        with pytest.raises(ConfigError, match=message):
            validate_music_transformer_config(_config(**values))
    parsed = MusicTransformerConfig.from_dict(
        {"augmentation": "false", "melody_is_monophonic": "yes", "primer_midi": "", "top_k": "12"},
        base_dir=tmp_path,
    )
    assert parsed.augmentation is False and parsed.melody_is_monophonic is True
    assert parsed.primer_midi is None and parsed.top_k == 12 and parsed.schedule_start_step == -1


def test_checkpoint_routing_uses_variant_directory(tmp_path: Path) -> None:
    from arrietty.checkpoint_paths import expected_variant_dir
    from arrietty.checkpoints import missing_checkpoints

    variant = "piano-transformer-unconditional"
    assert expected_variant_dir(tmp_path, variant, backend="music_transformer") == tmp_path / variant
    assert missing_checkpoints(tmp_path, variant, backend="music_transformer") == [
        "model.safetensors", "adafactor_slots.safetensors", "PROVENANCE.json"
    ]
    target = tmp_path / variant
    target.mkdir()
    for name in ("model.safetensors", "adafactor_slots.safetensors", "PROVENANCE.json"):
        (target / name).write_bytes(b"x")
    assert missing_checkpoints(tmp_path, variant, backend="music_transformer") == []


def _small_spec(has_inputs: bool = False):
    from arrietty.training.music_transformer_runtime import VariantSpec

    return VariantSpec(
        "tiny", has_inputs, num_layers=1, hidden_size=8, filter_size=16, num_heads=2,
        target_vocab=12, input_vocab=7, shared_embedding_and_softmax=not has_inputs, dropout=0.0, warmup_steps=10,
    )


def test_model_shapes_causality_and_conditioning_are_deterministic() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.music_transformer_runtime import build_model

    torch.manual_seed(3)
    model = build_model(_small_spec(True)).eval()
    for parameter in model.parameters():
        parameter.data.normal_(0.0, 0.2)
    targets = torch.tensor([[2, 3, 4, 5]])
    own = torch.tensor([[2, 3, 4]])
    other = torch.tensor([[4, 3, 2]])
    with torch.no_grad():
        logits = model(targets, own)
        changed_future = model(torch.tensor([[2, 3, 9, 8]]), own)
        mismatched = model(targets, other)
    assert logits.shape == (1, 4, 12)
    assert torch.equal(logits[:, :2], changed_future[:, :2]), "decoder must be causal"
    assert not torch.equal(logits, mismatched), "melody input must affect deterministic logits"


def test_runtime_loss_schedule_and_dropout_formulas() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.music_transformer_runtime import (
        broadcast_dropout,
        learning_rate,
        model_loss,
        padded_cross_entropy,
        timing_signal,
    )

    logits = torch.tensor([[[3.0, 1.0, -2.0], [0.0, 2.0, 1.0], [9.0, -4.0, 0.0]]])
    labels = torch.tensor([[0, 2, 0]])
    numerator, denominator = padded_cross_entropy(logits, labels)
    assert denominator.item() == 1 and model_loss(numerator, denominator) == pytest.approx(
        -torch.log_softmax(logits[0, 1], -1)[2].item()
    )
    assert learning_rate(0, 10_000) == pytest.approx(0.01)
    assert learning_rate(40_000, 10_000, 2.0) == pytest.approx(0.01)
    signal = timing_signal(3, 8)
    assert signal.shape == (1, 3, 8) and torch.allclose(signal[0, 0, :4], torch.zeros(4))
    generator = torch.Generator().manual_seed(0)
    dropped = broadcast_dropout(torch.ones(2, 5, 4), 0.5, (1,), True, generator)
    assert all(torch.equal(dropped[:, 0], dropped[:, i]) for i in range(1, 5))


def test_adafactor_matches_the_factored_update_formula_without_tensorflow() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.music_transformer_runtime import Adafactor

    initial = torch.tensor([[1.0, -2.0, 0.5], [0.25, 4.0, -1.0]])
    grad = torch.tensor([[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]])
    parameter = torch.nn.Parameter(initial.clone())
    parameter.grad = grad.clone()
    optimizer = Adafactor([("kernel", parameter, True)])
    lr, step = 0.03, 17
    oriented_value, oriented_grad = initial.t(), grad.t()
    mixing = (step + 1.0) ** -0.8
    squared = oriented_grad.square() + 1e-30
    vr = mixing * squared.mean(-1)
    vc = mixing * squared.mean(-2)
    update = oriented_grad * torch.rsqrt(vr / vr.mean(-1, keepdim=True)).unsqueeze(-1) * torch.rsqrt(vc).unsqueeze(-2)
    update /= max(1.0, float(update.square().mean().sqrt()))
    scale = lr * max(float(oriented_value.square().mean().sqrt()), 1e-3)
    expected = initial - (scale * update).t()
    optimizer.step(lr, step)
    assert torch.allclose(parameter, expected, atol=1e-7)
    assert torch.allclose(optimizer.entries[0][3]["vr"], vr)
    assert torch.allclose(optimizer.entries[0][3]["vc"], vc)


def test_tensorflow_name_mapping_accounts_for_every_small_model_parameter() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.music_transformer_runtime import build_model, tf_names, tf_to_torch

    spec = _small_spec(True)
    model = build_model(spec)
    mapping = tf_names(spec)
    assert set(mapping) == set(dict(model.named_parameters()))
    weights = {}
    for target, (source, transposed) in mapping.items():
        shape = tuple(dict(model.named_parameters())[target].shape)
        source_shape = tuple(reversed(shape)) if transposed else shape
        weights[source] = np.zeros(source_shape, np.float32)
    converted = tf_to_torch(spec, weights)
    assert set(converted) == set(mapping)
    assert all(converted[name].shape == tuple(dict(model.named_parameters())[name].shape) for name in converted)
    with pytest.raises(KeyError, match="unmapped"):
        tf_to_torch(spec, {**weights, "transformer/body/extra": np.zeros(1, np.float32)})


def test_score2perf_event_encodings_and_accompaniment_split(monkeypatch) -> None:
    note_seq = pytest.importorskip("note_seq")
    from arrietty.training import music_transformer_data as data

    sequence = note_seq.NoteSequence()
    sequence.tempos.add(qpm=120)
    sequence.notes.add(pitch=60, velocity=96, start_time=0.0, end_time=0.5, instrument=7)
    sequence.notes.add(pitch=48, velocity=80, start_time=0.0, end_time=1.0, instrument=0)
    sequence.total_time = 1.0
    performance = data.encode_performance(sequence)
    assert performance[-1] == 1 and data.target_vocab_size() == 310
    decoded = data.decode_performance(performance)
    assert sorted(note.pitch for note in decoded.notes) == [48, 60]
    melody_ids = data.encode_melody(sequence)
    assert all(2 <= token < 92 for token in melody_ids)
    monkeypatch.setattr(note_seq.melody_inference, "infer_melody_for_sequence", lambda *_args, **_kwargs: 7)
    accompaniment, melody = data.melody_segment(sequence)
    assert [note.pitch for note in accompaniment.notes] == [48]
    assert [note.pitch for note in melody.notes] == [60]


def test_drift_tolerant_melody_metric_keeps_exact_pitch_and_control_margin() -> None:
    note_seq = pytest.importorskip("note_seq")
    from arrietty.training.music_transformer import melody_following_rate

    melody, performance = note_seq.NoteSequence(), note_seq.NoteSequence()
    for index, pitch in enumerate((60, 62, 64, 65)):
        melody.notes.add(pitch=pitch, start_time=index * 4.0, end_time=index * 4.0 + 0.5)
        performance.notes.add(pitch=pitch, start_time=index * 4.0 + index * 0.11, end_time=index * 4.0 + 0.7)
    shifted = note_seq.NoteSequence()
    for note in melody.notes:
        shifted.notes.add(pitch=note.pitch + 5, start_time=note.start_time, end_time=note.end_time)
    assert melody_following_rate(performance, melody) == 1.0
    assert melody_following_rate(performance, melody, 0.1) == 0.25
    assert melody_following_rate(performance, shifted) == 0.0
    with pytest.raises(ValueError):
        melody_following_rate(performance, melody, -0.1)


def test_backend_facts_graph_fields_and_score_editor() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends import music_transformer as backend

    defaults = _default_paths(ROOT)
    definitions = backend.build_node_definitions(ROOT, defaults)
    assert backend_attribute("music_transformer", "READINESS") is backend.READINESS
    assert backend.RUNTIME_CONTRACT["train"][2] == "train_music_transformer"
    assert defaults["music_transformer_vendor"].endswith("MusicTransformer")
    prompt_fields = definitions["music_transformer_prompt"]["fields"]
    score = next(field for field in prompt_fields if field["key"] == "score")
    assert score["kind"] == "score" and score["score"]["format"] == "midi"
    assert definitions[backend.MODEL_NODE_TYPE]["backend"] == "music_transformer"


def test_no_placeholder_and_docs_describe_the_critical_contracts() -> None:
    paths = (
        "src/arrietty/model_backends/music_transformer.py", "src/arrietty/configs/music_transformer.py",
        "src/arrietty/assets/music_transformer.py", "src/arrietty/training/music_transformer.py",
        "src/arrietty/training/music_transformer_data.py", "src/arrietty/training/music_transformer_runtime.py",
    )
    assert all("TODO(integration)" not in (ROOT / path).read_text(encoding="utf-8") for path in paths)
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "accompaniment" in notice and "separate MIDI track" in notice
