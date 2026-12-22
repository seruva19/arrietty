from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.musicon_gen_assets import (
    MUSICON_GEN_ASSETS,
    MUSICON_GEN_TRAINING_ASSET,
    WEIGHTS_TERMS,
    inspect_musicon_gen_assets,
    verify_musicon_gen_checkpoints,
)
import arrietty.musicon_gen_assets as musicon_gen_assets
from arrietty.training.musicon_gen import codebook_cross_entropy
from arrietty.training.musicon_gen_conditioning import (
    add_framewise_control,
    chord_text_to_frames,
    chord_to_pitch_classes,
    fuse_musicon_gen_conditions,
    rhythm_from_bpm,
    run_control_injected_layers,
)
from arrietty.training.musicon_gen_lora import (
    ARCHITECTURE,
    CONTROL_INJECTION_LAYERS,
    LORA_LAYERS,
    apply_musicon_gen_lora,
    load_musicon_gen_adapter,
    save_musicon_gen_adapter,
    validate_musicon_gen_model,
)


class _TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, batch_first=True) for _ in range(48)]
        )
        self.dim = 1536
        self.condition_provider = SimpleNamespace(
            conditioners={
                "chord": SimpleNamespace(output_proj=nn.Linear(12, 8)),
                "beat": SimpleNamespace(output_proj=nn.Linear(1, 8)),
            }
        )
        self.fuser = SimpleNamespace(
            in_attn=True,
            fuse2cond={"sum": ["chord", "beat"], "prepend": ["chord", "description"]},
        )


def test_architecture_contract_is_musicgen_melody_1_5b() -> None:
    assert ARCHITECTURE.decoder_layers == 48
    assert ARCHITECTURE.hidden_size == 1536
    assert (ARCHITECTURE.codebooks, ARCHITECTURE.codebook_size, ARCHITECTURE.frame_rate) == (4, 2048, 50)
    assert CONTROL_INJECTION_LAYERS == tuple(range(0, 33, 4))
    assert LORA_LAYERS == tuple(range(0, 48, 4))


def test_checkpoint_contract_detects_expected_components() -> None:
    lm = _TinyLM()
    model = SimpleNamespace(
        lm=lm,
        compression_model=SimpleNamespace(num_codebooks=4, cardinality=2048, frame_rate=50),
    )
    observed = validate_musicon_gen_model(model)
    assert observed["decoder_layers"] == 48
    assert observed["chord_bins"] == 12
    assert observed["in_attention"] is True


def test_checkpoint_contract_accepts_real_moduledict_conditioners() -> None:
    lm = _TinyLM()
    lm.condition_provider.conditioners = nn.ModuleDict(
        {"chord": nn.Module(), "beat": nn.Module()}
    )
    lm.condition_provider.conditioners["chord"].output_proj = nn.Linear(12, 8)
    lm.condition_provider.conditioners["beat"].output_proj = nn.Linear(1, 8)
    model = SimpleNamespace(
        lm=lm,
        compression_model=SimpleNamespace(num_codebooks=4, cardinality=2048, frame_rate=50),
    )
    assert validate_musicon_gen_model(model)["beat_bins"] == 1


def test_checkpoint_contract_rejects_wrong_condition_fuser() -> None:
    lm = _TinyLM()
    lm.fuser.fuse2cond["sum"] = ["chord"]
    model = SimpleNamespace(
        lm=lm,
        compression_model=SimpleNamespace(num_codebooks=4, cardinality=2048, frame_rate=50),
    )
    with pytest.raises(Exception, match="architecture mismatch"):
        validate_musicon_gen_model(model)


def test_chord_and_rhythm_controls_follow_50_hz_contract() -> None:
    c_major = chord_to_pitch_classes("C")
    a_minor = chord_to_pitch_classes("A:min")
    assert c_major.nonzero().flatten().tolist() == [0, 4, 7]
    assert a_minor.nonzero().flatten().tolist() == [0, 4, 9]

    frames = chord_text_to_frames("C G", bpm=60, meter=1, duration_seconds=2)
    assert frames.shape == (100, 12)
    assert torch.equal(frames[0], c_major)
    assert torch.equal(frames[50], chord_to_pitch_classes("G"))

    rhythm = rhythm_from_bpm(bpm=60, meter=4, duration_seconds=2)
    assert rhythm.shape == (100, 1)
    assert rhythm[0, 0].item() == pytest.approx(1.9)
    assert rhythm[50, 0].item() == pytest.approx(0.9)


@pytest.mark.parametrize("chord_text", ["", "   ", ",", ",, ,,"])
def test_chord_text_rejects_progressions_without_chords(chord_text: str) -> None:
    class GuardedBar(str):
        def __new__(cls, value: str):
            instance = super().__new__(cls, value)
            instance.comma_split_count = 0
            return instance

        def split(self, sep: str | None = None, maxsplit: int = -1):
            if sep == ",":
                self.comma_split_count += 1
                if self.comma_split_count > 1:
                    raise AssertionError("comma-only progression did not advance")
            return super().split(sep, maxsplit)

    class GuardedChordText(str):
        def split(self, sep: str | None = None, maxsplit: int = -1):
            parts = super().split(sep, maxsplit)
            return [GuardedBar(part) for part in parts] if sep is None else parts

    with pytest.raises(ConfigError, match="no chord labels|chord text is empty"):
        chord_text_to_frames(GuardedChordText(chord_text), bpm=60, meter=1, duration_seconds=2)


def test_chord_text_skips_empty_bars_and_preserves_no_chord_labels() -> None:
    frames = chord_text_to_frames("C,,G , N,D", bpm=60, meter=1, duration_seconds=2)

    assert frames.shape == (100, 12)
    assert torch.equal(frames[:25], chord_to_pitch_classes("C").expand(25, -1))
    assert torch.equal(frames[25:50], chord_to_pitch_classes("G").expand(25, -1))
    assert torch.count_nonzero(frames[50:75]) == 0
    assert torch.equal(frames[75:], chord_to_pitch_classes("D").expand(25, -1))


def test_framewise_control_aligns_after_text_and_chord_prefix() -> None:
    hidden = torch.zeros(1, 7, 3)
    control = torch.arange(9, dtype=torch.float32).reshape(1, 3, 3)
    result = add_framewise_control(hidden, control)
    assert torch.equal(result[:, :4], hidden[:, :4])
    assert torch.equal(result[:, -3:], control)


def test_chord_prefix_and_framewise_control_are_injected_at_exact_layers() -> None:
    tokens = torch.zeros(1, 4, 2)
    text = torch.zeros(1, 1, 2)
    chords = torch.ones(1, 4, 2)
    rhythm = torch.full((1, 4, 2), 2.0)
    hidden, control = fuse_musicon_gen_conditions(
        tokens, text, chords, rhythm, chord_prefix_frames=2
    )
    assert hidden.shape == (1, 7, 2)
    assert torch.equal(hidden[:, :2], torch.ones(1, 2, 2))
    assert torch.equal(control, torch.full((1, 4, 2), 3.0))

    layers = nn.ModuleList([nn.Identity() for _ in range(33)])
    output = run_control_injected_layers(
        layers, hidden, control, injection_layers=CONTROL_INJECTION_LAYERS
    )
    assert torch.equal(output[:, :3], hidden[:, :3])
    assert torch.equal(output[:, -4:], torch.full((1, 4, 2), 27.0))


def test_packed_qkv_lora_is_a_real_weight_parametrization(tmp_path: Path) -> None:
    lm = _TinyLM()
    targets = apply_musicon_gen_lora(lm, rank=2, alpha=4)
    assert len(targets) == len(LORA_LAYERS) * 4
    assert "transformer.layers.0.self_attn.in_proj_weight" in targets
    assert "transformer.layers.44.linear2.weight" in targets

    trainable = [(name, parameter) for name, parameter in lm.named_parameters() if parameter.requires_grad]
    assert trainable
    assert all("lora_" in name for name, _parameter in trainable)
    qkv = lm.transformer.layers[0].self_attn
    original = qkv.parametrizations.in_proj_weight.original.detach().clone()
    with torch.no_grad():
        qkv.parametrizations.in_proj_weight[0].lora_B.fill_(0.25)
    assert not torch.equal(qkv.in_proj_weight, original)

    adapter_dir = save_musicon_gen_adapter(
        lm, tmp_path / "adapter", rank=2, alpha=4, base_revision="test-revision"
    )
    restored = _TinyLM()
    apply_musicon_gen_lora(restored, rank=2, alpha=4)
    loaded = load_musicon_gen_adapter(restored, adapter_dir)
    assert len(loaded) == len(targets)
    assert torch.equal(
        restored.transformer.layers[0].self_attn.parametrizations.in_proj_weight[0].lora_B,
        qkv.parametrizations.in_proj_weight[0].lora_B,
    )


def test_adapter_loader_rejects_wrong_base_revision(tmp_path: Path) -> None:
    lm = _TinyLM()
    apply_musicon_gen_lora(lm, rank=2, alpha=4)
    adapter_dir = save_musicon_gen_adapter(
        lm, tmp_path / "adapter", rank=2, alpha=4, base_revision="wrong"
    )
    with pytest.raises(Exception, match="base revision"):
        load_musicon_gen_adapter(lm, adapter_dir, expected_base_revision="expected")


def test_adapter_loader_rejects_tampered_metadata(tmp_path: Path) -> None:
    lm = _TinyLM()
    apply_musicon_gen_lora(lm, rank=2, alpha=4)
    adapter_dir = save_musicon_gen_adapter(
        lm, tmp_path / "adapter", rank=2, alpha=4, base_revision="expected"
    )
    metadata_path = adapter_dir / "adapter_config.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["targets"] = metadata["targets"][:-1]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(Exception, match="targets"):
        load_musicon_gen_adapter(lm, adapter_dir, expected_base_revision="expected")


def test_codebook_cross_entropy_averages_each_codebook_equally() -> None:
    logits = torch.tensor(
        [[[[4.0, 0.0], [0.0, 4.0]], [[0.0, 4.0], [4.0, 0.0]]]],
        requires_grad=True,
    )
    targets = torch.tensor([[[0, 1], [1, 0]]])
    mask = torch.tensor([[[True, False], [True, True]]])
    loss, per_codebook = codebook_cross_entropy(logits, targets, mask)
    expected_0 = nn.functional.cross_entropy(logits[:, 0, :1].reshape(-1, 2), torch.tensor([0]))
    expected_1 = nn.functional.cross_entropy(logits[:, 1].reshape(-1, 2), torch.tensor([1, 0]))
    assert torch.allclose(loss, (expected_0 + expected_1) / 2)
    assert len(per_codebook) == 2
    loss.backward()
    assert logits.grad is not None


def test_asset_pins_and_noncommercial_terms_are_exact(tmp_path: Path) -> None:
    state, compression = MUSICON_GEN_ASSETS
    assert (state.size, state.sha256) == (
        2_771_389_847,
        "a98dc74f6eb059a90cbb788864553925cbb67dee0cbc4e39a4237089c4b677bf",
    )
    assert (compression.size, compression.sha256) == (
        589,
        "4053c549fc0feda895fec82b607129d3b86cf85767d0a8540f3eee5e431a1bfd",
    )
    assert (MUSICON_GEN_TRAINING_ASSET.size, MUSICON_GEN_TRAINING_ASSET.sha256) == (
        12_779_125_149,
        "29d8540060d90250e8b94fcce53bbbe8c9df4e1eb32886096f44a5c29c46a536",
    )
    assert WEIGHTS_TERMS == "CC-BY-NC-4.0"
    report = inspect_musicon_gen_assets(tmp_path, include_training=True)
    assert len(report) == 3
    assert all(item["present"] is False and item["terms"] == WEIGHTS_TERMS for item in report.values())


def test_runtime_verification_rejects_equal_size_checkpoint_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trusted = b"trusted"
    spec = musicon_gen_assets.MusiConGenAsset(
        repo_id="test/repo",
        revision="revision",
        filename="state_dict.bin",
        size=len(trusted),
        sha256=hashlib.sha256(trusted).hexdigest(),
        directory="musicongen",
        role="test",
    )
    monkeypatch.setattr(musicon_gen_assets, "MUSICON_GEN_ASSETS", (spec,))
    target = tmp_path / "musicongen" / "state_dict.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"hostile")
    with pytest.raises(RuntimeError, match="integrity verification failed"):
        verify_musicon_gen_checkpoints(tmp_path)


def test_generation_control_manifest_resolves_relative_paths_without_audio(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from arrietty.training.musicon_gen import _read_rows

    manifest = tmp_path / "controls.csv"
    manifest.write_text("caption,chords,chord_path,beats_path\nKnown chord,C,annotations/chord.lab,annotations/beats.npy\n", encoding="utf-8")
    config = SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest),
        musicon_gen=SimpleNamespace(caption_column="caption", chord_column="chords",
                                   chord_path_column="chord_path", beat_path_column="beats_path"),
    )
    row, = _read_rows(config, require_audio=False)
    assert row["caption"] == "Known chord" and row["chords"] == "C"
    assert row["chord_path"] == str(tmp_path / "annotations/chord.lab")
    assert row["beats_path"] == str(tmp_path / "annotations/beats.npy")
    assert "audio_path" not in row
    with pytest.raises(ValueError, match="audio, caption, and chord controls"):
        _read_rows(config, require_audio=True)
