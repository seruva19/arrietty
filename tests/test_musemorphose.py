"""Contracts for the MuseMorphose backend.

Two things carry the risk here. The attribute classes are the model's whole point, and
they are recomputed from the score by upstream thresholds - an off-by-one bin silently
changes what the style knob means. And LoRA cannot reach q/k/v, because attention is
`nn.MultiheadAttention` with a fused `in_proj_weight`; a target list copied from a
sibling backend would match nothing and train nothing.
"""

from __future__ import annotations

import csv
import importlib
import pickle
import sys
from pathlib import Path

import pytest

from arrietty.config import RunConfig
from arrietty.config_base import ConfigError
from arrietty.config_musemorphose import ATTRIBUTE_CLASSES, MuseMorphoseConfig, validate_musemorphose_config
from arrietty.model_backends import musemorphose as backend
from arrietty.training.musemorphose_data import (
    POLYPHONY_BOUNDS,
    RHYTHM_BOUNDS,
    SLOTS_PER_BAR,
    MuseMorphoseManifestDataset,
    bar_attributes,
    collate_musemorphose,
    load_piece,
    load_vocabulary,
)

ROOT = Path(__file__).resolve().parents[1]


def _create_marker(path: str) -> None:
    Path(path).write_text("pickle reducer executed", encoding="utf-8")


class _MaliciousPickle:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return _create_marker, (str(self.marker),)


def _events(bars: list[list[tuple[int, int]]]) -> tuple[list[int], list[dict]]:
    """Build a REMI stream: each bar is a list of (position, notes-at-that-position)."""
    events: list[dict] = []
    positions: list[int] = []
    for bar in bars:
        positions.append(len(events))
        events.append({"name": "Bar", "value": None})
        for slot, count in bar:
            events.append({"name": "Beat", "value": slot})
            for _ in range(count):
                events.append({"name": "Note_Pitch", "value": 60})
    return positions, events


def _vocabulary(tmp_path: Path) -> Path:
    """Mirrors the released vocabulary's shape: no PAD and no UNK inside it.

    Upstream appends PAD one past the table, which is why the model head carries one
    more row than the vocabulary has entries. A fixture that invented PAD_None would
    guard a contract the real checkpoint does not have.
    """
    event2idx = {"Bar_None": 0, "EOS_None": 1, "Note_Pitch_60": 2}
    for slot in range(SLOTS_PER_BAR):
        event2idx[f"Beat_{slot}"] = 3 + slot
    idx2event = {value: key for key, value in event2idx.items()}
    path = tmp_path / "vocab.pkl"
    path.write_bytes(pickle.dumps([event2idx, idx2event]))
    return path


def _config(tmp_path: Path, rows: list[dict[str, str]], **section) -> RunConfig:
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["remi_path"])
        writer.writeheader()
        writer.writerows(rows)
    section.setdefault("vocab_path", str(_vocabulary(tmp_path)))
    return RunConfig.from_dict(
        {
            "project_name": "musemorphose-test",
            "output_dir": str(tmp_path / "runs"),
            "run_mode": "train",
            "dataset": {"manifest_csv": str(manifest)},
            "trainer": {
                "backend": "musemorphose",
                "model_variant": "musemorphose-base",
                "checkpoints_dir": str(tmp_path / "checkpoints"),
                "vendor_repo": str(ROOT / "vendor" / "MuseMorphose"),
            },
            "musemorphose": section,
        },
        base_dir=tmp_path,
    )


def test_lora_targets_avoid_the_fused_attention_projection() -> None:
    targets = backend.ADAPTER_TARGETS.split(",")
    assert targets == ["out_proj", "linear1", "linear2"]
    for unreachable in ("q_proj", "k_proj", "v_proj"):
        assert unreachable not in targets, (
            f"{unreachable} lives inside a fused in_proj_weight and cannot be targeted"
        )


def test_max_bars_excludes_later_bars_from_encoder_and_decoder(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    positions, events = _events([[(0, 1)], [(12, 1)]])
    (tmp_path / "piece.pkl").write_bytes(pickle.dumps((positions, events)))
    config = _config(tmp_path, [{"remi_path": "piece.pkl"}], max_bars=1, enc_seqlen=16, dec_seqlen=64)
    vocabulary, _ = load_vocabulary(config.musemorphose.vocab_path)
    item = MuseMorphoseManifestDataset(config, vocabulary)[0]
    first_bar = [vocabulary[f"{e['name']}_{e['value']}"] for e in events[:positions[1]]]
    assert item["decoder_input"].tolist() == first_bar[:-1]
    assert item["decoder_target"].tolist() == first_bar[1:]
    assert vocabulary["Beat_12"] not in item["encoder_bars"][0].tolist()


def test_attribute_thresholds_match_upstream() -> None:
    """Copied from the released attributes.py; drifting silently rescales the knob."""
    assert RHYTHM_BOUNDS == (0.2, 0.25, 0.32, 0.38, 0.44, 0.5, 0.63)
    assert POLYPHONY_BOUNDS == (2.63, 3.06, 3.50, 4.00, 4.63, 5.44, 6.44)
    assert len(RHYTHM_BOUNDS) + 1 == ATTRIBUTE_CLASSES
    assert len(POLYPHONY_BOUNDS) + 1 == ATTRIBUTE_CLASSES


def test_a_sparse_bar_scores_low_and_a_dense_one_scores_high() -> None:
    positions, events = _events([[(0, 1)], [(slot, 1) for slot in range(SLOTS_PER_BAR)]])
    rhythm, polyphony = bar_attributes(events, positions)
    assert len(rhythm) == len(polyphony) == 2
    assert rhythm[0] == 0, "one onset in sixteen slots is the lowest intensity"
    assert rhythm[1] == ATTRIBUTE_CLASSES - 1, "every slot filled is the highest"
    assert all(0 <= value < ATTRIBUTE_CLASSES for value in rhythm + polyphony)


def test_polyphony_counts_notes_per_sounding_slot() -> None:
    thin_positions, thin_events = _events([[(0, 1), (4, 1)]])
    thick_positions, thick_events = _events([[(0, 8), (4, 8)]])
    thin = bar_attributes(thin_events, thin_positions)[1][0]
    thick = bar_attributes(thick_events, thick_positions)[1][0]
    assert thin < thick, "eight notes per onset must bin higher than one"
    assert thin == 0 and thick == ATTRIBUTE_CLASSES - 1


def test_dataset_builds_the_three_dimensional_encoder_input(tmp_path: Path) -> None:
    positions, events = _events([[(0, 1), (8, 1)], [(0, 2)]])
    piece = tmp_path / "piece.pkl"
    piece.write_bytes(pickle.dumps([positions, events]))
    config = _config(tmp_path, [{"remi_path": "piece.pkl"}], max_bars=2, enc_seqlen=16, dec_seqlen=64)
    vocabulary, _ = load_vocabulary(Path(config.musemorphose.vocab_path))
    dataset = MuseMorphoseManifestDataset(config, vocabulary)

    sample = dataset[0]
    assert sample["encoder_bars"].shape == (2, 16), "one padded row per bar"
    assert sample["bar_positions"].shape[0] == 3, "one per bar plus a closing sentinel"
    assert sample["rhythm"].shape[0] == 2 and sample["polyphony"].shape[0] == 2

    batch = collate_musemorphose([sample], pad_token_id=dataset.pad_token)
    assert batch["encoder"].shape == (16, 1, 2), "(seqlen_per_bar, batch, n_bars)"
    assert batch["decoder_input"].shape == batch["decoder_target"].shape
    assert batch["padding_mask"].shape == (2, 16)


def test_collate_masks_padded_targets_out_of_the_loss(tmp_path: Path) -> None:
    """Padding only appears in a ragged batch, which is the case worth pinning."""
    short = tmp_path / "short.pkl"
    short.write_bytes(pickle.dumps(list(_events([[(0, 1)]]))))
    long = tmp_path / "long.pkl"
    long.write_bytes(pickle.dumps(list(_events([[(slot, 2) for slot in range(SLOTS_PER_BAR)]]))))
    config = _config(
        tmp_path,
        [{"remi_path": "short.pkl"}, {"remi_path": "long.pkl"}],
        max_bars=1, enc_seqlen=16, dec_seqlen=64,
    )
    vocabulary, _ = load_vocabulary(Path(config.musemorphose.vocab_path))
    dataset = MuseMorphoseManifestDataset(config, vocabulary)
    assert dataset.pad_token == len(vocabulary), "PAD sits one past the vocabulary"
    assert dataset.pad_token not in vocabulary.values(), "PAD must not collide with a real token"
    batch = collate_musemorphose([dataset[0], dataset[1]], pad_token_id=dataset.pad_token)

    targets = batch["decoder_target"]
    assert targets.shape == batch["decoder_input"].shape
    # The shorter example is padded; those positions must leave the loss.
    assert -100 in targets[:, 0].tolist()
    assert -100 not in targets[:, 1].tolist(), "the longest example needs no padding"
    assert batch["padding_mask"].any(), "padded encoder bars are masked out of attention"


def test_an_unmapped_event_is_refused_rather_than_silently_replaced(tmp_path: Path) -> None:
    """The released vocabulary has no UNK, so an unknown event is a real mismatch."""
    positions = [0]
    events = [{"name": "Bar", "value": None}, {"name": "Chord", "value": "Z_nonsense"}]
    piece = tmp_path / "piece.pkl"
    piece.write_bytes(pickle.dumps([positions, events]))
    config = _config(tmp_path, [{"remi_path": "piece.pkl"}], max_bars=1, enc_seqlen=16, dec_seqlen=64)
    vocabulary, _ = load_vocabulary(Path(config.musemorphose.vocab_path))
    dataset = MuseMorphoseManifestDataset(config, vocabulary)
    with pytest.raises(ConfigError, match="no entry for"):
        dataset[0]


def test_the_released_vocabulary_has_no_pad_or_unk_token() -> None:
    """Guards the assumption the pad handling rests on, against the real file."""
    vocabulary, _ = load_vocabulary(ROOT / "vendor" / "MuseMorphose" / "pickles" / "remi_vocab.pkl")
    assert "PAD_None" not in vocabulary and "UNK_None" not in vocabulary
    assert vocabulary["Bar_None"] == 0, "index 0 is a real token, never padding"
    assert max(vocabulary.values()) == len(vocabulary) - 1


def test_a_malformed_piece_is_reported_not_unpacked(tmp_path: Path) -> None:
    piece = tmp_path / "bad.pkl"
    piece.write_bytes(pickle.dumps({"not": "a pair"}))
    with pytest.raises(ConfigError, match="bar_positions"):
        load_piece(piece)


@pytest.mark.parametrize("loader", [load_piece, load_vocabulary])
def test_pickle_inputs_reject_arbitrary_globals_without_executing_them(tmp_path: Path, loader) -> None:
    marker = tmp_path / "executed.txt"
    payload = tmp_path / "hostile.pkl"
    payload.write_bytes(pickle.dumps(_MaliciousPickle(marker)))

    with pytest.raises(ConfigError, match="plain-data pickle"):
        loader(payload)

    assert not marker.exists()


def test_dataset_reports_a_missing_column(tmp_path: Path) -> None:
    config = _config(tmp_path, [{"remi_path": "piece.pkl"}])
    other = tmp_path / "other.csv"
    other.write_text("something_else\nvalue\n", encoding="utf-8")
    config.dataset.manifest_csv = other
    vocabulary, _ = load_vocabulary(Path(config.musemorphose.vocab_path))
    with pytest.raises(ConfigError, match="REMI column"):
        MuseMorphoseManifestDataset(config, vocabulary)


def test_manifest_first_row_routes_relative_piece_and_names_missing_file(tmp_path: Path) -> None:
    config = _config(tmp_path, [{"remi_path": "pieces/song.pkl"}])
    vocabulary, _ = load_vocabulary(Path(config.musemorphose.vocab_path))
    dataset = MuseMorphoseManifestDataset(config, vocabulary)
    expected = (tmp_path / "pieces/song.pkl").resolve()
    assert dataset.piece_path(0) == expected
    with pytest.raises(ConfigError, match=r"REMI piece is missing: .*song\.pkl"):
        dataset[0]


def test_attribute_classes_are_validated_against_the_trained_range(tmp_path: Path) -> None:
    config = _config(tmp_path, [{"remi_path": "p.pkl"}])
    validate_musemorphose_config(config)
    config.musemorphose.rhythm_class = ATTRIBUTE_CLASSES
    with pytest.raises(ConfigError, match="rhythm_class"):
        validate_musemorphose_config(config)
    config.musemorphose.rhythm_class = -1  # keep the source value
    validate_musemorphose_config(config)
    config.musemorphose.polyphony_class = -2
    with pytest.raises(ConfigError, match="polyphony_class"):
        validate_musemorphose_config(config)


def test_kl_schedule_is_validated(tmp_path: Path) -> None:
    config = _config(tmp_path, [{"remi_path": "p.pkl"}])
    config.musemorphose.kl_cycle_steps = 0
    with pytest.raises(ConfigError, match="KL schedule"):
        validate_musemorphose_config(config)


def test_beta_anneals_from_zero_and_is_capped() -> None:
    from arrietty.training.musemorphose import _beta

    section = MuseMorphoseConfig(kl_max_beta=0.01, kl_cycle_steps=100, no_kl_steps=10)
    assert _beta(1, section) == 0.0, "no KL pressure while the decoder warms up"
    assert _beta(5, section) == 0.0
    assert 0 < _beta(40, section) <= section.kl_max_beta
    assert _beta(99, section) == section.kl_max_beta, "capped, never overshooting"
    section.constant_kl = True
    assert _beta(1, section) == section.kl_max_beta


def test_vendored_tree_carries_what_the_backend_imports() -> None:
    tree = ROOT / "vendor" / "MuseMorphose"
    for relative in ("model/musemorphose.py", "pickles/remi_vocab.pkl", "remi2midi.py", "LICENSE"):
        assert (tree / relative).is_file(), f"vendored tree is missing {relative}"
    notice = (tree / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "069570279db65ffb3914ca9aacab8061badfacb3" in notice
    assert "CC-BY-4.0" in notice, "the weights licence must be stated"


def test_upstream_context_preserves_unrelated_lazy_imports(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from arrietty.training.musemorphose import upstream_context

    config = _config(tmp_path, [{"remi_path": "p.pkl"}])
    module_name = "musemorphose_unrelated_lazy_dependency"
    (tmp_path / f"{module_name}.py").write_text("VALUE = 7\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(module_name, None)

    with upstream_context(config):
        imported = importlib.import_module(module_name)

    assert imported.VALUE == 7
    assert sys.modules[module_name] is imported
    sys.modules.pop(module_name, None)


def test_example_config_parses() -> None:
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "musemorphose" / "example.yaml")
    assert config.trainer.backend == "musemorphose"
    assert list(config.lora.target_modules) == ["out_proj", "linear1", "linear2"]


def test_backend_declares_its_own_facts() -> None:
    """Tests the backend declaration contract independently of its current readiness level."""
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "CC-BY-4.0" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    # The declaration is what the centre reads, rather than a central table entry.
    declared = backend_attribute("musemorphose", "READINESS")
    assert declared is backend.READINESS
