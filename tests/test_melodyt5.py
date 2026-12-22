"""Tests for the MelodyT5 backend.

The bar-level stacks share weights. Copy tasks preserve the input melody; copy
alignment is checked against the published upstream example.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_melodyt5 import (
    COPY_TASKS,
    PATCH_LENGTH,
    PATCH_SIZE,
    SHARE_WEIGHTS,
    TASKS,
    MelodyT5Config,
    validate_melodyt5_config,
)
from arrietty.model_backends import melodyt5 as backend
from arrietty.training.melodyt5 import CopyGuard
from arrietty.training.melodyt5_data import Patchilizer, incomplete_tail, with_task

ROOT = Path(__file__).resolve().parent.parent

# Upstream's published harmonization example, from the model card. The input side is the
# bare melody; the output side is the same melody with chord symbols inserted.
UPSTREAM_INPUT = (
    "%%harmonization\nL:1/4\nM:4/4\nK:B\n"
    " B, | F D/C/ B, F | G3/4A/8B/8 G !fermata!F F |"
)
UPSTREAM_OUTPUT = (
    "E:5\nL:1/4\nM:4/4\nK:B\n"
    '"B" B, |"F#/A#" F"B" D/C/"G#m" B,"D#m" F |'
    '"G#m7/B" G3/4A/8B/8"C#" G"F#" !fermata!F"B" F |'
)


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "melodyt5" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.melodyt5, key, value)
    return config


# --- the prompt ---


def test_the_prompt_is_upstreams_two_marked_sections() -> None:
    section = MelodyT5Config(
        task="variation", input_abc="L:1/8\nM:6/8\nK:D\n|: AFD DFA :|"
    )
    assert section.build_prompt() == (
        "%%input\n%%variation\nL:1/8\nM:6/8\nK:D\n|: AFD DFA :|\n%%output\n"
    )


def test_the_output_prefix_follows_the_output_marker() -> None:
    section = MelodyT5Config(
        task="harmonization", input_abc="K:B\n B, |", output_prefix="E:5\nK:B"
    )
    assert section.build_prompt().endswith("%%output\nE:5\nK:B\n")


def test_every_task_name_is_one_upstream_knows() -> None:
    assert set(COPY_TASKS) <= set(TASKS)
    assert TASKS == (
        "cataloging", "generation", "harmonization", "melodization",
        "segmentation", "transcription", "variation",
    )


def test_an_unknown_task_is_refused() -> None:
    """The name is tokenised as ordinary text, so a misspelling would condition on
    nothing rather than error - which is why it is checked here instead."""
    with pytest.raises(ConfigError, match="Unknown MelodyT5 task"):
        validate_melodyt5_config(_config(task="harmonisation"))


# --- bar patching at MelodyT5's size ---


def test_the_task_marker_gets_a_patch_of_its_own() -> None:
    """TunesFormer only gives `%%score` a patch; MelodyT5 gives any `%%` line one. That
    is what makes the task name condition anything - without it the marker would be
    folded into the first bar."""
    patchilizer = Patchilizer()
    patches = patchilizer.encode(UPSTREAM_INPUT)
    decoded = [patchilizer.patch2bar(patch) for patch in patches]
    assert decoded[:4] == ["%%harmonization\n", "L:1/4\n", "M:4/4\n", "K:B\n"]


def test_the_patch_is_sixty_four_slots_wide() -> None:
    patchilizer = Patchilizer()
    assert patchilizer.patch_size == PATCH_SIZE == 64
    assert patchilizer.patch_length == PATCH_LENGTH == 256
    for patch in patchilizer.encode(UPSTREAM_OUTPUT):
        assert len(patch) == 64


def test_the_two_sides_line_up_patch_for_patch() -> None:
    """The copy reads `input_patches[n]` while writing `output_patches[n]`. They are only
    in step because the input's `%%harmonization` marker is balanced by the output's
    `E:5` control code - this is upstream's own published pair, and it lines up."""
    patchilizer = Patchilizer()
    source = patchilizer.encode(UPSTREAM_INPUT, add_special_patches=True)
    target = patchilizer.encode(UPSTREAM_OUTPUT, add_special_patches=True)
    for index in range(1, 5):
        assert patchilizer.patch2bar(source[index])[:2] not in {"", "\n"}
    # header patches, in the same positions on both sides
    assert [patchilizer.patch2bar(target[index]) for index in (2, 3, 4)] == [
        "L:1/4\n", "M:4/4\n", "K:B\n"
    ]
    assert [patchilizer.patch2bar(source[index]) for index in (2, 3, 4)] == [
        "L:1/4\n", "M:4/4\n", "K:B\n"
    ]


def test_an_output_ending_mid_bar_loses_its_tail() -> None:
    """The bar split pairs text with a following delimiter, so trailing characters with
    no bar line after them are not a bar and disappear. On the output side of a training
    pair that is silent data loss."""
    assert incomplete_tail("K:D\n|: AFD DFA :| GFE") == " GFE"
    assert incomplete_tail("K:D\n|: AFD DFA :|") == ""


def test_the_task_marker_is_added_only_when_absent() -> None:
    assert with_task("K:D\n|abc|", "variation").startswith("%%variation\n")
    assert with_task("%%generation\nK:D", "variation").startswith("%%generation")
    with pytest.raises(ConfigError, match="Unknown MelodyT5 task"):
        with_task("K:D", "nonsense")


# --- the copy mechanism ---


def _guard(reference: str, delimiter: str = '"') -> CopyGuard:
    """A guard over a reference bar, with the same `start=1` the model uses."""
    return CopyGuard([1] + [ord(c) for c in reference], delimiter, start=1)


def test_the_melody_is_taken_from_the_input_not_the_model() -> None:
    """Outside an annotation the model's proposal is discarded entirely."""
    guard = _guard("ABC")
    emitted = "".join(chr(guard.feed(ord(proposed))) for proposed in "XYZ")
    assert emitted == "ABC"
    assert guard.substituted == 3


def test_the_model_writes_inside_the_delimiters() -> None:
    """A `"` the model proposes where the input has none opens an annotation: from there
    until the closing `"` the model's own characters are kept, and the input cursor does
    not advance."""
    guard = _guard("ABC")
    emitted = "".join(chr(guard.feed(ord(proposed))) for proposed in '"Gm"ABC')
    assert emitted == '"Gm"ABC'


def test_a_delimiter_already_in_the_input_is_copied_like_any_character() -> None:
    """When the reference itself holds the delimiter the proposal matches it, so it is
    substituted rather than treated as the model opening an annotation."""
    guard = _guard('"C" A')
    emitted = "".join(chr(guard.feed(ord(proposed))) for proposed in "xxxxx")
    assert emitted == '"C" A'


def test_segmentation_uses_a_different_delimiter() -> None:
    assert COPY_TASKS == {"harmonization": '"', "segmentation": "!"}
    guard = _guard("ABC", "!")
    emitted = "".join(chr(guard.feed(ord(proposed))) for proposed in "!x!ABC")
    assert emitted == "!x!ABC"


def test_copy_tasks_need_an_output_prefix_that_starts_with_a_control_code() -> None:
    """The input side opens with its `%%task` patch. Without a patch in front of the
    output's header the two sides are off by one for the whole piece, and the copy
    reproduces the wrong bar every time - silently."""
    config = _config(task="harmonization", input_abc="K:B\n B, |", output_prefix="")
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="needs a prefix"):
        validate_melodyt5_config(config)

    config = _config(
        task="harmonization", input_abc="K:B\n B, |", output_prefix="L:1/4\nK:B"
    )
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="must start with an `E:` line"):
        validate_melodyt5_config(config)

    config = _config(
        task="harmonization", input_abc="K:B\n B, |", output_prefix="E:5\nL:1/4\nK:B"
    )
    config.run_mode = "generate"
    validate_melodyt5_config(config)


def test_a_non_copy_task_needs_no_prefix() -> None:
    config = _config(task="variation", input_abc="K:D\n|abc|", output_prefix="")
    config.run_mode = "generate"
    validate_melodyt5_config(config)


# --- the tied stacks ---


def test_the_release_shares_its_bar_level_weights() -> None:
    assert SHARE_WEIGHTS is True


def test_the_model_ties_without_a_scratch_directory() -> None:
    """The tied model configuration is constructed in memory."""
    source = (ROOT / "src" / "arrietty" / "training" / "melodyt5_model.py").read_text(
        encoding="utf-8"
    )
    # The name appears in the docstring, which is where the divergence is explained.
    # What must not appear is a CALL to it.
    body = source.split('"""', 2)[2]
    assert "from_encoder_decoder_pretrained(" not in body
    assert "random_model" in source, "the divergence should be named where it is made"


def test_build_model_invokes_the_explicit_weight_tie() -> None:
    source = (ROOT / "src" / "arrietty" / "training" / "melodyt5_model.py").read_text(
        encoding="utf-8"
    )
    assert "def tie_stacks(" in source
    assert "tie_stacks(model)" in source, "build_model must actually call it"
    assert "setattr(target, attribute, parameter)" in source


def test_the_tie_takes_and_leaves_cross_attention_alone() -> None:
    """The decoder's cross-attention has no twin in the encoder, which is why the tie is
    a name-by-name walk rather than one module assigned to the other."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from arrietty.training.melodyt5_model import MelodyT5, build_configs, tie_stacks

    model = MelodyT5(*build_configs())
    shared = tie_stacks(model)
    assert shared > 0
    encoder = model.patch_level_decoder.base.encoder
    decoder = model.patch_level_decoder.base.decoder.transformer
    assert encoder.h[0].attn.c_attn.weight is decoder.h[0].attn.c_attn.weight
    # Cross-attention exists on the decoder only, and keeps its own weights.
    assert hasattr(decoder.h[0], "crossattention")
    assert not hasattr(encoder.h[0], "crossattention")


def test_the_legacy_buffer_filter_covers_cross_attention() -> None:
    """The filter covers attention masks without matching trainable bias weights."""
    from arrietty.training.melodyt5 import LEGACY_BUFFERS
    from arrietty.training.tunesformer import LEGACY_BUFFERS as SELF_ATTENTION

    assert set(SELF_ATTENTION) < set(LEGACY_BUFFERS)
    assert ".crossattention.bias" in LEGACY_BUFFERS
    for real in ("h.0.crossattention.c_attn.bias", "h.0.crossattention.q_attn.bias"):
        assert not real.endswith(LEGACY_BUFFERS), f"{real} is a weight, not a mask"
    for mask in ("h.0.crossattention.bias", "h.0.crossattention.masked_bias"):
        assert mask.endswith(LEGACY_BUFFERS)


def test_the_load_is_strict_about_the_tie() -> None:
    source = (ROOT / "src" / "arrietty" / "training" / "melodyt5.py").read_text(
        encoding="utf-8"
    )
    assert "weights_only=True" in source
    assert "not tied" in source, "the error should name the likely cause"


# --- config ---


def test_the_example_config_validates() -> None:
    validate_melodyt5_config(_config())


def test_generation_without_a_score_is_refused() -> None:
    config = _config(input_abc="")
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="needs a score to transform"):
        validate_melodyt5_config(config)


def test_an_abc_file_is_read_from_disk(tmp_path: Path) -> None:
    path = tmp_path / "tune.abc"
    path.write_text("K:D\n|abc|", encoding="utf-8")
    section = MelodyT5Config(input_abc=str(path))
    assert section.resolved_input() == "K:D\n|abc|"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_patch": 0}, "max_patch"),
        ({"max_patch": PATCH_LENGTH + 1}, "positions"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_k": -1}, "top_k"),
        ({"temperature": 0.0}, "temperature"),
        ({"tunes": 0}, "tunes"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_melodyt5_config(_config(**overrides))


# --- the data path ---


def test_the_manifest_needs_both_sides(tmp_path: Path) -> None:
    from arrietty.training.melodyt5_data import MelodyT5ManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["input"])
        writer.writeheader()
        writer.writerow({"input": "K:D\n|abc|"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="score-to-score pair"):
        MelodyT5ManifestDataset(config)


def test_the_task_column_names_the_task_per_row(tmp_path: Path) -> None:
    from arrietty.training.melodyt5_data import MelodyT5ManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["input", "output", "task"])
        writer.writeheader()
        writer.writerow({"input": "K:D\n|abc|", "output": "K:D\n|abd|", "task": "variation"})
        writer.writerow({"input": "K:D\n|abc|", "output": "K:D\n|abe|", "task": "generation"})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = MelodyT5ManifestDataset(config)
    assert dataset.task_counts() == {"variation": 1, "generation": 1}
    assert dataset.pair(1)[0].startswith("%%generation\n")


def test_an_empty_side_is_refused(tmp_path: Path) -> None:
    from arrietty.training.melodyt5_data import MelodyT5ManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["input", "output", "task"])
        writer.writeheader()
        writer.writerow({"input": "K:D\n|abc|", "output": "  ", "task": "variation"})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = MelodyT5ManifestDataset(config)
    with pytest.raises(ConfigError, match="score-to-score"):
        dataset.pair(0)


# --- the backend module ---


def test_the_adapter_targets_gpt2_conv1d_naming() -> None:
    assert backend.ADAPTER_TARGETS == "c_attn,c_proj"
    assert "q_proj" not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "MIT" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("melodyt5", "READINESS") is backend.READINESS


def test_the_score_is_an_inference_control_only() -> None:
    trainer_sources = {edge["source"] for edge in backend.build_template_extra_edges()}
    assert "score" not in trainer_sources
    inference_sources = {edge["source"] for edge in backend.build_inference_extra_edges()}
    assert "score" in inference_sources


def test_the_score_node_offers_every_task() -> None:
    definitions = backend.build_node_definitions(ROOT, {"melodyt5_checkpoints": "checkpoints"})
    field = next(
        item for item in definitions["melodyt5_score"]["fields"] if item["key"] == "task"
    )
    assert set(field["options"]) == set(TASKS)


# --- provisioning ---


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.melodyt5_assets import REPOS, UPSTREAM

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)
    assert len(UPSTREAM[1]) == 40


def test_the_tokeniser_is_shared_with_tunesformer_rather_than_copied() -> None:
    """Same author, same representation, two parameters different. A copy per backend
    would let them drift, and a drift here is not a crash - it is a model conditioned on
    a representation slightly unlike the one it was trained on."""
    from arrietty.training import bar_patching
    from arrietty.training.melodyt5_data import Patchilizer as MelodyPatchilizer
    from arrietty.training.tunesformer_data import Patchilizer as TunesPatchilizer

    assert issubclass(MelodyPatchilizer, bar_patching.Patchilizer)
    assert issubclass(TunesPatchilizer, bar_patching.Patchilizer)
    assert MelodyPatchilizer().field_prefixes == ("%%",)
    assert TunesPatchilizer().field_prefixes == ("%%score",)


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/melodyt5.py",
        "src/arrietty/configs/melodyt5.py",
        "src/arrietty/assets/melodyt5.py",
        "src/arrietty/training/melodyt5.py",
        "src/arrietty/training/melodyt5_data.py",
        "src/arrietty/training/melodyt5_model.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"
