"""TunesFormer bar-patch representation and positional controls are checked against committed upstream outputs."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_tunesformer import (
    BAR_RANGE,
    CHAR_VOCAB_SIZE,
    PATCH_LENGTH,
    PATCH_SIZE,
    SIMILARITY_RANGE,
    TunesFormerConfig,
    validate_tunesformer_config,
)
from arrietty.model_backends import tunesformer as backend
from arrietty.training.tunesformer_data import (
    EOS_TOKEN_ID,
    Patchilizer,
    derive_control_code,
    normalise_abc,
    strip_control_codes,
    strip_tune_number,
)

ROOT = Path(__file__).resolve().parent.parent

# Upstream's own `prompt.txt`, verbatim. The trailing lead-in has no newline after it.
UPSTREAM_PROMPT = 'S:2\nB:9\nE:4\nB:9\nL:1/8\nM:3/4\nK:D\n de |"D" '

# One tune from upstream's committed `output_tunes/`, which is what the released model
# actually wrote from that prompt.
UPSTREAM_TUNE = (
    "X:1\nS:2\nB:9\nE:4\nB:9\nL:1/8\nM:3/4\nK:D\n"
    ' de |"D" f2 fedB | A2 AF A2 |"G" B2 Bd B2 |"D" A2 AF A2 |"D" f2 fedB | A2 AF A2 |'
    '"G" B2 Bd"A" ce | \n"D" d4 :: de |"D" f2 fdfa |"Em" g2 gfed |"A7" cecA ce |'
    '"D" fdfafd |"D" f2 fdfa |"Em" g2 gfed | \n"A7" cecA ce |"D" d4 :|'
)


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "tunesformer" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.tunesformer, key, value)
    return config


# --- the control block ---


def test_the_control_block_is_positional() -> None:
    """`S:n`, then a `B` for the first section, then `(E, B)` for each one after it.
    This is upstream's `prompt.txt` reproduced exactly."""
    section = TunesFormerConfig(
        sections=2, bars=[9, 9], similarity=[4], note_length="1/8", meter="3/4", key="D"
    )
    assert section.control_code() == "S:2\nB:9\nE:4\nB:9"
    assert section.build_prompt() == "S:2\nB:9\nE:4\nB:9\nL:1/8\nM:3/4\nK:D\n"


def test_a_single_section_has_no_similarity_code() -> None:
    """E: describes a section's resemblance to an earlier one, so the first has none."""
    section = TunesFormerConfig(sections=1, bars=[8], similarity=[])
    assert section.control_code() == "S:1\nB:8"


def test_four_sections_alternate_similarity_and_bars() -> None:
    section = TunesFormerConfig(sections=3, bars=[8, 8, 16], similarity=[10, 0])
    assert section.control_code() == "S:3\nB:8\nE:10\nB:8\nE:0\nB:16"


def test_the_lead_in_is_appended_without_a_newline() -> None:
    """A newline there would close the bar, and the model would continue a new one
    instead of finishing the one it was given."""
    section = TunesFormerConfig(sections=1, bars=[9], similarity=[], lead_in=' de |"D" ')
    assert section.build_prompt().endswith('K:D\n de |"D" ')


def test_a_mismatched_control_block_is_refused() -> None:
    with pytest.raises(ConfigError, match="one entry per section"):
        validate_tunesformer_config(_config(sections=3, bars=[9, 9], similarity=[4, 4]))
    with pytest.raises(ConfigError, match="one entry per section after the first"):
        validate_tunesformer_config(_config(sections=2, bars=[9, 9], similarity=[]))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sections": 0}, "sections"),
        ({"sections": 9, "bars": [9] * 9, "similarity": [4] * 8}, "sections"),
        ({"bars": [0, 9]}, "bars entries"),
        ({"bars": [BAR_RANGE[1] + 1, 9]}, "bars entries"),
        ({"similarity": [SIMILARITY_RANGE[1] + 1]}, "similarity entries"),
        ({"key": ""}, "key is required"),
        ({"max_patch": PATCH_LENGTH + 1}, "positions"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_k": -1}, "top_k"),
        ({"temperature": 0.0}, "temperature"),
        ({"tunes": 0}, "tunes"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_tunesformer_config(_config(**overrides))


def test_a_batch_larger_than_one_is_refused() -> None:
    """The forward pass squeezes the batch dimension away, so a batch of two is a shape
    error after the first step rather than a slow run."""
    config = _config()
    config.trainer.batch_size = 2
    with pytest.raises(ConfigError, match="batch_size: 1"):
        validate_tunesformer_config(config)


def test_the_example_config_validates() -> None:
    validate_tunesformer_config(_config())


def test_comma_separated_control_fields_parse() -> None:
    """The UI's text fields produce strings, and the compiled payload passes them
    through unchanged."""
    section = TunesFormerConfig.from_dict(
        {"sections": 3, "bars": "8, 8, 16", "similarity": "10,0"}, base_dir=ROOT
    )
    assert section.bars == [8, 8, 16]
    assert section.similarity == [10, 0]


# --- bar patching ---


def test_the_patchiliser_round_trips_upstreams_own_output() -> None:
    """Bit-for-bit against the tune the released model actually wrote. Verified equal to
    upstream's `Patchilizer` on all three of its committed tunes: 28 patches each, no
    oversized bars."""
    patchilizer = Patchilizer()
    patches = patchilizer.encode(UPSTREAM_TUNE, add_special_patches=True)
    assert len(patches) == 28
    assert patchilizer.decode(patches).strip() == UPSTREAM_TUNE.strip()
    assert patchilizer.oversized_bars(UPSTREAM_TUNE) == []


def test_every_patch_is_exactly_one_patch_wide() -> None:
    patchilizer = Patchilizer()
    for patch in patchilizer.encode(UPSTREAM_TUNE, add_special_patches=True):
        assert len(patch) == PATCH_SIZE
        assert all(0 <= value < CHAR_VOCAB_SIZE for value in patch)


def test_header_and_control_lines_each_take_a_whole_patch() -> None:
    """This is why the control block conditions the model: it is simply the first few
    patches of the sequence."""
    patchilizer = Patchilizer()
    patches = patchilizer.encode(UPSTREAM_PROMPT)
    decoded = [patchilizer.patch2bar(patch) for patch in patches]
    assert decoded[:7] == [
        "S:2\n", "B:9\n", "E:4\n", "B:9\n", "L:1/8\n", "M:3/4\n", "K:D\n"
    ]


def test_the_unfinished_tail_is_dropped_by_the_bar_split() -> None:
    """`split_bars` pairs text with a following delimiter, so a fragment with no bar
    line after it is not a bar. That asymmetry is what makes mid-bar prompting work -
    the leftover characters are seeded into the character decoder instead."""
    patchilizer = Patchilizer()
    assert patchilizer.split_bars(' de |"D" ') == [" de |"]
    patches = patchilizer.encode(UPSTREAM_PROMPT, add_special_patches=True)[:-1]
    assert UPSTREAM_PROMPT.startswith(patchilizer.decode(patches))
    assert UPSTREAM_PROMPT[len(patchilizer.decode(patches)):] == '"D" '


def test_a_leading_delimiter_joins_the_bar_that_follows() -> None:
    patchilizer = Patchilizer()
    assert patchilizer.split_bars("|: abc | def |") == ["|: abc |", " def |"]


def test_the_special_patches_decode_to_nothing() -> None:
    """bos and eos are below the printable range, so a decoded sequence is pure ABC."""
    patchilizer = Patchilizer()
    plain = patchilizer.encode(UPSTREAM_TUNE)
    special = patchilizer.encode(UPSTREAM_TUNE, add_special_patches=True)
    assert patchilizer.decode(special) == patchilizer.decode(plain)
    assert len(special) == len(plain) + 2


def test_an_oversized_bar_loses_its_tail_and_its_end_marker() -> None:
    """A patch is 32 slots INCLUDING its own bos and eos, so a bar longer than 30
    characters is truncated and the model is taught to continue a bar that never ends.
    Counted at launch rather than rejected: lead-sheet ABC often has a few."""
    patchilizer = Patchilizer()
    long_bar = "K:D\n" + "abcdefgabcdefgabcdefgabcdefgabcdefg |"
    oversized = patchilizer.oversized_bars(long_bar)
    assert len(oversized) == 1
    assert EOS_TOKEN_ID not in patchilizer.encode(long_bar)[-1]


def test_non_ascii_is_transliterated_and_then_checked() -> None:
    """`ord(c)` goes straight into a 128-way one-hot, so a character above 127 would be
    an IndexError raised from inside `one_hot` thousands of steps into an epoch.

    `unidecode` prevents it: measured over 0x80..0x30000 (excluding surrogates) it emits
    nothing above 127, so the guard is an invariant rather than a filter. It is checked
    directly here because the guarantee belongs to `unidecode`, not to this contract."""
    pytest.importorskip("unidecode")
    assert normalise_abc("K:D\n% café reel") == "K:D\n% cafe reel"
    assert all(ord(character) < CHAR_VOCAB_SIZE for character in normalise_abc("K:D\n% 中"))


def test_the_guard_names_the_character_it_refuses() -> None:
    """Exercised through `assert_ascii` rather than `normalise_abc`, because
    `unidecode` fixes everything before the guard sees it - so this is the only way to
    show the branch works at all, rather than assuming it."""
    from arrietty.training.tunesformer_data import assert_ascii

    with pytest.raises(ConfigError, match="ord 20013"):
        assert_ascii("K:D\n% 中")


# --- the derived annotation ---


def test_the_derivation_reproduces_the_counts_it_was_asked_for() -> None:
    """Measured against upstream's committed output: on all three tunes the derived S
    and B match the codes the model was GIVEN exactly, while the derived E lands one to
    two levels above the requested one - which measures how closely the model obeyed,
    not a fault in the derivation."""
    derived = derive_control_code(UPSTREAM_TUNE).split("\n")
    assert derived[0] == "S:2"
    assert derived[1] == "B:9"
    assert derived[3] == "B:9"
    similarity = int(derived[2].removeprefix("E:"))
    assert 4 <= similarity <= 6


def test_the_derivation_clamps_to_the_ranges_the_model_saw() -> None:
    """A code outside them is an unseen string, not an out-of-range value: it would not
    error, it would condition on nothing."""
    body = "K:C\n" + " | ".join(["abc"] * 60) + " |"
    for line in derive_control_code(body).split("\n"):
        value = int(line.split(":")[1])
        if line.startswith("B:"):
            assert BAR_RANGE[0] <= value <= BAR_RANGE[1]


def test_the_tune_number_is_stripped() -> None:
    """Upstream's dataset builder keeps `abc.split(chr(10))[1:]`, so the model never
    sees an `X:` line and the caller prints its own."""
    assert strip_tune_number("X:1\nL:1/8\nK:D\n|abc|") == "L:1/8\nK:D\n|abc|"
    assert strip_tune_number("L:1/8\nK:D") == "L:1/8\nK:D"
    assert strip_tune_number("\nX:1\nX:2\nL:1/8") == "L:1/8"


def test_control_codes_are_stripped_for_the_playable_file() -> None:
    """`S:`/`B:`/`E:` look like ABC fields and are tokenised as such, but no ABC parser
    accepts them - so the saved `.abc` carries them as a comment instead."""
    assert strip_control_codes("S:2\nB:9\nL:1/8\nK:D\n|abc|") == "L:1/8\nK:D\n|abc|"


# --- the sampler ---


def test_the_sampler_narrows_before_scaling() -> None:
    """Upstream composes nucleus, then top-k, then temperature. Nucleus membership is
    decided on the untempered distribution, so temperature reweights the survivors
    without letting new characters in."""
    torch = pytest.importorskip("torch")
    from arrietty.training.tunesformer import sample_token

    probabilities = torch.tensor([0.5, 0.3, 0.1, 0.06, 0.04])
    generator = torch.Generator().manual_seed(0)
    drawn = {
        sample_token(
            probabilities, top_p=0.8, top_k=0, temperature=5.0, generator=generator
        )
        for _ in range(200)
    }
    # 0.5 + 0.3 = 0.8, so only the first two are inside the nucleus however hot it gets.
    assert drawn <= {0, 1}


def test_top_k_narrows_the_nucleus_further() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.tunesformer import sample_token

    probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1])
    generator = torch.Generator().manual_seed(0)
    drawn = {
        sample_token(
            probabilities, top_p=1.0, top_k=2, temperature=1.0, generator=generator
        )
        for _ in range(200)
    }
    assert drawn <= {0, 1}


def test_the_nucleus_is_never_empty() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.tunesformer import sample_token

    probabilities = torch.tensor([0.99, 0.005, 0.005])
    generator = torch.Generator().manual_seed(0)
    assert (
        sample_token(
            probabilities, top_p=0.1, top_k=0, temperature=1.0, generator=generator
        )
        == 0
    )


def test_the_backend_does_not_depend_on_samplings() -> None:
    """Sampling functions do not require the external samplings package."""
    for name in ("src/arrietty/training/tunesformer.py",):
        assert "samplings" not in (ROOT / name).read_text(encoding="utf-8").replace(
            "`samplings`", ""
        ).replace("depending on samplings", "")


# --- the data path ---


def test_the_manifest_needs_a_column_of_abc(tmp_path: Path) -> None:
    from arrietty.training.tunesformer_data import TunesFormerManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption"])
        writer.writeheader()
        writer.writerow({"caption": "a jig"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="column of ABC notation"):
        TunesFormerManifestDataset(config)


def test_an_absent_control_column_is_derived(tmp_path: Path) -> None:
    from arrietty.training.tunesformer_data import TunesFormerManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["abc", "control_code"])
        writer.writeheader()
        writer.writerow({"abc": "X:1\nL:1/8\nK:D\n|abcd|efga|", "control_code": ""})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = TunesFormerManifestDataset(config)
    text = dataset.text(0)
    assert text.startswith("S:")
    assert "X:1" not in text


def test_an_empty_tune_is_refused(tmp_path: Path) -> None:
    from arrietty.training.tunesformer_data import TunesFormerManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["abc", "control_code"])
        writer.writeheader()
        writer.writerow({"abc": "   ", "control_code": "S:1\nB:8"})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = TunesFormerManifestDataset(config)
    with pytest.raises(ConfigError, match="empty tune"):
        dataset.text(0)


# --- the backend module ---


def test_the_adapter_targets_gpt2_conv1d_naming() -> None:
    assert backend.ADAPTER_TARGETS == "c_attn,c_proj"
    # `q_proj` is the BART / Llama spelling and matches nothing in a GPT-2.
    assert "q_proj" not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "MIT" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("tunesformer", "READINESS") is backend.READINESS


def test_the_form_is_an_inference_control_only() -> None:
    """During training the control codes come from the manifest, or are derived from the
    tune, so a node feeding a form to the trainer would condition on nothing."""
    trainer_sources = {edge["source"] for edge in backend.build_template_extra_edges()}
    assert "form" not in trainer_sources
    inference_sources = {edge["source"] for edge in backend.build_inference_extra_edges()}
    assert "form" in inference_sources


def test_the_form_port_is_optional_on_the_trainer() -> None:
    """It has to be declared there, because the inference node's inputs are built from
    the trainer's and there is no inference-only direction."""
    definitions = backend.build_node_definitions(ROOT, {"tunesformer_checkpoints": "checkpoints"})
    prompt = next(
        port for port in definitions[backend.TRAINER_NODE_TYPE]["inputs"]
        if port["key"] == "prompt"
    )
    assert prompt["required"] is False
    assert not prompt.get("training_only")


def test_the_form_node_exposes_every_control_code() -> None:
    definitions = backend.build_node_definitions(ROOT, {"tunesformer_checkpoints": "checkpoints"})
    fields = {field["key"] for field in definitions["tunesformer_form"]["fields"]}
    assert {"sections", "bars", "similarity", "note_length", "meter", "key", "lead_in"} <= fields


def test_the_runtime_node_defaults_to_a_batch_of_one() -> None:
    definitions = backend.build_node_definitions(ROOT, {"tunesformer_checkpoints": "checkpoints"})
    fields = {
        field["key"]: field.get("default")
        for field in definitions[backend.RUNTIME_NODE_TYPE]["fields"]
    }
    assert fields["batch_size"] == 1


# --- provisioning ---


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.tunesformer_assets import REPOS, UPSTREAM

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)
    assert len(UPSTREAM[1]) == 40


def test_provisioning_fetches_the_dual_decoder_not_the_flat_gpt2() -> None:
    """The same repository holds `config.json` + `pytorch_model.bin`, which is a
    different model - a flat single-decoder GPT-2. Every piece of HF tooling discovers
    that one, and it generates plausible ABC, so the mistake is invisible."""
    from arrietty import tunesformer_assets as assets

    assert assets.UPSTREAM_WEIGHTS == "weights.pth"
    source = (ROOT / "src" / "arrietty" / "assets" / "tunesformer.py").read_text(encoding="utf-8")
    assert "pytorch_model.bin" in source, "the trap should be named where it is avoided"
    assert "from_pretrained" not in (
        ROOT / "src" / "arrietty" / "training" / "tunesformer.py"
    ).read_text(encoding="utf-8").replace("PeftModel.from_pretrained", ""), (
        "the model must be constructed from constants, not discovered from the hub"
    )


def test_the_legacy_causal_mask_buffers_are_dropped_by_name() -> None:
    """The checkpoint was saved with transformers 4.18, which kept GPT-2's causal mask
    as a persistent buffer; current versions build it on the fly, so those names come
    back as unexpected. Measured on the released weights: 6 of them, all in the
    character decoder's three layers. They are filtered BY NAME rather than by relaxing
    the load, so a genuinely missing weight still fails."""
    from arrietty.training.tunesformer import LEGACY_BUFFERS

    assert LEGACY_BUFFERS == (".attn.bias", ".attn.masked_bias")
    # The leading dots matter: without them the filter also matches `attn.c_attn.bias`,
    # the fused QKV bias, and silently deletes a real weight from every layer.
    assert not "h.0.attn.c_attn.bias".endswith(LEGACY_BUFFERS)
    assert "h.0.attn.bias".endswith(LEGACY_BUFFERS)
    source = (ROOT / "src" / "arrietty" / "training" / "tunesformer.py").read_text(encoding="utf-8")
    assert "strict=False" in source and "missing or unexpected" in source, (
        "the relaxed load must still be checked afterwards"
    )


def test_the_reduced_state_dict_is_what_the_loader_looks_for() -> None:
    from arrietty.tunesformer_assets import FILES, STATE_DICT

    assert STATE_DICT in FILES
    source = (ROOT / "src" / "arrietty" / "training" / "tunesformer.py").read_text(encoding="utf-8")
    assert "weights_only=True" in source


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/tunesformer.py",
        "src/arrietty/configs/tunesformer.py",
        "src/arrietty/assets/tunesformer.py",
        "src/arrietty/training/tunesformer.py",
        "src/arrietty/training/tunesformer_data.py",
        "src/arrietty/training/tunesformer_model.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"
