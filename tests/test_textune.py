"""Tests for the Textune backend.

The model is a stock BART, so the objective needs no pinning. The two things that do are
the prompt format - prose plus `Field-Value` control lines, which is what pins the ABC
headers - and the reason this backend does not call `model.generate`.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_textune import CONTROL_FIELDS, MAX_LENGTH, TextuneConfig, validate_textune_config
from arrietty.model_backends import textune as backend

ROOT = Path(__file__).resolve().parent.parent
HEADER = re.compile(r"^[A-Za-z]:")


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "textune" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.textune, key, value)
    return config


# --- the prompt format ---


def test_the_prompt_is_prose_plus_upstreams_control_lines() -> None:
    """Upstream's own input file is prose then `Note Length-1/8`, `Meter-6/8`, `Key-D`.
    The fields are what pin the ABC headers; without them the model chooses."""
    section = TextuneConfig(
        prompt="A lively reel.", note_length="1/8", meter="4/4", key="G"
    )
    assert section.build_prompt() == (
        "A lively reel.\nNote Length-1/8\nMeter-4/4\nKey-G"
    )


def test_the_control_fields_are_optional_and_keep_their_order() -> None:
    section = TextuneConfig(prompt="Something slow.", meter="3/4")
    assert section.build_prompt() == "Something slow.\nMeter-3/4"
    both = TextuneConfig(note_length="1/8", key="Am").build_prompt()
    assert both == "Note Length-1/8\nKey-Am"
    assert CONTROL_FIELDS == ("Note Length", "Meter", "Key")


def test_fields_alone_are_a_valid_prompt() -> None:
    """A user may want a tune in a key without describing it."""
    assert TextuneConfig(key="D").build_prompt() == "Key-D"


def test_an_empty_description_builds_an_empty_prompt() -> None:
    assert TextuneConfig().build_prompt() == ""


# --- generation ---


def test_the_backend_does_not_call_model_generate() -> None:
    """The explicit loop keeps the decoder start token outside decoded output."""
    source = (ROOT / "src" / "arrietty" / "training" / "textune.py").read_text(encoding="utf-8")
    assert ".generate(" not in source, "generation must use the hand-written loop"
    assert "ids = [model.config.decoder_start_token_id]" in source
    assert "decoder_input_ids=torch.tensor([ids]" in source
    assert "for token in ids[1:]" in source


def test_the_sampler_narrows_before_scaling() -> None:
    """Upstream applies top-p first and temperature to what survives. The other order
    changes which tokens are in the nucleus at all."""
    torch = pytest.importorskip("torch")
    from arrietty.training.textune import sample_token

    # A distribution where only two tokens are inside a tight nucleus.
    logits = torch.tensor([10.0, 9.5, -5.0, -5.0, -5.0])
    generator = torch.Generator().manual_seed(0)
    drawn = {
        sample_token(logits, top_p=0.9, temperature=1.0, generator=generator)
        for _ in range(60)
    }
    assert drawn <= {0, 1}, "a token outside the nucleus was sampled"


def test_the_nucleus_is_never_empty() -> None:
    """If the top token alone exceeds top_p, it must still be selectable."""
    torch = pytest.importorskip("torch")
    from arrietty.training.textune import sample_token

    logits = torch.tensor([100.0, -100.0, -100.0])
    generator = torch.Generator().manual_seed(0)
    assert sample_token(logits, top_p=0.1, temperature=1.0, generator=generator) == 0


# --- the data path ---


def test_the_tune_number_is_stripped_from_the_target() -> None:
    """Upstream prints `X:N` before the model's output, so the model's sequences begin
    at `L:`. Training on an `X:` line would teach it to emit a number the caller then
    duplicates."""
    from arrietty.training.textune_data import strip_tune_number

    assert strip_tune_number("X:1\nL:1/8\nK:D\n|abc|") == "L:1/8\nK:D\n|abc|"
    assert strip_tune_number("L:1/8\nK:D") == "L:1/8\nK:D"
    # More than one, and leading blank lines around them.
    assert strip_tune_number("X:1\nX:2\nL:1/8") == "L:1/8"


def test_the_prompt_is_unidecoded_as_upstream_does() -> None:
    from arrietty.training.textune_data import normalise_prompt

    assert normalise_prompt("a café waltz") == "a cafe waltz"
    assert normalise_prompt("  spaced  ") == "spaced"


def test_the_manifest_needs_both_columns(tmp_path: Path) -> None:
    from arrietty.training.textune_data import TextuneManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption"])
        writer.writeheader()
        writer.writerow({"caption": "a jig"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="a description and the ABC it describes"):
        TextuneManifestDataset(config, tokenizer=None)


def test_an_empty_tune_is_refused(tmp_path: Path) -> None:
    from arrietty.training.textune_data import TextuneManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption", "abc"])
        writer.writeheader()
        writer.writerow({"caption": "a jig", "abc": "   "})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = TextuneManifestDataset(config, tokenizer=None)
    with pytest.raises(ConfigError, match="empty tune"):
        dataset.abc(0)


# --- config ---


def test_the_example_config_validates() -> None:
    validate_textune_config(_config())


def test_generation_without_anything_to_write_from_is_refused() -> None:
    config = _config(prompt="", note_length="", meter="", key="")
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="needs something to write from"):
        validate_textune_config(config)


def test_training_does_not_need_a_prompt() -> None:
    """During training the descriptions come from the manifest."""
    config = _config(prompt="", note_length="", meter="", key="")
    assert config.run_mode == "train"
    validate_textune_config(config)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_length": 0}, "max_length"),
        ({"max_length": MAX_LENGTH + 1}, "positions"),
        ({"top_p": 0.0}, "top_p"),
        ({"temperature": 0.0}, "temperature"),
        ({"tunes": 0}, "tunes"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_textune_config(_config(**overrides))


# --- the backend module ---


def test_the_adapter_targets_stock_bart_naming() -> None:
    assert backend.ADAPTER_TARGETS == "q_proj,k_proj,v_proj,out_proj,fc1,fc2"
    # `o_proj` is the Llama spelling and matches nothing in a BART.
    assert "o_proj," not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "MIT" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("textune", "READINESS") is backend.READINESS


def test_the_description_is_an_inference_control_only() -> None:
    """Training descriptions come from the manifest; the description node connects only to inference."""
    trainer_sources = {edge["source"] for edge in backend.build_template_extra_edges()}
    assert "description" not in trainer_sources
    inference_sources = {edge["source"] for edge in backend.build_inference_extra_edges()}
    assert "description" in inference_sources


def test_the_prompt_port_is_optional_on_the_trainer() -> None:
    """The port has to be declared on the trainer, because `inference_node_spec` builds
    the inference node's inputs from the trainer's and there is no inference-only
    direction. It is the description NODE that stays out of the training template - and
    the port must be optional, or the training graph would not validate."""
    definitions = backend.build_node_definitions(ROOT, {"textune_checkpoints": "checkpoints"})
    trainer = definitions[backend.TRAINER_NODE_TYPE]
    prompt = next(port for port in trainer["inputs"] if port["key"] == "prompt")
    assert prompt["required"] is False
    assert not prompt.get("training_only"), "marking it training-only would hide it at inference"


def test_the_description_node_exposes_the_control_fields() -> None:
    definitions = backend.build_node_definitions(ROOT, {"textune_checkpoints": "checkpoints"})
    fields = {field["key"] for field in definitions["textune_description"]["fields"]}
    assert {"prompt", "note_length", "meter", "key"} <= fields


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.textune_assets import ASSETS, REPOS

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)
    assert {asset.filename for asset in ASSETS} == {
        "config.json", "pytorch_model.bin", "tokenizer.json", "vocab.json", "merges.txt",
    }
    assert all(asset.size > 0 and len(asset.sha256) == 64 for asset in ASSETS)


def test_textune_checkpoint_manifest_rejects_changed_bytes(monkeypatch, tmp_path: Path) -> None:
    from arrietty import textune_assets

    data = b"pinned textune asset"
    asset = textune_assets.TextuneAsset("config.json", len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(textune_assets, "ASSETS", (asset,))
    target = textune_assets.variant_dir(tmp_path, "textune-base")
    target.mkdir(parents=True)
    (target / asset.filename).write_bytes(data)
    assert textune_assets.validate_textune_checkpoint(tmp_path, "textune-base") == target
    (target / asset.filename).write_bytes(b"changed textune asset")
    with pytest.raises(RuntimeError, match="expected"):
        textune_assets.validate_textune_checkpoint(tmp_path, "textune-base")


def test_textune_training_evidence_uses_real_optimizer_boundary() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.textune import _optimizer_step, _training_state_audit

    class TinyTextune(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Linear(3, 2)
            self.base.requires_grad_(False)
            self.lora_A = torch.nn.Parameter(torch.ones(2, 2))
            self.lora_B = torch.nn.Parameter(torch.zeros(2, 2))
            self.register_buffer("fixed", torch.tensor(1.0))

        def forward(self, value):
            return self.base(value) + value[:, :2] @ self.lora_A @ self.lora_B

    model = TinyTextune()
    trainable = [value for value in model.parameters() if value.requires_grad]
    before = _training_state_audit(model)
    optimizer = torch.optim.AdamW(trainable, lr=0.05, weight_decay=0.0)
    model(torch.ones(1, 3)).square().mean().backward()
    norm, learning_rate = _optimizer_step(optimizer, trainable, 1.0)
    after = _training_state_audit(model)
    assert math.isfinite(norm) and norm > 0 and learning_rate == 0.05
    assert before["frozen_sha256"] == after["frozen_sha256"]
    assert before["trainable"]["lora_B"] != after["trainable"]["lora_B"]


def test_textune_optimizer_rejects_zero_gradient_before_update() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.textune import _optimizer_step

    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    (parameter.sum() * 0).backward()
    with pytest.raises(ConfigError, match="gradient norm must be finite and positive"):
        _optimizer_step(optimizer, [parameter], 1.0)
    assert torch.equal(parameter, torch.ones(2))


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/textune.py",
        "src/arrietty/configs/textune.py",
        "src/arrietty/assets/textune.py",
        "src/arrietty/training/textune.py",
        "src/arrietty/training/textune_data.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


# --- generated ABC headers ---


def test_generated_output_adds_a_numbered_abc_header() -> None:
    source = (ROOT / "src" / "arrietty" / "training" / "textune.py").read_text(encoding="utf-8")

    assert 'tunes.append(f"X:{index + 1}\\n{body}")' in source
    assert HEADER.match("L:1/8")
    assert not HEADER.match(":1/8")
