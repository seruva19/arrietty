"""Tests for the ChatMusician backend.

The model is a stock LLaMA, so the tests pin the text form and the masking - the parts
that load, train and generate without complaint when they are wrong.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_chatmusician import (
    DEFAULT_BASE_ABC_PRIMER,
    INSTRUCTION_TUNED,
    MAX_LENGTH,
    MAX_SOURCE_TOKENS,
    ChatMusicianConfig,
)
from arrietty.training.chatmusician_data import (
    IGNORE,
    PAD_ID,
    collate,
    encode_pair,
    encode_plain,
    prompt_text,
    source_text,
    target_text,
)

ROOT = Path(__file__).resolve().parent.parent


class WordTokenizer:
    """Splits on spaces and keeps `</s>` whole - enough to see what the masking covers."""

    eos_token = "</s>"
    eos_token_id = 2

    def __init__(self) -> None:
        self.vocab = {"</s>": 2}

    def tokenize(self, text: str) -> list[str]:
        return text.split()

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self.vocab.setdefault(token, len(self.vocab) + 3) for token in tokens]

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        assert add_special_tokens is False, "upstream never lets the tokenizer add <s>"
        return {"input_ids": self.convert_tokens_to_ids(self.tokenize(text))}


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "chatmusician" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.chatmusician, key, value)
    return config


def test_the_text_form_matches_musicpile_sft() -> None:
    """MusicPile-sft row: instruction 'Human: ...\\n', input '... </s> ', output 'Assistant: X:1...'."""
    assert source_text("Design a melody.", "'A', 'D'") == "Human: Design a melody.\n'A', 'D' </s> "
    assert target_text("X:1\nK:A\nABc|\n") == "Assistant: X:1\nK:A\nABc|"
    assert prompt_text("Design a melody.") == "Human: Design a melody.\n </s> Assistant: "


def test_the_loss_covers_the_target_and_the_closing_eos_only() -> None:
    tokenizer = WordTokenizer()
    ids, labels = encode_pair(tokenizer, "Human: write </s>", "Assistant: X:1 abc", max_length=64, max_source=16)
    assert len(ids) == len(labels) == 7
    assert labels[:3] == [IGNORE] * 3
    assert labels[3:] == ids[3:] and ids[-1] == tokenizer.eos_token_id


def test_long_sources_are_cut_to_leave_room_for_the_score() -> None:
    tokenizer = WordTokenizer()
    source = " ".join(f"s{i}" for i in range(20))
    target = " ".join(f"t{i}" for i in range(20))
    ids, labels = encode_pair(tokenizer, source, target, max_length=16, max_source=8)
    assert sum(label == IGNORE for label in labels) == 8
    assert len(ids) == 16 - 3 + 1  # upstream reserves three positions and appends </s>


def test_the_base_model_is_supervised_on_every_token() -> None:
    ids, labels = encode_plain(WordTokenizer(), "X:1 K:C abc", max_length=64)
    assert ids == labels and IGNORE not in labels


def test_batches_pad_with_id_zero_not_the_out_of_range_pad_token() -> None:
    """`<pad>` is id 32000 in a 32000-row embedding; padding with it would index past the table."""
    inputs, labels, attention = collate([([5, 6, 7], [IGNORE, 6, 7]), ([5], [5])])
    assert PAD_ID == 0
    assert inputs.tolist() == [[5, 6, 7], [5, 0, 0]]
    assert labels.tolist() == [[IGNORE, 6, 7], [5, IGNORE, IGNORE]]
    assert attention.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_the_first_score_is_extracted_from_a_reply() -> None:
    from arrietty.training.chatmusician import extract_abc

    reply = "Assistant: Here you go.\nX:1\nL:1/8\nK:D\nDEF|\n\nsome chat"
    assert extract_abc(reply) == "X:1\nL:1/8\nK:D\nDEF|\n\nsome chat\n"
    assert extract_abc("no score at all") is None


def test_the_repetition_penalty_spares_the_stop_token() -> None:
    """The prompt contains </s>, so a plain penalty would suppress the end of every piece."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from arrietty.training.chatmusician import stop_exempt_repetition_penalty

    seen = torch.tensor([[2, 5, 7]])
    scores = torch.tensor([[1.0, 1.0, 4.0, 1.0, 1.0, 2.0, 1.0, -2.0]])
    penalised = stop_exempt_repetition_penalty(2.0, stop_token_id=2)(seen, scores.clone())
    assert penalised[0, 2] == 4.0  # the stop token keeps its score although it was seen
    assert penalised[0, 5] == 1.0 and penalised[0, 7] == -4.0  # seen music tokens are penalised both ways
    assert penalised[0, 0] == 1.0 and penalised[0, 3] == 1.0  # unseen tokens are untouched
    assert torch.equal(stop_exempt_repetition_penalty(1.0, stop_token_id=2)(seen, scores.clone()), scores)


def test_upstream_limits_are_the_defaults() -> None:
    section = ChatMusicianConfig()
    assert (section.context_length, section.max_source_tokens) == (MAX_LENGTH, MAX_SOURCE_TOKENS) == (2048, 1536)
    assert (section.temperature, section.top_k, section.top_p, section.repetition_penalty) == (0.2, 40, 0.9, 1.1)
    assert section.base_abc_primer == DEFAULT_BASE_ABC_PRIMER


def test_base_generation_uses_its_abc_primer_instead_of_generic_style_text() -> None:
    from arrietty.training.chatmusician import generation_prompt

    config = _config(base_abc_primer="X:7\nM:3/4\nK:D\nDEF|")
    config.trainer.model_variant = "chatmusician-base"
    config.eval.style_prompt = "instrumental electronic music."
    assert generation_prompt(config) == "X:7\nM:3/4\nK:D\nDEF|\n"


def test_base_generation_preserves_a_valid_legacy_abc_style_prompt() -> None:
    from arrietty.training.chatmusician import generation_prompt

    config = _config()
    config.trainer.model_variant = "chatmusician-base"
    config.eval.style_prompt = "X:9\nM:6/8\nK:G\nGAB|"
    assert generation_prompt(config) == "X:9\nM:6/8\nK:G\nGAB|\n"


def test_instruction_generation_keeps_the_musicpile_prompt() -> None:
    from arrietty.training.chatmusician import generation_prompt

    config = _config(instruction="Write a reel.", instruction_input="D minor")
    assert generation_prompt(config) == prompt_text("Write a reel.", "D minor")


def test_the_variants_name_their_text_form() -> None:
    assert INSTRUCTION_TUNED == {"chatmusician": True, "chatmusician-base": False}


def test_the_example_config_validates() -> None:
    from arrietty.config_chatmusician import validate_chatmusician_config

    validate_chatmusician_config(_config())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"context_length": 4096}, "context_length"), ({"max_source_tokens": 2048}, "max_source_tokens"),
     ({"top_p": 0.0}, "sampling"), ({"instruction": " "}, "instruction")],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    from arrietty.config_chatmusician import validate_chatmusician_config

    with pytest.raises(ConfigError, match=message):
        validate_chatmusician_config(_config(**overrides))


def test_base_generation_rejects_prose_as_an_abc_primer() -> None:
    from arrietty.config_chatmusician import validate_chatmusician_config

    config = _config(base_abc_primer="instrumental electronic music.")
    config.trainer.model_variant = "chatmusician-base"
    with pytest.raises(ConfigError, match="base_abc_primer"):
        validate_chatmusician_config(config)


def test_both_checkpoints_are_pinned_by_digest() -> None:
    from arrietty.chatmusician_assets import REPOS, SHARDS

    assert set(REPOS) == set(SHARDS) == set(INSTRUCTION_TUNED)
    for repo_id, revision in REPOS.values():
        assert repo_id.startswith("m-a-p/") and len(revision) == 40
    for shards in SHARDS.values():
        pinned = [pin for pin in shards.values() if pin is not None]
        assert len(pinned) == 2 and all(size > 1_000_000_000 and len(sha) == 64 for size, sha in pinned)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import chatmusician as backend

    assert backend.ADAPTER_TARGETS == "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    assert backend_attribute("chatmusician", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/chatmusician.py", "src/arrietty/configs/chatmusician.py",
                 "src/arrietty/assets/chatmusician.py", "src/arrietty/training/chatmusician.py",
                 "src/arrietty/training/chatmusician_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name


def test_chatmusician_dependency_contract_uses_slow_sentencepiece() -> None:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib

    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    chatmusician = extras["chatmusician"]
    assert "transformers>=4.57,<4.58" in chatmusician
    assert "sentencepiece>=0.2,<0.3" in chatmusician
    source = (ROOT / "src/arrietty/training/chatmusician.py").read_text(encoding="utf-8")
    assert 'AutoTokenizer.from_pretrained(str(base), use_fast=False)' in source
