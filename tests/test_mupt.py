"""Contracts for the MuPT backend.

The load-bearing part is text preparation. MuPT's corpus spells a newline as `<n>` and
a space as `<pad>`; plain ABC yields `<unk>` for both, and the model then trains on a
representation its weights never saw - a failure that shows up only as a loss above the
random baseline, never as an error. These tests pin the substitution, the round trip,
and the guard that refuses a corpus the prepared text cannot represent.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from arrietty.config import RunConfig
from arrietty.config_base import ConfigError
from arrietty.config_mupt import VARIANTS, MuptConfig, validate_mupt_config
from arrietty.training.mupt_tokenizer import (
    NEWLINE_TOKEN,
    SPACE_TOKEN,
    MuptTokenizer,
    prepare,
    restore,
)

ROOT = Path(__file__).resolve().parents[1]
ABC = "X:1\nL:1/8\nM:4/4\nK:C\nV:1\n|:CDEF GABc:|\n"


class _Base:
    """Stands in for the released tokenizer: exact-match lookup over a tiny vocabulary."""

    unk_token_id = 1
    pad_token_id = 0
    eos_token_id = 3
    vocab_size = 64

    def __init__(self) -> None:
        alphabet = sorted(set(ABC) - {"\n", " "})
        self._encoder = {piece: index + 10 for index, piece in enumerate(alphabet)}
        self._encoder[NEWLINE_TOKEN] = 104
        self._encoder[SPACE_TOKEN] = 0
        self._decoder = {value: key for key, value in self._encoder.items()}

    def _pieces(self, text: str) -> list[str]:
        pieces, position = [], 0
        while position < len(text):
            for atom in (NEWLINE_TOKEN, SPACE_TOKEN):
                if text.startswith(atom, position):
                    pieces.append(atom)
                    position += len(atom)
                    break
            else:
                pieces.append(text[position])
                position += 1
        return pieces

    def __call__(self, text: str, add_special_tokens: bool = True, **_kwargs):
        return {"input_ids": [self._encoder.get(p, self.unk_token_id) for p in self._pieces(text)]}

    def decode(self, ids: list[int]) -> str:
        return "".join(self._decoder.get(int(index), "") for index in ids)


def _config(tmp_path: Path, rows: list[dict[str, str]], **section) -> RunConfig:
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["abc_path"])
        writer.writeheader()
        writer.writerows(rows)
    return RunConfig.from_dict(
        {
            "project_name": "mupt-test",
            "output_dir": str(tmp_path / "runs"),
            "run_mode": "train",
            "dataset": {"manifest_csv": str(manifest)},
            "trainer": {
                "backend": "mupt",
                "model_variant": "mupt-190m",
                "checkpoints_dir": str(tmp_path / "checkpoints"),
            },
            "mupt": section,
        },
        base_dir=tmp_path,
    )


def test_prepare_rewrites_newlines_and_spaces_the_way_the_corpus_spells_them() -> None:
    prepared = prepare(ABC)
    assert "\n" not in prepared and " " not in prepared
    assert NEWLINE_TOKEN in prepared and SPACE_TOKEN in prepared
    assert restore(prepared) == ABC
    # The corpus represents newlines and spaces with these tokens.
    assert (NEWLINE_TOKEN, SPACE_TOKEN) == ("<n>", "<pad>")


def test_restore_is_the_exact_inverse_of_prepare() -> None:
    for text in (ABC, "", "K:C\n", "a b\nc", "  \n\n  "):
        assert restore(prepare(text)) == text


def test_tokenizer_round_trips_without_unknown_tokens() -> None:
    tokenizer = MuptTokenizer(_Base())
    ids = tokenizer.encode(ABC)
    assert ids, "encoding produced nothing"
    assert tokenizer.unknown_count(ids) == 0
    assert tokenizer.decode(ids) == ABC


def test_tokenizer_counts_unknowns_for_characters_outside_the_vocabulary() -> None:
    tokenizer = MuptTokenizer(_Base())
    ids = tokenizer.encode("K:C\n¡¿")
    assert tokenizer.unknown_count(ids) == 2


def test_tokenizer_rejects_an_unusable_checkpoint() -> None:
    with pytest.raises(ValueError, match="must be callable"):
        MuptTokenizer(object())


def test_batches_never_pad_with_the_space_token() -> None:
    """`<pad>` doubles as the space, so padding with it would decode as spaces."""
    tokenizer = MuptTokenizer(_Base())
    assert tokenizer.space_token_id == 0
    assert tokenizer.pad_token_id != tokenizer.space_token_id


def test_dataset_refuses_a_corpus_the_vocabulary_cannot_represent(tmp_path: Path) -> None:
    from arrietty.training.mupt_data import MuptManifestDataset

    score = tmp_path / "score.abc"
    score.write_text("¡¿¡¿¡¿\n", encoding="utf-8")
    config = _config(tmp_path, [{"abc_path": "score.abc"}], max_unknown_ratio=0.02)
    dataset = MuptManifestDataset(config, MuptTokenizer(_Base()))
    with pytest.raises(ConfigError, match="unknown tokens"):
        dataset[0]


def test_dataset_accepts_a_covered_score_and_truncates_to_the_window(tmp_path: Path) -> None:
    from arrietty.training.mupt_data import MuptManifestDataset

    score = tmp_path / "score.abc"
    score.write_text(ABC * 40, encoding="utf-8")
    config = _config(tmp_path, [{"abc_path": "score.abc"}], context_length=64)
    dataset = MuptManifestDataset(config, MuptTokenizer(_Base()))
    inputs, labels = dataset[0]
    assert int(inputs.shape[0]) == 64
    assert inputs.tolist() == labels.tolist(), "a plain LM run supervises every position"


def test_dataset_reports_a_missing_column(tmp_path: Path) -> None:
    from arrietty.training.mupt_data import MuptManifestDataset

    config = _config(tmp_path, [{"abc_path": "score.abc"}])
    other = tmp_path / "other.csv"
    other.write_text("something_else\nvalue\n", encoding="utf-8")
    config.dataset.manifest_csv = other
    with pytest.raises(ConfigError, match="ABC column"):
        MuptManifestDataset(config, MuptTokenizer(_Base()))


def test_collate_masks_padding(tmp_path: Path) -> None:
    import torch

    from arrietty.training.mupt_data import collate_mupt

    items = [(torch.tensor([5, 6, 7]), torch.tensor([5, 6, 7])), (torch.tensor([8]), torch.tensor([8]))]
    inputs, labels, attention = collate_mupt(items, pad_token_id=0)
    assert inputs.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert labels.tolist() == [[5, 6, 7], [8, -100, -100]]
    assert attention.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_config_validation(tmp_path: Path) -> None:
    config = _config(tmp_path, [{"abc_path": "a.abc"}])
    validate_mupt_config(config)
    config.trainer.model_variant = "mupt-does-not-exist"
    with pytest.raises(ConfigError, match="Unsupported MuPT model variant"):
        validate_mupt_config(config)
    config.trainer.model_variant = "mupt-190m"
    config.mupt.max_unknown_ratio = 1.5
    with pytest.raises(ConfigError, match="max_unknown_ratio"):
        validate_mupt_config(config)


def test_every_declared_variant_has_a_pinned_download() -> None:
    from arrietty.mupt_assets import REPOS

    assert set(REPOS) == set(VARIANTS)
    for repo_id, revision in REPOS.values():
        assert repo_id.startswith("m-a-p/MuPT-")
        assert len(revision) == 40, f"{repo_id} is not pinned to a full revision"


def test_example_config_parses() -> None:
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "mupt" / "example.yaml")
    assert config.trainer.backend == "mupt"
    assert config.mupt.abc_column == "abc_path"


def test_defaults_round_trip(tmp_path: Path) -> None:
    section = MuptConfig.from_dict({}, base_dir=tmp_path)
    assert section.context_length == 2048
    assert section.max_unknown_ratio == 0.02
