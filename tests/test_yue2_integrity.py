from __future__ import annotations

from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.training.yue2_data import load_records
from arrietty.training.yue2_integrity import (
    dataset_fingerprint,
    split_fingerprint,
    split_records,
    training_fingerprint,
    validate_resume_fingerprints,
)


def _config(manifest, **updates):
    values = dict(objective="semantic", cot="off", semantic_encoder="none")
    values.update(updates)
    return SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest), yue2=SimpleNamespace(**values))


def _record(group, row, split=None):
    return {
        "caption": f"song {row}", "lyrics": "", "abc": "", "source_group": group,
        "source_group_explicit": True, "split": split, "row_number": row,
        "audio_path": None, "semantic_tokens_path": None, "latents_path": None,
    }


def test_load_records_reads_custom_group_and_split_columns(tmp_path):
    (tmp_path / "tokens.json").write_text("[1]", encoding="utf-8")
    manifest = tmp_path / "data.csv"
    manifest.write_text(
        "caption,semantic_tokens_path,piece,partition\n"
        "one,tokens.json,album-a,train\n",
        encoding="utf-8",
    )
    records = load_records(_config(manifest, group_column="piece", split_column="partition"))
    assert records[0]["source_group"] == "album-a"
    assert records[0]["source_group_explicit"] is True
    assert records[0]["split"] == "train"


def test_duplicate_audio_bytes_are_rejected_even_under_different_names(tmp_path):
    (tmp_path / "tokens.json").write_text("[1]", encoding="utf-8")
    (tmp_path / "a.wav").write_bytes(b"same audio")
    (tmp_path / "b.wav").write_bytes(b"same audio")
    manifest = tmp_path / "data.csv"
    manifest.write_text(
        "caption,audio_path,semantic_tokens_path\n"
        "one,a.wav,tokens.json\n"
        "two,b.wav,tokens.json\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="duplicate audio content.*rows 2 and 3"):
        load_records(_config(manifest))


def test_explicit_split_rejects_partial_labels_and_group_leakage():
    with pytest.raises(ConfigError, match="every row"):
        split_records([_record("a", 2, "train"), _record("b", 3)], seed=7)
    with pytest.raises(ConfigError, match="crosses train and validation"):
        split_records([_record("a", 2, "train"), _record("a", 3, "validation")], seed=7)


def test_explicit_split_has_priority_over_validation_row_target():
    records = [_record("a", 2, "train"), _record("b", 3, "validation"), _record("c", 4, "train")]
    result = split_records(records, validation_rows=2, seed=99)
    assert result.explicit
    assert [row["row_number"] for row in result.train] == [2, 4]
    assert [row["row_number"] for row in result.validation] == [3]


def test_automatic_split_is_seeded_order_independent_and_holds_whole_groups():
    records = [_record("song-a", 2), _record("song-a", 3), _record("song-b", 4), _record("song-c", 5)]
    result = split_records(records, validation_rows=1, seed=42)
    reordered = split_records(list(reversed(records)), validation_rows=1, seed=42)
    assert result.validation_groups == reordered.validation_groups
    assert {_record["source_group"] for _record in result.train}.isdisjoint(
        {_record["source_group"] for _record in result.validation}
    )


def test_validation_fraction_requires_explicit_source_groups():
    implicit = _record("row:2", 2)
    implicit["source_group_explicit"] = False
    with pytest.raises(ConfigError, match="requires source groups"):
        split_records([implicit, _record("song-b", 3)], validation_fraction=0.5, seed=42)

    result = split_records([_record("a", 2), _record("b", 3), _record("c", 4)],
                           validation_fraction=0.34, seed=42)
    assert result.validation
    assert result.train


def test_content_fingerprints_are_path_independent_and_detect_changes(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    for directory in (left, right):
        (directory / "tokens.json").write_text("[1,2]", encoding="utf-8")
        manifest = directory / "data.csv"
        manifest.write_text("caption,semantic_tokens_path\nsong,tokens.json\n", encoding="utf-8")
    left_records = load_records(_config(left / "data.csv"))
    right_records = load_records(_config(right / "data.csv"))
    assert dataset_fingerprint(left_records) == dataset_fingerprint(right_records)
    (right / "tokens.json").write_text("[1,3]", encoding="utf-8")
    assert dataset_fingerprint(left_records) != dataset_fingerprint(load_records(_config(right / "data.csv")))


def test_training_fingerprint_and_resume_validation():
    rows = [_record("a", 2, "train"), _record("b", 3, "validation")]
    partition = split_records(rows)
    dataset_sha = dataset_fingerprint(rows)
    split_sha = split_fingerprint(partition)
    config = SimpleNamespace(
        trainer=SimpleNamespace(model_variant="YuE2-3B", precision="bf16", batch_size=1, epochs=5,
                                gradient_accumulation=4, learning_rate=1e-4, warmup_steps=2,
                                weight_decay=0.01, max_grad_norm=1.0, optimizer_type="adamw",
                                scheduler_type="cosine", quantization_mode="none",
                                phase_offload_mode="none", block_swap_count=0),
        lora=SimpleNamespace(rank=16, alpha=32, dropout=0.0, bias="none", target_modules=["q_proj"]),
        yue2=SimpleNamespace(objective="semantic", cot="off", train_on_score=False,
                             ar_loss_weight=1.0, nar_loss_weight=1.0, score_dropout=0.0,
                             max_length=2048, gradient_checkpointing=True, semantic_encoder="none",
                             regularizer_fraction=0.0, nar_companion="none", max_train_steps=100),
        eval=SimpleNamespace(seed=42),
    )
    training_sha = training_fingerprint(config, dataset_sha256=dataset_sha, split_sha256=split_sha)
    metadata = {"dataset_sha256": dataset_sha, "split_sha256": split_sha, "training_sha256": training_sha}
    validate_resume_fingerprints(metadata, **metadata)
    config.trainer.epochs = 6
    assert training_fingerprint(config, dataset_sha256=dataset_sha, split_sha256=split_sha) != training_sha
    with pytest.raises(ConfigError, match="dataset_sha256 differs"):
        validate_resume_fingerprints(metadata, dataset_sha256="bad", split_sha256=split_sha,
                                     training_sha256=training_sha)
