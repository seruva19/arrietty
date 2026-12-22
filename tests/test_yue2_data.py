from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from arrietty.config import ConfigError
from arrietty.training.yue2_data import CODEC_OFFSET, build_prefix, load_records, prepare_example


class Tokenizer:
    def encode(self, text):
        return [10 + index for index, _ in enumerate(text.split())]


def config(manifest, **updates):
    values = dict(objective="semantic", cot="off", max_length=2048, train_on_score=False)
    values.update(updates)
    return SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest), yue2=SimpleNamespace(**values))


def test_semantic_manifest_does_not_require_audio_and_masks_prefix(tmp_path):
    np.save(tmp_path / "tokens.npy", np.array([0, 32767], dtype=np.int32))
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,semantic_tokens_path\nfolk,hello,tokens.npy\n", encoding="utf-8")
    example = prepare_example(load_records(config(manifest))[0], config(manifest), Tokenizer())
    assert example["semantic_tokens"] == [0, 32767]
    assert example["input_ids"][-3:] == [CODEC_OFFSET, CODEC_OFFSET + 32767, 151852]
    assert example["labels"][:len(example["prefix_ids"])] == [-100] * len(example["prefix_ids"])
    assert example["latents"] is None


def test_relative_latents_are_float32_and_frames_must_align(tmp_path):
    np.save(tmp_path / "tokens.npy", np.array([1, 2]))
    np.save(tmp_path / "latent.npy", np.zeros((2, 64), dtype=np.float64))
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,semantic_tokens_path,latents_path\nx,y,tokens.npy,latent.npy\n", encoding="utf-8")
    example = prepare_example(load_records(config(manifest, objective="joint"))[0], config(manifest, objective="joint"), Tokenizer())
    assert tuple(example["latents"].shape) == (2, 64)
    assert str(example["latents"].dtype) == "torch.float32"
    np.save(tmp_path / "latent.npy", np.zeros((3, 64), dtype=np.float32))
    with pytest.raises(ConfigError, match="frame mismatch"):
        prepare_example(load_records(config(manifest, objective="joint"))[0], config(manifest, objective="joint"), Tokenizer())


def test_rejects_invalid_semantics_and_overlength_without_truncating(tmp_path):
    (tmp_path / "tokens.json").write_text("[1, 32768]", encoding="utf-8")
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,semantic_tokens_path\nx,y,tokens.json\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\[0, 32767\]"):
        prepare_example(load_records(config(manifest))[0], config(manifest), Tokenizer())
    (tmp_path / "tokens.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError, match="aligned cropping"):
        prepare_example(load_records(config(manifest, max_length=2))[0], config(manifest, max_length=2), Tokenizer())


def test_cot_requires_abc_and_train_on_score_only_unmasks_abc(tmp_path):
    np.save(tmp_path / "tokens.npy", np.array([3]))
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,abc,semantic_tokens_path\nx,y,C D,tokens.npy\n", encoding="utf-8")
    cfg = config(manifest, cot="full", train_on_score=True)
    example = prepare_example(load_records(cfg)[0], cfg, Tokenizer())
    prefix = example["prefix_ids"]
    abc_start = prefix.index(151847) + 1
    abc_end = prefix.index(151848)
    assert example["labels"][abc_start:abc_end + 1] == prefix[abc_start:abc_end + 1]
    assert all(value == -100 for value in example["labels"][:abc_start])
    dropped = example["score_dropout_prefix_ids"]
    assert dropped[dropped.index(151847) + 1] == 151848
    direct, _ = build_prefix(Tokenizer(), "x", "y", "off", "")
    assert dropped == direct
    assert example["score_dropout_labels"][:len(dropped)] == [-100] * len(dropped)
    manifest.write_text("caption,lyrics,abc,semantic_tokens_path\nx,y,,tokens.npy\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="requires ABC"):
        load_records(cfg)


def test_acoustic_context_counts_latent_boundaries(tmp_path):
    np.save(tmp_path / "latent.npy", np.zeros((4, 64), dtype=np.float32))
    np.save(tmp_path / "tokens.npy", np.arange(4, dtype=np.int64))
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,semantic_tokens_path,latents_path\nx,y,tokens.npy,latent.npy\n", encoding="utf-8")
    roomy = config(manifest, objective="acoustic", max_length=2048)
    prefix_length = len(prepare_example(load_records(roomy)[0], roomy, Tokenizer())["prefix_ids"])
    cfg = config(manifest, objective="acoustic", max_length=prefix_length + 5)
    with pytest.raises(ConfigError, match="aligned cropping"):
        prepare_example(load_records(cfg)[0], cfg, Tokenizer())


@pytest.mark.parametrize("objective", ["acoustic", "paired"])
def test_long_nar_tracks_validate_the_window_not_the_full_track(tmp_path, objective):
    frames = 1000
    np.save(tmp_path / "latent.npy", np.zeros((frames, 64), dtype=np.float32))
    np.save(tmp_path / "tokens.npy", np.arange(frames, dtype=np.int64))
    manifest = tmp_path / "data.csv"
    manifest.write_text(
        "caption,lyrics,semantic_tokens_path,latents_path\nx,y,tokens.npy,latent.npy\n",
        encoding="utf-8",
    )
    cfg = config(manifest, objective=objective, max_length=1100)

    example = prepare_example(load_records(cfg)[0], cfg, Tokenizer())

    assert tuple(example["latents"].shape) == (frames, 64)
    assert len(example["semantic_tokens"]) == frames


def test_semantic_objective_still_rejects_long_ar_sequence(tmp_path):
    np.save(tmp_path / "tokens.npy", np.arange(1000, dtype=np.int64))
    manifest = tmp_path / "data.csv"
    manifest.write_text(
        "caption,lyrics,semantic_tokens_path\nx,y,tokens.npy\n", encoding="utf-8",
    )
    cfg = config(manifest, objective="semantic", max_length=900)
    with pytest.raises(ConfigError, match="aligned cropping"):
        prepare_example(load_records(cfg)[0], cfg, Tokenizer())


def test_rejects_complex_arrays(tmp_path):
    np.save(tmp_path / "tokens.npy", np.array([1 + 2j]))
    manifest = tmp_path / "semantic.csv"
    manifest.write_text("caption,lyrics,semantic_tokens_path\nx,y,tokens.npy\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="1-D numeric"):
        prepare_example(load_records(config(manifest))[0], config(manifest), Tokenizer())
    np.save(tmp_path / "latent.npy", np.zeros((1, 64), dtype=np.complex64))
    np.save(tmp_path / "valid-tokens.npy", np.array([1], dtype=np.int64))
    manifest.write_text("caption,lyrics,semantic_tokens_path,latents_path\nx,y,valid-tokens.npy,latent.npy\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="finite numbers"):
        prepare_example(load_records(config(manifest, objective="acoustic"))[0], config(manifest, objective="acoustic"), Tokenizer())


def test_raw_audio_overlength_is_rejected_before_decode(tmp_path, monkeypatch):
    import soundfile

    audio = tmp_path / "long.wav"
    audio.touch()
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,audio_path\nx,y,long.wav\n", encoding="utf-8")
    monkeypatch.setattr(soundfile, "info", lambda path: SimpleNamespace(frames=480_000, samplerate=48_000))
    monkeypatch.setattr(soundfile, "read", lambda *args, **kwargs: pytest.fail("audio was decoded"))
    vae = SimpleNamespace(config=SimpleNamespace(sample_rate=48_000, downsampling_ratio=1920))
    cfg = config(manifest, objective="acoustic", max_length=20, semantic_encoder="mothersuperior-v9")
    with pytest.raises(ConfigError, match="aligned cropping"):
        prepare_example(load_records(cfg)[0], cfg, Tokenizer(), vae)
