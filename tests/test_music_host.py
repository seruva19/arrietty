"""Run-local adapter, dataset and preference artifacts for external samplers."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file

from arrietty.config import ConfigError, RunConfig
from arrietty.config_music_policies import (
    MultiLoraSlot, MultiLoraStack, PreferencePolicy, RewardPolicy, VENDOR_BRIDGES,
)
from arrietty.training import music_host
from arrietty.training.music_vendor_lora import vendor_stack
from arrietty.training.preference_io import PreferencePair, load_preference_dataset, write_preference_pairs


def _clips(root):
    t = np.arange(96000) / 48000
    tone = np.stack((np.sin(440 * np.pi * t), np.sin(441 * np.pi * t)), axis=1)
    paths = [root / "tone.wav", root / "silence.wav"]
    sf.write(paths[0], tone * 0.18, 48000)
    sf.write(paths[1], tone * 0, 48000)
    return paths


@pytest.mark.parametrize("backend", sorted(VENDOR_BRIDGES))
def test_vendor_adapter_merge_and_export(tmp_path, backend):
    config = RunConfig("music", tmp_path)
    config.trainer.backend = backend
    assert vendor_stack(config, tmp_path) is config
    ace = backend == "acestep"
    suffix = ".weight" if ace else ""
    a = "projection.lora_A" + suffix
    b = "projection.lora_B" + suffix
    factors = []
    slots = []
    for index in (1, 2):
        file = tmp_path / f"factor-{index}.safetensors"
        state = {a: torch.ones(1, 3) * index, b: torch.ones(4, 1)}
        save_file(state, str(file))
        slots.append(MultiLoraSlot(file, dit_scale=0.25 * index))
        factors.append(state[b] @ state[a] * slots[-1].dit_scale)
    export = tmp_path / "export.safetensors"
    config.multilora_stack = MultiLoraStack(tuple(slots), multilora_export_path=export)
    merged = vendor_stack(config, tmp_path)
    assert config.eval.adapter_path is None and merged.multilora_stack is None
    path = merged.eval.adapter_path
    if ace:
        assert json.loads((path / "adapter_config.json").read_text())["r"] == 2
        path = path / "adapter_model.safetensors"
    assert path.is_relative_to(tmp_path) and export.read_bytes() == path.read_bytes()
    state = load_file(str(export))
    torch.testing.assert_close(state[b] @ state[a], sum(factors))
    with pytest.raises(ConfigError, match="overwrite"):
        vendor_stack(config, tmp_path)
    for slot in slots:
        config.eval.adapter_path = slot.adapter_path
        with pytest.raises(ConfigError, match="overlaps"):
            vendor_stack(config, tmp_path)


@pytest.mark.parametrize("primary", [False, True])
@pytest.mark.parametrize("filename", ["adapter_model.safetensors", "custom.safetensors", "lora.pt"])
def test_vendor_stack_rejects_payload_aliases(tmp_path, primary, filename):
    config = RunConfig("music", tmp_path)
    config.trainer.backend = "acestep"
    root = tmp_path / "adapter"
    root.mkdir()
    file = root / filename
    file.touch()
    config.eval.adapter_path = root if primary else None
    paths = [file] if primary else [root, file]
    config.multilora_stack = MultiLoraStack(tuple(MultiLoraSlot(p) for p in paths))
    with pytest.raises(ConfigError, match="overlaps"):
        vendor_stack(config, tmp_path)
    assert not (tmp_path / "merged_adapters").exists()


@pytest.mark.parametrize("backend", sorted(VENDOR_BRIDGES))
def test_host_preparation_and_review_export(tmp_path, backend):
    config = RunConfig("music", tmp_path)
    config.trainer.backend = backend
    assert music_host.prepare_dataset(config, tmp_path) is config
    tone, silence = _clips(tmp_path)
    manifest = tmp_path / "source.csv"
    manifest.write_text("audio_path,caption,split\ntone.wav,piano,train\nsilence.wav,skip,validation\n")
    config.dataset.manifest_csv = manifest
    section = getattr(config, backend)
    section.dataset_prep_enabled = True
    section.min_chunk_seconds = 1
    section.chunk_duration_seconds = 3
    prepared = music_host.prepare_dataset(config, tmp_path)
    assert config.dataset.manifest_csv == manifest and prepared.dataset.manifest_csv != manifest
    with prepared.dataset.manifest_csv.open(encoding="utf-8") as stream:
        row, validation = csv.DictReader(stream)
    assert validation["split"] == "validation" and Path(validation["audio_path"]) == silence
    assert validation["caption"] == "skip"
    assert row["caption"] == "piano" and row["split"] == "train"
    assert Path(row["audio_path"]).is_file() and row["id"]
    decisions = tmp_path / "decisions.jsonl"
    write_preference_pairs([PreferencePair("piano", "", tone, silence)], decisions)
    config.preference_rl = PreferencePolicy(True, "reviews", decisions)
    music_host.export_reviews(config, tmp_path)
    pair, = load_preference_dataset(tmp_path / "review_preferences.jsonl")
    assert pair.chosen_audio == tone and pair.rejected_audio == silence


@pytest.mark.parametrize("backend", sorted(VENDOR_BRIDGES | {"tangoflux"}))
def test_ranking_produces_training_pair_without_moving_candidates(tmp_path, backend):
    config = RunConfig("music", tmp_path)
    config.trainer.backend = backend
    config.eval.style_prompt = "piano"
    tone, silence = _clips(tmp_path)
    outputs = [dict(status="generated", path=str(p)) for p in (silence, tone)]
    best = music_host.rank_candidates(config, tmp_path, outputs)
    assert Path(best) == tone and outputs[1]["reward_rank"] == 1
    assert len(outputs[1]["reward"]["breakdown"]) >= 2
    assert (tmp_path / "candidate_ranking.json").is_file()
    music_host.rank_candidates(config, tmp_path, outputs)
    pair, = load_preference_dataset(tmp_path / "candidate_preferences.jsonl")
    assert pair.source == "auto" and pair.chosen_audio == tone and pair.rejected_audio == silence


@pytest.mark.parametrize("names", [("songeval", "clap"), ("muq_mulan", "dsp_structure"), ("dsp_loudness",)])
def test_commercial_and_single_reward_guards(names):
    with pytest.raises(ConfigError):
        RewardPolicy(reward_components=names)


@pytest.mark.parametrize("backend", sorted(VENDOR_BRIDGES))
def test_vendor_train_only_and_chunk_conditioning(tmp_path, backend):
    from arrietty.training.runtime_prepare import build_dataset_json
    from arrietty.training.stable_audio3 import prepare_stable_audio3_dataset
    from arrietty.training.stable_audio_open import _materialize_dataset

    config = RunConfig("music", tmp_path)
    config.trainer.backend = backend
    _clips(tmp_path)
    manifest = tmp_path / "source.csv"
    manifest.write_text(
        "audio_path,caption,split,id,duration_sec,lyrics_path,notes_path,language,genre,bpm\n"
        "tone.wav,piano,train,,,,score.txt,en,jazz,130\n"
        "tone.wav,piano, ,,,,,de,folk,85\n"
        "silence.wav,skip,val,,,lyric.txt,notes.txt,fr,rock,90\n"
        "silence.wav,skip,test,song,1.5,,,,,\n"
    )
    (tmp_path / "lyric.txt").write_text("held out")
    config.dataset.manifest_csv = manifest
    section = getattr(config, backend)
    section.dataset_prep_enabled = True
    section.min_chunk_seconds = 1
    section.chunk_duration_seconds = 3
    for _ in range(2):
        prepared = music_host.prepare_dataset(config, tmp_path)
        with prepared.dataset.manifest_csv.open(encoding="utf-8") as stream:
            first, second, val, test = csv.DictReader(stream)
        assert (first["language"], first["genre"], first["bpm"]) == ("en", "jazz", "130")
        assert (second["language"], second["genre"], second["bpm"]) == ("de", "folk", "85")
        assert Path(first["notes_path"]) == tmp_path / "score.txt"
        assert val["id"] == "silence" and float(val["duration_sec"]) == 2
        assert test["id"] == "song" and float(test["duration_sec"]) == 1.5
        assert Path(val["lyrics_path"]) == tmp_path / "lyric.txt"
        assert Path(val["notes_path"]) == tmp_path / "notes.txt"
    section.dataset_prep_enabled = False
    if backend == "acestep":
        samples = build_dataset_json(prepared, tmp_path / "train.json")["samples"]
        assert [s["language"] for s in samples] == ["en", "de"]
    else:
        stale = tmp_path / backend / "dataset"
        stale.mkdir(parents=True)
        (stale / "previous.wav").write_bytes(b"held out")
        folder = (_materialize_dataset(prepared, tmp_path) if backend == "stable_audio_open" else
                  prepare_stable_audio3_dataset(prepared, run_dir=tmp_path, log_event=lambda *a: None))
        assert sorted(p.read_text() for p in folder.glob("*.txt")) == ["piano", "piano"]
        assert len(list(folder.glob("*.wav"))) == 2


@pytest.mark.parametrize("backend", ["acestep", "stable_audio3"])
def test_bom_split_without_host_preparation(tmp_path, backend):
    from arrietty.training.runtime_prepare import build_dataset_json
    from arrietty.training.stable_audio3 import prepare_stable_audio3_dataset

    config = RunConfig("music", tmp_path)
    config.trainer.backend = backend
    getattr(config, backend).dataset_prep_enabled = False
    _clips(tmp_path)
    manifest = tmp_path / "source.csv"
    manifest.write_text(
        "split,id,audio_path,caption\ntrain,keep,tone.wav,piano\n"
        "val,validation,silence.wav,strings\ntest,test,silence.wav,flute\n",
        encoding="utf-8-sig",
    )
    config.dataset.manifest_csv = manifest
    assert music_host.prepare_dataset(config, tmp_path) is config
    if backend == "acestep":
        samples = build_dataset_json(config, tmp_path / "train.json")["samples"]
        assert [s["caption"] for s in samples] == ["piano"]
    else:
        folder = prepare_stable_audio3_dataset(config, run_dir=tmp_path, log_event=lambda *a: None)
        assert [p.read_text() for p in folder.glob("*.txt")] == ["piano"]
        assert len(list(folder.glob("*.wav"))) == 1


@pytest.mark.parametrize("split", ["", ",split"])
def test_open_legacy_split_defaults_to_train(tmp_path, split):
    from arrietty.training.stable_audio_open import _materialize_dataset

    config = RunConfig("music", tmp_path)
    manifest = tmp_path / "legacy.csv"
    manifest.write_text(f"audio_path,caption{split}\ntone.wav,train" + (",\nmissing.wav,skip,val" if split else ""))
    (tmp_path / "tone.wav").write_bytes(b"train")
    config.dataset.manifest_csv = manifest
    folder = _materialize_dataset(config, tmp_path)
    assert [path.read_bytes() for path in folder.glob("*.wav")] == [b"train"]
