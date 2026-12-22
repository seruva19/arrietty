from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from arrietty.artifact_contracts import Provenance
from arrietty.data.audio_collection import collection_rows
from arrietty.graph_catalog_audio import utility_node_definitions
from arrietty.graph_execution import plan_audio_utility
from arrietty.training import music_dataset_prep as prep
from arrietty.training.audio_utilities import execute_audio_utility


def chord():
    t = np.arange(2 * prep.RATE) / prep.RATE
    mono = sum(np.sin(t * (2 * np.pi * freq)) for freq in (261.63, 329.63, 392))
    return np.stack((mono, mono)).astype(np.float32) * 0.05


def test_loudness_pitch_and_safe_gain():
    wave = chord()
    normalized = prep.normalize_loudness(wave)
    assert prep.integrated_lufs(normalized) == pytest.approx(-14, abs=0.1)
    limited = prep.normalize_loudness(wave, 0, -3)
    assert prep.true_peak(limited) <= 10**(-3/20) + 1e-6
    assert prep.estimate_key(wave) == "C major"
    augmented = prep.apply_safe_audio_augmentations(
        normalized, phase_flip_prob=1, random_gain_db=3, generator=torch.Generator().manual_seed(7),
    )
    assert augmented.abs().max() <= 1 and (augmented * normalized).sum() < 0
    torch.testing.assert_close(augmented[0], augmented[1])


def test_beat_and_lyric_ranges():
    flux = np.zeros(601)
    flux[5::50] = 1
    assert prep.estimate_bpm(flux) == 120
    config = SimpleNamespace(beat_aligned_chunking=True, chunk_duration_seconds=2, chunk_overlap_seconds=0)
    ranges = list(prep.chunk_ranges(6 * prep.RATE, flux, config))
    assert ranges[0] == (0, 205 * prep.HOP)
    timed = list(prep.chunk_ranges(6 * prep.RATE, flux, config, lrc_text="[00:01.50]Line"))
    assert timed[0] == (0, 72000) and timed[1][0] == timed[0][1]


def test_opt_in_audio_chain(tmp_path):
    definitions = utility_node_definitions()
    source = tmp_path / "source.wav"
    sf.write(source, chord().T[::2], 24000)
    (tmp_path / "song.lrc").write_text("[00:00.00]First\n[00:00.80]Second", encoding="utf-8")

    def run(kind, upstream=None, **params):
        node = dict(type=kind, id=kind, params=params)
        plan = plan_audio_utility(node, definitions[kind], tmp_path, upstream)
        return execute_audio_utility(plan, tmp_path / kind, upstream, Provenance(), lambda: None)[0]

    post = run("audio_postprocess", path=source.name, loudness_mode="bs1770", target_lufs=-14,
               true_peak_db=-2, phase_flip_prob=1)
    row, = collection_rows(Path(post.path))
    processed, rate = sf.read(row["audio_path"])
    assert rate == 24000 and processed[1, 0] < 0
    analysis = run("audio_analyzer", post, estimate_bpm=True, estimate_key=True, integrated_lufs=True, true_peak=True)
    metrics, = collection_rows(Path(analysis.path))
    assert float(metrics["lufs"]) == pytest.approx(-14, abs=0.2)
    assert float(metrics["true_peak_db"]) <= -2 and metrics["key"] == "C major"
    slices = run("audio_slicer", analysis, mode="beat", beat_aligned=True, max_sec=1.25, lrc_path="song.lrc")
    dataset = run("audio_dataset_manifest", slices, enrich_metadata=True)
    first, second = collection_rows(Path(dataset.path))
    assert first["lyrics"] == "First" and second["lyrics"] == "Second"
    assert float(first["end_sec"]) == float(second["lyrics_start_sec"]) == 0.8
    assert first["key"] and first["lufs"] and first["true_peak_db"] and "bpm" in first


def test_trim_silence_preserves_channel_alignment_and_margin():
    audio = torch.zeros(2, 1000)
    audio[0, 100:150] = 0.001
    audio[1, 200:700] = 0.1
    trimmed, offset = prep.trim_silence(audio, threshold_db=-40, margin_seconds=0.01, rate=1000)
    assert offset == 190
    torch.testing.assert_close(trimmed, audio[:, 190:710])
    with pytest.raises(prep.ConfigError, match="silence threshold"):
        prep.trim_silence(audio * 0)
