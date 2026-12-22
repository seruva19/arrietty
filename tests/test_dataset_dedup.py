from __future__ import annotations

import json
import time
import numpy as np
import soundfile as sf
import torch

from arrietty import lyrics_alignment
from arrietty.artifact_contracts import Provenance
from arrietty.data import duplicate_audit, pipeline
from arrietty.training import audio_utilities, music_dataset_prep


def test_perceptual_chroma_fp_2000_tracks_fast():
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, size=(2000, 192)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    # Inject near-duplicates
    base[500] = base[10] + rng.normal(0.0, 0.01, size=192).astype(np.float32)
    base[1500] = base[200] + rng.normal(0.0, 0.01, size=192).astype(np.float32)

    t0 = time.perf_counter()
    matches = duplicate_audit.deduplicate_chroma_fingerprints(base, threshold=0.92)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"deduplicate took {elapsed:.3f}s"
    pair_set = {(u, v) for u, v, _ in matches}
    assert (10, 500) in pair_set
    assert (200, 1500) in pair_set

    sr = 16000
    tone = np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
    fp1 = duplicate_audit.compute_chroma_fingerprint(tone, sr)
    fp2 = duplicate_audit.compute_chroma_fingerprint(tone * 0.5, sr)
    assert np.dot(fp1, fp2) > 0.999

    # Regression: oversized bucket (>128 identical tracks) must still return matches instead of 0.
    same = np.tile(base[0], (129, 1))
    big_matches = duplicate_audit.deduplicate_chroma_fingerprints(same, threshold=0.92)
    assert len(big_matches) > 0


def test_neural_captioner_and_ctc_forced_alignment(tmp_path):
    rows = [{"audio_path": str(tmp_path / "song.wav"), "caption": ""}]
    pipeline._apply_captioner(
        rows,
        {"provider": "neural", "prompt_preset": "studio", "caption_hook": lambda row, _p: "warm indie rock"},
    )
    assert rows[0]["caption"] == "studio, warm indie rock"

    samples = np.zeros(32000, dtype=np.float32)
    cues = lyrics_alignment.align(
        samples,
        16000,
        tmp_path / "song.wav",
        "first line\nsecond line",
        "ctc_forced",
        None,
        ctc_align_fn=lambda _s, _r, _p, lines: [(0.1, 0.9, lines[0]), (1.0, 1.8, lines[1])],
    )
    assert len(cues) == 2
    assert cues[0]["text"] == "first line"
    assert cues[1]["start_sec"] == 1.0


def test_tiled_vae_encode_and_random_crop():
    wave = torch.randn(2, 48000 * 6)
    gen = torch.Generator().manual_seed(0)
    cropped = music_dataset_prep.random_crop_waveform(wave, 48000 * 2, generator=gen)
    assert cropped.shape == (2, 48000 * 2)

    def fake_enc(chunk):
        # 100 latent frames per second
        frames = max(1, chunk.shape[-1] // 480)
        return torch.nn.functional.avg_pool1d(chunk[None], kernel_size=480, stride=480)[0][..., :frames]

    lat = music_dataset_prep.tiled_vae_encode(wave, fake_enc, tile_samples=48000 * 3, overlap_samples=48000 * 1)
    assert lat.shape == (2, 600)
    assert torch.isfinite(lat).all()


def test_audio_slicer_regions_json(tmp_path):
    sr = 16000
    wav = tmp_path / "song.wav"
    sf.write(wav, np.zeros((sr * 4, 2), dtype=np.float32), sr)
    prov = Provenance(source="test")
    regions = json.dumps({"regions": [{"id": "intro", "start_sec": 0.0, "end_sec": 1.0}, {"id": "chorus", "start_sec": 1.5, "end_sec": 3.0}]})
    plan = audio_utilities.AudioUtilityPlan(
        node_type="audio_slicer",
        params={
            "path": str(wav),
            "mode": "silence",
            "min_sec": 0.5,
            "max_sec": 30.0,
            "silence_db": -45.0,
            "min_silence_sec": 0.35,
            "regions_json": regions,
        },
    )
    ann, _audio, _files = audio_utilities.execute_audio_utility(plan, tmp_path / "out", None, prov, lambda: None)
    assert ann.row_count == 2
    rows = audio_utilities.collection_rows(tmp_path / "out" / "manifest.csv")
    assert [r["region_label"] for r in rows] == ["intro", "chorus"]
