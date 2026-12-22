from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from arrietty.config_base import ConfigError
from arrietty.training import flow_losses as flow
from arrietty.training import music_dataset_prep as prep
from arrietty.training import rewards


def _sine_stereo(freq: float, seconds: float, rate: int = prep.RATE, amp: float = 0.2) -> torch.Tensor:
    t = np.arange(int(round(seconds * rate)), dtype=np.float32) / rate
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return torch.from_numpy(np.stack((wave, wave)))


def _dominant_freq(wave: torch.Tensor, rate: int = prep.RATE) -> float:
    mono = wave.mean(0).detach().cpu().numpy()
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / rate)
    return float(freqs[int(np.argmax(spec))])


def test_slice_bar_and_section_aligned_detects_bars_and_section_change():
    # 120 BPM => 0.5 s/beat => 2.0 s/bar. Build 12 bars (24 s) with a sharp timbre shift at bar 4 (8.0 s).
    rate = prep.RATE
    total_sec = 24.0
    t = np.arange(int(total_sec * rate), dtype=np.float32) / rate
    beat_env = 1.0 + 2.5 * ((t % 0.5) < 0.04)
    low_section = np.sin(2.0 * np.pi * 220.0 * t)
    high_section = np.sin(2.0 * np.pi * 1760.0 * t) + 0.7 * np.sin(2.0 * np.pi * 3520.0 * t)
    mono = np.where(t < 8.0, low_section, high_section) * beat_env * 0.1
    stereo = np.stack((mono, mono)).astype(np.float32)

    slices = prep.slice_bar_and_section_aligned(
        stereo,
        bpm=120.0,
        bars_per_chunk=8,
        beats_per_bar=4,
        min_chunk_seconds=4.0,
        max_chunk_seconds=20.0,
        section_novelty_threshold=0.55,
    )
    assert len(slices) >= 2
    assert slices[0].start_sample == 0
    assert slices[-1].end_sample == stereo.shape[-1]
    assert any(s.boundary_reason == "section_transition" for s in slices)
    # Section cut should land near the 8.0 s (bar 4) transition on the bar grid.
    transition = next(s for s in slices if s.boundary_reason == "section_transition")
    assert transition.end_seconds == pytest.approx(8.0, abs=0.25)
    assert transition.bars == 4


def test_pitch_shift_with_key_sync_preserves_length_shifts_pitch_and_transposes_key():
    tone = _sine_stereo(440.0, seconds=1.5)
    result = prep.pitch_shift_with_key_sync(
        tone,
        semitones=2.0,
        key="C major",
        caption="energetic pop, 120 BPM, C major, piano",
    )
    assert result.waveform.shape == tone.shape
    expected_freq = 440.0 * (2.0 ** (2.0 / 12.0))
    assert _dominant_freq(result.waveform) == pytest.approx(expected_freq, rel=0.03)
    assert result.key == "D major"
    assert "D major" in result.caption
    assert "C major" not in result.caption

    assert prep.transpose_key_label("A minor", -2) == "G minor"
    assert prep.transpose_key_label("unknown", 2) == "unknown"

    with pytest.raises(ConfigError, match="semitones"):
        prep.pitch_shift_with_key_sync(tone, semitones=3.0)


def test_time_stretch_with_bpm_sync_scales_duration_preserves_pitch_and_updates_bpm():
    tone = _sine_stereo(440.0, seconds=1.5)
    result = prep.time_stretch_with_bpm_sync(
        tone,
        rate_factor=1.05,
        bpm=120.0,
        caption="indie rock, 120 BPM, bright guitar",
    )
    expected_len = int(round(tone.size(-1) / 1.05))
    assert abs(result.waveform.size(-1) - expected_len) <= 2
    assert _dominant_freq(result.waveform) == pytest.approx(440.0, rel=0.03)
    assert result.bpm == pytest.approx(126.0, abs=0.05)
    assert "126 BPM" in result.caption

    with pytest.raises(ConfigError, match="rate_factor"):
        prep.time_stretch_with_bpm_sync(tone, rate_factor=1.15, bpm=120.0)


def test_stem_dropout_and_structured_caption_dropout():
    drums = _sine_stereo(110.0, seconds=0.5, amp=0.15)
    bass = _sine_stereo(220.0, seconds=0.5, amp=0.15)
    vocals = _sine_stereo(660.0, seconds=0.5, amp=0.15)
    mix = drums + bass + vocals

    res = prep.stem_dropout_augment(
        mix,
        stems={"drums": drums, "bass": bass, "vocals": vocals},
        drop_prob=1.0,
        max_drop=1,
        generator=torch.Generator().manual_seed(3),
        caption="pop, drums, vocals",
    )
    assert len(res.dropped_stems) == 1
    assert f"no {res.dropped_stems[0]}" in res.caption
    # Separator hook pathway works identically when pre-separated stems are omitted.
    hook_res = prep.stem_dropout_augment(
        mix,
        separator=lambda _: {"drums": drums, "vocals": vocals},
        drop_prob=1.0,
        max_drop=2,  # Must never drop all stems.
        generator=torch.Generator().manual_seed(5),
    )
    assert len(hook_res.dropped_stems) == 1
    assert float(hook_res.waveform.abs().max()) > 0.05

    lyrics = "[Verse]\nMidnight neon lights"
    cap_out, lyr_out = prep.structured_caption_dropout(
        "pop, melancholic, piano, 120 BPM, C major",
        lyrics=lyrics,
        drop_genre_prob=1.0,
        drop_mood_prob=0.0,
        drop_instrument_prob=1.0,
        preserve_lyrics=True,
        generator=torch.Generator().manual_seed(11),
    )
    assert "pop" not in cap_out
    assert "piano" not in cap_out
    assert "melancholic" in cap_out
    assert "120 BPM" in cap_out
    assert lyr_out == lyrics


def test_sample_quality_weight_and_curriculum_order_sampler():
    clean = prep.normalize_loudness(_sine_stereo(330.0, seconds=2.0, amp=0.2), target_lufs=-14.0)
    clean_q = prep.compute_sample_quality_weight(clean, audiobox_pq=8.5)
    assert 0.8 <= clean_q.sample_weight <= 1.0
    assert clean_q.quarantine is False

    clipped = torch.clamp(_sine_stereo(330.0, seconds=2.0, amp=5.0), -1.0, 1.0)
    clipped_q = prep.compute_sample_quality_weight(clipped)
    assert 0.2 <= clipped_q.sample_weight < clean_q.sample_weight
    assert clipped_q.quarantine is True
    assert "clipping" in clipped_q.reasons

    mostly_silent = torch.zeros(2, prep.RATE * 2)
    mostly_silent[:, : prep.RATE // 5] = 0.05
    silent_q = prep.compute_sample_quality_weight(mostly_silent, audiobox_pq=2.0)
    assert 0.2 <= silent_q.sample_weight < 0.6
    assert silent_q.quarantine is True
    assert "excess_silence" in silent_q.reasons
    assert "low_audiobox_pq" in silent_q.reasons

    catalog = [
        {"duration_seconds": 48.0, "sample_weight": 0.65, "quarantine": False, "complexity": 0.9},
        {"duration_seconds": 8.0, "sample_weight": 0.98, "quarantine": False, "complexity": 0.1},
        {"duration_seconds": 12.0, "sample_weight": 0.22, "quarantine": True, "complexity": 0.2},
        {"duration_seconds": 16.0, "sample_weight": 0.90, "quarantine": False, "complexity": 0.3},
        {"duration_seconds": 32.0, "sample_weight": 0.80, "quarantine": False, "complexity": 0.6},
    ]
    sampler = prep.CurriculumOrderSampler(catalog, progress=0.1, exclude_quarantined=True)
    early = list(sampler)
    assert 2 not in early  # Quarantined clip excluded.
    assert early[0] == 1  # Shortest & cleanest first.
    assert len(early) < 4

    sampler.set_progress(0.55)
    mid = list(sampler)
    assert len(mid) > len(early) and 2 not in mid

    sampler.set_progress(0.9)
    late = list(sampler)
    assert late == [1, 3, 4, 0]


def test_weighted_velocity_loss_stem_mask_and_phased_scheduler():
    pred = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[3.0, 3.0], [3.0, 3.0]]], requires_grad=True)
    target = torch.zeros_like(pred)
    mask = torch.ones((2, 2), dtype=torch.bool)
    weights = torch.tensor([0.2, 1.0])

    weighted_loss = flow.masked_velocity_loss(pred, target, mask, sample_weight=weights)
    # Sample 0 MSE = 1.0 (w=0.2), Sample 1 MSE = 9.0 (w=1.0) => (0.2*1 + 1.0*9) / 1.2 = 9.2 / 1.2
    assert weighted_loss.item() == pytest.approx(9.2 / 1.2, rel=1e-5)
    weighted_loss.backward()
    assert pred.grad is not None and pred.grad.isfinite().all()

    # Stem energy mask emphasizes active vocal half over silent half.
    stem = torch.zeros(2, 1600)
    stem[:, 800:] = 0.5
    stem_mask = flow.compute_stem_energy_mask(stem, num_frames=4, min_weight=0.1)
    assert stem_mask.shape == (4,)
    assert float(stem_mask[0]) < float(stem_mask[-1])

    p2 = torch.tensor([[1.0, 1.0], [1.0, 1.0], [4.0, 4.0], [4.0, 4.0]], requires_grad=True)
    t2 = torch.zeros_like(p2)
    m2 = torch.ones(4, dtype=torch.bool)
    stem_loss = flow.stem_masked_velocity_loss(p2, t2, m2, stem_mask)
    plain_loss = flow.masked_velocity_loss(p2, t2, m2)
    assert stem_loss.item() > plain_loss.item()
    stem_loss.backward()
    assert p2.grad is not None and p2.grad.norm() > 0

    scheduler = flow.PhasedLyricMusicalityScheduler(
        total_steps=100,
        phase1_fraction=0.40,
        repa_max_weight=1.0,
        repa_min_weight=0.05,
        mrstft_max_weight=0.3,
        mrstft_t_max=0.25,
    )
    w_early = scheduler.weights_at(20)
    assert w_early["phase"] == "phase1_repa"
    assert w_early["repa_weight"] == pytest.approx(1.0)
    assert w_early["mrstft_weight"] == pytest.approx(0.0)

    w_mid = scheduler.weights_at(70)
    assert w_mid["phase"] == "phase2_mrstft"
    assert 0.05 < float(w_mid["repa_weight"]) < 1.0
    assert 0.0 < float(w_mid["mrstft_weight"]) < 0.3

    w_end = scheduler.weights_at(100)
    assert w_end["repa_weight"] == pytest.approx(0.05, abs=1e-6)
    assert w_end["mrstft_weight"] == pytest.approx(0.3, abs=1e-6)

    wave = torch.arange(256).float().sin().repeat(2, 1).requires_grad_()
    vel_loss = wave.square().mean()
    repa_val = torch.tensor(0.4)
    # High t=0.6 disables MR-STFT even in phase 2; low t=0.1 enables it.
    total_hi_t, tel_hi = scheduler.compute_phased_loss(
        80,
        velocity_loss=vel_loss,
        repa_loss=repa_val,
        mrstft_pred=wave,
        mrstft_target=wave.detach() * 0.7,
        t=0.6,
    )
    assert tel_hi["mrstft_loss"] == 0.0
    total_lo_t, tel_lo = scheduler.compute_phased_loss(
        80,
        velocity_loss=vel_loss,
        repa_loss=repa_val,
        mrstft_pred=wave,
        mrstft_target=wave.detach() * 0.7,
        t=0.1,
    )
    assert tel_lo["mrstft_loss"] > 0.0
    assert total_lo_t.item() > total_hi_t.item()


def test_lyric_pitch_telemetry_tracker_pairs_wer_and_f0():
    steady_vocal = _sine_stereo(261.63, seconds=1.0, amp=0.25)
    wers = iter([0.35, 0.12])
    tracker = rewards.LyricPitchTelemetryTracker(whisper_hook=lambda _w, _l: next(wers))
    p1 = tracker.record(10, steady_vocal, lyrics="[Verse]\nhello world")
    p2 = tracker.record(20, steady_vocal, lyrics="[Verse]\nhello world")
    p3 = tracker.record(30, steady_vocal, lyrics="[Instrumental]")

    assert p1.whisper_wer == pytest.approx(0.35)
    assert p2.whisper_wer == pytest.approx(0.12)
    assert p3.whisper_wer is None
    assert p1.f0_pitch_stability > 0.8
    assert math.isfinite(p1.f0_hz) and p1.f0_hz == pytest.approx(261.63, rel=0.05)

    summary = tracker.to_dict()
    assert summary["latest_whisper_wer"] == pytest.approx(0.12)
    assert summary["best_whisper_wer"] == pytest.approx(0.12)
    assert summary["best_f0_pitch_stability"] > 0.8
    assert len(summary["points"]) == 3


def test_quarantine_csv_parsing_non48k_bpm_bounds_and_cache_v3(tmp_path):
    from arrietty.config_base import ConfigError

    # Explicit CSV string boolean parsing ("False" != True, "true" == True) + all-quarantined raises ConfigError.
    csv_rows = [
        {"duration_seconds": "10.0", "sample_weight": "0.95", "quarantine": "False"},
        {"duration_seconds": "12.0", "sample_weight": "0.20", "quarantine": "true"},
        {"duration_seconds": "15.0", "sample_weight": "0.85", "quarantine": "0"},
    ]
    sampler = prep.CurriculumOrderSampler(csv_rows, progress=1.0, exclude_quarantined=True)
    assert list(sampler) == [0, 2]

    all_bad = [{"duration_seconds": "10.0", "sample_weight": "0.2", "quarantine": "true"}]
    with pytest.raises(ConfigError, match="quarantined"):
        prep.CurriculumOrderSampler(all_bad, progress=1.0, exclude_quarantined=True).active_indices()

    # Non-48kHz BPM detection (16 kHz) should accurately detect ~120 BPM rather than assuming 48 kHz.
    sr_16k = 16000
    t_16k = np.arange(int(16.0 * sr_16k), dtype=np.float32) / sr_16k
    beat_env = 0.05 + 0.6 * ((t_16k % 0.5) < 0.03)
    mono_16k = (np.sin(2.0 * np.pi * 440.0 * t_16k) * beat_env).astype(np.float32)
    beats_16k = torch.from_numpy(np.stack((mono_16k, mono_16k)))
    slices_16k = prep.slice_bar_and_section_aligned(
        beats_16k, rate=sr_16k, bars_per_chunk=4, min_chunk_seconds=2.0, max_chunk_seconds=12.0
    )
    assert slices_16k
    assert 105.0 <= slices_16k[0].bpm <= 135.0

    # Single bar > max_chunk_seconds must raise ConfigError explicitly.
    with pytest.raises(ConfigError, match="exceeds max_chunk_seconds"):
        prep.slice_bar_and_section_aligned(
            beats_16k, rate=sr_16k, bpm=60.0, bars_per_chunk=1, min_chunk_seconds=1.0, max_chunk_seconds=2.0
        )

    # Stale v2 cache in prepare_music_dataset must be ignored and rebuilt with v3 columns.
    wav_path = tmp_path / "src.wav"
    import json
    import soundfile as sf
    from arrietty.configs.acemusic_flash import AceMusicFlashConfig

    wave = _sine_stereo(440.0, seconds=3.0, amp=0.2)
    sf.write(str(wav_path), wave.T.numpy(), prep.RATE, format="WAV", subtype="PCM_16")

    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir(parents=True, exist_ok=True)
    # Seed a legacy v2 report file lacking version=3.
    (prep_dir / "dataset_prep_report.json").write_text(
        '{"version": 2, "fingerprint": "stale", "manifest_sha256": "stale"}', encoding="utf-8"
    )
    section = AceMusicFlashConfig.from_dict(
        {
            "dataset_prep_output_dir": str(prep_dir),
            "chunk_seconds": 10.0,
            "chunk_overlap_seconds": 0.0,
            "min_chunk_seconds": 1.0,
            "beat_aligned_chunking": False,
            "min_quality_score": 0.0,
        },
        base_dir=tmp_path,
    )
    manifest = prep.prepare_music_dataset(
        section,
        run_dir=tmp_path,
        sources=lambda _out: [(wav_path, "test caption", "", 0.0, 3.0)],
        load_audio=lambda p: torch.from_numpy(sf.read(str(p), always_2d=True, dtype="float32")[0].T),
        settings={"test": 1},
    )
    header = manifest.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "sample_weight" in header and "quarantine" in header
    report_data = json.loads((prep_dir / "dataset_prep_report.json").read_text(encoding="utf-8"))
    assert report_data["version"] == 3
