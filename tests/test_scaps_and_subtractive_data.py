"""Unit and contract tests for SCAPs (structured_captions) and Subtractive Training pairs."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from arrietty.data import (
    GlobalCaptionSpec,
    StructuredCaption,
    StructuredCaptionError,
    SubtractiveGuardConfig,
    SubtractivePairError,
    SubtractiveTrackInput,
    TimeVaryingSegment,
    build_subtractive_pairs,
    render_delta_caption,
    render_structured_caption,
    resolve_subtractive_backend_capability,
    supports_subtractive_audio_conditioning,
)


def test_scaps_deterministic_rendering_and_dict_roundtrip() -> None:
    payload_a = {
        "global": {
            "summary": "  Cinematic synthwave   drive  ",
            "genre": ["synthwave", "electronic", "Synthwave"],
            "mood": "nocturnal | propulsive",
            "instrumentation": ["analog bass", "arpeggiator", "linndrum"],
            "bpm": 118.0,
            "key": "F minor",
            "time_signature": "4/4",
            "vocal_style": "instrumental",
            "production_tags": ["wide stereo", "tape saturation"],
            "extra_attributes": {"era": "1984", "mix_bus": "warm"},
        },
        "time_varying": [
            {
                "start_sec": 8.0,
                "end_sec": 16.0,
                "section": "drop",
                "description": "Punchy gated snare and driving octave bass enter",
                "active_stems": ["drums", "bass", "synth"],
                "energy": "high",
            },
            {
                "start_sec": 0.0,
                "end_sec": 8.0,
                "section_label": "intro",
                "description": "Shimmering pad and muted arpeggio swell",
                "active_stems": ["synth"],
                "energy": "low",
            },
        ],
        "duration_sec": 16.0,
    }
    # Reversed extra_attributes key insertion and unsorted segments must render identically.
    payload_b = {
        **payload_a,
        "global": {
            **payload_a["global"],
            "extra_attributes": {"mix_bus": "warm", "era": "1984"},
        },
        "time_varying": list(reversed(payload_a["time_varying"])),
    }

    r1 = render_structured_caption(payload_a, max_tokens=256)
    r2 = render_structured_caption(payload_b, max_tokens=256)
    assert r1.prompt == r2.prompt
    assert r1.content_sha256 == r2.content_sha256
    assert not r1.truncated
    assert r1.warnings == ()
    assert "[0.00s-8.00s | intro" in r1.prompt
    assert r1.prompt.index("0.00s-8.00s") < r1.prompt.index("8.00s-16.00s")

    scap = StructuredCaption.from_dict(payload_a)
    roundtripped = StructuredCaption.from_dict(scap.to_dict())
    assert render_structured_caption(roundtripped, max_tokens=256).prompt == r1.prompt


def test_scaps_hard_token_budget_truncation_stages_and_warnings() -> None:
    scap = StructuredCaption(
        global_spec=GlobalCaptionSpec(
            summary=" energetic funk groove with tight rhythm section ",
            genre=("funk", "soul"),
            instrumentation=("slap bass", "clavinet", "brass", "drums"),
            mood=("upbeat", "groovy"),
            bpm=108.0,
            musical_key="E minor",
            time_signature="4/4",
            production_tags=("dry room", "analog"),
            extra_attributes=(("region", "studio_a"),),
        ),
        time_varying=tuple(
            TimeVaryingSegment(
                start_sec=float(i * 4),
                end_sec=float((i + 1) * 4),
                section_label=f"part_{i}",
                description=f" syncopated horn stabs and bass fills bar {i + 1}",
                active_stems=("bass", "horns", "drums"),
            )
            for i in range(6)
        ),
    )
    full = render_structured_caption(scap, max_tokens=512)
    assert not full.truncated and full.kept_segments == 6

    # Stage 1: Partial segment truncation
    mid_budget = full.token_count - 25
    mid = render_structured_caption(scap, max_tokens=mid_budget)
    assert mid.truncated is True
    assert mid.token_count <= mid_budget
    assert 0 < mid.kept_segments < 6
    assert mid.dropped_segments == 6 - mid.kept_segments
    assert "time_varying_segments_truncated" in mid.warning_codes

    # Stage 2: Global field dropping
    tight = render_structured_caption(scap, max_tokens=14)
    assert tight.truncated is True
    assert tight.token_count <= 14
    assert tight.kept_segments == 0
    assert "global_fields_truncated" in tight.warning_codes
    assert len(tight.dropped_global_fields) >= 1

    # Stage 3: Ultra-tight hard cap (even 3 tokens!) + adversarial custom tokenizer
    tiny = render_structured_caption(scap, max_tokens=3)
    assert tiny.truncated is True
    assert tiny.token_count <= 3
    assert "hard_token_cap_applied" in tiny.warning_codes

    char_tok = lambda text: list(text)  # 1 token per character
    char_capped = render_structured_caption(scap, max_tokens=19, tokenizer_fn=char_tok)
    assert char_capped.truncated is True
    assert len(char_capped.prompt) == char_capped.token_count <= 19


def test_scaps_schema_validation_guards() -> None:
    with pytest.raises(StructuredCaptionError):
        StructuredCaption()  # empty global and no segments
    with pytest.raises(StructuredCaptionError):
        TimeVaryingSegment(start_sec=4.0, end_sec=4.0, description="zero span")
    with pytest.raises(StructuredCaptionError):
        TimeVaryingSegment(start_sec=True, end_sec=4.0, description="bool start")  # type: ignore[arg-type]
    with pytest.raises(StructuredCaptionError):
        GlobalCaptionSpec(bpm=True)  # type: ignore[arg-type]
    with pytest.raises(StructuredCaptionError):
        StructuredCaption(
            global_spec=GlobalCaptionSpec(summary="valid"),
            time_varying=(TimeVaryingSegment(0.0, 12.0, "too long"),),
            duration_sec=10.0,
        )
    with pytest.raises(StructuredCaptionError):
        StructuredCaption(
            global_spec=GlobalCaptionSpec(summary="no overlap"),
            time_varying=(
                TimeVaryingSegment(0.0, 5.0, "a"),
                TimeVaryingSegment(4.0, 8.0, "b"),
            ),
            allow_overlapping_segments=False,
        )
    with pytest.raises(StructuredCaptionError):
        render_structured_caption({"global": {"summary": "ok"}}, max_tokens=True)  # type: ignore[arg-type]


def test_subtractive_backend_capability_check() -> None:
    assert supports_subtractive_audio_conditioning("musicgen_stem") is True
    assert supports_subtractive_audio_conditioning("audiox") is True
    assert supports_subtractive_audio_conditioning("melodyflow") is True
    assert resolve_subtractive_backend_capability("audiox").condition_audio_column == "audio_condition_path"

    # Reject symbolic, pure text-to-music, source-separation, and unknown backends
    for unsupported in ("notagen", "mmt", "lumina_t2music", "demucs", "nonexistent_backend"):
        assert supports_subtractive_audio_conditioning(unsupported) is False
        with pytest.raises(SubtractivePairError):
            resolve_subtractive_backend_capability(unsupported)


def test_subtractive_pairs_offline_builder_energy_and_leakage_guards(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Orthogonal frequency stems so true cross-correlation is ~0
    drums = (0.30 * np.sin(2 * math.pi * 110.0 * t)).astype(np.float32)
    bass = (0.28 * np.sin(2 * math.pi * 233.0 * t)).astype(np.float32)
    silent_guitar = (1e-5 * np.sin(2 * math.pi * 440.0 * t)).astype(np.float32)

    stems_dir = tmp_path / "raw_stems"
    stems_dir.mkdir()
    drums_wav = stems_dir / "drums.wav"
    bass_wav = stems_dir / "bass.wav"
    guitar_wav = stems_dir / "guitar.wav"
    bleed_backing_wav = stems_dir / "bleed_backing.wav"

    sf.write(str(drums_wav), drums, sr, subtype="FLOAT")
    sf.write(str(bass_wav), bass, sr, subtype="FLOAT")
    sf.write(str(guitar_wav), silent_guitar, sr, subtype="FLOAT")
    # Bleed stem containing 60% of drums signal -> must trip stem_leakage guard!
    bleed_backing = (0.25 * np.sin(2 * math.pi * 317.0 * t) + 0.60 * drums).astype(np.float32)
    sf.write(str(bleed_backing_wav), bleed_backing, sr, subtype="FLOAT")

    tracks = [
        SubtractiveTrackInput(
            track_id="clean_track",
            stems={"drums": drums_wav, "bass": bass_wav, "guitar": guitar_wav},
            base_caption="funk trio groove",
            stem_descriptions={"drums": "tight dry acoustic drums", "bass": "round fingerstyle bass"},
        ),
        SubtractiveTrackInput(
            track_id="leaky_track",
            stems={"drums": drums_wav, "backing": bleed_backing_wav},
            target_stems=("drums",),
            base_caption="live room bleed recording",
        ),
    ]

    out_dir = tmp_path / "subtractive_dataset"
    report = build_subtractive_pairs(
        tracks,
        output_dir=out_dir,
        backend="audiox",
        guards=SubtractiveGuardConfig(
            min_stem_rms_db=-40.0,
            min_stem_energy_ratio=0.02,
            max_leakage_correlation=0.20,
        ),
    )

    accepted_ids = {p.pair_id for p in report.pairs}
    assert accepted_ids == {"clean_track__add_drums", "clean_track__add_bass"}

    rejection_reasons = {(r.track_id, r.removed_stem): r.reason_code for r in report.rejections}
    assert rejection_reasons[("clean_track", "guitar")] == "low_stem_energy"
    assert rejection_reasons[("leaky_track", "drums")] == "stem_leakage"

    # Verify linear superposition full_mix == mix_minus_stem + stem and manifest columns
    drums_rec = next(p for p in report.pairs if p.removed_stem == "drums")
    full_audio, _ = sf.read(str(drums_rec.full_mix_path), dtype="float32")
    minus_audio, _ = sf.read(str(drums_rec.mix_minus_stem_path), dtype="float32")
    assert np.allclose(full_audio - minus_audio, drums, atol=1e-5)
    assert "tight dry acoustic drums" in drums_rec.delta_caption

    rows = list(csv.DictReader(report.manifest_csv.open("r", encoding="utf-8")))
    assert len(rows) == 2
    assert "audio_condition_path" in rows[0]
    assert rows[0]["audio_condition_path"] == rows[0]["mix_minus_stem_path"]

    # Strict mode raises immediately on guard violation
    with pytest.raises(SubtractivePairError, match="stem_leakage"):
        build_subtractive_pairs(
            [tracks[1]],
            output_dir=tmp_path / "strict_fail",
            backend="musicgen_stem",
            strict=True,
        )

    prompt, truncated, warnings = render_delta_caption(
        "drums",
        stem_description=" crisp breakbeat drums ",
        structured_caption={"global": {"genre": ["breakbeat"], "bpm": 132}},
        max_tokens=6,
    )
    assert truncated is True and len(warnings) >= 1 and len(prompt) > 0


def test_edge_cases_duplicate_stems_tight_segment_budget_and_short_intervals(
    tmp_path: Path,
) -> None:
    # 1. Duplicate normalized stem keys must fail closed rather than silently overwriting.
    with pytest.raises(SubtractivePairError, match="duplicate normalized stem key"):
        SubtractiveTrackInput(
            track_id="dup_stems",
            stems={
                "Lead Guitar": tmp_path / "a.wav",
                "lead_guitar": tmp_path / "b.wav",
                "bass": tmp_path / "c.wav",
            },
            full_mix=None,
        )

    # 2. Time-varying-only caption under tight max_tokens must truncate rather than emit empty prompt.
    rendered = render_structured_caption(
        {
            "global": {},
            "time_varying": [{"start_sec": 0, "end_sec": 1, "description": "drums and percussion"}],
        },
        max_tokens=5,
    )
    assert rendered.prompt != ""
    assert 1 <= rendered.token_count <= 5
    assert rendered.kept_segments == 1
    assert "hard_token_cap_applied" in rendered.warning_codes

    # 3. Sub-5ms positive intervals must expand display precision instead of collapsing to [0.00s-0.00s].
    short_seg = render_structured_caption(
        {
            "global": {},
            "time_varying": [{"start_sec": 0.0, "end_sec": 0.004, "description": "attack transient"}],
        },
        max_tokens=64,
    )
    assert "[0.000s-0.004s]" in short_seg.prompt


def test_stage1_regressions_antiphase_leakage_headroom_collision_and_truncation(
    tmp_path: Path,
) -> None:
    from arrietty.data.subtractive_pairs import compute_max_lagged_leakage_correlation

    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    sig = (0.35 * np.sin(2 * math.pi * 220.0 * t)).astype(np.float32)

    # 1. Anti-phase stereo bleed ([+s, -s] cancels in mono fold, must still be caught per channel).
    stereo_stem = np.stack([sig, -sig], axis=1)
    stereo_backing = np.stack([0.8 * sig, -0.8 * sig], axis=1)
    corr = compute_max_lagged_leakage_correlation(stereo_stem, stereo_backing, sample_rate_hz=sr)
    assert corr > 0.99

    # 2. Upfront collision precheck fails closed BEFORE creating output_dir/pairs.
    s_dir = tmp_path / "stems"
    s_dir.mkdir()
    a_wav = s_dir / "a.wav"
    b_wav = s_dir / "b.wav"
    sf.write(str(a_wav), sig, sr, subtype="FLOAT")
    sf.write(str(b_wav), (0.30 * np.sin(2 * math.pi * 330.0 * t)).astype(np.float32), sr, subtype="FLOAT")

    dup_out = tmp_path / "collision_out"
    t1 = SubtractiveTrackInput(track_id="same_id", stems={"drums": a_wav, "bass": b_wav})
    with pytest.raises(SubtractivePairError, match="Duplicate track_id"):
        build_subtractive_pairs([t1, t1], output_dir=dup_out, backend="audiox")
    assert not (dup_out / "pairs").exists()

    # 3. Backing peak headroom scaling prevents >1.0 backing clipping when full_mix <= 0.98.
    hi_mix_wav = s_dir / "hi_mix.wav"
    inv_stem_wav = s_dir / "inv_stem.wav"
    base_a = (0.60 * np.sin(2 * math.pi * 110.0 * t)).astype(np.float32)
    # Construct full_mix <= 0.95 while full_mix - stem exceeds 1.15 before uniform scaling.
    stem_hi = (-0.55 * np.sin(2 * math.pi * 110.0 * t)).astype(np.float32)
    mix_hi = (0.65 * np.sin(2 * math.pi * 110.0 * t) + 0.20 * np.sin(2 * math.pi * 330.0 * t)).astype(np.float32)
    sf.write(str(hi_mix_wav), mix_hi, sr, subtype="FLOAT")
    sf.write(str(inv_stem_wav), stem_hi, sr, subtype="FLOAT")
    headroom_report = build_subtractive_pairs(
        [
            SubtractiveTrackInput(
                track_id="headroom_track",
                stems={"lead": inv_stem_wav},
                full_mix=hi_mix_wav,
                target_stems=("lead",),
            )
        ],
        output_dir=tmp_path / "headroom_out",
        backend="audiox",
        guards=SubtractiveGuardConfig(max_leakage_correlation=1.0),
    )
    assert len(headroom_report.pairs) == 1
    backing_saved, _ = sf.read(str(headroom_report.pairs[0].mix_minus_stem_path), dtype="float32")
    full_saved, _ = sf.read(str(headroom_report.pairs[0].full_mix_path), dtype="float32")
    assert float(np.max(np.abs(backing_saved))) <= 0.9801
    assert float(np.max(np.abs(full_saved))) <= 0.9801

    # 4. Exact zero-energy stem is rejected as low_stem_energy.
    zero_wav = s_dir / "zero.wav"
    sf.write(str(zero_wav), np.zeros_like(base_a), sr, subtype="FLOAT")
    zero_rep = build_subtractive_pairs(
        [SubtractiveTrackInput(track_id="zero_trk", stems={"silent": zero_wav, "bass": b_wav})],
        output_dir=tmp_path / "zero_out",
        backend="audiox",
    )
    assert any(r.removed_stem == "silent" and r.reason_code == "low_stem_energy" for r in zero_rep.rejections)

    # 5. Stage 3 hard token cap updates kept_segments when timeline is truncated away.
    capped = render_structured_caption(
        {
            "global": {"summary": "alpha beta gamma delta epsilon zeta"},
            "time_varying": [
                {"start_sec": 0.0, "end_sec": 2.0, "description": "intro pad"},
                {"start_sec": 2.0, "end_sec": 4.0, "description": "main groove"},
            ],
        },
        max_tokens=3,
    )
    assert capped.kept_segments == 0
    assert capped.dropped_segments == 2
    assert "time_varying_segments_truncated" in capped.warning_codes
