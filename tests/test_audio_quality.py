import json
import math
import wave
from pathlib import Path

import pytest

from arrietty import audio_quality


def _write_pcm_wav(path: Path, *, width: int, samples: list[int], channels: int = 2) -> None:
    if width == 1:
        payload = bytes(sample + 128 for sample in samples)
    else:
        payload = b"".join(
            sample.to_bytes(width, byteorder="little", signed=True) for sample in samples
        )
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(16000)
        handle.writeframes(payload)


def _write_float_wav(path: Path, samples: list[float]) -> None:
    np = pytest.importorskip("numpy")
    soundfile = pytest.importorskip("soundfile")
    soundfile.write(
        path,
        np.asarray(samples, dtype=np.float32),
        16000,
        format="WAV",
        subtype="FLOAT",
    )


def test_audio_paths_accept_valid_mix_with_silent_intermediate(monkeypatch, tmp_path: Path) -> None:
    mix = tmp_path / "mix.mp3"
    stem = tmp_path / "vocal-stem.mp3"
    mix.touch()
    stem.touch()

    monkeypatch.setattr(
        audio_quality,
        "inspect_audio",
        lambda path, **_: {
            "path": str(path),
            "ok": Path(path).name == "mix.mp3",
            "issues": [] if Path(path).name == "mix.mp3" else ["audio is silent"],
        },
    )

    report = audio_quality.inspect_audio_paths([tmp_path])

    assert report["ok"] is True
    assert len(report["audio"]) == 2


def test_audio_paths_reject_when_no_valid_audio_exists(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "silent.mp3").touch()
    monkeypatch.setattr(
        audio_quality,
        "inspect_audio",
        lambda path, **_: {"path": str(path), "ok": False, "issues": ["audio is silent"]},
    )

    assert audio_quality.inspect_audio_paths([tmp_path])["ok"] is False


def test_audio_paths_forward_quality_gate_thresholds(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "sample.wav").touch()
    received: dict[str, float] = {}

    def inspect(path, **thresholds):
        del path
        received.update(thresholds)
        return {"ok": True, "issues": []}

    monkeypatch.setattr(audio_quality, "inspect_audio", inspect)
    report = audio_quality.inspect_audio_paths(
        [tmp_path],
        minimum_seconds=1.5,
        minimum_rms=0.02,
        maximum_peak=0.95,
    )

    assert report["ok"] is True
    assert received == {"minimum_seconds": 1.5, "minimum_rms": 0.02, "maximum_peak": 0.95}


@pytest.mark.parametrize(
    ("width", "samples", "expected_rms"),
    [
        (1, [-128, 127, 0, 64], 0.747402),
        (2, [-32768, 32767, 0, 16384], 0.749990),
        (3, [-8388608, 8388607, 0, 4194304], 0.750000),
        (4, [-2147483648, 2147483647, 0, 1073741824], 0.750000),
    ],
)
def test_inspect_audio_decodes_integer_pcm_widths(
    tmp_path: Path, width: int, samples: list[int], expected_rms: float
) -> None:
    path = tmp_path / f"pcm-{width * 8}.wav"
    _write_pcm_wav(path, width=width, samples=samples)

    report = audio_quality.inspect_audio(path, minimum_seconds=0)

    assert report["ok"] is True
    assert report["channels"] == 2
    assert report["peak"] == 1.0
    assert report["rms"] == pytest.approx(expected_rms, abs=1e-6)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_inspect_audio_reports_integer_pcm_silence(
    tmp_path: Path, width: int
) -> None:
    path = tmp_path / f"silence-{width * 8}.wav"
    _write_pcm_wav(path, width=width, samples=[0, 0, 0, 0])

    report = audio_quality.inspect_audio(path, minimum_seconds=0)

    assert report["ok"] is False
    assert report["peak"] == 0.0
    assert report["rms"] == 0.0
    assert report["issues"] == ["audio is silent"]


@pytest.mark.parametrize(
    "samples",
    [
        [float("nan")],
        [float("inf")],
        [-float("inf")],
        [0.25, float("nan"), float("inf"), -float("inf")],
    ],
)
def test_inspect_audio_rejects_non_finite_float_wav(
    tmp_path: Path, samples: list[float]
) -> None:
    path = tmp_path / "non-finite.wav"
    _write_float_wav(path, samples)

    report = audio_quality.inspect_audio(path, minimum_seconds=0)

    assert report["ok"] is False
    assert "audio contains non-finite samples" in report["issues"]
    assert report["peak"] is None
    assert report["rms"] is None
    json.dumps(report, allow_nan=False)


def test_inspect_audio_preserves_finite_float_wav_metrics(tmp_path: Path) -> None:
    path = tmp_path / "finite-float.wav"
    _write_float_wav(path, [0.25, -0.5])

    report = audio_quality.inspect_audio(path, minimum_seconds=0)

    assert report["ok"] is True
    assert report["peak"] == 0.5
    assert report["rms"] == pytest.approx(0.395285, abs=1e-6)
    json.dumps(report, allow_nan=False)


def test_inspect_audio_computes_large_float_wav_metrics_in_float64(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    maximum = float(np.finfo(np.float32).max)
    path = tmp_path / "large-finite-float.wav"
    _write_float_wav(path, [maximum, -maximum])

    report = audio_quality.inspect_audio(path, minimum_seconds=0)

    assert report["ok"] is False
    assert report["issues"] == ["audio exceeds normalized range"]
    assert report["peak"] == maximum
    assert math.isfinite(report["rms"])
    assert report["rms"] == pytest.approx(maximum, rel=1e-15)
    json.dumps(report, allow_nan=False)


def test_inspect_audio_paths_keep_any_valid_file_semantics(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.wav"
    valid = tmp_path / "valid.wav"
    _write_float_wav(invalid, [float("nan")])
    _write_float_wav(valid, [0.25, -0.5])

    report = audio_quality.inspect_audio_paths([tmp_path], minimum_seconds=0)
    by_name = {Path(item["path"]).name: item for item in report["audio"]}

    assert report["ok"] is True
    assert by_name["invalid.wav"]["ok"] is False
    assert by_name["invalid.wav"]["peak"] is None
    assert by_name["valid.wav"]["ok"] is True
    assert by_name["valid.wav"]["rms"] > 0
    json.dumps(report, allow_nan=False)


def test_inspect_audio_verifiable_mir_and_vocal_per_gates(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    soundfile = pytest.importorskip("soundfile")

    sr = 24000
    t = np.arange(sr, dtype=np.float64) / sr
    clean_l = (0.20 * np.sin(2 * math.pi * 220.0 * t)).astype(np.float32)
    clean_r = (0.20 * np.sin(2 * math.pi * 277.18 * t)).astype(np.float32)
    clean_wav = tmp_path / "clean_stereo.wav"
    soundfile.write(str(clean_wav), np.stack([clean_l, clean_r], axis=1), sr, subtype="FLOAT")

    ok_report = audio_quality.inspect_audio(
        clean_wav,
        verifiable_mir_enabled=True,
        max_true_peak_dbtp=-1.0,
        min_phase_corr=-0.2,
        target_lufs=-14.0,
        max_vocal_per=0.25,
        vocal_per_provenance="asr_transcript",
        lyrics="shine bright",
        vocal_transcript="shine bright",
    )
    assert ok_report["ok"] is True
    assert ok_report["verifiable_mir"]["deterministic_signal"]["tier"] == "deterministic_dsp"
    assert ok_report["vocal_per"]["per"] == 0.0

    # Anti-phase + bad transcript trips both stereo phase correlation and vocal PER gates.
    antiphase_wav = tmp_path / "antiphase.wav"
    soundfile.write(str(antiphase_wav), np.stack([clean_l, -clean_l], axis=1), sr, subtype="FLOAT")
    bad_report = audio_quality.inspect_audio_paths(
        [antiphase_wav],
        verifiable_mir_enabled=True,
        max_true_peak_dbtp=-1.0,
        min_phase_corr=0.0,
        max_vocal_per=0.10,
        vocal_per_provenance="asr_transcript",
        lyrics="shine bright tonight",
        vocal_transcript="completely wrong words",
    )
    assert bad_report["ok"] is False
    issues = bad_report["audio"][0]["issues"]
    assert any("stereo phase correlation" in msg for msg in issues)
    assert any("vocal PER" in msg for msg in issues)
