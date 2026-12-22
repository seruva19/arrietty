from pathlib import Path

import pytest

from arrietty.heartlib_assets import heartmula_model_directory

from arrietty.training.heartlib_generate import _audio_output_path


@pytest.mark.parametrize("variant,name", [
    ("heartmula_3b", "HeartMuLa-oss-3B-happy-new-year"),
    ("heartmula_rl_3b", "HeartMuLa-RL-oss-3B-20260123"),
])
def test_heartlib_selects_exact_release_directory(tmp_path: Path, variant: str, name: str) -> None:
    (tmp_path / "HeartMuLa-oss-unrelated").mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        heartmula_model_directory(tmp_path, variant)
    expected = tmp_path / name
    expected.mkdir()
    assert heartmula_model_directory(tmp_path, variant) == expected


def test_heartlib_rejects_unknown_model_variant(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        heartmula_model_directory(tmp_path, "unknown")


def test_heartlib_generation_respects_configured_wave_filename(tmp_path: Path) -> None:
    configured = tmp_path / "fresh.wav"

    assert _audio_output_path(configured, tmp_path / "run") == configured


def test_heartlib_generation_uses_generated_filename_for_directory(tmp_path: Path) -> None:
    configured = tmp_path / "audio"

    assert _audio_output_path(configured, tmp_path / "run") == configured / "generated.wav"


def test_heartlib_generation_defaults_to_run_eval_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"

    assert _audio_output_path(None, run_dir) == run_dir / "eval" / "generated.wav"
