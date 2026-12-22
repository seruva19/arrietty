from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.training.runtime_execute import _candidate_output


def _generate_payload(tmp_path: Path, candidates: int) -> dict:
    return {
        "project_name": "candidate-test",
        "output_dir": str(tmp_path / "output"),
        "run_mode": "generate",
        "trainer": {
            "backend": "diffrhythm2",
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "vendor_repo": str(tmp_path / "vendor"),
            "model_variant": "diffrhythm2",
        },
        "eval": {"adapter_path": str(tmp_path / "adapter"), "candidate_count": candidates},
    }


def test_candidate_output_preserves_file_extension(tmp_path: Path) -> None:
    assert _candidate_output(tmp_path / "sample.wav", tmp_path, 2) == tmp_path / "sample-candidate-02.wav"


def test_candidate_output_uses_numbered_subdirectory(tmp_path: Path) -> None:
    assert _candidate_output(tmp_path / "samples", tmp_path, 3) == tmp_path / "samples" / "candidate-03"


@pytest.mark.parametrize("count", [0, 17])
def test_candidate_count_is_bounded(tmp_path: Path, count: int) -> None:
    with pytest.raises(ConfigError, match="candidate_count"):
        RunConfig.from_dict(_generate_payload(tmp_path, count))
