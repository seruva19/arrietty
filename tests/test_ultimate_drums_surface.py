from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.config_ultimate_drums import (
    CHECKPOINT_BYTES, CHECKPOINT_FILENAME, CHECKPOINT_SHA256, CHECKPOINT_REVISION,
    MODEL_VARIANT, SOURCE_REVISION, UltimateDrumsConfig, validate_ultimate_drums_config,
)


def _run(tmp_path: Path, mode: str, **options: object) -> SimpleNamespace:
    section = UltimateDrumsConfig.from_dict({
        "source_dir": "vendor/ultimate-drums", "checkpoint_path": CHECKPOINT_FILENAME,
        **options,
    }, base_dir=tmp_path)
    return SimpleNamespace(
        ultimate_drums=section, run_mode=mode,
        trainer=SimpleNamespace(
            model_variant=MODEL_VARIANT, auto_download_checkpoints=False,
            quantization_mode="none", block_swap_count=0, phase_offload_mode="none",
            batch_size=1, gradient_accumulation=1, precision="fp32",
            gradient_checkpointing=False, resume_from=None, num_workers=0,
            max_grad_norm=1.0,
        ),
        dataset=SimpleNamespace(manifest_csv=tmp_path / "train.csv"),
    )


def test_pinned_4l_v4_metadata_and_relative_paths(tmp_path: Path) -> None:
    cfg = _run(tmp_path, "train")
    validate_ultimate_drums_config(cfg)
    assert cfg.ultimate_drums.source_dir == tmp_path / "vendor/ultimate-drums"
    assert CHECKPOINT_FILENAME.endswith("4L_9107_steps_0.5467_loss_0.8231_acc.pth")
    assert len(CHECKPOINT_SHA256) == 64 and CHECKPOINT_BYTES == 238291506
    assert len(SOURCE_REVISION) == len(CHECKPOINT_REVISION) == 40


def test_automatic_checkpoint_provisioning_is_supported(tmp_path: Path) -> None:
    cfg = _run(tmp_path, "train")
    cfg.trainer.auto_download_checkpoints = True
    validate_ultimate_drums_config(cfg)


def test_conditional_midi_required_for_generation(tmp_path: Path) -> None:
    cfg = _run(tmp_path, "generate")
    with pytest.raises(ConfigError, match="condition_midi"):
        validate_ultimate_drums_config(cfg)
    cfg.ultimate_drums.condition_midi = tmp_path / "input.mid"
    validate_ultimate_drums_config(cfg)


@pytest.mark.parametrize("field", ["prompt", "audio_column", "guidance_scale", "unrecognized"])
def test_generic_and_unknown_knobs_fail_loudly(tmp_path: Path, field: str) -> None:
    with pytest.raises(ConfigError, match="generic fields|Unknown"):
        UltimateDrumsConfig.from_dict({field: "value"}, base_dir=tmp_path)


def test_invalid_optimizer_and_sequence_guard(tmp_path: Path) -> None:
    cfg = _run(tmp_path, "train", optimizer="adafactor")
    with pytest.raises(ConfigError, match="adamw"):
        validate_ultimate_drums_config(cfg)
    cfg.ultimate_drums.optimizer = "adamw"
    cfg.ultimate_drums.max_new_tokens = 8193
    with pytest.raises(ConfigError, match="generation length"):
        validate_ultimate_drums_config(cfg)


@pytest.mark.parametrize("field,value", [
    ("phase_offload_mode", "cpu"),
    ("batch_size", 2),
    ("gradient_accumulation", 2),
    ("precision", "bf16"),
    ("num_workers", 1),
])
def test_unsupported_runtime_knobs_fail_closed(tmp_path: Path, field: str, value: object) -> None:
    cfg = _run(tmp_path, "train")
    setattr(cfg.trainer, field, value)
    with pytest.raises(ConfigError):
        validate_ultimate_drums_config(cfg)
