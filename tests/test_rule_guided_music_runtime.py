from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arrietty.config_base import ConfigError
from arrietty.training.rule_guided_music import validate_dataset
from arrietty.training.rule_guided_music_lora import (
    DIFFUSION_SHA256, HF_REVISION, SOURCE_REVISION, VAE_SHA256, validate_source,
)


def test_release_pins_are_complete() -> None:
    assert len(SOURCE_REVISION) == len(HF_REVISION) == 40
    assert len(VAE_SHA256) == len(DIFFUSION_SHA256) == 64


def test_packaged_rule_guided_source_does_not_require_stripped_git_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundled = tmp_path / "arrietty" / "_vendor" / "rule-guided-music"
    for relative in (
        "LICENSE", "UPSTREAM_NOTICE.md", "guided_diffusion/dit.py",
        "guided_diffusion/gaussian_diffusion.py", "guided_diffusion/pr_datasets_all.py",
        "guided_diffusion/script_util.py", "music_rule_guidance/rule_maps.py",
        "taming/models/klvae_pedal.py", "taming-transformers/configs/pr/kl/f8-all-onset.yaml",
    ):
        path = bundled / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("reviewed fixture", encoding="utf-8")
    monkeypatch.setattr(
        "arrietty.training.rule_guided_music_lora.bundled_vendor_source",
        lambda backend: bundled,
    )
    monkeypatch.setattr(
        "arrietty.training.rule_guided_music_lora.subprocess.run",
        lambda *_args, **_kwargs: pytest.fail("packaged source must not require .git"),
    )

    validate_source(bundled)


def test_exact_external_rule_guided_checkout_does_not_require_package_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "rule-guided-music"
    for relative in (
        "LICENSE", "guided_diffusion/dit.py", "guided_diffusion/gaussian_diffusion.py",
        "guided_diffusion/pr_datasets_all.py", "guided_diffusion/script_util.py",
        "music_rule_guidance/rule_maps.py", "taming/models/klvae_pedal.py",
        "taming-transformers/configs/pr/kl/f8-all-onset.yaml",
    ):
        path = checkout / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("upstream fixture", encoding="utf-8")
    monkeypatch.setattr(
        "arrietty.training.rule_guided_music_lora.bundled_vendor_source",
        lambda backend: None,
    )
    monkeypatch.setattr(
        "arrietty.training.rule_guided_music_lora.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=f"{SOURCE_REVISION}\n"),
    )

    validate_source(checkout)


def test_piano_roll_csv_contract(tmp_path: Path) -> None:
    roll = tmp_path / "roll.npy"
    np.save(roll, np.zeros((3, 128, 2800), dtype=np.uint8))
    manifest = tmp_path / "train.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["midi_filename", "classes"])
        writer.writeheader()
        writer.writerow({"midi_filename": str(roll), "classes": "1"})
    assert validate_dataset(manifest) == 1
    invalid = np.zeros((3, 128, 2800), dtype=np.uint8)
    invalid[0, 60, 0] = 255
    np.save(roll, invalid)
    with pytest.raises(ConfigError, match="uint8 values in 0..127"):
        validate_dataset(manifest)
    np.save(roll, np.zeros((3, 128, 2800), dtype=np.uint8))
    np.save(roll, np.zeros((3, 128, 2560), dtype=np.uint8))
    with pytest.raises(ConfigError, match="2689"):
        validate_dataset(manifest)
    np.save(roll, np.zeros((3, 128, 2800), dtype=np.uint8))
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["midi_filename", "classes"])
        writer.writeheader()
        writer.writerow({"midi_filename": str(roll), "classes": "3"})
    with pytest.raises(ConfigError, match="class must be"):
        validate_dataset(manifest)
