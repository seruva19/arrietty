"""Tests for the Riffusion backend.

The interesting risk here is not that something errors - it is that a spectrogram
computed with the wrong geometry trains cleanly and decodes to noise. So most of these
pin the conversion contract rather than the plumbing.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from arrietty.config import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_riffusion import RiffusionConfig, validate_riffusion_config
from arrietty.model_backends import riffusion as backend
from arrietty.training.riffusion_spectrogram import (
    image_from_spectrogram,
    spectrogram_from_image,
)

ROOT = Path(__file__).resolve().parent.parent


# --- the derived geometry ---


def test_released_geometry_matches_the_upstream_params() -> None:
    section = RiffusionConfig()
    assert section.n_fft == 17640          # 400 ms at 44.1 kHz
    assert section.win_length == 4410      # 100 ms
    assert section.hop_length == 441       # 10 ms
    assert section.clip_seconds == pytest.approx(5.12)


def test_image_width_sets_the_clip_length() -> None:
    assert RiffusionConfig(image_width=1024).clip_seconds == pytest.approx(10.24)
    assert RiffusionConfig(image_width=256).clip_seconds == pytest.approx(2.56)


# --- the image codec ---


def _amplitudes(frequencies: int = 64, frames: int = 32, channels: int = 1) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((channels, frequencies, frames)).astype(np.float32) * 1e6


def test_image_round_trip_preserves_the_shape_of_the_spectrogram() -> None:
    amplitudes = _amplitudes()
    image = image_from_spectrogram(amplitudes, power=0.25)
    assert image.dtype == np.uint8 and image.shape == (64, 32)

    recovered = spectrogram_from_image(image, power=0.25, max_value=30e6)
    # The decoder cannot know the original peak, so it is right up to a gain.
    scale = float(amplitudes.max()) / 30e6
    assert np.allclose(recovered * scale, amplitudes, rtol=0.05, atol=amplitudes.max() * 0.02)


def test_the_image_is_flipped_so_low_frequencies_sit_at_the_bottom() -> None:
    amplitudes = np.zeros((1, 8, 4), dtype=np.float32)
    amplitudes[0, 0, :] = 1e6  # the lowest mel bin is the loud one
    image = image_from_spectrogram(amplitudes, power=0.25)
    # Loud is dark after the inversion, and the flip puts bin 0 on the last row.
    assert image[-1].max() == 0
    assert image[0].min() == 255


def test_loud_is_dark() -> None:
    amplitudes = np.array([[[1e6, 1.0]]], dtype=np.float32)
    image = image_from_spectrogram(amplitudes, power=0.25)
    assert image[0, 0] < image[0, 1]


def test_stereo_uses_the_green_and_blue_channels() -> None:
    amplitudes = _amplitudes(channels=2)
    image = image_from_spectrogram(amplitudes, power=0.25)
    assert image.shape == (64, 32, 3)
    # Upstream stacks zeros into red *after* the inversion, so the unused channel is
    # 0 rather than 255. It is never read back, which is why it can be either.
    assert (image[:, :, 0] == 0).all()
    recovered = spectrogram_from_image(image, power=0.25, stereo=True, max_value=30e6)
    assert recovered.shape == amplitudes.shape


def test_the_frame_axis_is_forced_to_the_image_width() -> None:
    """A clip of exactly the nominal duration yields one frame too many.

    `center=True` emits floor(samples / hop) + 1 frames, so 5.12 s at a 441-sample hop
    is 513 columns, not 512. Left to the caller, that surfaces as a VAE shape error
    that says nothing about its cause.
    """
    import torch

    from arrietty.training.riffusion_spectrogram import SpectrogramCodec

    section = RiffusionConfig(num_frequencies=64, image_width=16, sample_rate=8000,
                              padded_duration_ms=64, window_duration_ms=32, step_size_ms=8,
                              max_frequency=3000)
    codec = SpectrogramCodec(section, device="cpu")
    samples = int(section.hop_length * section.image_width)  # one frame too many
    for length in (samples, samples // 2, samples * 2):
        image = codec.image_from_audio(torch.zeros(1, length))
        assert image.shape == (64, 16), f"{length} samples produced {image.shape}"


def test_more_than_two_channels_is_refused() -> None:
    with pytest.raises(ValueError, match="mono or stereo"):
        image_from_spectrogram(_amplitudes(channels=3))


# --- validation ---


def _config(**overrides):
    config = load_run_config(ROOT / "configs" / "riffusion" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.riffusion, key, value)
    return config


def test_the_example_config_validates() -> None:
    validate_riffusion_config(_config())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_frequencies": 500}, "multiple of 8"),
        ({"image_width": 100}, "multiple of 8"),
        ({"max_frequency": 30000}, "Nyquist"),
        ({"min_frequency": 12000}, "min_frequency < max_frequency"),
        ({"window_duration_ms": 800}, "cannot exceed padded_duration_ms"),
        ({"power_for_image": 0.0}, "power_for_image"),
        ({"guidance_scale": 0.5}, "classifier-free guidance"),
        ({"num_griffin_lim_iters": 0}, "num_griffin_lim_iters"),
    ],
)
def test_invalid_geometry_is_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_riffusion_config(_config(**overrides))


def test_the_image_must_survive_the_vae_downsampling() -> None:
    """512 is a multiple of 8; the error says why, not merely that it is wrong."""
    with pytest.raises(ConfigError, match="8x-downsampling VAE"):
        validate_riffusion_config(_config(image_width=513))


# --- the backend module ---


def test_lora_targets_are_the_stable_diffusion_attention_projections() -> None:
    assert backend.ADAPTER_TARGETS == "to_q,to_k,to_v,to_out.0"
    assert "q_proj" not in backend.ADAPTER_TARGETS, "that is the transformers naming, not diffusers"


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "OpenRAIL" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("riffusion", "READINESS") is backend.READINESS


def test_the_node_surface_describes_a_spectrogram_model() -> None:
    """The node surface exposes spectrogram and diffusion controls."""
    definitions = backend.build_node_definitions(ROOT, {"riffusion_checkpoints": "checkpoints"})
    assert "riffusion_spectrogram" in definitions
    fields = {field["key"] for field in definitions["riffusion_spectrogram"]["fields"]}
    assert {"step_size_ms", "num_frequencies", "image_width", "max_frequency"} <= fields

    sampling = {field["key"] for field in definitions["riffusion_sampling"]["fields"]}
    assert {"num_inference_steps", "guidance_scale"} <= sampling
    assert "top_p" not in sampling, "Riffusion is a diffusion model, not a token sampler"

    renderer = {field["key"] for field in definitions["riffusion_renderer"]["fields"]}
    assert "num_griffin_lim_iters" in renderer
    assert "soundfont_path" not in renderer, "there is no MIDI here to synthesise"


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/riffusion.py",
        "src/arrietty/configs/riffusion.py",
        "src/arrietty/assets/riffusion.py",
        "src/arrietty/training/riffusion.py",
        "src/arrietty/training/riffusion_data.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.riffusion_assets import REPOS

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40, "a moving branch makes a run unreproducible"


# --- the dataset ---


def test_the_dataset_reports_a_missing_audio_column(tmp_path: Path) -> None:
    from arrietty.training.riffusion_data import RiffusionManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["wrong_column", "caption"])
        writer.writeheader()
        writer.writerow({"wrong_column": "a.wav", "caption": "x"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="no 'audio_path' column"):
        RiffusionManifestDataset(config, tokenizer=None)
