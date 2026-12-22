"""Sequence-length contracts for SonicMaster's vendored rotary positions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _runtime():
    pytest.importorskip("torch")
    vendor = Path(__file__).resolve().parents[1] / "vendor" / "SonicMaster"
    spec = importlib.util.spec_from_file_location("sonicmaster_rotary_test_model", vendor / "model.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(vendor))
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        pytest.skip(f"SonicMaster runtime dependency unavailable: {exc}")
    finally:
        sys.path.remove(str(vendor))
    return module


class _TransformerSpy:
    def __init__(self, torch):
        self.device = torch.device("cpu")
        self.calls = []

    def __call__(self, *, hidden_states, img_ids, txt_ids, **_kwargs):
        assert img_ids.shape[:2] == hidden_states.shape[:2]
        assert txt_ids.shape[0] == hidden_states.shape[0]
        self.calls.append((tuple(hidden_states.shape), tuple(img_ids.shape)))
        return (self._torch.zeros_like(hidden_states),)

    @property
    def _torch(self):
        import torch

        return torch


def _model_double(runtime, torch, *, training=False):
    transformer = _TransformerSpy(torch)
    observed = {}

    def encode_text(prompt):
        batch = len(prompt)
        return torch.zeros(batch, 2, 4), torch.ones(batch, 2, dtype=torch.bool)

    def encode_text_cfg(prompt, num_samples_per_prompt=1):
        batch = 2 * num_samples_per_prompt
        return torch.zeros(batch, 2, 4), torch.ones(batch, 2, dtype=torch.bool)

    def audio_cond(value):
        observed.setdefault("conditioning_frames", []).append(value.shape[-1])
        return torch.zeros(value.shape[0], 2)

    fake = SimpleNamespace(
        audio_seq_len=645,
        transformer=transformer,
        training=training,
        uncondition=False,
        encode_text=encode_text,
        encode_text_classifier_free=encode_text_cfg,
        encode_duration=lambda duration: torch.zeros(duration.shape[0], 1, 4),
        fc_text=lambda value: torch.zeros(value.shape[0], 2),
        audio_cond=audio_cond,
        fc_text_audio=lambda value: torch.zeros(value.shape[0], 4),
    )
    return fake, transformer, observed


@pytest.mark.parametrize("frames", (43, 645), ids=("short", "released-default"))
def test_training_rotary_ids_follow_actual_encoded_frames(frames: int) -> None:
    runtime = _runtime()
    torch = runtime.torch
    fake, transformer, observed = _model_double(runtime, torch)
    clean = torch.zeros(1, frames, 64)
    degraded = torch.zeros_like(clean)

    loss, *_ = runtime.TangoFlux.forward(fake, clean, degraded, ["prompt"], torch.tensor([2]))

    assert loss.isfinite()
    assert transformer.calls == [((1, frames, 64), (1, frames, 3))]
    assert observed["conditioning_frames"] == [min(frames, 645 // 3)]
    assert fake.audio_seq_len == 645


@pytest.mark.parametrize("frames", (43, 645), ids=("short", "released-default"))
@pytest.mark.parametrize(
    ("solver", "guidance_scale"),
    (("Euler", 1.0), ("rk4", 3.0)),
    ids=("euler-no-cfg", "rk4-cfg"),
)
def test_inference_rotary_ids_follow_actual_encoded_frames(
    frames: int, solver: str, guidance_scale: float
) -> None:
    runtime = _runtime()
    torch = runtime.torch
    fake, transformer, observed = _model_double(runtime, torch)
    latents = torch.zeros(1, frames, 64)

    result = runtime.TangoFlux.inference_flow(
        fake,
        latents,
        "prompt",
        audiocond_latents=latents,
        num_inference_steps=1,
        guidance_scale=guidance_scale,
        duration=2,
        disable_progress=True,
        solver=solver,
    )

    assert result.shape == latents.shape
    assert transformer.calls
    assert all(hidden[1] == ids[1] == frames for hidden, ids in transformer.calls)
    assert observed["conditioning_frames"] == [min(frames, 645 // 3)]


def test_audio_latent_pairs_must_be_equal_and_nonempty() -> None:
    runtime = _runtime()
    torch = runtime.torch

    with pytest.raises(ValueError, match="nonempty"):
        runtime._actual_audio_sequence_length(torch.zeros(1, 0, 64))
    with pytest.raises(ValueError, match="identical shapes"):
        runtime._actual_audio_sequence_length(torch.zeros(1, 43, 64), torch.zeros(1, 42, 64))

