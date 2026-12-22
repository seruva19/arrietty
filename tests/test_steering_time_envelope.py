"""Acceptance tests for MusicRFM time_envelope steering and DAW AI section stitching."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.daw_ai_actions import (
    build_time_envelope_for_region,
    execute_daw_ai_action,
    plan_section_segments,
    stitch_section_audio,
)
from arrietty.daw_project import DawAutomationLane, DawClip, DawMarkerSpec, DawProjectDocument, DawTake, DawTrack
from arrietty.training.activation_steering import (
    STEERING_SCHEMA_VERSION,
    SteeringArtifactMetadata,
    SteeringHookSession,
    SteeringSlot,
    SteeringTimeMap,
    SteeringVectorBundle,
)


class _TinyDiT(nn.Module):
    def __init__(self, dim: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(n_layers)])
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


def _make_bundle(dim: int = 16, vec: torch.Tensor | None = None, backend_id: str = "acestep") -> SteeringVectorBundle:
    if vec is None:
        v = torch.zeros(dim, dtype=torch.float32)
        v[0] = 1.0
    else:
        v = vec.to(torch.float32)
    meta = SteeringArtifactMetadata(
        backend_id=backend_id,
        method="rfm_agop",
        concept_name="energy",
        layers=(0,),
        layer_importance={"0": 1.0},
        hidden_dims={"0": dim},
        schema_version=STEERING_SCHEMA_VERSION,
    )
    return SteeringVectorBundle(vectors={0: v}, rms_scales={0: 0.25}, metadata=meta)


def test_steering_slot_time_envelope_validation_and_legacy_bitwise_parity(tmp_path: Path) -> None:
    from arrietty.training.activation_steering import save_steering_bundle

    bundle = _make_bundle()
    vec_path = tmp_path / "energy.safetensors"
    save_steering_bundle(bundle, vec_path, project_root=tmp_path)

    # Decreasing timestamps MUST raise ConfigError
    with pytest.raises((ConfigError, TypeError)):
        SteeringSlot(vector_path=vec_path, scale=1.0, time_envelope=((0.8, 1.0), (0.2, 0.5)))

    # Constant envelope ((0.0, 1.0),) MUST be bitwise identical to legacy time_envelope=None
    model = _TinyDiT()
    x = torch.zeros(2, 8, 16, dtype=torch.float32)

    slot_legacy = SteeringSlot(vector_path=vec_path, scale=1.0)
    slot_const_env = SteeringSlot(vector_path=vec_path, scale=1.0, time_envelope=((0.0, 1.0),))
    assert getattr(slot_const_env, "time_envelope", None) == ((0.0, 1.0),)

    with SteeringHookSession(model, [slot_legacy], backend_id="acestep", project_root=tmp_path):
        out_legacy = model(x)
    with SteeringHookSession(model, [slot_const_env], backend_id="acestep", project_root=tmp_path):
        out_env = model(x)

    assert torch.equal(out_legacy, out_env)


def test_steering_time_envelope_btd_bdt_slice_and_ar_time_map() -> None:
    from arrietty.training import activation_steering as mod

    assert hasattr(mod, "SteeringTimeMap"), "SteeringTimeMap contract missing"
    SteeringTimeMap = mod.SteeringTimeMap

    model = _TinyDiT(dim=16)
    bundle = _make_bundle(dim=16)
    env = ((0.0, 0.0), (0.5, 1.0), (1.0, 0.0))

    # 1. Standard BTD (B, T, D): endpoints ~0, midpoint peak
    x_btd = torch.zeros(1, 5, 16)
    with SteeringHookSession(model, [(bundle, 1.0, env)], backend_id="acestep"):
        y = model(x_btd)
    assert abs(float(y[0, 0, 0])) < 1e-6
    assert float(y[0, 2, 0]) > 0.5
    assert abs(float(y[0, 4, 0])) < 1e-6

    # 2. Padded / prefix token_slice leaves tokens outside slice untouched
    x_pad = torch.zeros(1, 8, 16)
    with SteeringHookSession(model, [(bundle, 1.0, ((0.0, 1.0), (1.0, 1.0)))], backend_id="acestep") as sess:
        sess.set_time_map(SteeringTimeMap(token_slice=slice(2, 6)))
        y_pad = model(x_pad)
    assert torch.all(y_pad[:, :2, :] == 0)
    assert torch.all(y_pad[:, 6:, :] == 0)
    assert float(y_pad[0, 3, 0]) > 0.5

    # 3. Channel-first BDT (B, D, T)
    x_bdt = torch.zeros(1, 16, 5)
    with SteeringHookSession(model, [(bundle, 1.0, env)], backend_id="acestep") as sess:
        sess.set_time_map(SteeringTimeMap(layout="bdt"))
        y_bdt = model(x_bdt)
    assert abs(float(y_bdt[0, 0, 0])) < 1e-6
    assert float(y_bdt[0, 0, 2]) > 0.5

    # 4. AR T=1 without ar_token_pos on non-constant envelope fails closed by default
    x_ar = torch.zeros(1, 1, 16)
    with SteeringHookSession(model, [(bundle, 1.0, env)], backend_id="acestep") as sess:
        with pytest.raises(ConfigError):
            model(x_ar)
        sess.set_time_map(SteeringTimeMap(ar_token_pos=2, ar_total_tokens=5))
        y_ar = model(x_ar)
    assert float(y_ar[0, 0, 0]) > 0.5


def test_section_stitching_preserves_exact_duration_and_repaint_take_alignment(tmp_path: Path) -> None:
    sr = 48000
    lane = DawAutomationLane(
        id="lane_rfm",
        param_id="rfm_steering:energy",
        points=((0.0, 0.0), (15.0, 1.5), (30.0, 0.0)),
    )
    env = build_time_envelope_for_region(lane, 0.0, 30.0)
    assert env[0] == (0.0, 0.0)
    assert env[-1] == (1.0, 0.0)

    markers = (
        DawMarkerSpec(id="m1", name="Verse", time_sec=0.0, prompt="warm verse", lora="lora_a"),
        DawMarkerSpec(id="m2", name="Chorus", time_sec=10.0, prompt="big chorus", lora="lora_b"),
        DawMarkerSpec(id="m3", name="Outro", time_sec=20.0, prompt="soft outro", lora="lora_a"),
    )
    segments = plan_section_segments(markers, 0.0, 30.0, default_prompt="base", default_lora=None, crossfade_sec=0.15)
    assert len(segments) == 3

    # Three 10s sections stitched with context handles MUST equal exact 30.000s (1_440_000 frames), NOT 29.7s!
    rendered = [
        np.full((int(round((seg.render_end_sec - seg.render_start_sec) * sr)), 2), 0.25 * (idx + 1), dtype=np.float32)
        for idx, seg in enumerate(segments)
    ]
    stitched = stitch_section_audio(rendered, sample_rate_hz=sr, expected_frames=30 * sr, crossfade_sec=0.15)
    assert stitched.shape == (30 * sr, 2)

    # Repaint preserves audio outside [region_start, region_end] and appends new take without deleting original
    src_path = tmp_path / "projects" / "ai1" / "takes" / "orig.wav"
    src_path.parent.mkdir(parents=True, exist_ok=True)
    orig_audio = np.full((2 * sr, 2), 0.1, dtype=np.float32)
    sf.write(str(src_path), orig_audio, sr, subtype="PCM_24")

    doc = DawProjectDocument(
        slug="ai1",
        title="AI 1",
        sample_rate_hz=sr,
        tracks=(
            DawTrack(
                id="trk_1",
                name="Lead",
                kind="audio",
                clips=(
                    DawClip(
                        id="clip_1",
                        name="Clip",
                        kind="audio",
                        start_sec=0.0,
                        offset_sec=0.0,
                        duration_sec=2.0,
                        active_take_id="t0",
                        takes=(DawTake(id="t0", label="Orig", kind="audio", audio_path="takes/orig.wav"),),
                    ),
                ),
                automation_lanes=(lane,),
            ),
        ),
    )

    def _fake_synth(seg, sr_hz):
        n = int(round((seg.render_end_sec - seg.render_start_sec) * sr_hz))
        return np.full((n, 2), 0.5, dtype=np.float32)

    result = execute_daw_ai_action(
        doc,
        project_root=tmp_path,
        track_id="trk_1",
        clip_id="clip_1",
        action="repaint",
        start_sec=0.5,
        end_sec=1.5,
        backend_id="acestep",
        prompt="brighter chorus",
        synth_fn=_fake_synth,
    )
    updated_clip = result.document.tracks[0].clips[0]
    assert len(updated_clip.takes) == 2
    assert updated_clip.active_take_id != "t0"
    new_audio, _ = sf.read(str(tmp_path / "projects" / "ai1" / updated_clip.takes[-1].audio_path), dtype="float32")
    assert new_audio.shape == orig_audio.shape
    # Outside region (< 0.4s) remains verbatim original (~0.1); inside center (~1.0s) is new (~0.5)
    assert float(np.mean(new_audio[: sr // 5])) == pytest.approx(0.1, abs=1e-3)
    assert float(np.mean(new_audio[int(0.8 * sr) : int(1.2 * sr)])) == pytest.approx(0.5, abs=1e-3)


def test_zero_envelope_slot_excluded_before_orthogonalization() -> None:
    model = _TinyDiT(dim=4)
    v = torch.tensor([1.0, 0.0, 0.0, 0.0])
    b_zero = _make_bundle(dim=4, vec=v)
    b_active = _make_bundle(dim=4, vec=v)
    x = torch.zeros(1, 4, 4)

    with SteeringHookSession(
        model,
        [
            (b_zero, 1.0, ((0.0, 0.0), (1.0, 0.0))),
            (b_active, 1.0),
        ],
        backend_id="acestep",
        orthogonalize=True,
    ):
        y = model(x)
    assert torch.all(y[0, :, 0] > 0.1)


def test_token_slice_zero_step_raises_config_error() -> None:
    model = _TinyDiT(dim=4)
    bundle = _make_bundle(dim=4, vec=torch.tensor([1.0, 0.0, 0.0, 0.0]))
    x = torch.zeros(1, 4, 4)

    with SteeringHookSession(
        model,
        [(bundle, 1.0, ((0.0, 0.0), (1.0, 1.0)))],
        backend_id="acestep",
    ) as session:
        session.set_time_map(SteeringTimeMap(token_slice=slice(0, 2, 0)))
        with pytest.raises(ConfigError, match="step must be 1"):
            model(x)


def test_dit_single_token_slice_does_not_trigger_ar_decode_error() -> None:
    model = _TinyDiT(dim=4)
    bundle = _make_bundle(dim=4, vec=torch.tensor([1.0, 0.0, 0.0, 0.0]))
    x = torch.zeros(1, 10, 4)

    with SteeringHookSession(
        model,
        [(bundle, 1.0, ((0.0, 0.0), (1.0, 1.0)))],
        backend_id="acestep",
        strict_time_map=True,
    ) as session:
        session.set_time_map(SteeringTimeMap(token_slice=slice(5, 6), u_start=0.4, u_end=0.4))
        y = model(x)
        assert session.time_map_degraded is False
    assert float(y[0, 5, 0]) > 0.05
    assert float(y[0, 4, 0]) == pytest.approx(0.0, abs=1e-6)


def test_1d_hidden_preserves_rank_with_dynamic_envelope() -> None:
    model = _TinyDiT(dim=4)
    bundle = _make_bundle(dim=4, vec=torch.tensor([1.0, 0.0, 0.0, 0.0]))
    x = torch.zeros(4)

    with SteeringHookSession(
        model,
        [(bundle, 1.0, ((0.0, 0.0), (1.0, 1.0)))],
        backend_id="acestep",
    ) as session:
        session.set_time_map(SteeringTimeMap(ar_token_pos=1, ar_total_tokens=2))
        y = model(x)
    assert y.shape == (4,)
    assert float(y[0]) > 0.1


def test_list_output_block_steering_preserves_list_and_modifies_hidden() -> None:
    """Blocks returning [hidden_states] (e.g. DiffRhythm2 LlamaNARDecoderLayer) must be steered."""
    class _ListBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
            return [x]

    class _ListDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_ListBlock(), _ListBlock()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.transformer_blocks:
                res = blk(x)
                assert isinstance(res, list)
                x = res.pop(0)
            return x

    model = _ListDiT()
    bundle = _make_bundle(dim=4, vec=torch.tensor([1.0, 0.0, 0.0, 0.0]))
    x = torch.zeros(1, 5, 4)

    with SteeringHookSession(
        model,
        [(bundle, 1.0, ((0.0, 0.0), (0.5, 1.5), (1.0, 0.0)))],
        backend_id="acestep",
    ):
        y = model(x)
    assert float(y[0, 2, 0]) > 0.1
    assert float(y[0, 0, 0]) == pytest.approx(0.0, abs=1e-6)
