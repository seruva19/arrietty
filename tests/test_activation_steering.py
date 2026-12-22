"""Acceptance tests for MusicRFM forward-only activation steering (#6)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.activation_steering import (
    SUPPORTED_STEERING_BACKENDS,
    SteeringHookSession,
    SteeringSlot,
    calibrate_steering_scale,
    extract_activation_steering,
    load_steering_bundle,
    orthogonalize_steering_slots,
    resolve_steering_layer_modules,
    save_steering_bundle,
)


class _ToyBlock(nn.Module):
    def __init__(self, dim: int, *, tuple_out: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)
        self.tuple_out = tuple_out

    def forward(self, x: torch.Tensor):
        out = self.proj(x)
        return (out, None) if self.tuple_out else out


class _ToyTransformerModel(nn.Module):
    def __init__(self, dim: int = 32, n_layers: int = 4, attr_path: str = "blocks", tuple_out: bool = False) -> None:
        super().__init__()
        layers = nn.ModuleList([_ToyBlock(dim, tuple_out=tuple_out) for _ in range(n_layers)])
        if attr_path == "decoder.layers":
            self.decoder = nn.Module()
            self.decoder.layers = layers
        elif attr_path == "transformer.blocks":
            self.transformer = nn.Module()
            self.transformer.blocks = layers
        elif attr_path == "dit.blocks":
            self.dit = nn.Module()
            self.dit.blocks = layers
        elif attr_path == "model.layers":
            self.model = nn.Module()
            self.model.layers = layers
        else:
            self.blocks = layers
        self._attr_path = attr_path

    def _layers(self) -> nn.ModuleList:
        obj: object = self
        for part in self._attr_path.split("."):
            obj = getattr(obj, part)
        return obj  # type: ignore[return-value]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self._layers():
            out = blk(h)
            h = out[0] if isinstance(out, tuple) else out
        return h


def test_rfm_agop_and_mean_diff_pca_extraction_and_auto_select() -> None:
    rng = torch.Generator().manual_seed(42)
    dim = 32
    true_dir = torch.zeros(dim)
    true_dir[0] = 1.0

    # Large sample -> auto chooses rfm_agop
    pos_acts = {
        0: torch.randn(10, dim, generator=rng) * 0.2 + 2.0 * true_dir,
        1: torch.randn(10, dim, generator=rng) * 0.2,
        2: torch.randn(10, dim, generator=rng) * 0.2 + 0.5 * true_dir,
    }
    neg_acts = {
        0: torch.randn(10, dim, generator=rng) * 0.2 - 2.0 * true_dir,
        1: torch.randn(10, dim, generator=rng) * 0.2,
        2: torch.randn(10, dim, generator=rng) * 0.2 - 0.5 * true_dir,
    }
    bundle = extract_activation_steering(
        pos_acts, neg_acts, method="auto", top_k_layers=2, concept_name="warm_vocal", backend_id="acestep"
    )
    assert bundle.metadata.method == "rfm_agop"
    assert bundle.metadata.backend_id == "acestep"
    assert 0 in bundle.vectors
    assert len(bundle.vectors) == 2
    cos = float(torch.dot(bundle.vectors[0].float(), true_dir) / bundle.vectors[0].float().norm())
    assert cos > 0.90

    # Small sample (<= 4) -> auto chooses mean_diff_pca
    small_bundle = extract_activation_steering(
        {0: pos_acts[0][:3]}, {0: neg_acts[0][:3]}, method="auto", top_k_layers=1
    )
    assert small_bundle.metadata.method == "mean_diff_pca"


def test_width_invariant_rms_perturbation_and_hook_cleanup() -> None:
    # Verify RMS(delta_h) / RMS(h) == |alpha| identically for D=64 and D=512
    ratios = []
    for dim in (64, 512):
        rng = torch.Generator().manual_seed(100 + dim)
        model = _ToyTransformerModel(dim=dim, n_layers=2, attr_path="blocks")
        x = torch.randn(4, 8, dim, generator=rng)
        base_rms = float(torch.sqrt(torch.mean(x.float() ** 2)))
        pos = {0: x.reshape(-1, dim) + 0.5}
        neg = {0: x.reshape(-1, dim) - 0.5}
        bundle = extract_activation_steering(pos, neg, method="mean_diff_pca", top_k_layers=1, backend_id="acestep")
        # Force rms_scale to exact base_rms for exact ratio measurement
        bundle.rms_scales[0] = base_rms
        alpha = 0.5
        with SteeringHookSession(model, [(bundle, alpha)], backend_id="acestep", orthogonalize=False):
            steered = model(x)
        delta_rms = float(torch.sqrt(torch.mean((steered - x).float() ** 2)))
        ratios.append(delta_rms / base_rms)
        assert len(model.blocks[0]._forward_hooks) == 0

    assert math.isclose(ratios[0], 0.5, rel_tol=0.05)
    assert math.isclose(ratios[1], 0.5, rel_tol=0.05)
    assert abs(ratios[0] - ratios[1]) < 0.02


def test_orthogonalize_slots_and_safetensors_roundtrip_and_errors(tmp_path: Path) -> None:
    v1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    v2 = torch.tensor([0.8, 0.6, 0.0, 0.0])
    ortho = orthogonalize_steering_slots([{0: v1}, {0: v2}])
    dot = float(torch.dot(ortho[0][0], ortho[1][0]))
    assert abs(dot) < 1e-5
    assert math.isclose(float(ortho[1][0].norm()), float(v2.norm()), rel_tol=1e-4)

    bundle = extract_activation_steering(
        {0: torch.ones(4, 16), 1: torch.ones(4, 16) * 2.0},
        {0: -torch.ones(4, 16), 1: -torch.ones(4, 16) * 2.0},
        backend_id="acestep",
        concept_name="bright_synth",
    )
    out_file = tmp_path / "bright_synth.safetensors"
    save_steering_bundle(bundle, out_file, project_root=tmp_path)
    loaded = load_steering_bundle(out_file, project_root=tmp_path)
    assert loaded.metadata.concept_name == "bright_synth"
    assert loaded.metadata.backend_id == "acestep"
    assert torch.allclose(loaded.vectors[0].float(), bundle.vectors[0].float(), atol=1e-3)

    # Incompatible backend / dimension must raise ConfigError
    model = _ToyTransformerModel(dim=32, n_layers=2)
    with pytest.raises(ConfigError):
        with SteeringHookSession(model, [(loaded, 1.0)], backend_id="diffrhythm2", strict_backend=True):
            pass

    # Path escape rejected
    with pytest.raises(ConfigError):
        save_steering_bundle(bundle, tmp_path / ".." / "escape.safetensors", project_root=tmp_path)


def test_partial_hook_registration_rollback() -> None:
    model = _ToyTransformerModel(dim=16, n_layers=2)
    bundle = extract_activation_steering(
        {0: torch.ones(4, 16), 1: torch.ones(4, 16)},
        {0: -torch.ones(4, 16), 1: -torch.ones(4, 16)},
        backend_id="acestep",
    )

    def _boom(_hook):
        raise RuntimeError("hook registration failure")

    model.blocks[1].register_forward_hook = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="hook registration failure"):
        with SteeringHookSession(model, [(bundle, 1.0)], backend_id="acestep"):
            pass
    # Layer 0 hook registered before layer 1 failure MUST have been rolled back
    assert len(model.blocks[0]._forward_hooks) == 0


def test_calibrate_steering_scale_meets_audible_delta_gate() -> None:
    sr = 48000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    base_wave = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    bundle = extract_activation_steering(
        {0: torch.ones(4, 16)}, {0: -torch.ones(4, 16)}, backend_id="acestep"
    )

    def _render(scale: float) -> np.ndarray:
        high_boost = 0.25 * scale * np.sin(2.0 * np.pi * 6000.0 * t)
        mono = base_wave + high_boost
        return np.stack([mono, mono], axis=0)

    res = calibrate_steering_scale(_render, bundle, candidate_scales=(0.0, 0.2, 1.0, 1.5), target_delta_db=1.5, sample_rate=sr)
    assert res.passed is True
    assert res.audible_delta_db >= 1.5
    assert res.recommended_scale in (0.2, 1.0, 1.5)


@pytest.mark.parametrize(
    "backend_id,attr_path,tuple_out",
    [
        ("acestep", "decoder.layers", False),
        ("acemusic_flash", "dit.blocks", True),
        ("diffrhythm2", "transformer.blocks", False),
        ("stable_audio3", "transformer.blocks", True),
        ("open_qwen_music", "model.layers", False),
    ],
)
def test_all_five_tier1_backends_observable_steering_delta(
    tmp_path: Path, backend_id: str, attr_path: str, tuple_out: bool
) -> None:
    assert backend_id in SUPPORTED_STEERING_BACKENDS
    model = _ToyTransformerModel(dim=24, n_layers=3, attr_path=attr_path, tuple_out=tuple_out)
    modules = resolve_steering_layer_modules(model, backend_id)
    assert len(modules) == 3

    bundle = extract_activation_steering(
        {0: torch.ones(5, 24), 1: torch.ones(5, 24)},
        {0: -torch.ones(5, 24), 1: -torch.ones(5, 24)},
        backend_id=backend_id,
    )
    vec_path = save_steering_bundle(bundle, tmp_path / f"{backend_id}.safetensors", project_root=tmp_path)
    slot = SteeringSlot(vector_path=vec_path, scale=1.25, label="test_slot")

    x = torch.randn(2, 6, 24)
    with torch.no_grad():
        base_out = model(x)
        with SteeringHookSession(model, [slot], backend_id=backend_id, orthogonalize=True):
            steered_out = model(x)
        after_out = model(x)

    delta = float((steered_out - base_out).abs().mean())
    assert delta > 0.1, f"{backend_id}: expected observable steering delta, got {delta}"
    assert torch.allclose(base_out, after_out, atol=1e-6), f"{backend_id}: hooks leaked after session exit"


def test_five_tier1_backend_wrapper_entrypoints_and_catalog_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.training.acemusic_flash_sampler import run_acemusic_flash_with_steering
    from arrietty.training.acestep_infer import run_acestep_with_steering
    from arrietty.training.activation_steering import serialize_steering_slots
    from arrietty.training.diffrhythm2_generate import run_diffrhythm2_with_steering
    from arrietty.training.native_runner import apply_open_qwen_music_steering
    from arrietty.training.stable_audio3 import apply_stable_audio3_steering_session

    catalog = _node_type_map(tmp_path)
    assert "concept_steering_extractor" in catalog

    x = torch.randn(1, 4, 16)
    cases = [
        ("acestep", "decoder.layers", False, lambda m, s: run_acestep_with_steering(m, lambda: m(x), s)),
        ("acemusic_flash", "dit.blocks", True, lambda m, s: run_acemusic_flash_with_steering(m, lambda: m(x), s)),
        ("diffrhythm2", "transformer.blocks", False, lambda m, s: run_diffrhythm2_with_steering(m, lambda: m(x), s)),
        (
            "stable_audio3",
            "transformer.blocks",
            True,
            lambda m, s: _run_ctx(apply_stable_audio3_steering_session(m, s), lambda: m(x)),
        ),
    ]
    for backend_id, attr_path, tuple_out, runner in cases:
        model = _ToyTransformerModel(dim=16, n_layers=2, attr_path=attr_path, tuple_out=tuple_out)
        bundle = extract_activation_steering({0: torch.ones(4, 16)}, {0: -torch.ones(4, 16)}, backend_id=backend_id)
        vec_path = save_steering_bundle(bundle, tmp_path / f"wrap_{backend_id}.safetensors", project_root=tmp_path)
        slot = SteeringSlot(vector_path=vec_path, scale=1.0)
        with torch.no_grad():
            base = model(x)
            steered = runner(model, [slot])
        assert float((steered - base).abs().mean()) > 0.1

    # Open-Qwen-Music via ARRIETTY_STEERING_SLOTS_JSON env forwarding
    oqm_model = _ToyTransformerModel(dim=16, n_layers=2, attr_path="model.layers", tuple_out=False)
    oqm_bundle = extract_activation_steering({0: torch.ones(4, 16)}, {0: -torch.ones(4, 16)}, backend_id="open_qwen_music")
    oqm_path = save_steering_bundle(oqm_bundle, tmp_path / "wrap_oqm.safetensors", project_root=tmp_path)
    monkeypatch.setenv("ARRIETTY_STEERING_SLOTS_JSON", serialize_steering_slots([SteeringSlot(vector_path=oqm_path, scale=1.0)]))
    with torch.no_grad():
        base_oqm = oqm_model(x)
        with apply_open_qwen_music_steering(oqm_model):
            steered_oqm = oqm_model(x)
    assert float((steered_oqm - base_oqm).abs().mean()) > 0.1


def _run_ctx(ctx, fn):
    with ctx:
        return fn()
