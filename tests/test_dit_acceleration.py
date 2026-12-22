"""Acceptance tests for the PyTorch-native DiT acceleration stack."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.dit_acceleration import (
    CompileRuntimeConfig,
    CompileRuntimeSession,
    RuntimeQuantConfig,
    RuntimeQuantSession,
    StepCacheConfig,
    StepCacheSession,
    is_sensitive_audio_layer,
    probe_quant_capability,
    resolve_acceleration_plan,
    snap_duration_bucket,
)


class _CountingBlock(nn.Module):
    def __init__(self, dim: int = 16, scale: float = 0.05) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(dim) * scale)
        self.call_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        return x + self.linear(x)


class _TupleBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.call_count = 0

    def forward(self, hidden: torch.Tensor, enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.call_count += 1
        return hidden + 0.01 * self.proj(hidden), enc + 0.01 * enc


class _TinyDiTModel(nn.Module):
    def __init__(self, n_blocks: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.time_embedding = nn.Linear(dim, dim)
        self.text_embed = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([_CountingBlock(dim) for _ in range(n_blocks)])
        self.final_projection = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


def test_step_cache_guards_turbo_unknown_training_and_missing_branch() -> None:
    model = _TinyDiTModel(n_blocks=4).eval()
    x = torch.ones(1, 4, 16)

    # 1. Turbo <= 8 steps hard reject in strict mode, transparent bypass when non-strict
    with pytest.raises(ConfigError):
        with StepCacheSession(model, StepCacheConfig(mode="first_block_cache", num_inference_steps=8, strict=True)):
            pass

    with StepCacheSession(model, StepCacheConfig(mode="first_block_cache", num_inference_steps=8, strict=False)) as sess:
        assert sess.stats.bypassed is True
        assert sess.stats.bypass_reason == "turbo_steps_guard"
        with torch.no_grad():
            model(x)
        assert sess.stats.cache_hits == 0

    # 2. Unknown step count (None) fails closed
    with pytest.raises(ConfigError):
        with StepCacheSession(model, StepCacheConfig(mode="teacache", num_inference_steps=None, strict=True)):
            pass

    # 3. Training mode rejected
    model.train()
    with pytest.raises(ConfigError):
        with StepCacheSession(model, StepCacheConfig(mode="first_block_cache", num_inference_steps=20, strict=True)):
            pass
    model.eval()

    # 4. Calling without explicit branch context fails closed
    with StepCacheSession(model, StepCacheConfig(mode="first_block_cache", num_inference_steps=20, strict=True)) as sess:
        with torch.no_grad():
            with pytest.raises(ConfigError):
                model(x)


def test_step_cache_cfg_branch_isolation_and_transactional_restore() -> None:
    model = _TinyDiTModel(n_blocks=4).eval()
    cfg = StepCacheConfig(mode="first_block_cache", num_inference_steps=20, warmup_steps=1, tail_steps=1, rel_l1_thresh=0.5)
    orig_forwards = [blk.forward for blk in model.blocks]

    x_cond = torch.ones(1, 4, 16) * 2.0
    x_uncond = torch.ones(1, 4, 16) * -3.0

    with StepCacheSession(model, cfg) as sess:
        with torch.no_grad():
            for step in range(4):
                with sess.step_context(step, branch="cond"):
                    y_cond = model(x_cond)
                with sess.step_context(step, branch="uncond"):
                    y_uncond = model(x_uncond)
                # Cond and uncond outputs MUST preserve opposite signs (zero cross-branch contamination)
                assert float(y_cond.mean()) > 0.0
                assert float(y_uncond.mean()) < 0.0
        assert sess.stats.cache_hits > 0
        assert sess.stats.branch_hits.get("cond", 0) > 0
        assert sess.stats.branch_hits.get("uncond", 0) > 0
        # Tail blocks were actually skipped on hits
        assert model.blocks[1].call_count < model.blocks[0].call_count

    # Forwards restored after __exit__
    for blk, orig in zip(model.blocks, orig_forwards):
        assert blk.forward == orig


def test_sensitive_layer_filter_positive_and_negative_guarantees() -> None:
    # Must protect sensitive audio/adapter layers (including descendants)
    for sensitive in (
        "time_embedding",
        "model.timestep.0",
        "transformer.flow_head",
        "final_projection",
        "blocks.0.norm1",
        "blocks.0.adaln_modulation.1",
        "vae.decoder.conv_out",
        "blocks.0.attn.q_proj.lora_A",
    ):
        assert is_sensitive_audio_layer(sensitive) is True, f"Expected sensitive: {sensitive}"

    # Must NOT falsely exclude transformer body projections or text_embed
    for quantizable in (
        "text_embed",
        "blocks.0.attn.proj_out",
        "blocks.0.attn.to_q",
        "blocks.0.mlp.fc1",
        "blocks.12.ffn.w2",
    ):
        assert is_sensitive_audio_layer(quantizable) is False, f"Falsely excluded: {quantizable}"


def test_quant_capability_gate_and_conflict_resolution_matrix() -> None:
    # Blackwell sm_100 & sm_120 support NVFP4; Hopper sm_90 supports fp8_per_row;
    # Ada sm_89 falls back from fp8_per_row -> fp8_scaled (PerTensor FP8); CPU falls back to none
    cap_blackwell = probe_quant_capability(
        torch.device("cuda:0"),
        capability_override={"sm": (10, 0), "torch_version": (2, 7), "cuda_version": (12, 8), "torchao_nvfp4": True, "torchao_fp8": True},
    )
    assert cap_blackwell.supports_nvfp4 is True
    assert cap_blackwell.supports_fp8_per_row is True

    cap_hopper = probe_quant_capability(
        torch.device("cuda:0"),
        capability_override={"sm": (9, 0), "torch_version": (2, 7), "cuda_version": (12, 8), "torchao_nvfp4": False, "torchao_fp8": True},
    )
    assert cap_hopper.supports_nvfp4 is False
    assert cap_hopper.supports_fp8_per_row is True

    cap_ada = probe_quant_capability(
        torch.device("cuda:0"),
        capability_override={"sm": (8, 9), "torch_version": (2, 7), "cuda_version": (12, 8), "torchao_nvfp4": False, "torchao_fp8": True},
    )
    assert cap_ada.supports_nvfp4 is False
    assert cap_ada.supports_fp8_per_row is False
    assert cap_ada.supports_fp8_scaled is True

    # Duration bucket snapping
    assert snap_duration_bucket(12.0) == 15.0
    assert snap_duration_bucket(30.0) == 30.0
    assert snap_duration_bucket(75.0) == 120.0
    assert snap_duration_bucket(135.0) == 150.0

    # Conflict 1: StepCache + CUDA Graphs -> downgrade to max_autotune_no_cudagraphs + compile_scope=regional
    plan1 = resolve_acceleration_plan(
        compile_mode="cudagraphs",
        step_cache_mode="taylorseer",
        num_inference_steps=28,
        block_swap_active=False,
        steering_active=False,
        device_type="cuda",
    )
    assert plan1.compile_effective == "max_autotune_no_cudagraphs"
    assert plan1.compile_scope == "regional"
    assert "step_cache_incompatible_with_cudagraphs" in plan1.conflicts

    # Conflict 2: BlockSwap + StepCache + CUDA Graphs + torchao FP8
    plan2 = resolve_acceleration_plan(
        compile_mode="reduce_overhead",
        step_cache_mode="teacache",
        num_inference_steps=28,
        block_swap_active=True,
        steering_active=True,
        quant_mode="fp8_per_row",
        device_type="cuda",
    )
    assert plan2.step_cache_effective == "none"
    assert plan2.compile_effective == "regional"
    assert plan2.compile_scope == "regional"
    assert plan2.steering_static_buffers is True
    assert plan2.quant_effective == "fp8_scaled"

    # Strict mode raises on any conflict
    with pytest.raises(ConfigError):
        resolve_acceleration_plan(
            compile_mode="cudagraphs",
            step_cache_mode="taylorseer",
            num_inference_steps=28,
            device_type="cuda",
            strict=True,
        )

    # RuntimeQuantSession keeps sensitive layers untouched
    model = _TinyDiTModel(n_blocks=2).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with RuntimeQuantSession(model, RuntimeQuantConfig(mode="fp8_scaled", strict=False), device=torch.device("cpu")) as report:
        assert report.effective_mode == "fp8_scaled"
        assert report.skipped_sensitive_count >= 2
        assert isinstance(model.time_embedding, nn.Linear)
        assert isinstance(model.final_projection, nn.Linear)


def test_step_cache_teacache_taylorseer_tuple_streams_and_rollback() -> None:
    # 1. Multi-stream tuple outputs with TeaCache + polynomial rescaling
    class _TupleDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_TupleBlock(16) for _ in range(4)])

        def forward(self, hidden: torch.Tensor, enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            for blk in self.blocks:
                hidden, enc = blk(hidden, enc)
            return hidden, enc

    tmodel = _TupleDiT().eval()
    h = torch.ones(1, 4, 16)
    e = torch.ones(1, 2, 16) * -0.5
    tea_cfg = StepCacheConfig(
        mode="teacache",
        num_inference_steps=20,
        warmup_steps=1,
        tail_steps=1,
        rel_l1_thresh=0.5,
        poly_coeffs=(0.5, 0.0),
    )
    with StepCacheSession(tmodel, tea_cfg) as sess:
        with torch.no_grad():
            for step in range(4):
                with sess.step_context(step, branch="cond"):
                    out_h, out_e = tmodel(h, e)
                    assert out_h.shape == h.shape
                    assert out_e.shape == e.shape
        assert sess.stats.cache_hits > 0
        assert tmodel.blocks[1].call_count < tmodel.blocks[0].call_count

    # 2. TaylorSeer order 1 & order 2 finite differences with sigma coordinates
    model_ts = _TinyDiTModel(n_blocks=4).eval()
    ts_cfg = StepCacheConfig(
        mode="taylorseer",
        num_inference_steps=20,
        warmup_steps=0,
        tail_steps=1,
        taylor_order=2,
        taylor_interval=2,
    )
    with StepCacheSession(model_ts, ts_cfg) as sess:
        with torch.no_grad():
            for step in range(8):
                sigma = 1.0 - step * 0.1
                x_step = torch.ones(1, 4, 16) * (1.0 + 0.05 * step)
                with sess.step_context(step, branch="cond", sigma=sigma):
                    y = model_ts(x_step)
                    assert torch.isfinite(y).all()
        # Insufficient history on step 1 & 3 (<3 full samples) forces full compute;
        # once >=3 full samples exist (steps 0, 1, 2 -> step 3, 5, 7), odd steps hit!
        assert sess.stats.cache_hits >= 2
        assert model_ts.blocks[1].call_count < model_ts.blocks[0].call_count

    # 3. Grad-enabled runtime guard fails closed in strict mode
    model_g = _TinyDiTModel(n_blocks=3).eval()
    with StepCacheSession(model_g, StepCacheConfig(mode="first_block_cache", num_inference_steps=20, strict=True)) as sess:
        with torch.enable_grad():
            with sess.step_context(0, branch="cond"):
                with pytest.raises(ConfigError):
                    model_g(torch.ones(1, 4, 16))

    # 4. Transactional rollback on partial __enter__ failure
    class _ReadOnlyForwardBlock(nn.Module):
        def __setattr__(self, name: str, value: object) -> None:
            if name == "forward":
                raise RuntimeError("injected patch failure")
            super().__setattr__(name, value)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    b0 = _CountingBlock(16)
    b1 = _ReadOnlyForwardBlock()
    orig_b0_forward = b0.forward

    class _PartialModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([b0, b1])

    pmodel = _PartialModel().eval()
    with pytest.raises(RuntimeError, match="injected patch failure"):
        with StepCacheSession(pmodel, StepCacheConfig(mode="first_block_cache", num_inference_steps=20)):
            pass
    assert b0.forward == orig_b0_forward


def test_runtime_quant_shared_alias_fallback_and_compile_session() -> None:
    # Shared module aliased under both sensitive (time_embedding) and normal (blocks.0.linear) MUST stay untouched
    shared = nn.Linear(16, 16, bias=False)
    shared.weight.requires_grad_(False)

    class _AliasedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.time_embedding = shared
            self.body_proj = shared
            self.safe_proj = nn.Linear(16, 16, bias=False)
            self.safe_proj.weight.requires_grad_(False)

    amodel = _AliasedModel().eval()
    with RuntimeQuantSession(amodel, RuntimeQuantConfig(mode="fp8_scaled", strict=False), device="cpu") as rep:
        assert rep.effective_mode == "fp8_scaled"
        assert rep.quantized_count == 1
        assert amodel.time_embedding is shared
        assert amodel.body_proj is shared
        assert type(amodel.safe_proj).__name__ == "FP8ScaledLinear"

    # Deterministic fallback chains: CPU nvfp4 -> none; CUDA sm_89 nvfp4 -> fp8_scaled when torchao_fp8=False
    m2 = _TinyDiTModel(n_blocks=2).eval()
    for p in m2.parameters():
        p.requires_grad_(False)
    with RuntimeQuantSession(m2, RuntimeQuantConfig(mode="nvfp4", strict=False), device="cpu") as rep_cpu:
        assert rep_cpu.effective_mode == "none"
        assert rep_cpu.fallback_reason is not None

    with pytest.raises(ConfigError):
        with RuntimeQuantSession(m2, RuntimeQuantConfig(mode="nvfp4", strict=True), device="cpu"):
            pass

    # CompileRuntimeSession regional patching + transactional restore
    m3 = _TinyDiTModel(n_blocks=3).eval()
    orig_fwds = [b.forward for b in m3.blocks]
    compiled_calls: list[dict] = []

    def _fake_compile(fn, **kwargs):
        compiled_calls.append(kwargs)
        return lambda *a, **kw: fn(*a, **kw)

    with CompileRuntimeSession(
        m3,
        CompileRuntimeConfig(mode="regional", scope="regional", duration_sec=45.0),
        compiler_fn=_fake_compile,
    ) as crep:
        assert crep.effective_mode == "regional"
        assert crep.scope == "regional"
        assert crep.bucket_duration_sec == 60.0
        assert crep.compiled_modules == 3
        assert len(compiled_calls) == 3
        y = m3(torch.ones(1, 4, 16))
        assert y.shape == (1, 4, 16)
    for b, orig in zip(m3.blocks, orig_fwds):
        assert b.forward == orig

    # Rules 1, 3, 6 conflict matrix checks
    p_turbo = resolve_acceleration_plan(step_cache_mode="teacache", num_inference_steps=6, device_type="cuda")
    assert p_turbo.step_cache_effective == "none"
    assert "turbo_or_unknown_steps" in p_turbo.conflicts

    p_cpu_cg = resolve_acceleration_plan(compile_mode="cudagraphs", device_type="cpu")
    assert p_cpu_cg.compile_effective == "regional"
    assert "cudagraphs_requires_cuda" in p_cpu_cg.conflicts

    p_steer = resolve_acceleration_plan(compile_mode="cudagraphs", steering_active=True, device_type="cuda")
    assert p_steer.compile_effective == "max_autotune_no_cudagraphs"
    assert p_steer.steering_static_buffers is True
    assert "steering_hooks_downgrade_cudagraphs" in p_steer.conflicts


def test_dit_acceleration_review_regressions() -> None:
    # 1. Sensitive audio layers cover Flux/DiT timestep/adaln/top-level proj_out while preserving attn.proj_out
    for sensitive in (
        "timestep_embedder.linear_1",
        "t_embedder.mlp.0",
        "t_block.0",
        "adaln_single.linear",
        "proj_out",
        "dit.proj_out",
    ):
        assert is_sensitive_audio_layer(sensitive) is True, f"Missed sensitive layer: {sensitive}"
    assert is_sensitive_audio_layer("blocks.0.attn.proj_out") is False

    # 2. Non-strict CompileRuntimeSession recovers when lazy torch.compile fails on first forward()
    model = _TinyDiTModel(n_blocks=2).eval()
    orig_fwds = [b.forward for b in model.blocks]

    def _lazy_failing_compile(fn, **kwargs):
        def _boom(*args, **kw):
            raise RuntimeError("BackendCompilerFailed: missing triton")

        return _boom

    with CompileRuntimeSession(
        model,
        CompileRuntimeConfig(mode="max_autotune_no_cudagraphs", scope="regional", strict=False),
        compiler_fn=_lazy_failing_compile,
    ) as rep:
        y = model(torch.ones(1, 4, 16))
        assert y.shape == (1, 4, 16)
        assert rep.effective_mode == "none"
        assert rep.compiled_modules == 0
        assert rep.fallback_reason is not None and "compile_failed" in rep.fallback_reason
        for b, orig in zip(model.blocks, orig_fwds):
            assert b.forward == orig

    # 3. quantize_runtime_model infers model device when device=None (does not force CPU)
    m_meta = _TinyDiTModel(n_blocks=1).eval()
    for p in m_meta.parameters():
        p.requires_grad_(False)
    from arrietty.training.dit_acceleration import _infer_model_device

    assert _infer_model_device(m_meta) == torch.device("cpu")
    with RuntimeQuantSession(m_meta, RuntimeQuantConfig(mode="fp8_scaled", strict=False)) as qrep:
        assert qrep.effective_mode == "fp8_scaled"
        assert qrep.quantized_count >= 1


def test_step_cache_list_output_blocks_like_diffrhythm2() -> None:
    class _ListCountingBlock(nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.linear = nn.Linear(dim, dim, bias=False)
            nn.init.eye_(self.linear.weight)
            self.call_count = 0

        def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
            self.call_count += 1
            return [x + 0.01 * self.linear(x)]

    class _ListDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_ListCountingBlock(8) for _ in range(3)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.transformer_blocks:
                res = blk(x)
                assert isinstance(res, list)
                x = res.pop(0)
            return x

    model = _ListDiT().eval()
    cfg = StepCacheConfig(mode="first_block_cache", num_inference_steps=20, warmup_steps=1, tail_steps=1, rel_l1_thresh=0.5)
    x = torch.ones(1, 4, 8)
    with StepCacheSession(model, cfg) as sess:
        with torch.no_grad():
            for step in range(4):
                with sess.step_context(step, branch="cond"):
                    y = model(x)
                    assert y.shape == x.shape
        assert sess.stats.cache_hits > 0
        assert model.transformer_blocks[1].call_count < model.transformer_blocks[0].call_count
