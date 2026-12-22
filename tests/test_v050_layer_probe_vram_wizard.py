from __future__ import annotations

import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training import frozen_quantization, optimization_capabilities, peft_native
from scripts import check_env_resolution


def test_fp8_scaled_quantization_replaces_frozen_linears_and_preserves_trainable():
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen_proj = nn.Linear(16, 16)
            self.trainable_proj = nn.Linear(16, 16)
            for p in self.frozen_proj.parameters():
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.trainable_proj(self.frozen_proj(x))

    model = _Block()
    x = torch.randn(2, 16)
    with torch.no_grad():
        ref_out = model(x)

    events: list[tuple] = []
    count = frozen_quantization.quantize_frozen_linears_with_policy(
        model,
        mode="fp8_scaled",
        frozen_only=True,
        fail_if_unsupported=True,
        device=torch.device("cpu"),
        log_event=lambda lvl, tag, msg, data: events.append((lvl, tag, msg, data)),
    )
    assert count == 1
    assert isinstance(model.frozen_proj, peft_native.FP8ScaledLinear)
    assert isinstance(model.trainable_proj, nn.Linear)
    assert any(tag == "quantization" and data and data.get("mode") == "fp8_scaled" for _, tag, _, data in events)

    out = model(x)
    assert torch.isfinite(out).all()
    assert (out - ref_out).abs().mean().item() < 0.25
    out.sum().backward()
    assert model.trainable_proj.weight.grad is not None and torch.isfinite(model.trainable_proj.weight.grad).all()


@pytest.mark.parametrize(
    ("vram_gb", "expected_tier", "expected_batch", "expected_rank"),
    [
        (12.0, "12gb", 1, 16),
        (16.0, "16gb", 1, 16),
        (24.0, "24gb", 2, 32),
        (32.0, "32gb", 2, 32),
        (48.0, "40gb+", 4, 64),
    ],
)
def test_auto_fit_vram_profile_respects_capabilities_across_tiers(vram_gb, expected_tier, expected_batch, expected_rank):
    # Pick a backend with frozen_int8/fp8_scaled + gradient_checkpointing support (e.g., musicgen or acestep).
    res = optimization_capabilities.auto_fit_vram_profile("acestep", vram_gb, run_mode="train")
    assert res["tier"] == expected_tier
    profile = res["profile"]
    assert profile["batch_size"] == expected_batch
    assert profile["lora_rank"] == expected_rank
    # Never recommend an unsupported quantization mode.
    assert optimization_capabilities.supports_frozen_quantization("acestep", profile["quantization_mode"], "train")
    if vram_gb <= 24.0 and optimization_capabilities.supports_frozen_quantization("acestep", "fp8_scaled", "train"):
        assert profile["quantization_mode"] == "fp8_scaled"
    if vram_gb >= 32.0:
        assert profile["quantization_mode"] == "none"

    with pytest.raises(ConfigError):
        optimization_capabilities.auto_fit_vram_profile("acestep", 0.0)
    with pytest.raises(ConfigError):
        optimization_capabilities.auto_fit_vram_profile("acestep", 24.0, run_mode="invalid")


def test_check_env_resolution_script_passes():
    count, errors = check_env_resolution.check_all(diff_only=False, dry_compile=False)
    assert count >= 1
    assert errors == []


def test_tier1_golden_vram_stack_coverage_meets_target_and_hooks_are_wired(tmp_path):
    from types import SimpleNamespace
    from arrietty.training import stable_audio3, stable_audio3_train, yue_infer, yue2, native_runner
    from arrietty import yue_runner

    tier1 = ("acemusic_flash", "stable_audio3", "yue2", "open_qwen_music", "diffrhythm2", "yue", "acestep")
    total = 0
    for backend in tier1:
        caps = optimization_capabilities.optimization_capabilities(backend)
        quant = bool(caps.frozen_int8 or caps.frozen_nf4 or caps.frozen_convrot8 or caps.frozen_fp8_scaled)
        gc = bool(caps.gradient_checkpointing)
        offload = bool(caps.phase_cpu_offload_modes or caps.offload_encoder or caps.offload_encoder_modes)
        swap = bool(caps.transformer_block_swap_modes)
        precomp = bool(caps.precompute_vae_latents or caps.precompute_conditioning_embeddings)
        total += sum([quant, gc, offload, swap, precomp])
    assert total >= 31, f"Expected Tier-1 Golden VRAM coverage >= 31/35, got {total}/35"

    # Stable Audio 3 CLI parser accepts fp8_scaled, --gradient-checkpointing, and --offload-encoder.
    sa3_args = stable_audio3_train._parser().parse_args([
        "--vendor-repo", str(tmp_path),
        "--quantization-mode", "fp8_scaled",
        "--gradient-checkpointing",
        "--offload-encoder",
    ])
    assert sa3_args.quantization_mode == "fp8_scaled"
    assert sa3_args.gradient_checkpointing is True
    assert sa3_args.offload_encoder is True
    dummy_diff = SimpleNamespace(pretransform=nn.Linear(4, 4), conditioner=nn.Linear(4, 4))
    for p in dummy_diff.pretransform.parameters():
        p.requires_grad_(False)
    for p in dummy_diff.conditioner.parameters():
        p.requires_grad_(False)
    assert stable_audio3_train._offload_stable_audio3_encoders(dummy_diff) == 2

    # Stable Audio 3 launcher emits --gradient-checkpointing and --offload-encoder.
    sa3_cfg = SimpleNamespace(
        project_name="sa3-test",
        trainer=SimpleNamespace(
            vendor_repo=tmp_path,
            checkpoints_dir=tmp_path,
            model_variant="small-music-base",
            asset_offline_mode=False,
            quantization_mode="fp8_scaled",
            quantize_frozen_only=True,
            quantization_fail_if_unsupported=True,
            gradient_checkpointing=True,
            offload_encoder=True,
            block_swap_count=0,
            block_swap_resident_blocks=-1,
            block_swap_resident_fraction=1.0,
            learning_rate=1e-4,
            batch_size=1,
            precision="bf16",
            save_every=10,
            log_every=5,
            sample_every_n_epochs=0,
            num_workers=0,
            resume_from=None,
        ),
        lora=SimpleNamespace(rank=16, alpha=32, dropout=0.0, target_modules=()),
        dataset=SimpleNamespace(max_duration=10.0),
        stable_audio3=SimpleNamespace(
            adapter_type="lora",
            base_precision="bf16",
            steps=10,
            seed=42,
            logger="none",
            checkpoint_every=10,
            demo_every=0,
            exclude_modules=(),
            svd_bases_path=None,
        ),
    )
    sa3_cmd = stable_audio3.build_stable_audio3_train_command(sa3_cfg, run_dir=tmp_path, data_dir=tmp_path)
    assert "--gradient-checkpointing" in sa3_cmd
    assert "--offload-encoder" in sa3_cmd
    assert "fp8_scaled" in sa3_cmd

    # YuE inference parser and runner support --phase-offload-mode cpu.
    yue_args = yue_infer.build_parser().parse_args([
        "--vendor-repo", str(tmp_path),
        "--stage1-model", "s1",
        "--lyrics-txt", "l.txt",
        "--genre-txt", "g.txt",
        "--output-dir", str(tmp_path),
        "--conditioning-mode", "cot",
        "--phase-offload-mode", "cpu",
    ])
    assert yue_args.phase_offload_mode == "cpu"
    yue_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            vendor_repo=tmp_path,
            checkpoints_dir=tmp_path,
            model_variant="en_cot",
            base_model=None,
            device="cpu",
            phase_offload_mode="cpu",
        ),
        eval=SimpleNamespace(
            adapter_path=tmp_path,
            lyrics="[verse]\nhello world",
            style_prompt="pop",
            audio_output="eval",
            duration_seconds=30.0,
            seed=7,
        ),
        yue=SimpleNamespace(preprocess_mode="cot", model_cache_dir=None),
        multilora_stack=None,
    )
    yue_cmds = yue_runner.build_yue_generate_commands(yue_cfg, run_dir=tmp_path)
    assert "--phase-offload-mode" in yue_cmds[0] and "cpu" in yue_cmds[0]

    # YuE2 precompute cache key is deterministic and changes on content change.
    k1 = yue2._precompute_cache_key({"audio_sha256": "abc", "caption": "rock", "lyrics": "", "abc": ""}, SimpleNamespace(yue2=SimpleNamespace(objective="acoustic", cot="off", max_length=1024)))
    k2 = yue2._precompute_cache_key({"audio_sha256": "def", "caption": "rock", "lyrics": "", "abc": ""}, SimpleNamespace(yue2=SimpleNamespace(objective="acoustic", cot="off", max_length=1024)))
    assert len(k1) == 32 and k1 != k2

    # Open-Qwen-Music native runner parser accepts --phase-offload-mode and rejects unsupported block swap.
    nr_args = native_runner.build_parser().parse_args([
        "--backend", "open_qwen_music",
        "--checkpoint", str(tmp_path),
        "--quantization-mode", "fp8_scaled",
        "--phase-offload-mode", "cpu",
        "--block-swap-count", "2",
        "--output", str(tmp_path / "out.wav"),
    ])
    assert nr_args.phase_offload_mode == "cpu"
    with pytest.raises(ValueError, match="block swapping"):
        native_runner.run_open_qwen_music(nr_args)


def test_vram_autofit_api_routes_work(tmp_path):
    from starlette.testclient import TestClient
    from arrietty.api import create_app

    (tmp_path / "web").mkdir(parents=True, exist_ok=True)
    app = create_app(tmp_path, trusted_test_client=True)
    client = TestClient(app, base_url="http://127.0.0.1")
    for route in ("/api/workspace/hardware/vram-autofit", "/api/studio/vram-autofit"):
        resp = client.post(
            route,
            json={"backend": "acemusic_flash", "vram_gb": 16.0, "run_mode": "train", "target_component": "dit"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["backend"] == "acemusic_flash"
        assert data["tier"] == "16gb"
        assert data["profile"]["quantization_mode"] == "fp8_scaled"
        assert data["profile"]["gradient_checkpointing"] is True
        assert data["profile"]["offload_encoder"] is True

        lm_resp = client.post(
            route,
            json={"backend": "acemusic_flash", "vram_gb": 16.0, "run_mode": "train", "target_component": "lm"},
        )
        assert lm_resp.status_code == 200
        assert lm_resp.json()["profile"]["quantization_mode"] != "fp8_scaled"

    bad = client.post("/api/workspace/hardware/vram-autofit", json={"backend": "acestep", "vram_gb": -4})
    assert bad.status_code == 400


def test_reverify_fixes_mixgrpo_slot16_chroma_budget_and_probe_isolation(tmp_path):
    import numpy as np
    import soundfile as sf
    from arrietty.data import duplicate_audit
    from arrietty.graph_catalog_data import data_node_definitions
    from arrietty.graph_catalog_training import training_node_definitions
    from arrietty.graph_compile_inputs import connected_music_policies
    from arrietty.model_backends import acemusic_flash as flash_backend
    from arrietty.training import flow_grpo

    # 1) MixGRPO rejects deterministic sampler accepting sde_window without validated step_trace.
    def fake_euler_ignoring_window(velocity, noise, *, steps, solver, sde_window, generator):
        return noise

    class _Scorer:
        def score_batch(self, clips, **_kw):
            from types import SimpleNamespace
            return [SimpleNamespace(score=float(i)) for i in range(len(clips))]

    model = nn.Linear(2, 2)
    with pytest.raises(ConfigError, match="step_trace"):
        flow_grpo.mix_grpo_step(
            model,
            lambda x, t: model(x),
            torch.zeros(4, 2),
            lambda z: torch.zeros(2, 4000) + z.mean(),
            _Scorer(),
            sampler=fake_euler_ignoring_window,
            group_size=2,
            steps=4,
            sde_window_size=2,
            max_seconds=2.0,
            sample_rate=4000,
            latent_fps=5.0,
        )

    # 2) Studio catalog & compiler expose and compile slot 16 for both multilora_stack and acemusic_multilora.
    train_defs = training_node_definitions({"acemusic_flash_checkpoints": str(tmp_path), "output_dir": str(tmp_path)})
    stack_field_keys = {f["key"] for f in train_defs["multilora_stack"]["fields"]}
    assert "slot_16_adapter_path" in stack_field_keys
    compiled = connected_music_policies(
        {"multilora_stack": {"params": {"slot_16_adapter_path": "adapters/slot16.safetensors", "slot_16_dit_scale": 0.75}}},
    )
    assert len(compiled["multilora_stack"]["multilora_slots"]) == 1
    assert compiled["multilora_stack"]["multilora_slots"][0]["adapter_path"] == "adapters/slot16.safetensors"

    flash_defs = flash_backend.build_node_definitions(tmp_path, {"acemusic_flash_checkpoints": str(tmp_path)})
    flash_ml_keys = {f["key"] for f in flash_defs[flash_backend.MULTILORA_NODE_TYPE]["fields"]}
    assert "slot_16_adapter_path" in flash_ml_keys
    payload: dict = {}
    flash_backend.extend_compile_payload(
        payload,
        model_node={"params": {}},
        optional_inputs={"acemusic_multilora": {"params": {"slot_16_adapter_path": str(tmp_path / "s16.safetensors"), "slot_16_dit_scale": 0.5}}},
        output_dir=tmp_path,
    )
    assert len(payload["acemusic_flash"]["multilora_slots"]) == 1
    assert payload["acemusic_flash"]["multilora_slots"][0]["dit_scale"] == 0.5

    # 3) Studio duplicate_audit selector exposes perceptual_chroma_fp, and chroma enforces verified bounds + duration budget.
    data_defs = data_node_definitions({"dataset_manifest": str(tmp_path / "manifest.csv")})
    method_field = next(f for f in data_defs["duplicate_audit"]["fields"] if f["key"] == "method")
    assert "perceptual_chroma_fp" in method_field["options"]

    wav_path = tmp_path / "tone.wav"
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.2 * np.sin(2.0 * np.pi * 440.0 * t), sr)
    manifest = tmp_path / "manifest.csv"
    rows = [
        {"id": "bad_bounds", "audio_path": str(wav_path), "split": "train", "start_sec": "5.0", "end_sec": "10.0"},
        {"id": "over_dur", "audio_path": str(wav_path), "split": "train", "start_sec": "0.0", "end_sec": "2.0"},
    ]
    manifest.write_text(
        f"id,audio_path,split,start_sec,end_sec\n"
        f"bad_bounds,{wav_path},train,5.0,10.0\n"
        f"over_dur,{wav_path},train,0.0,2.0\n",
        encoding="utf-8",
    )
    import json
    from pathlib import Path

    summary = duplicate_audit.materialize_duplicate_audit(
        rows,
        ["id", "audio_path", "split", "start_sec", "end_sec"],
        {"method": "perceptual_chroma_fp", "max_audio_seconds": 1.0, "error_policy": "skip"},
        source=manifest,
        source_digest="0" * 64,
        source_count=len(rows),
        input_lineage_id="lineage-test",
        operation_id="op-test",
        operation_index=1,
        run_dir=tmp_path / "audit_run",
        normalize_rows=lambda items: items,
        split_manifest=None,
        split_operation_index=None,
        split_operation_id=None,
    )
    report = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
    by_id = {row["input_id"]: row for row in report["rows"]}
    assert by_id["bad_bounds"]["chroma_fp"]["status"] == "unverified"
    assert by_id["over_dur"]["chroma_fp"]["status"] == "unverified"
    assert by_id["over_dur"]["chroma_fp"]["reason"] == "chroma_duration_limit"

    # 4) probe_layer_eq_profile preserves existing gradients and per-submodule training flags.
    class _MixedModeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.train_branch = nn.Linear(8, 8)
            self.eval_branch = nn.Linear(8, 8)
            self.eval_branch.eval()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.train_branch(x) + self.eval_branch(x)

    net = _MixedModeNet()
    net.train_branch.train(True)
    net.eval_branch.train(False)
    existing_grad = torch.full_like(net.train_branch.weight, 7.5)
    net.train_branch.weight.grad = existing_grad.clone()

    profile = peft_native.probe_layer_eq_profile(
        net,
        {"bright_air": [(torch.randn(2, 8), torch.randn(2, 8))]},
        model_id="mixed-test",
        include_fisher=True,
    )
    assert "train_branch" in profile.layer_sensitivities
    assert net.train_branch.training is True
    assert net.eval_branch.training is False
    assert net.train_branch.weight.grad is not None
    torch.testing.assert_close(net.train_branch.weight.grad, existing_grad)
