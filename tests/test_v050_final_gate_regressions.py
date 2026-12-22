"""Regression tests covering v0.5.0 release verification findings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from arrietty.backend_manifest import OptimizationCapabilities
from arrietty.config_base import ConfigError
from arrietty.configs import acemusic_flash as acemusic_flash_cfg
from arrietty.configs import music_policies
from arrietty.data import duplicate_audit
from arrietty.training import (
    diffrhythm2_helpers,
    flow_grpo,
    multilora,
    optimization_capabilities,
    peft_native,
    preference_io,
    slider_training,
    stable_audio3_train,
    yue2,
    yue_infer,
)
from scripts import check_env_resolution


# ---------------------------------------------------------------------------
# P0-1: MAX_MULTILORA_SLOTS single source of truth across Studio & compilers
# ---------------------------------------------------------------------------
def test_p0_1_max_multilora_slots_wired_everywhere(tmp_path: Path) -> None:
    from arrietty.graph_catalog_training import training_node_definitions
    from arrietty.graph_compile_inputs import connected_music_policies
    from arrietty.model_backends import acemusic_flash as flash_backend

    assert music_policies.MAX_MULTILORA_SLOTS == 16
    train_defs = training_node_definitions({"acemusic_flash_checkpoints": str(tmp_path), "output_dir": str(tmp_path)})
    assert "slot_16_adapter_path" in {f["key"] for f in train_defs["multilora_stack"]["fields"]}

    compiled = connected_music_policies(
        {"multilora_stack": {"params": {"slot_16_adapter_path": "slot16.safetensors", "slot_16_dit_scale": 0.9}}}
    )
    assert compiled["multilora_stack"]["multilora_slots"][0]["adapter_path"] == "slot16.safetensors"

    flash_defs = flash_backend.build_node_definitions(tmp_path, {"acemusic_flash_checkpoints": str(tmp_path)})
    assert "slot_16_adapter_path" in {f["key"] for f in flash_defs[flash_backend.MULTILORA_NODE_TYPE]["fields"]}


# ---------------------------------------------------------------------------
# P0-2 + P1-7: YuE2 precompute cache schema v2, weights_only=True, full key, metadata reconstruction
# ---------------------------------------------------------------------------
def test_p0_2_and_p1_7_yue2_cache_schema_v2_safe_load_and_key_invalidation(tmp_path: Path) -> None:
    audio_file = tmp_path / "track.wav"
    audio_file.write_bytes(b"audio-v1")
    sem_file = tmp_path / "sem.npy"
    sem_file.write_bytes(b"sem-v1")
    lat_file = tmp_path / "lat.pt"
    lat_file.write_bytes(b"lat-v1")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "qwen.tiktoken").write_bytes(b"tok-v1")
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()

    cfg = SimpleNamespace(
        yue2=SimpleNamespace(objective="acoustic", cot="off", max_length=1024, acoustic_window_frames=250, semantic_encoder="mert")
    )
    rec = {
        "audio_path": audio_file,
        "semantic_tokens_path": sem_file,
        "latents_path": lat_file,
        "caption": "synthwave",
        "lyrics": "[verse]\nhi",
        "abc": "",
        "split": "train",
        "source_group": "grp-a",
        "row_number": 3,
    }
    k_base = yue2._precompute_cache_key(rec, cfg, model_dir=model_dir, vae_dir=vae_dir)
    assert len(k_base) == 32

    # Key must change when VAE weights change in place (when latents are encoded via VAE).
    rec_raw_audio = {**rec, "latents_path": None}
    vae_weights = vae_dir / "model.safetensors"
    vae_weights.write_bytes(b"vae-weights-v1")
    k_vae1 = yue2._precompute_cache_key(rec_raw_audio, cfg, model_dir=model_dir, vae_dir=vae_dir)
    vae_weights.write_bytes(b"vae-weights-v2-replaced")
    k_vae2 = yue2._precompute_cache_key(rec_raw_audio, cfg, model_dir=model_dir, vae_dir=vae_dir)
    assert k_vae2 != k_vae1

    sem_file.write_bytes(b"sem-v2-different-length")
    k_sem = yue2._precompute_cache_key(rec, cfg, model_dir=model_dir, vae_dir=vae_dir)
    assert k_sem != k_base

    (model_dir / "qwen.tiktoken").write_bytes(b"tok-v2-longer")
    k_tok = yue2._precompute_cache_key(rec, cfg, model_dir=model_dir, vae_dir=vae_dir)
    assert k_tok != k_sem

    # Serialized payload must be weights_only-loadable, strip Path / row metadata,
    # and reconstruct supervised input_ids/labels/dropout sequences for semantic & joint _loss().
    from arrietty.training import yue2_data

    cfg.yue2.objective = "semantic"
    cfg.yue2.train_on_score = True
    cfg.yue2.gradient_checkpointing = False
    cfg.yue2.score_dropout = 0.0
    prefix_ids = [1, 2, 3, 4]
    semantic_tokens = [4, 5]
    abc_span = (1, 2)
    dropout_prefix = [1, 9]
    cold_item: dict = {
        "prefix_ids": prefix_ids,
        "semantic_tokens": semantic_tokens,
        "latents": torch.ones(2, 4),
        "semantic_source": "file",
        "frames_trimmed": 0,
        "abc_span": abc_span,
        "score_dropout_prefix_ids": dropout_prefix,
        "split": "train",
        "source_group": "stale-group",
        "row_number": 999,
        "audio_path": audio_file,
    }
    cold_item.update(
        yue2_data.build_supervised_sequences(
            prefix_ids,
            semantic_tokens,
            objective="semantic",
            train_on_score=True,
            abc_span=abc_span,
            score_dropout_prefix_ids=dropout_prefix,
        )
    )
    payload = yue2._serialize_yue2_cache_payload(cold_item, k_tok)
    assert payload["schema_version"] == yue2.YUE2_CACHE_SCHEMA_VERSION
    assert "split" not in payload
    assert "source_group" not in payload
    assert "audio_path" not in payload

    cache_file = tmp_path / "item.pt"
    torch.save(payload, cache_file)

    # Current manifest metadata and supervised sequences must be reconstructed identically.
    updated_rec = {**rec, "split": "val", "source_group": "grp-b", "row_number": 42}
    loaded = yue2._load_yue2_cache_payload(cache_file, k_tok, updated_rec, config=cfg)
    assert loaded is not None
    assert loaded["split"] == "val"
    assert loaded["source_group"] == "grp-b"
    assert loaded["row_number"] == 42
    assert loaded["audio_path"] == audio_file
    assert loaded["input_ids"] == cold_item["input_ids"]
    assert loaded["labels"] == cold_item["labels"]
    assert loaded["score_dropout_input_ids"] == cold_item["score_dropout_input_ids"]
    assert loaded["score_dropout_labels"] == cold_item["score_dropout_labels"]

    # Verify cold vs warm semantic _loss() numerical equivalence (including score_dropout=1.0).
    vocab = max(max(cold_item["input_ids"]), max(cold_item["score_dropout_input_ids"])) + 8

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, 8)
            self.layers = nn.ModuleList([])
            self.norm = nn.Identity()

        def rotary_emb(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            zeros = torch.zeros((*positions.shape, 8), dtype=torch.float32, device=positions.device)
            return zeros, zeros

    class _TinySemanticModel(nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(max_position_embeddings=256)
            self.model = _TinyBackbone(vocab_size)
            self.lm_head = nn.Linear(8, vocab_size)

    torch.manual_seed(0)
    tiny_lm = _TinySemanticModel(vocab)
    loss_cold = yue2._loss(tiny_lm, cold_item, cfg)
    loss_warm = yue2._loss(tiny_lm, loaded, cfg)
    assert torch.isfinite(loss_warm)
    assert torch.allclose(loss_cold, loss_warm)

    cfg.yue2.score_dropout = 1.0
    tiny_lm.train()
    loss_cold_drop = yue2._loss(tiny_lm, cold_item, cfg)
    loss_warm_drop = yue2._loss(tiny_lm, loaded, cfg)
    assert torch.isfinite(loss_warm_drop)
    assert torch.allclose(loss_cold_drop, loss_warm_drop)

    # Mismatched key or old schema is rejected safely.
    assert yue2._load_yue2_cache_payload(cache_file, "0" * 32, updated_rec, config=cfg) is None
    bad_payload = {**payload, "schema_version": 1}
    torch.save(bad_payload, cache_file)
    assert yue2._load_yue2_cache_payload(cache_file, k_tok, updated_rec, config=cfg) is None

    # Corrupt/unsafe pickle file returns None cleanly under weights_only=True.
    cache_file.write_bytes(b"not a valid torch checkpoint")
    assert yue2._load_yue2_cache_payload(cache_file, k_tok, updated_rec, config=cfg) is None


# ---------------------------------------------------------------------------
# P1-1: svd_orthogonal handles duplicate adapters [X, X, Y] & reorthogonalizes
# ---------------------------------------------------------------------------
def test_p1_1_svd_orthogonal_handles_duplicate_and_nearly_collinear_adapters() -> None:
    torch.manual_seed(7)
    x = torch.randn(16, 16)
    y = torch.randn(16, 16)
    merged_xxy = multilora.merge_multiple_adapters([x, x.clone(), y], method="svd_orthogonal")
    assert torch.isfinite(merged_xxy).all()
    assert merged_xxy.norm().item() > 0.1

    # Duplicate X must not annihilate Y's orthogonal component.
    x_flat = x.reshape(-1)
    y_flat = y.reshape(-1)
    y_orth = y_flat - (torch.dot(y_flat, x_flat) / torch.dot(x_flat, x_flat)) * x_flat
    proj = torch.dot(merged_xxy.reshape(-1), y_orth / y_orth.norm()).item()
    assert abs(proj) > 0.1

    # Nearly collinear adapters stay finite and well-conditioned.
    x_near = x + 1e-6 * y
    merged_near = multilora.merge_multiple_adapters([x, x_near, y], method="svd_orthogonal")
    assert torch.isfinite(merged_near).all()


# ---------------------------------------------------------------------------
# P1-2 + P1-3: Explicit FP8 capabilities, backend-aware optimizer, ACE Flash LM guard
# ---------------------------------------------------------------------------
def test_p1_2_and_p1_3_fp8_capabilities_optimizer_allowlist_and_lm_guard() -> None:
    assert OptimizationCapabilities().frozen_fp8_scaled is False
    assert optimization_capabilities.supports_frozen_quantization("acestep", "fp8_scaled", "train") is False
    assert optimization_capabilities.supports_frozen_quantization("diffrhythm2", "fp8_scaled", "train") is True
    assert optimization_capabilities.supports_frozen_quantization("yue2", "fp8_scaled", "train") is True

    # YuE2 does not support adafactor; 12GB tier must pick an allowed optimizer (came/adamw).
    yue2_12 = optimization_capabilities.auto_fit_vram_profile("yue2", 12.0, run_mode="train")
    yue2_caps = optimization_capabilities.optimization_capabilities("yue2")
    assert yue2_12["profile"]["optimizer_type"] in yue2_caps.supported_optimizers
    assert yue2_12["profile"]["optimizer_type"] != "adafactor"

    # ACE Music Flash LM and combined 'both' targets must never recommend fp8_scaled, while DiT target does.
    lm_prof = optimization_capabilities.auto_fit_vram_profile(
        "acemusic_flash", 16.0, run_mode="train", target_component="lm"
    )
    both_prof = optimization_capabilities.auto_fit_vram_profile(
        "acemusic_flash", 16.0, run_mode="train", target_component="both"
    )
    dit_prof = optimization_capabilities.auto_fit_vram_profile(
        "acemusic_flash", 16.0, run_mode="train", target_component="dit"
    )
    assert lm_prof["profile"]["quantization_mode"] != "fp8_scaled"
    assert both_prof["profile"]["quantization_mode"] != "fp8_scaled"
    assert dit_prof["profile"]["quantization_mode"] == "fp8_scaled"

    # Config validation strictly rejects fp8_scaled for acemusic_flash LM training.
    bad_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            model_variant=acemusic_flash_cfg.ACEMUSIC_FLASH_VARIANTS[0],
            quantization_mode="fp8_scaled",
            quantization_fail_if_unsupported=True,
        ),
        lora=SimpleNamespace(ema_mode="none"),
        acemusic_flash=SimpleNamespace(
            training_target="lm",
            edm2_ema_sigma=0.0,
            adapter_type="lora",
            lokr_dora=False,
            quantize_base="none",
        ),
    )
    with pytest.raises(ConfigError, match="fp8_scaled"):
        acemusic_flash_cfg.validate_acemusic_flash_config(bad_cfg)


# ---------------------------------------------------------------------------
# P1-5: Stable Audio 3 encoder offload hooks stage & restore on CPU
# ---------------------------------------------------------------------------
def test_p1_5_stable_audio3_encoder_offload_moves_modules_to_cpu() -> None:
    diff = SimpleNamespace(pretransform=nn.Linear(4, 4), conditioner=nn.Linear(4, 4))
    for mod in (diff.pretransform, diff.conditioner):
        for p in mod.parameters():
            p.requires_grad_(False)
    moved = stable_audio3_train._offload_stable_audio3_encoders(diff)
    assert moved == 2
    assert next(diff.pretransform.parameters()).device.type == "cpu"
    assert next(diff.conditioner.parameters()).device.type == "cpu"


# ---------------------------------------------------------------------------
# P1-6: DiffRhythm2 style embedding uses mulan device cleanly
# ---------------------------------------------------------------------------
def test_p1_6_diffrhythm2_style_embedding_respects_mulan_device(tmp_path: Path) -> None:
    wav_path = tmp_path / "ref.wav"
    sf.write(str(wav_path), np.zeros((24000, 1), dtype=np.float32), 24000)

    class _FakeMuLan(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.seen_devices: list[str] = []

        def forward(self, wavs=None, texts=None):
            if wavs is not None:
                self.seen_devices.append(wavs.device.type)
            return torch.ones(1, 8, device=self.p.device)

    mulan = _FakeMuLan()
    out = diffrhythm2_helpers._style_embedding(mulan, wav_path, torch.device("cpu"))
    assert out.shape == (8,)
    assert mulan.seen_devices == ["cpu"]


# ---------------------------------------------------------------------------
# P1-8: check_env_resolution parses real uv TOML schema & rejects invalid configs
# ---------------------------------------------------------------------------
def test_p1_8_check_env_resolution_validates_uv_toml_schema(tmp_path: Path) -> None:
    good = tmp_path / "good-uv.toml"
    good.write_text(
        'index-strategy = "unsafe-best-match"\n'
        'constraint-dependencies = ["torch==2.7.0", "numpy>=1.26"]\n'
        'override-dependencies = ["scipy>=1.11"]\n'
        '[[index]]\n'
        'name = "pytorch-cu126"\n'
        'url = "https://download.pytorch.org/whl/cu126"\n',
        encoding="utf-8",
    )
    assert check_env_resolution.validate_env_profile(good) == []

    bad = tmp_path / "bad-uv.toml"
    bad.write_text(
        'index-strategy = "not-a-strategy"\n'
        'constraint-dependencies = ["!!!bad-req"]\n',
        encoding="utf-8",
    )
    errs = check_env_resolution.validate_env_profile(bad)
    assert len(errs) >= 2

    # Dedicated backend profiles must resolve their real pyproject.toml extras via install policy.
    pyproject_extras = (
        check_env_resolution._load_toml(check_env_resolution.PYPROJECT_PATH)
        .get("project", {})
        .get("optional-dependencies", {})
    )
    for profile_name in (
        "mlp-singer-torch26-cu126-uv.toml",
        "rule-guided-torch27-cu126-uv.toml",
        "rule-guided-torch27-cu128-uv.toml",
        "yourmt3-plus-torch27-cu126-uv.toml",
        "yourmt3-plus-torch27-cu128-uv.toml",
    ):
        matched = check_env_resolution._matched_pyproject_extra(
            check_env_resolution.ENV_DIR / profile_name,
            pyproject_extras,
        )
        assert len(matched) > 0, f"Expected non-empty pyproject extras for {profile_name}"

    # Shared profiles must keep independent backend extras in separate compile units (no cross-backend false conflicts).
    shared_profile = check_env_resolution.ENV_DIR / "torch-cu128-uv.toml"
    shared_data = check_env_resolution._load_toml(shared_profile)
    shared_pkgs, shared_constraints, shared_errs = check_env_resolution._parse_uv_profile(shared_profile, shared_data)
    assert shared_errs == []
    units = dict(
        check_env_resolution._build_profile_compile_units(
            shared_profile,
            shared_pkgs,
            shared_constraints,
            pyproject_extras,
        )
    )
    assert "anyaccomp" in units and "composers_assistant" in units
    assert any(r.startswith("transformers>=5") for r in units["anyaccomp"])
    assert not any(r.startswith("transformers==4.57") for r in units["anyaccomp"])
    assert any(r.startswith("transformers==4.57") for r in units["composers_assistant"])
    assert not any(r.startswith("transformers>=5") for r in units["composers_assistant"])


# ---------------------------------------------------------------------------
# P1-9: duplicate_audit bounds candidate pairs and marks audit incomplete on cap overflow
# ---------------------------------------------------------------------------
def test_p1_9_duplicate_audit_caps_are_bounded_and_flag_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert duplicate_audit.MAX_EXHAUSTIVE_PCM_ROWS == 512
    assert duplicate_audit.MAX_INDEXED_CANDIDATE_PAIRS == 50_000
    assert duplicate_audit.MAX_REPORTED_UNVERIFIED_PAIRS == 2_000
    assert duplicate_audit.MAX_LSH_CANDIDATE_PAIRS == 50_000

    # Force a tiny exhaustive PCM cap to verify exact_source_and_pcm rejects exceeding MAX_EXHAUSTIVE_PCM_ROWS.
    monkeypatch.setattr(duplicate_audit, "MAX_EXHAUSTIVE_PCM_ROWS", 2)
    with pytest.raises(ConfigError, match="exact_source_and_pcm"):
        duplicate_audit.validate_duplicate_audit_params({"method": "exact_source_and_pcm", "max_rows": 4})

    # Force max_candidate_pairs=1 on 4 identical files to verify indexed cap omission + incomplete audit flag.
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    rows = []
    for idx in range(4):
        wav = tmp_path / f"t{idx}.wav"
        sf.write(str(wav), tone, sr)
        rows.append({"id": f"r{idx}", "audio_path": str(wav), "split": "train"})
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,split\n" + "\n".join(f"{r['id']},{r['audio_path']},train" for r in rows) + "\n",
        encoding="utf-8",
    )
    summary = duplicate_audit.materialize_duplicate_audit(
        rows,
        ["id", "audio_path", "split"],
        {"method": "exact_source", "max_candidate_pairs": 1, "error_policy": "skip"},
        source=manifest,
        source_digest="1" * 64,
        source_count=len(rows),
        input_lineage_id="lin-cap",
        operation_id="op-cap",
        operation_index=1,
        run_dir=tmp_path / "audit_out",
        normalize_rows=lambda items: items,
        split_manifest=None,
        split_operation_index=None,
        split_operation_id=None,
    )
    report = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
    issue_codes = {str(item.get("code", "")) for item in report.get("diagnostics", {}).get("issues", [])}
    assert "indexed_pair_budget_exceeded" in issue_codes
    assert report.get("status") == "incomplete"
    assert report.get("diagnostics", {}).get("status") == "incomplete"
    assert report.get("methods", {}).get("source_sha256", {}).get("status") == "incomplete"
    assert len(report.get("candidates", [])) == 1


# ---------------------------------------------------------------------------
# P1-10: MixGRPO validates per-step is_stochastic, strictly descending dt, and positive variance
# ---------------------------------------------------------------------------
def test_p1_10_mix_grpo_validates_step_trace_integrity_and_variance() -> None:
    model = nn.Linear(2, 2)

    class _ConstScorer:
        def score(self, clips, **_kw):
            return [SimpleNamespace(score=1.0, breakdown={"r1": 1.0, "r2": 1.0}) for _ in clips]

    class _VaryScorer:
        def score(self, clips, **_kw):
            return [SimpleNamespace(score=float(i), breakdown={"r1": float(i), "r2": float(i)}) for i, _ in enumerate(clips)]

    def bad_stochastic_sampler(velocity, noise, *, steps, solver, sde_window, step_trace, generator):
        for idx in range(steps):
            # Lie about is_stochastic (always False even inside sde_window).
            step_trace.append(
                (noise.detach(), 1.0 - idx / steps, torch.zeros_like(noise), noise.detach(), -1.0 / steps, False)
            )
        return noise

    with pytest.raises(ConfigError, match="stochastic|window|step_trace"):
        flow_grpo.mix_grpo_step(
            model,
            lambda x, t: model(x),
            torch.zeros(4, 2),
            lambda z: torch.zeros(2, 4000) + z.mean(),
            _VaryScorer(),
            sampler=bad_stochastic_sampler,
            group_size=2,
            steps=4,
            sde_window_size=2,
            max_seconds=2.0,
            sample_rate=4000,
            latent_fps=5.0,
        )

    def bad_dt_sampler(velocity, noise, *, steps, solver, sde_window, step_trace, generator):
        win_start, win_end = sde_window
        for idx in range(steps):
            step_trace.append(
                (
                    noise.detach(),
                    1.0 - idx / steps,
                    torch.zeros_like(noise),
                    noise.detach(),
                    +0.25,  # Invalid non-descending positive dt!
                    bool(win_start <= idx < win_end),
                )
            )
        return noise

    with pytest.raises(ConfigError, match="dt|descending|step_trace"):
        flow_grpo.mix_grpo_step(
            model,
            lambda x, t: model(x),
            torch.zeros(4, 2),
            lambda z: torch.zeros(2, 4000) + z.mean(),
            _VaryScorer(),
            sampler=bad_dt_sampler,
            group_size=2,
            steps=4,
            sde_window_size=2,
            max_seconds=2.0,
            sample_rate=4000,
            latent_fps=5.0,
        )

    def valid_sampler(velocity, noise, *, steps, solver, sde_window, step_trace, generator):
        win_start, win_end = sde_window
        x = noise
        for idx in range(steps):
            is_s = bool(win_start <= idx < win_end)
            t_cur = 1.0 - idx / steps
            v_cur = velocity(x, t_cur)
            x_next = x - (1.0 / steps) * v_cur
            step_trace.append(
                (x.detach(), t_cur, v_cur.detach(), x_next.detach(), -1.0 / steps, is_s)
            )
            x = x_next
        return x

    # Non-positive variance_fn must be rejected before replay.
    with pytest.raises(ConfigError, match="variance"):
        flow_grpo.mix_grpo_step(
            model,
            lambda x, t: model(x),
            torch.zeros(4, 2),
            lambda z: torch.zeros(2, 4000) + z.mean(),
            _VaryScorer(),
            sampler=valid_sampler,
            variance_fn=lambda t, dt: torch.zeros_like(t),
            group_size=2,
            steps=4,
            sde_window_size=2,
            max_seconds=2.0,
            sample_rate=4000,
            latent_fps=5.0,
        )

    # Valid trace with constant rewards and diversity_penalty_weight=0 produces finite zero policy loss.
    loss, metrics = flow_grpo.mix_grpo_step(
        model,
        lambda x, t: model(x),
        torch.zeros(4, 2),
        lambda z: torch.zeros(2, 4000) + z.mean(),
        _ConstScorer(),
        sampler=valid_sampler,
        group_size=2,
        steps=4,
        sde_window_size=2,
        diversity_penalty_weight=0.0,
        max_seconds=2.0,
        sample_rate=4000,
        latent_fps=5.0,
        return_metrics=True,
    )
    assert torch.isfinite(loss)
    assert metrics["sde_steps"] == 2.0
    assert metrics["ode_steps"] == 2.0


# ---------------------------------------------------------------------------
# P1-11: Tinder preference store rejects path traversal and non-regular/symlink targets
# ---------------------------------------------------------------------------
def test_p1_11_tinder_feedback_rejects_escape_and_non_regular_target(tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    project_root.mkdir()
    outside = tmp_path / "outside.jsonl"

    with pytest.raises(ConfigError, match="project root"):
        preference_io.append_tinder_feedback_record(
            outside,
            assignment_id="a1",
            choice_label="l1",
            project_root=project_root,
        )

    dir_target = project_root / ".arrietty" / "not_a_file"
    dir_target.mkdir(parents=True)
    with pytest.raises(ConfigError, match="regular file"):
        preference_io.append_tinder_feedback_record(
            dir_target,
            assignment_id="a1",
            choice_label="l1",
            project_root=project_root,
        )

    # Try symlink check if OS permissions allow creating symlinks.
    link_path = project_root / ".arrietty" / "link.jsonl"
    try:
        os.symlink(outside, link_path)
    except OSError:
        return
    with pytest.raises(ConfigError, match="symlink|reparse|project root"):
        preference_io.append_tinder_feedback_record(
            link_path,
            assignment_id="a1",
            choice_label="l1",
            project_root=project_root,
        )


# ---------------------------------------------------------------------------
# P2-1: probe_layer_eq_profile works under torch.no_grad() and rejects torch.inference_mode()
# ---------------------------------------------------------------------------
def test_p2_1_probe_layer_eq_profile_grad_and_inference_mode_guards() -> None:
    net = nn.Sequential(nn.Linear(8, 8))
    pairs = {"high_air": [(torch.randn(2, 8), torch.randn(2, 8))]}

    with torch.no_grad():
        prof = peft_native.probe_layer_eq_profile(net, pairs, model_id="nograd-test", include_fisher=True)
    assert "0" in prof.layer_sensitivities

    with torch.inference_mode():
        with pytest.raises(ConfigError, match="inference_mode"):
            peft_native.probe_layer_eq_profile(net, pairs, model_id="infmode-test", include_fisher=True)


# ---------------------------------------------------------------------------
# P2-2: Measured EQ profile threads through MultiLoRASlot & classify_layer_eq
# ---------------------------------------------------------------------------
def test_p2_2_measured_eq_profile_routes_through_slot_and_classify(tmp_path: Path) -> None:
    prof = peft_native.MeasuredModelEqProfile(
        model_id="test-dit",
        axes=("high_air", "rhythm", "timbre"),
        layer_sensitivities={"layers.0.attn.q_proj": {"high_air": 0.9, "rhythm": 0.1, "timbre": 0.1}},
    )
    prof_path = prof.save_json(tmp_path / "eq_profile.json")
    stack = music_policies.MultiLoraStack(
        multilora_slots=(music_policies.MultiLoraSlot(adapter_path="a.safetensors"),),
        measured_eq_profile=prof_path,
    )
    assert stack.measured_eq_profile == prof_path
    ctrl = stack.controller()
    assert ctrl.measured_profile is not None

    weights = peft_native.parse_block_eq_bands({"high_air": 2.0, "rhythm": 0.5, "timbre": 0.5})
    measured_scale = peft_native.classify_layer_eq("layers.0.attn.q_proj", 8, weights, measured_profile=prof)
    heuristic_scale = peft_native.classify_layer_eq("layers.0.attn.q_proj", 8, weights, measured_profile=None)
    assert measured_scale > 1.2
    assert measured_scale != heuristic_scale


# ---------------------------------------------------------------------------
# P2-3: Core-safe audio_loudness works independently of torch / training
# ---------------------------------------------------------------------------
def test_p2_3_core_safe_audio_loudness_numpy_only() -> None:
    from arrietty import audio_loudness

    t = np.linspace(0.0, 1.0, audio_loudness.RATE, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.25 * np.sin(2.0 * np.pi * 1000.0 * t)] * 2, axis=0)
    lufs = audio_loudness.integrated_lufs(stereo)
    peak = audio_loudness.true_peak(stereo)
    assert -25.0 < lufs < -5.0
    assert 0.24 <= peak <= 0.27


# ---------------------------------------------------------------------------
# P2-4: YuE portable vendor source applies phase_offload_mode=cpu GC/cleanup
# ---------------------------------------------------------------------------
def test_p2_4_yue_portable_source_phase_offload() -> None:
    minimal_vendor = (
        'attn_implementation="flash_attention_2"\n'
        'model = torch.compile(model)\n'
        'model_stage2 = torch.compile(model_stage2)\n'
        '        prompt_ids = stage2_output\n'
        '    model.cpu()\n'
        '    del model\n'
        '    torch.cuda.empty_cache()\n'
        "print('Stage 2 DONE.\\n')\n"
        'run_n_segments = min(args.run_n_segments+1, len(lyrics))\n'
        'output_duration = prompt.shape[-1] // 50 // 6 * 6\n'
        'if output_duration*50 != prompt.shape[-1]:\n'
    )
    with_offload = yue_infer._portable_vendor_source(minimal_vendor, phase_offload_mode="cpu")
    without_offload = yue_infer._portable_vendor_source(minimal_vendor, phase_offload_mode="none")
    assert "del model_stage2" in with_offload
    assert "del model_stage2" not in without_offload


# ---------------------------------------------------------------------------
# P2-5: Slider training measures post-update calibration delta even for 1-step runs
# ---------------------------------------------------------------------------
def test_p2_5_slider_post_update_calibration_on_one_step_run(tmp_path: Path) -> None:
    torch.manual_seed(0)

    class _TinyDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.q_proj(x)

    model = _TinyDiT()

    def predict_fn(x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return model(x + cond)

    def encode_prompt(text: str) -> torch.Tensor:
        val = 0.5 if "bright" in text else (-0.5 if "dark" in text else 0.0)
        return torch.full((1, 4, 8), val)

    cfg = slider_training.SliderConfig(
        rank=4,
        alpha=8.0,
        steps=1,
        learning_rate=5e-2,
        target_scale=3.0,
        latent_source="paired_latents",
        min_delta_norm_check=1e-5,
    )
    summary = slider_training.train_slider_adapter(
        model,
        predict_fn,
        [slider_training.SliderContrastPair("bright", "dark", "neutral")],
        cfg,
        encode_prompt=encode_prompt,
        latent_shape=(1, 4, 8),
        target_modules=["q_proj"],
        base_latents=[torch.randn(1, 4, 8)],
        output_dir=tmp_path / "slider_out",
        device=torch.device("cpu"),
        seed=123,
    )
    assert summary["final_delta_norm"] > 1e-5
    assert summary["amplitude_calibration_ok"] is True


# ---------------------------------------------------------------------------
# P1-E: Open-Qwen-Music launch hook handles integer return count from quantize_frozen_linears_with_policy
# ---------------------------------------------------------------------------
def test_p1_e_open_qwen_music_hook_handles_int_quantize_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from arrietty.training import frozen_quantization, native_runner

    script_src = native_runner._open_qwen_music_launch_script().split("\n_install_nyquist_trim()\n")[0]

    def _run_hook(returned_count: int) -> None:
        fake_pkg = types.ModuleType("open_qwen_music")
        fake_render = types.ModuleType("open_qwen_music.render")
        fake_inf = types.ModuleType("open_qwen_music.render.inference")

        class _FakeRenderer:
            def __init__(self) -> None:
                self.backbone = nn.Linear(4, 4)

            def _refine(self, spectrum, use_refiner: bool = True):
                del use_refiner
                return spectrum

        fake_inf._FakeRenderer = _FakeRenderer
        fake_pkg.render = fake_render
        fake_render.inference = fake_inf
        monkeypatch.setitem(sys.modules, "open_qwen_music", fake_pkg)
        monkeypatch.setitem(sys.modules, "open_qwen_music.render", fake_render)
        monkeypatch.setitem(sys.modules, "open_qwen_music.render.inference", fake_inf)
        monkeypatch.setenv("ARRIETTY_OQM_QUANT_MODE", "int8")
        monkeypatch.setenv("ARRIETTY_OQM_PHASE_OFFLOAD", "none")
        monkeypatch.setenv("ARRIETTY_OQM_ALLOW_UNSUPPORTED_QUANT", "0")
        monkeypatch.setattr(
            frozen_quantization,
            "quantize_frozen_linears_with_policy",
            lambda *a, **kw: returned_count,
        )
        ns: dict = {}
        exec(script_src, ns)
        ns["_install_nyquist_trim"]()
        _FakeRenderer()

    # Positive integer count must succeed in strict mode.
    _run_hook(3)

    # Zero count must fail loudly in strict mode.
    with pytest.raises(RuntimeError, match="matched 0 frozen Linear modules"):
        _run_hook(0)
