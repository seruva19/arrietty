from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from arrietty.config import ConfigError, RunConfig
from arrietty.training import yue2, yue2_generate, yue2_runtime


def _config(**trainer_updates):
    trainer = dict(
        precision="fp32", optimizer_type="adamw", quantization_mode="none",
        device="cpu", batch_size=1, gradient_accumulation=2, epochs=1,
        learning_rate=1e-3, weight_decay=0.0, warmup_steps=0,
        scheduler_type="constant", max_grad_norm=100.0, resume_from=None,
        log_every=1, save_every=0,
    )
    trainer.update(trainer_updates)
    return SimpleNamespace(
        trainer=SimpleNamespace(**trainer),
        yue2=SimpleNamespace(objective="acoustic", cot="off", train_on_score=False),
        lora=SimpleNamespace(target_modules=[], rank=2, alpha=4, dropout=0.0, bias="none"),
        eval=SimpleNamespace(seed=7),
    )


def _generation_payload(tmp_path: Path, **yue2_updates):
    yue2_section = {"generation_mode": "base", **yue2_updates}
    return {
        "project_name": "yue2-generate",
        "output_dir": str(tmp_path / "runs"),
        "run_mode": "generate",
        "trainer": {
            "backend": "yue2", "model_variant": "YuE2-3B",
            "vendor_repo": str(tmp_path / "vendor"),
            "checkpoints_dir": str(tmp_path / "checkpoints"),
        },
        "yue2": yue2_section,
    }


def test_yue2_base_generation_config_does_not_require_adapter(tmp_path):
    config = RunConfig.from_dict(_generation_payload(tmp_path))
    assert config.yue2.generation_mode == "base"
    assert config.eval.adapter_path is None


def test_yue2_base_generation_config_rejects_ambiguous_adapter(tmp_path):
    payload = _generation_payload(tmp_path)
    payload["eval"] = {"adapter_path": str(tmp_path / "adapter")}
    with pytest.raises(ConfigError, match="must not set eval"):
        RunConfig.from_dict(payload)


def test_yue2_adapter_generation_still_requires_adapter(tmp_path):
    with pytest.raises(ConfigError, match="eval.adapter_path is required"):
        RunConfig.from_dict(_generation_payload(tmp_path, generation_mode="adapter"))


def test_yue2_base_generation_config_rejects_companion(tmp_path):
    with pytest.raises(ConfigError, match="nar_companion=none"):
        RunConfig.from_dict(_generation_payload(tmp_path, nar_companion="mothersuperior-v9"))


class BranchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Module()
        self.layer.self_attn = nn.ModuleDict({name: nn.Linear(2, 2) for name in ("q_proj", "k_proj", "v_proj", "o_proj")})
        self.layer.nar_self_attn = nn.ModuleDict({name: nn.Linear(2, 2) for name in ("q_proj", "k_proj", "v_proj", "o_proj")})
        self.vae2llm = nn.Linear(64, 2)
        self.llm2vae = nn.Linear(2, 64)


@pytest.mark.parametrize(
    ("objective", "included", "excluded"),
    [("semantic", ".self_attn.", ".nar_self_attn."),
     ("acoustic", ".nar_self_attn.", ".self_attn."),
     ("joint", ".self_attn.", None)],
)
def test_target_modules_select_objective_branch(objective, included, excluded):
    cfg = _config()
    cfg.yue2.objective = objective
    names = yue2_runtime.target_modules(BranchModel(), cfg)
    head_names = {"vae2llm", "llm2vae"}
    assert names and all(
        included in name or objective == "joint" or name in head_names for name in names
    )
    if excluded:
        assert not any(excluded in name for name in names)
    if objective == "joint":
        assert any(".self_attn." in name for name in names)
        assert any(".nar_self_attn." in name for name in names)
    if objective == "acoustic":
        assert head_names <= set(names)


def test_paired_target_discovery_covers_both_branches():
    cfg = _config()
    cfg.yue2.objective = "paired"
    names = yue2_runtime.target_modules(BranchModel(), cfg)
    assert any(".self_attn." in name and ".nar_self_attn." not in name for name in names)
    assert any(".nar_self_attn." in name for name in names)


def test_attach_adapter_freezes_base_and_rejects_bias(monkeypatch):
    captured = {}

    class LoraConfig:
        def __init__(self, **kwargs): captured.update(kwargs)

    def wrap(model, _config):
        for parameter in model.parameters(): parameter.requires_grad_(False)
        model.layer.self_attn["q_proj"].register_parameter("adapter", nn.Parameter(torch.ones(1)))
        return model

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=LoraConfig, get_peft_model=wrap))
    cfg = _config(); cfg.lora.target_modules = ["q_proj"]
    model = yue2_runtime.attach_adapter(BranchModel(), cfg)
    assert captured["bias"] == "none"
    assert captured["modules_to_save"] is None
    assert {"vae2llm", "llm2vae"} <= set(captured["target_modules"])
    assert [name for name, parameter in model.named_parameters() if parameter.requires_grad] == ["layer.self_attn.q_proj.adapter"]
    cfg.lora.bias = "all"
    with pytest.raises(ConfigError, match="bias=none"):
        yue2_runtime.attach_adapter(BranchModel(), cfg)


def test_training_optimization_runs_after_peft_and_preserves_trainable_lora(monkeypatch):
    order = []

    def attach(base, _config):
        order.append("attach")
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        base.register_parameter("lora_adapter", nn.Parameter(torch.ones(1)))
        return base

    def optimize(model, _config, **_kwargs):
        order.append("optimize")
        assert model.lora_adapter.requires_grad
        assert not any(
            parameter.requires_grad
            for name, parameter in model.named_parameters()
            if name != "lora_adapter"
        )
        model.base_was_quantized = True
        return 1

    monkeypatch.setattr(yue2, "attach_adapter", attach)
    monkeypatch.setattr("arrietty.training.model_optimization.apply_model_optimization", optimize)
    cfg = _config(quantization_mode="int8")

    model = yue2._optimized_adapter(BranchModel(), cfg, torch, lambda *args: None)

    assert order == ["attach", "optimize"]
    assert model.base_was_quantized
    assert model.lora_adapter.requires_grad


def test_yue2_installs_block_swap_on_decoder_layer_sequence(monkeypatch):
    class TinyYuE(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])

    captured = {}
    monkeypatch.setattr(yue2, "attach_adapter", lambda model, _config: model)
    monkeypatch.setattr(
        "arrietty.training.model_optimization.apply_model_optimization",
        lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        "arrietty.training.block_swap.install_transformer_block_swap",
        lambda model, blocks, config, **kwargs: captured.update(
            model=model, blocks=tuple(blocks), config=config, kwargs=kwargs
        ),
    )
    cfg = _config(block_swap_count=1)
    base = TinyYuE()
    model = yue2._optimized_adapter(base, cfg, torch, lambda *args: None)

    assert captured["model"] is model
    assert captured["blocks"] == tuple(base.model.layers)
    assert captured["kwargs"]["device"] == torch.device("cpu")


def test_adapter_metadata_round_trip_and_epoch_resume(tmp_path, monkeypatch):
    class Saved:
        def save_pretrained(self, path, **kwargs):
            (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

    cfg = _config()
    path = tmp_path / "epoch-0002"
    identities = {"mot": {"id": "base"}, "vae": {"id": "vae"}}
    runtime_sha256 = "runtime-digest"
    yue2_runtime.save_adapter(Saved(), path, cfg, conditioning="text", step=5, epoch=2,
                              weights=identities, runtime_sha256=runtime_sha256)
    metadata = yue2_runtime.adapter_metadata(path)
    assert (metadata["objective"], metadata["conditioning"], metadata["step"], metadata["epoch"]) == ("acoustic", "text", 5, 2)
    assert metadata["format_version"] == 5
    assert metadata["lora_targets"] == ["k_proj", "o_proj", "q_proj", "v_proj"]
    assert metadata["nar_companion"] is None and metadata["semantic_encoder"] is None
    assert metadata["weights"] == identities
    assert metadata["runtime_sha256"] == runtime_sha256
    assert (metadata["ar_loss_weight"], metadata["nar_loss_weight"], metadata["score_dropout"]) == (1.0, 1.0, 0.0)

    optimizer = SimpleNamespace(state_dict=lambda: {"value": 1})
    scheduler = SimpleNamespace(state_dict=lambda: {"value": 2})
    fingerprints = {"dataset_sha256": "dataset", "split_sha256": "split", "training_sha256": "training"}
    yue2._save(Saved(), path, optimizer, scheduler, cfg, "text", 2, 5,
               identities, runtime_sha256, fingerprints=fingerprints)
    loaded = {}
    target_optimizer = SimpleNamespace(load_state_dict=lambda state: loaded.setdefault("optimizer", state))
    target_scheduler = SimpleNamespace(load_state_dict=lambda state: loaded.setdefault("scheduler", state))
    peft = SimpleNamespace(load_peft_weights=lambda *a, **k: {"adapter": torch.ones(1)},
                           set_peft_model_state_dict=lambda model, state: loaded.setdefault("adapter", state))
    monkeypatch.setitem(sys.modules, "peft", peft)
    cfg.trainer.resume_from = path
    epoch, step = yue2._resume(object(), target_optimizer, target_scheduler, cfg, "text",
                               lambda *a: None, identities, runtime_sha256,
                               fingerprints=fingerprints)
    assert (epoch, step) == (2, 5)
    assert loaded["optimizer"] == {"value": 1} and loaded["scheduler"] == {"value": 2}
    cfg.yue2.cot = "full"
    with pytest.raises(ConfigError, match="cot differs"):
        yue2._resume(object(), target_optimizer, target_scheduler, cfg, "text",
                     lambda *a: None, identities, runtime_sha256)
    cfg.yue2.cot = "off"
    cfg.yue2.train_on_score = True
    with pytest.raises(ConfigError, match="train_on_score differs"):
        yue2._resume(object(), target_optimizer, target_scheduler, cfg, "text",
                     lambda *a: None, identities, runtime_sha256)
    cfg.yue2.train_on_score = False
    cfg.yue2.ar_loss_weight = 2.0
    with pytest.raises(ConfigError, match="ar_loss_weight differs"):
        yue2._resume(object(), target_optimizer, target_scheduler, cfg, "text",
                     lambda *a: None, identities, runtime_sha256)


def _paired_config():
    cfg = _config()
    cfg.yue2 = SimpleNamespace(
        objective="paired", cot="off", train_on_score=False,
        ar_rank=8, ar_alpha=12, ar_learning_rate=2e-4, ar_steps=101, ar_scale=0.55,
        nar_rank=24, nar_alpha=36, nar_learning_rate=3e-4, nar_steps=202, nar_scale=0.9,
        ar_target_modules=["q_proj", "k_proj"],
        nar_target_modules=["q_proj", "k_proj", "down_proj"],
        ar_manifest_csv=None, nar_manifest_csv=None,
        regularizer_fraction=0.25,
    )
    return cfg


def test_paired_stage_configs_are_independent_and_exact():
    cfg = _paired_config()
    cfg.yue2.nar_disk_kv_cache = True
    ar = yue2._paired_stage_config(cfg, "ar")
    nar = yue2._paired_stage_config(cfg, "nar")

    assert (ar.yue2.objective, ar.lora.rank, ar.lora.alpha) == ("semantic", 8, 12)
    assert (ar.trainer.learning_rate, ar.yue2.max_train_steps) == (2e-4, 101)
    assert ar.yue2.regularizer_fraction == 0.25
    assert (nar.yue2.objective, nar.lora.rank, nar.lora.alpha) == ("acoustic", 24, 36)
    assert (nar.trainer.learning_rate, nar.yue2.max_train_steps) == (3e-4, 202)
    assert nar.yue2.regularizer_fraction == 0.0
    assert ar.yue2.nar_disk_kv_cache is False
    assert nar.yue2.nar_disk_kv_cache is True
    assert cfg.yue2.objective == "paired" and cfg.lora.rank == 2


@pytest.mark.parametrize(("key", "invalid_value", "diagnostic"), [
    ("settings", [], "settings requires exactly AR and NAR"),
    ("dialects", {"ar": "peft-lora-v1"}, "dialects requires exactly AR and NAR"),
    ("stages", {"ar": {}, "nar": {}}, "AR stage provenance differs"),
    ("adapters", {"ar": "../outside", "nar": "nar_adapter"}, "paths must stay inside"),
    ("rank", True, "rank/alpha must be positive integers"),
    ("rank", 9, "rank/alpha metadata differs"),
])
def test_paired_bundle_round_trip_preserves_settings_and_strict_members(tmp_path, key, invalid_value, diagnostic):
    class Saved:
        def __init__(self, rank, alpha):
            self.peft_config = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha}

        def save_pretrained(self, path, **kwargs):
            (Path(path) / "adapter_config.json").write_text(json.dumps(self.peft_config), encoding="utf-8")

    cfg = _paired_config()
    bundle = tmp_path / "final_adapter"
    identities = {"mot": {"id": "base"}, "vae": {"id": "vae"}}
    for branch in ("ar", "nar"):
        stage = yue2._paired_stage_config(cfg, branch)
        yue2_runtime.save_adapter(
            Saved(stage.lora.rank, stage.lora.alpha), bundle / f"{branch}_adapter", stage, conditioning="semantic",
            step=getattr(cfg.yue2, f"{branch}_steps"), epoch=1,
            weights=identities, runtime_sha256="runtime",
        )
    saved = yue2_runtime.save_paired_bundle(
        bundle, cfg, weights=identities, runtime_sha256="runtime",
    )

    assert saved["settings"] == {
        "ar": {"rank": 8, "alpha": 12, "learning_rate": 2e-4, "steps": 101, "scale": 0.55,
               "target_modules": ["k_proj", "q_proj"], "manifest_csv": ""},
        "nar": {"rank": 24, "alpha": 36, "learning_rate": 3e-4, "steps": 202, "scale": 0.9,
                "target_modules": ["down_proj", "k_proj", "q_proj"], "manifest_csv": ""},
    }
    components = yue2_runtime.resolve_adapter_components(tmp_path)
    assert [(branch, path.name) for branch, path, _metadata in components] == [
        ("ar", "ar_adapter"), ("nar", "nar_adapter"),
    ]

    pair_path = bundle / "arrietty_adapter.json"
    malformed = json.loads(pair_path.read_text(encoding="utf-8"))
    if key == "rank":
        malformed["settings"]["ar"][key] = invalid_value
    else:
        malformed[key] = invalid_value
    pair_path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ConfigError, match=diagnostic):
        yue2_runtime.resolve_adapter_components(bundle)
    pair_path.write_text(json.dumps(saved), encoding="utf-8")

    peft_path = bundle / "ar_adapter" / "adapter_config.json"
    original_config = peft_path.read_text(encoding="utf-8")
    peft_config = json.loads(original_config)
    peft_config["r"] += 1
    peft_path.write_text(json.dumps(peft_config), encoding="utf-8")
    with pytest.raises(ConfigError, match="AR PEFT rank/alpha differs"):
        yue2_runtime.resolve_adapter_components(bundle)
    peft_path.write_text(original_config, encoding="utf-8")

    nar_metadata_path = bundle / "nar_adapter" / "arrietty_adapter.json"
    nar_metadata = json.loads(nar_metadata_path.read_text(encoding="utf-8"))
    nar_metadata["adapter_branch"] = "ar"
    nar_metadata_path.write_text(json.dumps(nar_metadata), encoding="utf-8")
    with pytest.raises(ConfigError, match="NAR member targets the wrong branch"):
        yue2_runtime.resolve_adapter_components(bundle)


def test_scaled_merge_applies_each_scale_before_merge(monkeypatch, tmp_path):
    calls = []

    class Layer:
        def scale_layer(self, scale):
            calls.append(("scale", scale))

    class Adapted:
        def __init__(self, base, path):
            self.base, self.path, self.layer = base, path, Layer()

        def modules(self):
            return [self, self.layer]

        def merge_and_unload(self):
            calls.append(("merge", self.path))
            return SimpleNamespace(eval=lambda: (self.base, self.path))

    peft = SimpleNamespace(PeftModel=SimpleNamespace(
        from_pretrained=lambda base, path: Adapted(base, path),
    ))
    monkeypatch.setitem(sys.modules, "peft", peft)
    first = yue2_generate._merge_scaled_adapter("base", tmp_path / "ar", 0.5)
    second = yue2_generate._merge_scaled_adapter(first, tmp_path / "nar", 1.25)

    assert calls == [
        ("scale", 0.5), ("merge", str(tmp_path / "ar")),
        ("scale", 1.25), ("merge", str(tmp_path / "nar")),
    ]
    assert second == (("base", str(tmp_path / "ar")), str(tmp_path / "nar"))
    assert yue2_generate._merge_scaled_adapter("base", tmp_path / "ar", 0.0) == "base"


class _FlatNarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        layer = nn.Module()
        layer.nar_self_attn = nn.Module()
        layer.nar_self_attn.q_proj = nn.Linear(2, 2, bias=False)
        self.model.layers = nn.ModuleList([layer])
        self.vae2llm = nn.Linear(2, 2, bias=False)
        self.llm2vae = nn.Linear(2, 2, bias=False)
        for parameter in self.parameters():
            nn.init.constant_(parameter, 1.0)


def _flat_nar_adapter(path, *, wrong_branch=False):
    from safetensors.torch import save_file

    path.mkdir()
    target = (
        "model.layers.0.self_attn.q_proj" if wrong_branch
        else "model.layers.0.nar_self_attn.q_proj"
    )
    tensors = {}
    for name in (target, "vae2llm", "llm2vae"):
        tensors[f"{name}.lora_A"] = torch.tensor([[1.0, 2.0]])
        tensors[f"{name}.lora_B"] = torch.tensor([[3.0], [4.0]])
    save_file(tensors, str(path / "lora.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({
        "rank": 1, "alpha": 2.0, "dropout": 0.0, "include_heads": True,
        "tensors": 6, "base_model": "test/tiny-yue2",
    }), encoding="utf-8")


def test_flat_nar_adapter_uses_alpha_rank_scale_for_blocks_and_heads(tmp_path):
    adapter = tmp_path / "nar"
    _flat_nar_adapter(adapter)
    base, midpoint, full = _FlatNarModel(), _FlatNarModel(), _FlatNarModel()
    yue2_runtime.apply_flat_adapter(base, adapter, 0.0)
    yue2_runtime.apply_flat_adapter(midpoint, adapter, 0.5)
    yue2_runtime.apply_flat_adapter(full, adapter, 1.0)
    delta = torch.tensor([[3.0, 6.0], [4.0, 8.0]]) * 2.0

    for name in (
        "model.layers.0.nar_self_attn.q_proj", "vae2llm", "llm2vae",
    ):
        base_weight = base.get_submodule(name).weight
        midpoint_weight = midpoint.get_submodule(name).weight
        full_weight = full.get_submodule(name).weight
        assert torch.equal(base_weight, torch.ones_like(base_weight))
        assert torch.equal(full_weight, base_weight + delta)
        assert torch.equal(midpoint_weight, base_weight + 0.5 * delta)

    metadata = yue2_runtime.adapter_metadata(adapter)
    assert (metadata["adapter_branch"], metadata["dialect"]) == (
        "nar", "yue2-flat-lora-v1",
    )
    assert metadata["lora"] == {"rank": 1, "alpha": 2.0, "dropout": 0.0}


def test_flat_adapter_rejects_tensors_from_the_wrong_branch(tmp_path):
    adapter = tmp_path / "wrong"
    _flat_nar_adapter(adapter, wrong_branch=True)
    with pytest.raises(ConfigError, match="targets the wrong branch"):
        yue2_runtime.load_flat_adapter(adapter)


def test_joint_loss_weights_and_drops_score_payload_deterministically(monkeypatch):
    from arrietty.training import yue2_objective

    calls = {}
    def acoustic(model, prefix, *args, **kwargs):
        calls["prefix"] = prefix
        return torch.tensor(4.0)
    def semantic(model, ids, labels, *args):
        calls["ids"] = ids.tolist()
        calls["labels"] = labels.tolist()
        return torch.tensor(3.0)
    monkeypatch.setattr(yue2_objective, "acoustic_loss", acoustic)
    monkeypatch.setattr(yue2_objective, "semantic_loss", semantic)
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.tensor(0.0))
    cfg = _config()
    cfg.yue2 = SimpleNamespace(objective="joint", gradient_checkpointing=False, ar_loss_weight=2.0,
                               nar_loss_weight=0.5, score_dropout=0.5, ar_kl_weight=0.0)
    item = {"prefix_ids": [1, 2, 3], "score_dropout_prefix_ids": [1, 3],
            "input_ids": [1, 2, 3, 4], "labels": [-100, -100, -100, 4],
            "score_dropout_input_ids": [1, 3, 4], "score_dropout_labels": [-100, -100, 4],
            "latents": torch.zeros(1, 64), "semantic_tokens": [0]}
    model = nn.Linear(1, 1).train()
    assert yue2._loss(model, item, cfg).item() == pytest.approx(8.0)
    assert calls == {"prefix": [1, 3], "ids": [[1, 3, 4]], "labels": [[-100, -100, 4]]}


def test_partial_accumulation_uses_actual_group_size(tmp_path, monkeypatch):
    class Tiny(nn.Module):
        def __init__(self): super().__init__(); self.weight = nn.Parameter(torch.tensor(1.0))
        @classmethod
        def from_pretrained(cls, *args, **kwargs): return cls()

    module = ModuleType("yue2.modeling_yue2"); module.YuE2ForCausalLM = Tiny
    package = ModuleType("yue2"); package.__path__ = []
    monkeypatch.setitem(sys.modules, "yue2", package)
    monkeypatch.setitem(sys.modules, "yue2.modeling_yue2", module)
    monkeypatch.setattr(yue2, "import_runtime", lambda config: package)
    monkeypatch.setattr(yue2, "model_paths", lambda config: (tmp_path, tmp_path))
    monkeypatch.setattr(yue2, "checkpoint_identities", lambda *args: {"mot": {}, "vae": {}})
    monkeypatch.setattr(yue2, "runtime_identity", lambda config: "runtime")
    examples = [
        {"value": value, "source_group": f"row:{index}", "source_group_explicit": False,
         "split": None, "row_number": index, "audio_path": None, "semantic_tokens": [index]}
        for index, value in enumerate([1.0, 3.0, 9.0], 1)
    ]
    monkeypatch.setattr(yue2, "_prepare", lambda *args, **kwargs: (examples, "text"))
    monkeypatch.setattr(yue2, "attach_adapter", lambda model, config: model)
    monkeypatch.setattr(yue2, "_loss", lambda model, item, config: model.weight * item["value"])
    monkeypatch.setattr(yue2, "_save", lambda *args, **kwargs: None)
    gradients = []

    class CaptureOptimizer:
        def __init__(self, params, **kwargs): self.params = list(params)
        def zero_grad(self, set_to_none=True):
            for parameter in self.params: parameter.grad = None
        def step(self): gradients.append(float(self.params[0].grad))
        def state_dict(self): return {}

    class Scheduler:
        def step(self): pass
        def get_last_lr(self): return [1e-3]
        def state_dict(self): return {}

    monkeypatch.setattr(torch.optim, "AdamW", CaptureOptimizer)
    import arrietty.training.lr_schedule as schedules
    monkeypatch.setattr(schedules, "build_lr_scheduler", lambda *a, **k: Scheduler())
    cfg = _config()
    torch.manual_seed(cfg.eval.seed)
    order = torch.randperm(3).tolist()
    expected = [( [1.0, 3.0, 9.0][order[0]] + [1.0, 3.0, 9.0][order[1]] ) / 2,
                [1.0, 3.0, 9.0][order[2]]]
    yue2.train_yue2_lora(cfg, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)
    assert gradients == expected


@pytest.mark.parametrize("field,value,message", [
    ("precision", "fp16", "bf16 or fp32"),
])
def test_training_rejects_unsupported_modes(tmp_path, monkeypatch, field, value, message):
    package = ModuleType("yue2"); package.__path__ = []
    modeling = ModuleType("yue2.modeling_yue2"); modeling.YuE2ForCausalLM = object
    monkeypatch.setitem(sys.modules, "yue2", package)
    monkeypatch.setitem(sys.modules, "yue2.modeling_yue2", modeling)
    monkeypatch.setattr(yue2, "import_runtime", lambda config: package)
    cfg = _config(**{field: value})
    with pytest.raises(ConfigError, match=message):
        yue2.train_yue2_lora(cfg, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


def _generation_config(tmp_path):
    cfg = _config()
    cfg.trainer.device = "cpu"
    cfg.eval = SimpleNamespace(adapter_path=tmp_path / "adapter", audio_output=tmp_path / "out.wav",
                               seed=4, style_prompt="style", lyrics="words", duration_seconds=1.0)
    cfg.yue2 = SimpleNamespace(cot="off", abc="", guidance_scale=1.0, generation_mode="adapter",
                               max_new_tokens=8,
                               min_new_tokens=1, temperature=1.0, top_p=.9, top_k=5,
                               repetition_penalty=1.0, ode_steps=2)
    return cfg


@pytest.mark.parametrize("conditioning", ["text", "semantic"])
def test_generation_routes_by_adapter_conditioning(tmp_path, monkeypatch, conditioning):
    calls = []
    pipeline_options = {}
    adapter = tmp_path / "adapter"; adapter.mkdir(); (adapter / "adapter_config.json").write_text("{}")
    model_dir = tmp_path / "model"; vae_dir = tmp_path / "vae"; vae_dir.mkdir()
    (vae_dir / "config.json").write_text(json.dumps({"sample_rate": 48000, "downsampling_ratio": 1920}))

    class Plan:
        prefix = [1]; truncated = False
        def save(self, path): Path(path).mkdir(parents=True)
    class Pipe:
        def __init__(self, *a, **k):
            pipeline_options.update(k)
            self.weights = {"mot": {"id": "base"}, "vae": {"id": "vae"}}
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def _load_model(self): return object()
        def plan(self, **kwargs): calls.append("plan"); return Plan()
        def generate_semantic(self, plan, sampling): calls.append("semantic"); return SimpleNamespace(tokens=[2], truncated=False)
        def synthesize(self, semantic): calls.append("synthesize"); return np.zeros((1, 64), np.float32)
        def decode(self, latents): return np.zeros(100, np.float32)
    package = ModuleType("yue2"); package.YuE2Pipeline = Pipe
    protocol = ModuleType("yue2.protocol"); protocol.GenerationConfig = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "yue2", package); monkeypatch.setitem(sys.modules, "yue2.protocol", protocol)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(
        from_pretrained=lambda base, path: SimpleNamespace(merge_and_unload=lambda: SimpleNamespace(eval=lambda: object())))))
    monkeypatch.setattr(yue2_generate, "import_runtime", lambda config: None)
    monkeypatch.setattr(yue2_generate, "adapter_path", lambda path: Path(path))
    monkeypatch.setattr(yue2_generate, "adapter_metadata", lambda path: {
        "conditioning": conditioning, "weights": {"mot": {"id": "base"}, "vae": {"id": "vae"}},
        "runtime_sha256": "runtime",
    })
    monkeypatch.setattr(yue2_generate, "runtime_identity", lambda config: "runtime")
    monkeypatch.setattr(yue2_generate, "model_paths", lambda config: (model_dir, vae_dir))
    monkeypatch.setattr(yue2_generate, "_text_latents", lambda *args: calls.append("text") or np.zeros((1, 64), np.float32))
    cfg = _generation_config(tmp_path)
    cfg.trainer.phase_offload_mode = "cpu"
    yue2_generate.generate(cfg, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)
    assert pipeline_options["offload_ar"] is True
    assert ("text" in calls) == (conditioning == "text")
    assert ("semantic" in calls and "synthesize" in calls) == (conditioning == "semantic")


def test_base_generation_uses_released_semantic_path_without_loading_adapter(tmp_path, monkeypatch):
    calls = []
    model_dir = tmp_path / "model"
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    (vae_dir / "config.json").write_text(
        json.dumps({"sample_rate": 48_000, "downsampling_ratio": 1920}), encoding="utf-8",
    )

    class Plan:
        prefix = [1]
        truncated = False

        def save(self, path):
            Path(path).mkdir(parents=True)

    class Pipe:
        def __init__(self, *args, **kwargs):
            self.weights = {"mot": {"id": "base"}, "vae": {"id": "vae"}}
            self._model = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def _load_model(self):
            calls.append("load-base")
            self._model = object()
            return self._model

        def plan(self, **kwargs):
            calls.append(("plan", kwargs))
            return Plan()

        def generate_semantic(self, _plan, *, sampling):
            calls.append(("semantic", sampling))
            return SimpleNamespace(tokens=[2], truncated=False)

        def synthesize(self, semantic):
            calls.append(("synthesize", semantic.tokens))
            return np.zeros((25, 64), np.float32)

        def decode(self, latents):
            return np.ones((100, 2), np.float32) * 0.01

    package = ModuleType("yue2")
    package.YuE2Pipeline = Pipe
    protocol = ModuleType("yue2.protocol")
    protocol.GenerationConfig = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "yue2", package)
    monkeypatch.setitem(sys.modules, "yue2.protocol", protocol)
    monkeypatch.setattr(yue2_generate, "import_runtime", lambda config: None)
    monkeypatch.setattr(yue2_generate, "model_paths", lambda config: (model_dir, vae_dir))
    monkeypatch.setattr(yue2_generate, "_text_latents", lambda *_args: (_ for _ in ()).throw(
        AssertionError("base generation must not use experimental text-only NAR")
    ))
    cfg = _generation_config(tmp_path)
    cfg.eval.adapter_path = None
    cfg.yue2.generation_mode = "base"

    yue2_generate.generate(
        cfg, run_dir=tmp_path, log_event=lambda *args: None, update_metrics=lambda *args: None,
    )

    assert "load-base" in calls
    semantic = next(call for call in calls if isinstance(call, tuple) and call[0] == "semantic")
    assert semantic[1]["max_tokens"] == 8
    assert semantic[1]["min_tokens"] == 1
    assert ("synthesize", [2]) in calls
    generation = json.loads((tmp_path / "out-artifacts" / "generation.json").read_text())
    assert generation["generation_mode"] == "base"
    assert generation["conditioning"] == "semantic"
    assert generation["audio_subtype"] == "PCM_16"
    assert generation["adapter"] is None


def test_base_generation_rejects_adapter_or_companion(tmp_path):
    cfg = _generation_config(tmp_path)
    cfg.yue2.generation_mode = "base"
    with pytest.raises(ConfigError, match="must not set eval.adapter_path"):
        yue2_generate.generate(
            cfg, run_dir=tmp_path, log_event=lambda *args: None, update_metrics=lambda *args: None,
        )
    cfg.eval.adapter_path = None
    cfg.yue2.nar_companion = "mothersuperior-v9"
    with pytest.raises(ConfigError, match="nar_companion=none"):
        yue2_generate.generate(
            cfg, run_dir=tmp_path, log_event=lambda *args: None, update_metrics=lambda *args: None,
        )


def test_adapter_identity_mismatch_is_rejected():
    metadata = {
        "weights": {"mot": {"sha": "trained"}, "vae": {"sha": "vae"}},
        "runtime_sha256": "runtime-a",
    }
    with pytest.raises(ConfigError, match="mot checkpoint identity"):
        yue2_runtime.verify_adapter_identities(
            metadata, {"mot": {"sha": "other"}, "vae": {"sha": "vae"}}, "runtime-a"
        )
    with pytest.raises(ConfigError, match="runtime identity"):
        yue2_runtime.verify_adapter_identities(
            metadata, metadata["weights"], "runtime-b"
        )


def test_old_adapter_metadata_without_identities_is_rejected(tmp_path):
    path = tmp_path / "adapter"
    path.mkdir()
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (path / "arrietty_adapter.json").write_text(json.dumps({
        "format_version": 1, "backend": "yue2",
        "source_revision": yue2_runtime.SOURCE_REVISION,
    }), encoding="utf-8")
    with pytest.raises(ConfigError, match="supported Arrietty"):
        yue2_runtime.adapter_metadata(path)
