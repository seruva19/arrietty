import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError, LoraConfig, RunConfig
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import lora_utils as lora
from arrietty.training import peft_native as native
from arrietty.training.flow_losses import PowerEMA
from arrietty.training.preference_losses import crpo_flow_dpo_loss, simpo_loss


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        yield


def inject(model, kind, targets=("0",), **kwargs):
    lora.freeze_module(model)
    return lora.apply_lora_adapters(
        model, target_modules=list(targets), rank=2, alpha=4, dropout=0, bias_mode="none", adapter_kind=kind, **kwargs,
    )


@pytest.mark.parametrize("kind", ["lora", "dora", "lokr", "loha", "oft", "lora_xs"])
def test_adapter_identity_update_and_checkpoint(kind, tmp_path):
    model = nn.Sequential(nn.Linear(6, 8))
    x = torch.randn(4, 6)
    original = model(x).detach()
    assert inject(model, kind) == ["0"]
    if kind == "lora":
        assert type(model[0]) is lora.LoRALinear
    torch.testing.assert_close(model(x), original)
    model(x).square().mean().backward()
    lora.build_sota_optimizer(model).step()
    expected = model(x).detach()
    assert not torch.equal(original, expected)
    with native.adapters_disabled(model):
        torch.testing.assert_close(model(x), original)
    path = lora.save_final_lora_adapter(model=model, run_dir=tmp_path, metadata={})
    if kind == "lora":
        model[0].base.bias.requires_grad_(True)
        lora.load_lora_state(model, path)
        model[0].base.bias.requires_grad_(False)
    with torch.no_grad():
        for param in lora.iter_trainable_parameters(model):
            param.zero_()
    assert lora.load_lora_state(model, path) == ["0"]
    torch.testing.assert_close(model(x), expected)


@pytest.mark.parametrize("optimizer", ["muon", "came", "adamw", "adafactor"])
def test_pissa_rank_stabilization_and_loraplus(optimizer):
    model = nn.Sequential(nn.Linear(4, 4))
    x = torch.randn(3, 4)
    baseline = model(x).detach()
    inject(model, "lora", init_mode="pissa", use_rslora=True)
    assert model[0].scaling == pytest.approx(4 / 2**0.5)
    assert model[0].initial_B.norm() > 0
    torch.testing.assert_close(model(x), baseline)
    opt = lora.build_sota_optimizer(model, optimizer, learning_rate=0.001, loraplus_lr_ratio=3)
    assert [g["lr"] for g in opt.param_groups] == [0.001, 0.003]
    model(x).sum().backward()
    opt.step()
    assert torch.isfinite(model(x)).all() and not torch.equal(model(x), baseline)


def test_scopes_and_fisher():
    model = nn.Module()
    model.blocks = nn.ModuleList(nn.Sequential(nn.Linear(4, 4)) for _ in range(3))
    selected = inject(model, "dora", block_scope="style", fisher_ppx_enabled=True,
                      fisher_batches=[torch.ones(1, 4)],
                      fisher_loss_fn=lambda m, x: (m.blocks[0](x) + 10 * m.blocks[1](x)).sum())
    assert selected == ["blocks.0.0", "blocks.1.0"]
    assert model.fisher_rank_map == {"blocks.0.0": 1, "blocks.1.0": 3}
    assert isinstance(model.blocks[2][0], nn.Linear)
    with pytest.raises(ConfigError, match="calibration"):
        inject(nn.Sequential(nn.Linear(2, 2)), "lora", fisher_ppx_enabled=True)


def test_scoped_symbolic_projections():
    from arrietty.training import aria, notochord

    aria_model = nn.Module()
    aria_model.encode_layers = nn.ModuleList(
        nn.ModuleDict({key: nn.Linear(4, 4) for key in aria.TARGET_FAMILIES}) for _ in range(3)
    )
    selected = aria.inject_aria_lora(
        aria_model, rank=2, alpha=4, dropout=0, adapter_kind="oft", block_scope="timbre",
    )
    assert set(selected) == {f"encode_layers.2.{key}" for key in aria.TARGET_FAMILIES}
    before = aria._training_state_audit(aria_model)
    aria_model.encode_layers[2].mixed_qkv(torch.randn(1, 4)).sum().backward()
    lora.build_sota_optimizer(aria_model).step()
    native.validate_effective_update(aria_model)
    assert before["frozen_sha256"] == aria._training_state_audit(aria_model)["frozen_sha256"]

    config = SimpleNamespace(lora=LoraConfig(adapter_kind="lokr", block_scope="style", rank=2))
    recurrent = nn.Module()
    recurrent.time_emb = nn.ModuleDict({"proj": nn.Linear(4, 4)})
    recurrent.end_proj = nn.Linear(4, 4)
    assert notochord._inject_lora(recurrent, config) == ["time_emb.proj"]
    assert isinstance(recurrent.time_emb.proj, native.LoKrLinear)
    assert isinstance(recurrent.end_proj, nn.Linear)


def test_8bit_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    with pytest.raises(ConfigError, match="bitsandbytes"):
        lora.build_sota_optimizer(nn.Linear(4, 4), "adamw8bit")


def test_catalog_compiles_shared_policies(tmp_path):
    root = Path(__file__).parents[1]
    definitions = _node_type_map(root)
    policies = {
        "multilora_stack": {"slot_1_adapter_path": "one", "slot_1_dit_scale": 0.75, "multilora_merge_method": "ties"},
        "reward_scorer": {"reward_components": "dsp_loudness, dsp_structure"},
        "preference_rl": {"preference_rl_enabled": True, "simpo_beta": 1.7},
    }
    sinks = [d for d in definitions.values() if d["role"] in ("training_sink", "inference_sink") and d.get("backend")]
    assert len({d["backend"] for d in sinks}) >= 146
    for sink in sinks:
        assert policies.keys() <= {port["key"] for port in sink["inputs"] if not port.get("required", True)}
    graph = json.loads((root / "configs/diffrhythm2/workflow-training.json").read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    options = dict(adapter_kind="dora", use_rslora=True, init_mode="pissa", block_scope="style",
                   fisher_ppx_enabled=True, ema_mode="power", ema_power=0.12, dop_enabled=True, anchor_alpha=0.2)
    nodes["lora"]["params"].update(options, fisher_rank_map='{"blocks.0.q_proj": 2}')
    nodes["optimizer"]["params"].update(optimizer_type="came", loraplus_lr_ratio=3)
    for name, params in policies.items():
        graph["nodes"].append(dict(id=name, type=name, params=params))
        graph["edges"].append(dict(source=name, source_port=name, target="trainer", target_port=name))
    payload = compile_graph_spec(graph, tmp_path).config_payload
    cfg = RunConfig.from_dict(payload, base_dir=tmp_path)
    assert cfg.trainer.optimizer_type == "came"
    assert cfg.lora == LoraConfig.from_dict(payload["lora"])
    assert options.items() <= cfg.to_dict()["lora"].items()
    assert cfg.lora.loraplus_lr_ratio == 3 and cfg.lora.fisher_rank_map == {"blocks.0.q_proj": 2}
    assert cfg.multilora_stack.controller().scales("dit") == [0.75]
    assert cfg.reward_scorer.scorer().config.reward_components == ("dsp_loudness", "dsp_structure")
    assert cfg.preference_rl.objective("lm").keywords["beta"] == 1.7
    restored = RunConfig.from_dict(cfg.to_dict(), base_dir=tmp_path)
    for name in policies:
        assert getattr(restored, name) == getattr(cfg, name)
    assert LoraConfig.from_dict({}) == LoraConfig()

    inference = json.loads((root / "configs/diffrhythm2/workflow-inference.json").read_text(encoding="utf-8"))
    for name, params in policies.items():
        inference["nodes"].append(dict(id=name, type=name, params=params))
        inference["edges"].append(dict(source=name, source_port=name, target="inference", target_port=name))
    generated = compile_graph_spec(inference, tmp_path).config_payload
    for name in policies:
        assert generated[name] == payload[name]


class TinyAttention(nn.Module):
    def __init__(self, fused=False):
        super().__init__()
        if fused:
            self.wqkv = nn.Linear(8, 24)
        else:
            self.q_proj = nn.Linear(8, 8)

    def forward(self, x, **kwargs):
        q, k, v = self.wqkv(x).chunk(3, -1) if hasattr(self, "wqkv") else (self.q_proj(x), x, x)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal="input_pos" in kwargs)


def family_forward(family, monkeypatch, x):
    if family == "heartlib":
        from arrietty.training.heartlib_objective import _run_transformer

        module = TinyAttention()
        return module, "q_proj", lambda: _run_transformer(
            module, x, torch.arange(5)[None], torch.ones(5, 5).tril().bool(), checkpoint=True,
        )
    if family == "seedvc":
        from arrietty.training.seedvc import flow_matching_loss

        class TinyCFM(nn.Module):
            def __init__(self):
                super().__init__()
                self.estimator = TinyAttention(fused=True)

            def forward(self, mel, lengths, prompts, condition, style):
                velocity = self.estimator(mel.transpose(1, 2) + condition)
                return (velocity - style).square().mean(), velocity

        module = TinyCFM()

        def run():
            loss = flow_matching_loss(module, x.transpose(1, 2), torch.tensor([5]), torch.tensor([1]), x * 0.1, x)
            return module.estimator(x) + loss

        return module, "wqkv", run

    from arrietty.training.diffrhythm2 import _predict_velocity

    class TinyDiT(TinyAttention):
        def __init__(self):
            super().__init__()
            self.text_embed = nn.Embedding(4, 8)
            self.latent_embed = nn.Linear(8, 8)

        def forward(self, x, time, **kwargs):
            return super().forward(x + time[..., None]), None, None

    cache = SimpleNamespace(BlockFlowMatchingCache=lambda **kw: SimpleNamespace(cache_text=nullcontext))
    monkeypatch.setitem(sys.modules, "diffrhythm2.cache_utils", cache)
    module = nn.Module()
    module.transformer = TinyDiT()
    return module, "q_proj", lambda: _predict_velocity(
        module, text_tokens=torch.tensor([[1, 2]]), style_prompt=torch.zeros(8), target_latent=x,
    )[0]


@pytest.mark.parametrize("family", ["diffrhythm2", "heartlib", "seedvc"])
@pytest.mark.parametrize("kind", ["dora", "lokr", "oft"])
def test_cpu_preference_step(family, kind, monkeypatch):
    x = torch.randn(1, 5, 8)
    model, target, forward = family_forward(family, monkeypatch, x)
    state = torch.random.get_rng_state()
    reference = forward().detach()
    assert len(inject(model, kind, [target])) == 1
    ema = PowerEMA(model, 0.10)
    ema.update()
    before = {k: v.clone() for k, v in ema.shadow.items()}
    torch.random.set_rng_state(state)
    prediction = forward()
    torch.testing.assert_close(prediction, reference)
    logps = prediction.log_softmax(-1)
    token = simpo_loss(logps[..., 0], logps[..., 1], [5], [5])
    flow = crpo_flow_dpo_loss(prediction, reference, x, prediction, reference, -x, beta=1)
    parameters = list(lora.iter_trainable_parameters(model))
    for loss in (token, flow):
        grads = torch.autograd.grad(loss, parameters, retain_graph=True)
        assert torch.isfinite(loss) and all(g.isfinite().all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
    (token + flow).backward()
    lora.build_sota_optimizer(model).step()
    ema.update()
    assert ema.step == 2 and all(v.isfinite().all() for v in ema.shadow.values())
    assert any(not torch.equal(v, before[k]) for k, v in ema.shadow.items())
