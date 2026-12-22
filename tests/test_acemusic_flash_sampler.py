"""Offline checks for ACE Music training, inference and Studio composition."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch as st
import torch
from torch import nn

from arrietty.config_acemusic_flash import AceMusicFlashConfig, MultiLoraSlot, OPTIONAL_FIELDS
from arrietty.config_base import ConfigError
from arrietty.training import acemusic_flash as flash
from arrietty.training import acemusic_flash_dit as dit
from arrietty.training import acemusic_flash_losses as losses
from arrietty.training import acemusic_flash_peft as peft
from arrietty.training import acemusic_flash_sampler as sampler
import test_acemusic_flash as fixtures

tiny_dit = fixtures.tiny_dit
small_encoder = fixtures.small_encoder


def lora():
    return SimpleNamespace(rank=2, alpha=2, dropout=0, bias="none")


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("exact", [False, True])
def test_missing_declared_projection(tmp_path, physical, exact):
    root = tmp_path / "adapter"
    root.mkdir()
    model = nn.ModuleDict({key: nn.Linear(2, 2) for key in ("q_proj", "v_proj")})
    st.save_file({"q_proj.lora_A": torch.eye(2), "q_proj.lora_B": torch.eye(2)},
                 root / "adapter_model.safetensors")
    meta = dict(rank=2, alpha=2, target_modules=["q_proj", "v_proj"], block_scope="all")
    if exact:
        meta["matched_modules"] = list(model)
    base = tmp_path / "base"
    base.mkdir()
    st.save_file(model.state_dict(), base / "weights.safetensors")
    with pytest.raises(ConfigError, match="declared targets"):
        if physical:
            flash.merge_acemusic_flash_adapter(base, root, tmp_path / "merged", meta)
        else:
            controller = sampler.MultiLoraController([MultiLoraSlot(root)])
            with controller.attach(model, "lm", {0: (root, meta)}):
                pytest.fail("truncated adapter attached")
    assert not model.q_proj._forward_hooks and not (tmp_path / "merged").exists()


@pytest.mark.parametrize("targets,options,expected", [
    (["proj"], {}, ["q_proj"]),
    (["prompt_proj", "flow_head"], {"block_scope": "style"}, ["prompt_proj"]),
    (["prompt_proj", "flow_head"], {"block_scope": "timbre"}, ["flow_head"]),
    (["prompt_proj", "flow_head"], {"b_lora_preset": "style"}, ["prompt_proj"]),
    (["prompt_proj", "lm_only"], {"block_scope": "all"}, ["prompt_proj"]),
])
def test_adapter_target_selection(tmp_path, targets, options, expected):
    names = ["prompt_proj", "flow_head"] if options else ["q_proj"]
    model = nn.ModuleDict({key: nn.Linear(2, 2, bias=False) for key in names})
    trained = deepcopy(model)
    scope = options.get("block_scope", options.get("b_lora_preset", "full"))
    section = AceMusicFlashConfig(training_target="dit", b_lora_preset="full" if scope == "all" else scope)
    matched = peft.apply_adapters(trained, lora(), section, targets)
    assert matched == expected
    for name in matched:
        nn.init.ones_(trained[name].lora_A)
        nn.init.ones_(trained[name].lora_B)
    meta = dict(rank=2, alpha=2, target_modules=targets, target="dit", **options)
    if not options:
        meta["matched_modules"] = matched
    root = flash._save_final_adapter(torch, st, run_dir=tmp_path, model=trained, metadata=meta, trainer_state={})
    meta = flash.load_acemusic_flash_adapter_metadata(root)
    base = tmp_path / "base"
    base.mkdir()
    st.save_file(model.state_dict(), base / "weights.safetensors")
    dit.merge_acemusic_flash_dit_adapter(base, root, tmp_path / "merged", meta)
    merged = st.load_file(tmp_path / "merged" / "weights.safetensors")
    controller = sampler.MultiLoraController([MultiLoraSlot(root)])
    with controller.attach(model, "dit", {0: (root, meta)}):
        for name in names:
            output = trained[name](torch.eye(2))
            torch.testing.assert_close(model[name](torch.eye(2)), output)
            torch.testing.assert_close(merged[name + ".weight"].T, output)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("truncated", [False, True])
def test_fisher_projection_inventory(tmp_path, nested, truncated):
    model = nn.Sequential(*(nn.ModuleDict({"q_proj": nn.Linear(2, 2)}) for _ in range(2)))
    base, root, dest = (tmp_path / name for name in ("base", "adapter", "merged"))
    base.mkdir()
    root.mkdir()
    st.save_file(model.state_dict(), base / "weights.safetensors")
    options = {"rank_map": {"0.q_proj": 1}}
    state = {"0.q_proj.lora_A": torch.ones(1, 2), "0.q_proj.lora_B": torch.ones(2, 1)}
    if truncated:
        options["rank_map"]["1.q_proj"] = 2
    else:
        state.update({"1.q_proj.lora_A": torch.eye(2), "1.q_proj.lora_B": torch.eye(2)})
    st.save_file(state, root / "adapter_model.safetensors")
    meta = dict(rank=2, alpha=2, target_modules=["q_proj"])
    meta.update({"adapter_options": options} if nested else options)
    controller = sampler.MultiLoraController([MultiLoraSlot(root)])
    attachment = controller.attach(model, "lm", {0: (root, meta)})
    if truncated:
        with pytest.raises(ConfigError, match="rank_map"), attachment:
            pytest.fail("truncated Fisher adapter attached")
        with pytest.raises(ConfigError, match="rank_map"):
            flash.merge_acemusic_flash_adapter(base, root, dest, meta)
        assert not dest.exists() and not model[0].q_proj._forward_hooks
    else:
        flash.merge_acemusic_flash_adapter(base, root, dest, meta)
        merged = st.load_file(dest / "weights.safetensors")
        with attachment:
            for i, block in enumerate(model):
                expected = merged[f"{i}.q_proj.weight"].T + block.q_proj.bias
                torch.testing.assert_close(block.q_proj(torch.eye(2)), expected)


def test_visit_gates_checkpoint_and_resume(tmp_path):
    model, _ = fixtures._tiny_loop_lm(tmp_path)
    model.requires_grad_(False).train()
    flash._install_lm_loop(model, tmp_path / "loop", 32, True)
    section = AceMusicFlashConfig(loop_pass_aware=True)
    peft.apply_adapters(model, lora(), section, ["gate_proj"])
    layer = model.model.layers[1].mlp.gate_proj
    nn.init.normal_(layer.lora_B)
    ids = torch.tensor([[2, 3, 5, 7]])
    baseline = model(ids).logits.detach()
    loop = model.model.loop
    loop.visit_gates = nn.Parameter(torch.ones(2))
    result = model(ids).logits
    torch.testing.assert_close(result, baseline)
    result.square().sum().backward()
    assert loop.visit_gates.grad.abs().min() > 0
    groups = peft.optimizer_groups(model, 0.02, 2, 3)
    assert groups[-1]["lr"] == 0.06 and groups[-1]["params"][0] is loop.visit_gates
    loop.residual_scale = 0.5
    assert not torch.equal(model(ids).logits, baseline)
    nn.init.constant_(loop.visit_gates, 0.75)
    meta = {"target": "lm", "loop_pass_aware": True}
    root = flash._save_final_adapter(torch, st, run_dir=tmp_path, model=model, metadata=meta, trainer_state={})
    nn.init.zeros_(loop.visit_gates)
    flash._load_adapter_parameters(torch, st, model, root, lora_linear_type=peft.LoRALinear)
    assert loop.visit_gates.tolist() == [0.75, 0.75]
    ema = losses.PowerEMA(model, 0.1)
    ema.update()
    saved = ema.state_dict()
    saved["shadow"] = {k: v.half() for k, v in saved["shadow"].items()}
    ema.load_state_dict(saved)
    assert all(v.dtype == torch.float32 and not v.is_cuda for v in ema.shadow.values())


def test_presets_respect_target_intersection():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Sequential(nn.Linear(4, 4)) for _ in range(3)])
    model.prompt_proj = nn.Linear(4, 4)
    model.flow_head = nn.Linear(4, 4)
    section = AceMusicFlashConfig(b_lora_preset="style", exclude_patterns=("blocks.1",))
    targets = ["0", "prompt_proj", "flow_head"]
    assert peft.apply_adapters(deepcopy(model), lora(), section, targets) == ["blocks.0.0", "prompt_proj"]
    section.b_lora_preset = "timbre"
    assert peft.apply_adapters(deepcopy(model), lora(), section, targets) == ["blocks.2.0", "flow_head"]
    section.attention_scope = "cross"
    assert not peft.apply_adapters(model, lora(), section, targets)


def test_fisher_budget_injection_and_atomic_merge(tmp_path):
    model = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(2)]).requires_grad_(False)
    source = tmp_path / "base"
    source.mkdir()
    st.save_file(model.state_dict(), source / "weights.safetensors")
    x = torch.ones(3, 4)
    path = tmp_path / "fisher_map.json"
    ranks = peft.compute_fisher_rank_map(model, [x, x], base_rank=2, min_rank=1, max_rank=3,
                                         target_modules=["0", "1"], output_path=path,
                                         loss_fn=lambda net, data: (net[0](data) + net[1](data) * 5).sum())
    assert ranks == json.loads(path.read_text()) == {"0": 1, "1": 3}
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    peft.apply_peft_adapters(model, lora(), AceMusicFlashConfig(), ["0", "1"], rank_map=ranks)
    for layer in model:
        nn.init.ones_(layer.lora_B)
    root = flash._save_final_adapter(torch, st, run_dir=tmp_path, model=model,
                                     metadata={"rank": 2, "alpha": 2}, trainer_state={})
    meta = flash.load_acemusic_flash_adapter_metadata(root)
    assert meta["rank_map"] == ranks
    dest = tmp_path / "merged"
    with pytest.raises(ConfigError):
        flash.merge_acemusic_flash_adapter(source, root, dest, {**meta, "rank_map": {"1": 1}})
    assert not dest.exists()
    flash.merge_acemusic_flash_adapter(source, root, dest, meta)
    merged = st.load_file(dest / "weights.safetensors")
    for i, layer in enumerate(model):
        torch.testing.assert_close(x @ merged[f"{i}.weight"].T, layer(x))


def test_contrastive_and_temporal():
    x = torch.ones(2, 8, 4, requires_grad=True)
    assert losses.contrastive_fm_loss(x[:1], x[:1]) == 0
    loss = losses.contrastive_fm_loss(x, torch.zeros_like(x))
    loss.backward()
    assert (x.grad < 0).all()
    value = torch.arange(24)
    assert torch.equal(losses.temporal_perturbation(value, 0), value)
    perturbed = losses.temporal_perturbation(value, 1)
    assert not torch.equal(perturbed, value) and torch.equal(value, torch.arange(24))


@pytest.mark.parametrize("shape", [(2, 320), (1, 2, 160), (45, 128)])
def test_stereo_spectral_gate(shape):
    x = torch.randn(shape, requires_grad=True)
    y = torch.randn_like(x)
    assert losses.stereo_mrstft_loss(x, y, 0.35) == 0
    decoder = (lambda z: z[:, :2].T.unsqueeze(0)) if shape == (45, 128) else None
    loss = losses.stereo_mrstft_loss(x, y, 0.2, decoder=decoder)
    assert loss > 0
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_teacher_license_and_timing(tmp_path):
    with pytest.raises(ConfigError, match="allow_non_commercial"):
        AceMusicFlashConfig.from_dict({"ag_repa_teacher": "muq"}, base_dir=tmp_path)
    section = AceMusicFlashConfig.from_dict({"ag_repa_teacher": "muq", "allow_non_commercial_teachers": True,
                                              "ag_repa_weight": 1.0}, base_dir=tmp_path)
    with pytest.raises(ConfigError, match="teacher_features"):
        losses.teacher_features({}, section)
    features = losses.teacher_features({}, section, lambda name, sample: torch.ones(5, 6))
    projector = losses.AGProjector(4, 6)
    loss = losses.ag_repa_loss(projector, torch.ones(10, 4), features)
    loss.backward()
    assert 0 <= loss <= 2 and projector[0].weight.grad.abs().sum()
    assert "seconds_start" not in dit.format_dit_condition("song", "", 4)[0]
    prompt = dit.format_dit_condition("song", "", 4, True, 2, 9)[0]
    assert "seconds_start: 2" in prompt and "seconds_total: 9" in prompt


@pytest.mark.parametrize("kind", ["muon", "came"])
def test_optimizer_steps(kind, tmp_path):
    config = fixtures._config(tmp_path)
    config.acemusic_flash.optimizer_type = kind
    params = [nn.Parameter(torch.ones(shape)) for shape in ((6, 3), (3,), ())]
    opt = flash._optimizer(torch, config, params)
    for _ in range(2):
        opt.zero_grad()
        sum(p.square().sum() for p in params).backward()
        opt.step()
    assert all(torch.isfinite(p).all() and (p != 1).any() for p in params)
    with pytest.raises(ConfigError, match="optimizer_type"):
        flash._check_resume_options({"optimizer_type": "adamw"}, config)


def test_missing_prodigy(tmp_path, monkeypatch):
    from arrietty.training.peft_native import ProdigyOptimizer

    config = fixtures._config(tmp_path)
    config.acemusic_flash.optimizer_type = "prodigy"
    monkeypatch.setitem(sys.modules, "prodigyopt", None)
    params = [nn.Parameter(torch.ones(4, 2))]
    opt = flash._optimizer(torch, config, params)
    assert isinstance(opt, ProdigyOptimizer)


@pytest.mark.parametrize("solver", ["euler", "midpoint", "heun", "ab3", "dpmpp_2m", "sde"])
def test_shifted_flow(solver):
    grid = sampler.flow_schedule(4, 2)
    assert grid.tolist() == pytest.approx([1, 6/7, 2/3, 0.4, 0])
    x = torch.ones(1, 3, 2)

    def run():
        return sampler.sample_dit_flow(lambda z, t: torch.ones_like(z), x, steps=4, solver=solver,
                                       sampler_flow_shift=2, generator=torch.Generator().manual_seed(7))

    result = run()
    assert torch.isfinite(result).all() and torch.equal(result, run())
    if solver != "sde":
        torch.testing.assert_close(result, torch.zeros_like(result), atol=1e-6, rtol=0)


def test_guidance_momentum_interval():
    axis = torch.tensor([[1.0, 0.0]])
    delta = torch.ones_like(axis)
    out, state = sampler.projected_guidance(axis, delta)
    torch.testing.assert_close(out, torch.tensor([[0.0, 1.0]]))
    second, _ = sampler.projected_guidance(axis, delta, state)
    torch.testing.assert_close(second, out / 2)
    calls = []

    def negative(x, t):
        calls.append(t)
        return axis - delta

    result = sampler.sample_dit_flow(lambda x, t: axis, torch.zeros_like(axis), steps=4, solver="euler",
                                     unconditional=negative, cfg_scale=3, apg_enabled=True,
                                     guidance_interval_start=0.25, guidance_interval_end=0.75)
    assert calls == [0.75, 0.5]
    torch.testing.assert_close(result, torch.tensor([[-1.0, -0.75]]))


def test_step_skip_and_stack(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2, bias=False))
    nn.init.zeros_(model[0].weight)
    st.save_file({"0.lora_A": torch.eye(2), "0.lora_B": torch.eye(2)}, tmp_path / "adapter_model.safetensors")
    scales = [0.0, 0.5, 1.0, 1.5]
    slots = [MultiLoraSlot(tmp_path, s, 0.5, 0, 0.75) for s in scales]
    ctrl = sampler.MultiLoraController(slots)
    assert ctrl.scales("lm") == scales
    x = torch.ones(1, 2)
    seen = []

    def velocity(z, t):
        seen.append(model(x)[0, 0].item())
        return model(x)

    with ctrl.attach(model, "dit", {i: (tmp_path, dict(rank=2, alpha=2)) for i in range(4)}):
        sampler.sample_dit_flow(velocity, x, steps=4, solver="euler", controller=ctrl, lora_skip_early_steps=1)
    assert seen == [0, 2, 2, 0]
    assert not model(x).any()
    with pytest.raises(ConfigError):
        sampler.MultiLoraController(slots * 5)


@pytest.mark.parametrize("method", ["linear", "slerp", "ties", "dare", "svd_orthogonal"])
def test_merges_and_export(method, tmp_path):
    a = torch.arange(24.0).reshape(6, 4)
    result = sampler.merge_multiple_adapters([a, a], [0.25, 0.75], method=method)
    assert torch.isfinite(result).all()
    assert torch.equal(result, sampler.merge_multiple_adapters([a, a], [0.25, 0.75], method=method))
    if method in ("linear", "slerp"):
        torch.testing.assert_close(result, a)
    path = tmp_path / "merged.safetensors"
    sampler.export_single_file_safetensors(path, {"dit.q_proj": result})
    with st.safe_open(path, framework="pt") as data:
        assert data.metadata()["backend"] == "acemusic_flash"
        torch.testing.assert_close(data.get_tensor("lora_dit_q_proj.lora_up.weight") @
                                   data.get_tensor("lora_dit_q_proj.lora_down.weight"), result)


def test_runtime_and_token_filters():
    detect = sampler.detect_optimal_runtime_backend
    assert detect((7, 5), lambda _: True) == "pytorch"
    assert detect((8, 0), lambda _: True) == "nanovllm"
    assert detect((8, 9), lambda _: True) == "vllm"
    assert detect((12, 0), lambda _: False) == "pytorch"
    assert detect((9, 0), lambda name: name == "vllm") == "pytorch"
    probs = sampler.filter_probabilities(torch.tensor([0.9, 0.09, 0.01]), 0.2, 0.8)
    assert probs.tolist() == [1, 0, 0]


def test_studio_and_legacy_graphs(tmp_path):
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph, _inference_template_graph

    specs = _node_type_map(tmp_path)
    for key in ("sampler", "multilora"):
        assert specs["acemusic_flash_" + key]["backend"] == "acemusic_flash"
        port = next(p for p in specs["inference_acemusic_flash"]["inputs"] if p["key"] == "acemusic_" + key)
        assert not port["required"] and port["allowed_source_backends"] == ["acemusic_flash"]
    path = Path(__file__).parents[1] / "configs/acemusic_flash/workflow-inference-multilora-apg.json"
    graph = json.loads(path.read_text())
    next(n for n in graph["nodes"] if n["id"] == "multilora")["params"]["slot_1_adapter_path"] = "voice"
    config = compile_graph_spec(graph, project_root=tmp_path).config
    section = config.acemusic_flash
    assert section.apg_enabled and section.sampler_solver == "heun" and section.cfg_scale == 3
    assert section.multilora_slots[0].dit_scale == 0.85
    data = config.to_dict()["acemusic_flash"]
    assert AceMusicFlashConfig.from_dict(data, base_dir=tmp_path) == section
    for template in (_template_graph, _inference_template_graph):
        legacy = compile_graph_spec(template(tmp_path, "acemusic_flash"), project_root=tmp_path).config
        assert set(OPTIONAL_FIELDS + ["multilora_slots"]).isdisjoint(legacy.to_dict()["acemusic_flash"])


def test_native_dit_training_objectives(tiny_dit, monkeypatch):
    section = tiny_dit.acemusic_flash
    section.ag_repa_weight = 0.1
    section.ag_repa_teacher = "mert"
    section.stereo_mrstft_weight = 0.01
    model, silence = dit.load_dit(section.dit_dir, torch.device("cpu"), torch.float32)
    peft.apply_adapters(model, lora(), section, ["gate_proj"])
    model.ag_projector = losses.AGProjector(16, 8)
    sample = dict(latents=torch.randn(6, 128), music_tokens=torch.arange(6), prompt_h=torch.randn(1, 4, 16),
                  lyric_h=torch.randn(1, 5, 16), teacher_features=torch.randn(3, 8))
    monkeypatch.setattr(losses, "sample_timestep", lambda *args: torch.tensor([0.1]))
    loss = dit.flow_loss(model, silence, sample, section, decoder=lambda x: x[:, :2].T.unsqueeze(0))
    loss.backward()
    assert model.ag_projector[0].weight.grad.abs().sum() and torch.isfinite(loss)


@pytest.mark.parametrize("targets", [{}, {"target_modules": ["model.layers.0.0"]}])
def test_logical_visit_weights_and_boundary(tmp_path, targets):
    class Boundary(nn.Module):
        def __init__(self):
            super().__init__()
            self.loop = SimpleNamespace(write=torch.ones(2))
            self.layer = nn.Sequential(nn.Linear(2, 2, bias=False))
            nn.init.eye_(self.layer[0].weight)

    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([Boundary(), Boundary()])
    controller = sampler.MultiLoraController([MultiLoraSlot(tmp_path)])
    st.save_file({"model.layers.0.0.lora_A": torch.eye(2), "model.layers.0.0.lora_B": torch.eye(2),
                  "model.loop.visit_gates": torch.tensor([0.0, 2.0])}, tmp_path / "adapter_model.safetensors")
    meta = dict(rank=2, alpha=2, loop_pass_aware=True, loop_residual_scaling=True,
                loop_layout=[0, 1, 0], loop_depth=2, **targets)
    with controller.attach(model, "lm", {0: (tmp_path, meta)}, layout=(0, 0)):
        x = torch.full((2,), 2.0)
        first, second = [m.layer(x) for m in model.model.layers]
        torch.testing.assert_close(first, 1 + x / (2 * 2**0.5))
        torch.testing.assert_close(second, first * 3)
    assert torch.equal(model.model.layers[0].layer(x), x)


def test_native_render_with_stereo_decoder(tiny_dit, monkeypatch, tmp_path):
    from arrietty.acemusic_flash_assets import resolved_acemusic_flash_assets

    config = tiny_dit
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    section = config.acemusic_flash
    section.cfg_scale, section.sampler_solver, section.dit_steps = 2, "heun", 2
    section.apg_enabled = True
    paths = resolved_acemusic_flash_assets(config)
    monkeypatch.setattr(dit, "_load_text", lambda *args: lambda *a, **k: (torch.ones(1, 2, 16), torch.ones(1, 3, 16)))

    class Decoder:
        def __init__(self, path, device):
            assert path == paths["audio decoder"]

        def decode(self, value):
            assert value.shape == (5, 128) and torch.isfinite(value).all()
            return value[:, :2].repeat_interleave(1920, 0)

    monkeypatch.setitem(sys.modules, "acemusic.backend.pytorch.audio_decoder",
                        SimpleNamespace(AceMusicFlashAudioDecoder=Decoder))
    monkeypatch.setitem(sys.modules, "acemusic.lm.conditions",
                        SimpleNamespace(Condition=SimpleNamespace, format_condition=lambda c: ("prompt", "lyrics")))
    emitted = []
    session = SimpleNamespace(directory=tmp_path, options={"seed": 12}, timeline=SimpleNamespace(validate_latent=lambda: None),
                              state=dict(condition=dict(caption="song", lyrics="", duration_seconds=0.2),
                                         music_tokens=[1, 2, 3, 4, 5]), append=lambda start, data: emitted.append(data))

    class Pipeline:
        def __init__(self, commands, logs, staged, quiet):
            assert staged and set(commands) == {"lm"}

    pipe = sampler.native_pipeline(Pipeline, {"lm": ["lm"]}, config, paths, session, {})
    pipe.render_whole(session)
    assert emitted[0].shape == (9600, 2) and session.timeline.committed == 9600


def test_loop_fisher_preparation(tmp_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, _ = fixtures._tiny_loop_lm(tmp_path)
    model.requires_grad_(False).to(device)
    model.model.rotary_emb.cpu()
    section = AceMusicFlashConfig(lm_use_loop=True, loop_residual_scaling=True, max_seq_length=32)
    flash._prepare_lm_calibration(model, tmp_path / "loop", section, False, device)
    loop = model.model.loop
    assert loop.residual_scale == 0.5
    assert all(b.device == device for m in (loop, model.model.rotary_emb) for b in m.buffers())
    ids = torch.tensor([[2, 3, 5, 7]], device=device)
    ranks = peft.compute_fisher_rank_map(
        model, [ids], base_rank=2, min_rank=1, max_rank=3, target_modules=["gate_proj"],
        loss_fn=lambda net, batch: net(batch).logits.square().mean(),
    )
    assert len(ranks) == 3


@pytest.mark.parametrize("flag", ["loop_pass_aware", "loop_residual_scaling", "gates"])
def test_loop_merge_rejected_before_staging(tmp_path, flag):
    root = tmp_path / "adapter"
    root.mkdir()
    state = {"0.lora_A": torch.eye(2), "0.lora_B": torch.eye(2)}
    if flag == "gates":
        state["model.loop.visit_gates"] = torch.ones(2)
    st.save_file(state, root / "adapter_model.safetensors")
    dest = tmp_path / "output" / "merged"
    with pytest.raises(ConfigError, match="logical-layer"):
        flash.merge_acemusic_flash_adapter(tmp_path / "source", root, dest, {"rank": 2, "alpha": 2, flag: True})
    assert not dest.parent.exists()


def test_training_decoder_backward(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "weights.safetensors").touch()

    class Snake(nn.Module):
        shape = (1, -1, 1)
        alpha = inverse_beta = torch.ones(1)

        def forward(self, x):
            raise AssertionError("Inference-only activation")

    class Spectral(nn.Module):
        def __init__(self):
            super().__init__()
            self.snake = Snake()
            self.projection = nn.Conv1d(128, 4, 1)

        def forward(self, x):
            y = self.projection(self.snake(x)).repeat_interleave(4, -1)
            return tuple(z.unsqueeze(-1).expand(-1, -1, -1, 2048) for z in y.chunk(2, 1))

    model = Spectral()
    runtime = SimpleNamespace(model=model, half=False, samples_per_latent=1920, window=torch.hann_window(4096))
    monkeypatch.setitem(sys.modules, "acemusic.backend.pytorch.audio_decoder",
                        SimpleNamespace(AceMusicFlashAudioDecoder=lambda *args: runtime))

    def inverse(x, fft, hop, window_size, window, length):
        return torch.istft(x, fft, hop, window_size, window, length=length)

    monkeypatch.setitem(sys.modules, "acemusic.backend.pytorch.audio_decoder_model",
                        SimpleNamespace(istft_center_true=inverse))
    decode = dit._training_decoder(tmp_path, "cpu", True)
    x, y = (torch.randn(3, 128, requires_grad=True) for _ in range(2))
    assert decode(x).shape == (1, 2, 5760)
    losses.stereo_mrstft_loss(x, y, 0.1, decoder=decode).backward()
    assert x.grad.abs().sum() > 0 and y.grad is None
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    with pytest.raises(ConfigError, match="decoder_dir"):
        dit._training_decoder(None, "cpu", False)


def test_clean_reconstruction_with_perturbations(monkeypatch):
    section = AceMusicFlashConfig(dit_max_audio_frames=6, input_perturbation=0.1, temporal_perturbation_p=1,
                                  stereo_mrstft_weight=1, use_timing_context=True)
    sample = dict(latents=torch.randn(9, 128), music_tokens=torch.arange(9), prompt_h=torch.ones(1),
                  lyric_h=torch.ones(1), frame_mask=torch.tensor([1, 1, 1, 0, 1, 1, 1, 1, 1]))
    monkeypatch.setattr(losses, "sample_timestep", lambda *args: torch.tensor([0.2]))
    monkeypatch.setattr(torch, "randn_like", lambda x, **kw: torch.ones_like(x))
    decoded = []

    def decoder(x):
        decoded.append(x)
        return x[:, :2].T.unsqueeze(0)

    def exact(value, *args):
        assert not value[3].any()
        return 1 - sample["latents"][:6]

    dit.flow_loss(exact, torch.zeros(1, 128), sample, section, decoder=decoder)
    assert len(decoded) == 2
    for value in decoded:
        torch.testing.assert_close(value, sample["latents"][:3])


def test_timbre_alignment_only_reaches_adapter(tiny_dit):
    section = tiny_dit.acemusic_flash
    section.b_lora_preset = "timbre"
    model, _ = dit.load_dit(section.dit_dir, torch.device("cpu"), torch.float32)
    model.requires_grad_(False)
    # Six layers place the first timbre adapter after the midpoint.
    model.transformer.layers.extend([deepcopy(model.transformer.layers[1]) for _ in range(4)])
    peft.apply_adapters(model, lora(), section, ["flow_head"])
    with pytest.raises(ConfigError, match="upstream"):
        dit._alignment_tap(model)
    peft.apply_adapters(model, lora(), section, ["gate_proj"])
    model.ag_projector = losses.AGProjector(16, 8)
    x = torch.randn(6, 128)
    _, hidden = model(x, x, torch.ones(6, dtype=torch.long), torch.arange(6), torch.tensor([0.3]),
                      torch.randn(1, 4, 16), torch.randn(1, 5, 16), return_hidden=True)
    losses.ag_repa_loss(model.ag_projector, hidden, torch.randn(6, 8)).backward()
    assert model.alignment_tap == 4
    assert model.transformer.layers[4].mlp.gate_proj.lora_B.grad.abs().sum() > 0
    assert model.ag_projector[0].weight.grad.abs().sum() > 0


def test_ab3_midpoint_and_history_boundaries(tmp_path):
    x = torch.zeros(1)
    assert sampler.sample_dit_flow(lambda z, t: z * 0 + t, x, steps=1).item() == -0.5
    ctrl = sampler.MultiLoraController([MultiLoraSlot(tmp_path)])
    for solver in ("ab3", "dpmpp_2m"):
        result = sampler.sample_dit_flow(lambda z, t: torch.full_like(z, ctrl.scales("dit")[0]), x, steps=4,
                                         solver=solver, lora_skip_early_steps=2, controller=ctrl)
        assert result.item() == pytest.approx(-0.5)
        result = sampler.sample_dit_flow(lambda z, t: x, x, steps=4, solver=solver, cfg_scale=2,
                                         unconditional=lambda z, t: x - 1, guidance_interval_start=0.5)
        assert result.item() == pytest.approx(-0.5)
    result = sampler.sample_dit_flow(lambda z, t: x, x, steps=2, solver="euler", cfg_scale=2,
                                     unconditional=lambda z, t: x - 1, apg_enabled=True,
                                     controller=ctrl, lora_skip_early_steps=1)
    assert result.item() == -1


@pytest.mark.parametrize("seed", [12, -1])
def test_studio_slots_comparison(tmp_path, monkeypatch, seed):
    from arrietty.training import runtime_execute as runtime

    config = fixtures._config(tmp_path, run_mode="generate")
    root = fixtures._write_assets(config)
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.eval.seed = seed
    config.eval.compare_base = True
    config.eval.candidate_count = 2
    section = config.acemusic_flash
    section.multilora_slots = (MultiLoraSlot(tmp_path),)
    section.multilora_export_path = tmp_path / "merged.safetensors"
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=tmp_path, sample_dir=tmp_path),
                              stop_event=SimpleNamespace(is_set=lambda: False))
    calls = []
    noise = []
    st.save_file({"flow_head.lora_A": torch.ones(1, 2), "flow_head.lora_B": torch.ones(2, 1)},
                 tmp_path / "adapter_model.safetensors")
    monkeypatch.setattr(flash, "validate_acemusic_flash_adapter", lambda *a: dict(target="dit", rank=1, alpha=1))
    monkeypatch.setattr(dit, "_load_text", lambda *a: lambda *a, **k: (torch.ones(1), torch.ones(1)))
    model = nn.Module()
    model.flow_head = nn.Linear(2, 2, bias=False)
    monkeypatch.setattr(dit, "load_dit", lambda *a: (model, torch.zeros(1, 128)))
    monkeypatch.setitem(sys.modules, "acemusic.backend.pytorch.audio_decoder",
                        SimpleNamespace(AceMusicFlashAudioDecoder=lambda *a: SimpleNamespace(decode=lambda x: x[:, :2])))
    monkeypatch.setitem(sys.modules, "acemusic.lm.conditions",
                        SimpleNamespace(Condition=SimpleNamespace, format_condition=lambda c: ("prompt", "lyrics")))

    def sample(velocity, initial, **kwargs):
        noise.append(initial)
        return initial

    def generate(managed, config):
        calls.append(config)
        directory = tmp_path / str(len(calls))
        config.eval.audio_output = directory / "audio-out"
        fixtures._check_generation(config, directory, monkeypatch, "base", root, render=True)

    monkeypatch.setattr(sampler, "sample_dit_flow", sample)
    monkeypatch.setattr(runtime, "emit_run_event", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(runtime, "_execute_single_generate", generate)
    runtime._execute_generate(managed, config)
    first = calls[0].eval.seed
    assert first >= 0 and (seed < 0 or first == seed)
    assert [c.eval.seed for c in calls] == [first, first + 1, first, first + 1]
    assert torch.equal(noise[0], noise[2]) and torch.equal(noise[1], noise[3])
    assert not torch.equal(noise[0], noise[1])
    assert st.load_file(section.multilora_export_path)
    assert len(calls) == 4 and all(c.eval.adapter_path is None for c in calls)
    assert [c.acemusic_flash.multilora_slots for c in calls] == [(), (), section.multilora_slots, section.multilora_slots]
    assert [c.acemusic_flash.multilora_export_path for c in calls] == [None, None, section.multilora_export_path, None]


@pytest.mark.parametrize("mode", ["stack", "loop", "slots", "export"])
def test_prompt_suite_adapter_isolation(tmp_path, monkeypatch, mode):
    from arrietty.prompt_suites import PromptSuite
    from arrietty.training import runtime_execute
    from test_evaluation_grid_runtime import _managed, _wav

    config = fixtures._config(tmp_path, run_mode="generate")
    config.trainer.device = "cpu"
    config.eval.compare_base = True
    config.eval.prompt_suite = PromptSuite.from_dict({
        "version": 1, "suite_id": "songs",
        "cases": [{"id": "piano", "style_prompt": "piano", "seeds": [7, 8]}],
    })
    section = config.acemusic_flash

    def adapter(name, target, **extra):
        root = tmp_path / name
        root.mkdir()
        meta = dict(backend="acemusic_flash", model_variant=config.trainer.model_variant,
                    target=target, rank=1, alpha=1, **extra)
        (root / "metadata.json").write_text(json.dumps(meta))
        st.save_file({"proj.lora_A": torch.ones(1, 1), "proj.lora_B": torch.ones(1, 1)},
                     root / "adapter_model.safetensors")
        return root

    if mode == "stack":
        config.eval.adapter_path = adapter("selected", "lm")
        section.dit_adapter_path = adapter("extra", "dit")
    if mode in ("stack", "slots"):
        section.multilora_slots = (MultiLoraSlot(adapter("slot", "dit")),)
    if mode == "loop":
        config.eval.adapter_path = adapter("loop", "lm", loop_residual_scaling=True,
                                           loop_layout=[0, 1, 0], loop_depth=2)
    if mode == "export":
        config.eval.adapter_path = adapter("selected", "dit")
    if mode in ("slots", "export"):
        section.multilora_export_path = tmp_path / "merged.safetensors"
    before = config.to_dict()
    seen = []

    def render(managed, mapped, *, run_dir):
        selected = flash.resolve_generation_adapters(mapped)
        controller, stack = sampler.resolve_stack(mapped, selected)
        native = flash.uses_native_render(mapped.acemusic_flash, selected.get("lm", (None, {}))[1])
        path = mapped.acemusic_flash.multilora_export_path
        export = {} if path else None
        outputs = []
        for target in ("lm", "dit"):
            model = nn.Module()
            model.proj = nn.Linear(1, 1, bias=False)
            nn.init.ones_(model.proj.weight)
            model.model = SimpleNamespace(layers=[])
            with controller.attach(model, target, stack[target], layout=[0, 0], export=export):
                outputs.append(model.proj(torch.ones(1, 1)).item())
        if path:
            sampler.export_single_file_safetensors(path, export)
        seen.append((mapped.eval.seed, native, outputs, path, [len(stack[t]) for t in ("lm", "dit")]))
        _wav(mapped.eval.audio_output / "sample.wav")

    monkeypatch.setattr(runtime_execute, "_execute_single_generate_impl", render)
    runtime_execute.execute_backend_run(_managed(config, mode), config)
    active = {"stack": [1, 2], "loop": [1, 0], "slots": [0, 1], "export": [0, 1]}[mode]
    assert len(seen) == 4
    for i, seed in enumerate((7, 8)):
        base, adapted = seen[2 * i:2 * i + 2]
        assert base == (seed, True, [1, 1], None, [0, 0])
        assert adapted == (seed, True, [1 + n for n in active],
                           None if i else section.multilora_export_path, active)
    if section.multilora_export_path:
        assert st.load_file(section.multilora_export_path)
    assert config.to_dict() == before


@pytest.mark.parametrize("loop", [False, True])
def test_prompt_suite_reuses_only_compatible_baselines(tmp_path, loop):
    from arrietty.prompt_suites import PromptSuite
    from arrietty.training.evaluation_grid_runtime import execute_checkpoint_grid
    from test_evaluation_grid_runtime import _managed, _wav

    config = fixtures._config(tmp_path)
    config.trainer.device = "cpu"
    config.eval.compare_base = config.eval.compare_base_once = True
    config.eval.prompt_suite = PromptSuite.from_dict({
        "version": 1, "suite_id": "songs",
        "cases": [{"id": "piano", "style_prompt": "piano", "seeds": [7]}],
    })
    points = []
    for i, aware in enumerate((False, loop), 1):
        root = tmp_path / f"step-{i}"
        root.mkdir()
        meta = dict(backend="acemusic_flash", model_variant=config.trainer.model_variant,
                    target="lm", loop_pass_aware=aware)
        (root / "metadata.json").write_text(json.dumps(meta))
        points.append(root)
    seen = []

    def render(managed, mapped, *, run_dir):
        adapters = flash.resolve_generation_adapters(mapped)
        lm_meta = adapters.get("lm", (None, {}))[1]
        seen.append((bool(adapters), flash.uses_native_render(mapped.acemusic_flash, lm_meta)))
        _wav(mapped.eval.audio_output / "sample.wav")

    execute_checkpoint_grid(_managed(config, "checkpoints"), config, points, render)
    expected = [(False, False), (True, False)]
    assert seen == expected + ([(False, True), (True, True)] if loop else [(True, False)])


def test_static_export_constraints_and_bias(tmp_path, monkeypatch):
    path = tmp_path / "combined.safetensors"
    sampler.export_single_file_safetensors(path, {"dit.flow_head": torch.eye(2), "dit.flow_head.bias": torch.ones(2)})
    keys = st.load_file(path)
    assert "lora_dit_flow_head.diff_b" in keys and "lora_dit_flow_head.lora_up.weight" in keys
    config = fixtures._config(tmp_path, run_mode="generate")
    section = config.acemusic_flash
    section.multilora_export_path = tmp_path / "new.safetensors"
    monkeypatch.setattr(flash, "validate_acemusic_flash_adapter", lambda *args: {"target": "dit"})
    section.multilora_slots = (MultiLoraSlot(tmp_path, step_interval_end=0.5),)
    with pytest.raises(ConfigError, match="Static export"):
        sampler.resolve_stack(config, {})
    section.multilora_slots = ()
    section.lora_skip_early_steps = 1
    with pytest.raises(ConfigError, match="Static export"):
        sampler.resolve_stack(config, {})
    section.lora_skip_early_steps = 0
    with pytest.raises(ConfigError, match="Static export"):
        sampler.resolve_stack(config, {"lm": (tmp_path, dict(loop_residual_scaling=True))})
    section.multilora_slots = (MultiLoraSlot(tmp_path),) * 16
    config.eval.adapter_path = tmp_path
    with pytest.raises(ConfigError, match="16 adapters"):
        fixtures.validate_acemusic_flash_config(config)


@pytest.mark.parametrize("gate", [0.0, 0.5])
def test_gated_bias_matches_inference(tmp_path, gate):
    base = nn.Linear(2, 2).requires_grad_(False)
    layer = peft.LoRALinear(deepcopy(base), rank=2, alpha=2, bias_mode="all")
    with torch.no_grad():
        layer.bias.add_(2)
        layer.lora_B.fill_(1)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Sequential(base)])
    name = "model.layers.0.0."
    state = {name + key: tensor for key, tensor in peft.adapter_parts(layer).items()}
    state["model.loop.visit_gates"] = torch.tensor([gate])
    path = tmp_path / "adapter_model.safetensors"
    st.save_file(state, path)
    ctrl = sampler.MultiLoraController([MultiLoraSlot(tmp_path)])
    meta = dict(rank=2, alpha=2, loop_pass_aware=True, loop_layout=[0, 1, 0], loop_depth=1, bias="all")
    x = torch.randn(4, 2)
    trained = peft.loop_layer(layer, x, torch.tensor(gate))
    if not gate:
        assert torch.equal(trained, base(x))
    with ctrl.attach(model, "lm", {0: (tmp_path, meta)}, layout=(0,)):
        torch.testing.assert_close(base(x), trained)
    with pytest.raises(ConfigError, match="layout"), ctrl.attach(model, "lm", {0: (tmp_path, meta)}, layout=(1,)):
        pass
    state[name + "base_bias"] = torch.ones(1)
    st.save_file(state, path)
    with pytest.raises(ConfigError, match="bias"), ctrl.attach(model, "lm", {0: (tmp_path, meta)}, layout=(0,)):
        pass
    del state[name + "base_bias"]
    st.save_file(state, path)
    with pytest.raises(ConfigError, match="bias"), ctrl.attach(model, "lm", {0: (tmp_path, meta)}, layout=(0,)):
        pass
    assert not base._forward_hooks


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pissa_zero_update_exact(tmp_path, dtype):
    model = nn.Sequential(nn.Linear(2, 2, dtype=dtype))
    x = torch.ones(1, 2, dtype=dtype)
    expected = model(x)
    st.save_file({f"0.{prefix}_{factor}": torch.eye(2) * 64
                  for prefix in ("lora", "initial") for factor in "AB"}, tmp_path / "adapter_model.safetensors")
    ctrl = sampler.MultiLoraController([MultiLoraSlot(tmp_path)])
    with ctrl.attach(model, "dit", {0: (tmp_path, dict(rank=2, alpha=2, init_mode="pissa"))}):
        assert torch.equal(model(x), expected)


@pytest.mark.parametrize("optimizer", [peft.MuonOptimizer, peft.CAMEOptimizer])
def test_bf16_master_accumulates_and_resumes(optimizer):
    param = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    opt = optimizer([param], lr=1e-5)
    param.grad = torch.ones_like(param)
    for _ in range(150):
        opt.step()
    master = opt.state[param]["master"].clone()
    assert master.dtype == torch.float32 and master < 1 and param.item() == 1
    saved = deepcopy(opt.state_dict())
    opt = optimizer([param])
    opt.load_state_dict(saved)
    assert torch.equal(opt.state[param]["master"], master)
    for _ in range(150):
        opt.step()
    assert param.item() < 1 and torch.equal(param, opt.state[param]["master"].bfloat16())


def test_native_generation_settings_and_explicit_penalty(tmp_path, monkeypatch):
    config = fixtures._config(tmp_path, run_mode="generate")
    root = fixtures._write_assets(config)
    config.trainer.device = "cuda"
    config.eval.audio_output = tmp_path / "audio-out"
    section = config.acemusic_flash
    assert section.lm_repetition_penalty == 1.2 and "lm_repetition_penalty" not in config.to_dict()["acemusic_flash"]
    section.lm_repetition_penalty = 1.0
    section.sampler_solver = "midpoint"
    assert config.to_dict()["acemusic_flash"]["lm_repetition_penalty"] == 1.0
    monkeypatch.setattr(sampler, "detect_optimal_runtime_backend", lambda **kw: pytest.fail("explicit Transformers"))
    original = sampler.native_pipeline

    def pipeline(cls, commands, config, paths, session, adapters):
        assert session.options["sampling"]["music"]["penalty"] == 1.0
        assert session.options["sampler"] == "ab3"
        return original(cls, commands, config, paths, session, adapters)

    monkeypatch.setattr(sampler, "native_pipeline", pipeline)
    fixtures._check_generation(config, tmp_path, monkeypatch, "base", root)
    settings = json.loads((tmp_path / "run/acemusic_sessions/session/native_sampler.json").read_text())
    assert settings["sampler_solver"] == "midpoint" and settings["lm_backend"] == "transformers"


def test_disabled_losses_fp16_overflow():
    x = torch.full((2, 128), 60000, dtype=torch.float16, requires_grad=True)
    zero = losses.contrastive_fm_loss([x], [x]) + losses.stereo_mrstft_loss(x, x, 0.9)
    assert zero.dtype == torch.float32 and zero == 0
    zero.backward()
    assert not x.grad.any()


def test_preset_respects_explicit_attention_targets(tmp_path):
    config = fixtures._config(tmp_path)
    config.acemusic_flash.training_target = "dit"
    config.acemusic_flash.b_lora_preset = "timbre"
    payload = config.to_dict()
    explicit = fixtures.RunConfig.from_dict(payload)
    assert dit._dit_targets(explicit.lora, explicit.acemusic_flash) == ["q_proj", "k_proj", "v_proj", "o_proj"]
    del payload["lora"]["target_modules"]
    implicit = fixtures.RunConfig.from_dict(payload)
    assert "flow_head" in dit._dit_targets(implicit.lora, implicit.acemusic_flash)
    assert "target_modules" not in implicit.to_dict()["lora"]
