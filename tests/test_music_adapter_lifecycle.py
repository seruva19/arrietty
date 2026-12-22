"""CPU checks for native checkpoint recipes, averaging and composition."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from arrietty.config import ConfigError, RunConfig
from arrietty.config_music_policies import MultiLoraSlot, MultiLoraStack, PreferencePolicy
from arrietty.config_training import LoraConfig
from arrietty.training import audiox, flow_losses, heartlib, lora_utils, music_ar, music_flow, music_vocal
from arrietty.training.adapter_baseline import materialize_zero_adapter
from arrietty.training.multilora import export_single_file_safetensors
from arrietty.training.music_vendor_lora import _read, vendor_stack
from arrietty.training.preference_io import PreferencePair


def config(root, backend="heartlib", **options):
    torch.manual_seed(42)
    cfg = RunConfig("music", root)
    cfg.trainer.backend, cfg.trainer.model_variant = backend, "tiny"
    cfg.lora = LoraConfig(rank=2, alpha=4, target_modules=["0", "1"], **options)
    return cfg


@pytest.mark.parametrize("scope,count", [("style", 16), ("timbre", 8)])
def test_audiox_scoped_round_trip(tmp_path, scope, count):
    cfg = config(tmp_path, "audiox", block_scope=scope)
    model = nn.Module()
    model.model = nn.Module()
    model.model.model = nn.Module()
    transformer = model.model.model.transformer = nn.Module()
    transformer.layers = nn.ModuleList(nn.Module() for _ in range(24))
    for block in transformer.layers:
        block.self_attn = nn.Module()
        block.self_attn.to_qkv = nn.Linear(2, 6)
    fresh = deepcopy(model)
    _, adapter = audiox._inject_lora(model, cfg)
    adapter.save(model, tmp_path)
    names = audiox._saved_targets(fresh, tmp_path, audiox._target_names(fresh))
    assert names == adapter.metadata["target_modules"] and len(names) == count
    assert music_flow.load_native(fresh, tmp_path, "audiox", "tiny")
    assert set(lora_utils.lora_state_dict(fresh)) == set(lora_utils.lora_state_dict(model))


def test_resume_recipe_defaults_and_fisher(tmp_path):
    cfg = config(tmp_path)
    heartlib._validate_resume_metadata(cfg, {})
    with pytest.raises(ConfigError, match="adapter_options"):
        heartlib._validate_resume_metadata(cfg, {"adapter_options": {"use_rslora": True}})
    cfg.lora.use_rslora = True
    with pytest.raises(ConfigError, match="adapter_options"):
        heartlib._validate_resume_metadata(cfg, {})
    cfg = config(tmp_path, "diffrhythm2", fisher_ppx_enabled=True)
    saved = {"fisher_ppx_enabled": True, "rank_map": {"q": 2}}
    assert lora_utils.resume_options(cfg, {"adapter_options": saved}) == saved
    cfg.lora.fisher_rank_map = {"q": 3}
    with pytest.raises(ConfigError, match="adapter_options"):
        lora_utils.resume_options(cfg, {"adapter_options": saved})


def test_loraplus_full_layout(tmp_path):
    cfg = config(tmp_path, loraplus_lr_ratio=3)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    music_ar.inject(model, cfg)
    opt = music_ar.optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 / (1 + step))
    model(torch.eye(4)).sum().backward()
    opt.step()
    scheduler.step()
    state = dict(optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), step=1)
    assert len(opt.param_groups) == 2
    heartlib._validate_full_optimizer(state, model, cfg)
    heartlib._validate_full_scheduler(state)
    state["scheduler"]["_last_lr"].reverse()
    with pytest.raises(ConfigError, match="learning rates"):
        heartlib._validate_full_scheduler(state)
    state["optimizer"]["param_groups"].reverse()
    with pytest.raises(ConfigError, match="layout"):
        heartlib._validate_full_optimizer(state, model, cfg)


@pytest.mark.parametrize("mode", ["power", "exp"])
def test_average_full_and_weights_only(tmp_path, mode):
    cfg = config(tmp_path, ema_mode=mode, ema_power=0.1)
    model = nn.Sequential(nn.Linear(4, 4))
    music_ar.inject(model, cfg)
    opt = music_ar.optimizer(model, cfg)
    avg = music_ar.Average(model, cfg, opt)
    opt.step()
    model[0].lora_B.data.fill_(2)
    opt.step()
    avg.checkpoint(tmp_path, final=True)
    selected = model[0].lora_B.detach().clone()
    if mode == "exp":
        torch.testing.assert_close(selected, torch.full_like(selected, 0.2))
    cfg.trainer.resume_mode = "weights"
    assert music_ar.Average(model, cfg, opt, tmp_path).ema.step == 0
    torch.testing.assert_close(model[0].lora_B, selected)
    cfg.trainer.resume_mode = "full"
    assert music_ar.Average(model, cfg, opt, tmp_path).ema.step == 2
    torch.testing.assert_close(model[0].lora_B, torch.full_like(selected, 2))


@pytest.mark.parametrize("kind", ["dora", "lora", "loha"])
def test_identity_and_voice_bias(tmp_path, kind):
    cfg = config(tmp_path, "seedvc", adapter_kind=kind, bias="all")
    model = nn.Sequential(nn.Linear(4, 4))
    base = deepcopy(model)
    music_ar.inject(model, cfg)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(1)
    out = tmp_path / "voice.safetensors"
    cfg.multilora_stack = MultiLoraStack(multilora_export_path=out)
    flags = []
    avg = NS(checkpoint=lambda path, final: flags.append(final))
    music_vocal.save(model, cfg, tmp_path / "step", avg, pytest.fail, final=False)
    assert not out.exists()
    music_vocal.save(model, cfg, tmp_path / "final", avg, pytest.fail)
    assert flags == [False, True]
    torch.testing.assert_close(load_file(out)["lora_dit_0.diff_b"], torch.ones(4))
    path = materialize_zero_adapter(tmp_path / "final", tmp_path / "base")
    fresh = deepcopy(base)
    assert music_ar.load(fresh, cfg, path)
    torch.testing.assert_close(fresh(torch.eye(4)), base(torch.eye(4)))
    lora_utils.load_lora_state(fresh, tmp_path / "final")
    assert fresh[0].adapters_enabled
    torch.testing.assert_close(fresh.eval()(torch.eye(4)), model.eval()(torch.eye(4)))


def test_plain_lora_reuse_restores_bias(tmp_path):
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(2, 2))
    x = torch.eye(2)
    original = model(x).detach()
    lora_utils.apply_lora_adapters(model, target_modules=["0"], rank=1, alpha=1, dropout=0, bias_mode="all")
    assert type(model[0]) is lora_utils.LoRALinear
    trained = tmp_path / "trained"
    trained.mkdir()
    state = lora_utils.lora_state_dict(model)
    state["0.base_bias"] = model[0].bias.detach() + 2
    state["0.lora_B"] = torch.ones_like(state["0.lora_B"])
    torch.save(state, trained / "lora.pt")
    identity = materialize_zero_adapter(trained, tmp_path / "identity")
    lora_utils.load_lora_state(model, trained)
    expected = model(x).detach()
    lora_utils.load_lora_state(model, identity)
    assert not model[0].adapters_enabled
    torch.testing.assert_close(model[0].bias, model[0].original_bias)
    torch.testing.assert_close(model(x), original)
    lora_utils.load_lora_state(model, trained)
    assert model[0].adapters_enabled
    torch.testing.assert_close(model[0].bias, state["0.base_bias"])
    torch.testing.assert_close(model(x), expected)


def test_native_exact_targets_recipe_and_identity(tmp_path):
    cfg = config(tmp_path, "yue2")
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    base = deepcopy(model)
    adapter = music_ar.inject(model, cfg)
    adapter.metadata["target_modules"] = ("0", "1")
    adapter.save(model, tmp_path)
    meta = tmp_path / "adapter_config.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "base_sha256": "abc"}))
    music_ar.resume(model, tmp_path)
    policy = MultiLoraStack((MultiLoraSlot(tmp_path),))
    for variant, digest in [("other", None), ("tiny", "def")]:
        with pytest.raises(ConfigError, match="Incompatible"):
            policy.controller().native_entries("yue2", variant, digest)
    state = lora_utils.lora_state_dict(model)
    torch.save({k: v for k, v in state.items() if k.startswith("0.")}, tmp_path / "lora.pt")
    before = deepcopy(base.state_dict())
    with pytest.raises(ConfigError, match="declared targets"):
        music_ar.merge(base, "yue2", policy)
    torch.testing.assert_close(before, base.state_dict())


@pytest.mark.parametrize("algo", ["kto", "tkto"])
def test_replay_and_detached_baseline(tmp_path, algo):
    cfg = config(tmp_path, "magnet", dropout=0.5)
    cfg.preference_rl = PreferencePolicy(True, lm_preference_algo=algo)
    model = nn.Sequential(nn.Linear(4, 4))
    music_ar.inject(model, cfg)
    model[0].lora_B.data.fill_(1)
    prefs = music_ar.Preferences(cfg, model)
    opt = music_ar.optimizer(model, cfg)
    avg = music_ar.Average(model, cfg, opt, preferences=prefs)
    draws = []
    original = prefs.objective

    def objective(values, *args, **kwargs):
        if algo == "tkto":
            mask = kwargs["token_mask"]
            assert mask.device == values.device and mask.dtype == torch.float64
        return original(values, *args, **kwargs)

    def predict(i):
        draws.append((i, torch.is_grad_enabled(), torch.rand(1).item()))
        return model(torch.eye(4))[:, 0]

    prefs.objective = objective
    pair = PreferencePair("folk", "", tmp_path / "a", tmp_path / "b", token_mask=[1e-50] * 4)
    prefs.example((pair, [1, 2]), predict).backward()
    assert [grad for _, grad, _ in draws] == [False, True, False, True]
    assert draws[0][2] == draws[1][2] and draws[2][2] == draws[3][2]
    avg.checkpoint(tmp_path)
    new = music_ar.Preferences(cfg, model)
    music_ar.Average(model, cfg, opt, tmp_path, preferences=new)
    assert not new.baseline.value.requires_grad
    torch.testing.assert_close(new.baseline.value, prefs.baseline.value)
    legacy = music_ar.Preferences(cfg, model)
    music_ar.Average(model, cfg, opt, tmp_path / "legacy" / "step", preferences=legacy)
    assert legacy.baseline.value is None


@pytest.mark.parametrize("backend", ["acestep", "stable_audio3"])
def test_static_vendor_scaling_and_intervals(tmp_path, backend):
    cfg = config(tmp_path, backend)
    ace = backend == "acestep"
    suffix = ".weight" if ace else ""
    file = tmp_path / "in.safetensors"
    options = dict(use_rslora=True, alpha=4, lora_alpha=4, r=2)
    save_file({"p.lora_A" + suffix: torch.eye(2), "p.lora_B" + suffix: torch.eye(2)},
              file, metadata={"lora_config": json.dumps(options)})
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(file),))
    merged = vendor_stack(cfg, tmp_path)
    modules, settings = _read(merged.eval.adapter_path, ace)
    assert not settings["use_rslora"]
    a, b, scale = modules["p"]
    torch.testing.assert_close(b @ a * scale, torch.eye(2) * (4 / 2**0.5))
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(file, step_interval_end=0.5),))
    with pytest.raises(ConfigError, match="interval"):
        vendor_stack(cfg, tmp_path)
    with pytest.raises(ConfigError, match="interval"):
        music_ar.merge(nn.Module(), "yue", cfg.multilora_stack)


@pytest.mark.parametrize("ace,field", [(True, "target_modules"), (False, "target_modules"), (False, "include")])
def test_vendor_missing_declared_projection(tmp_path, ace, field):
    options = {field: ["q_proj", "v_proj"]}
    if ace:
        (tmp_path / "adapter_config.json").write_text(json.dumps(options))
    prefix = "base_model.model.block.q_proj" if ace else "model.block.q_proj.parametrizations.weight.0"
    suffix = ".weight" if ace else ""
    file = tmp_path / "adapter_model.safetensors"
    save_file({prefix + ".lora_" + key + suffix: torch.eye(2) for key in ("A", "B")},
              file, metadata={"lora_config": json.dumps(options)})
    with pytest.raises(ConfigError, match="declared targets"):
        _read(tmp_path, ace)


@pytest.mark.parametrize("key", ["rank_pattern", "alpha_pattern", "use_dora"])
def test_peft_stack_rejects_unsupported_options(tmp_path, key):
    options = {"r": 2, "lora_alpha": 2, key: True if key == "use_dora" else {"0": 2}}
    (tmp_path / "adapter_config.json").write_text(json.dumps(options))
    save_file({"0.lora_A.weight": torch.eye(2), "0.lora_B.weight": torch.eye(2)},
              tmp_path / "adapter_model.safetensors")
    with pytest.raises(ConfigError, match="PEFT"):
        music_ar.merge_one(nn.Sequential(nn.Linear(2, 2)), "yue", tmp_path)


def test_dense_export_collision_and_power_domain(tmp_path):
    with pytest.raises(ConfigError, match="collision"):
        export_single_file_safetensors(tmp_path / "out.safetensors", {"a.b_c": torch.eye(2), "a_b.c": torch.eye(2)})
    for value in (0, 0.30):
        with pytest.raises(ConfigError):
            flow_losses.PowerEMA(nn.Module(), value)
        with pytest.raises(ConfigError):
            replace(LoraConfig(), ema_mode="power", ema_power=value)


def test_missing_base_and_extra_resume_options(tmp_path):
    cfg = config(tmp_path, "yue2")
    model = nn.Sequential(nn.Linear(4, 4))
    adapter = music_ar.inject(model, cfg)
    adapter.save(model, tmp_path)
    controller = MultiLoraStack((MultiLoraSlot(tmp_path),)).controller()
    with pytest.raises(ConfigError, match="adapter base"):
        controller.native_entries("yue2", base_hash="abc")
    (tmp_path / "adapter_config.json").write_text(json.dumps({**adapter.metadata, "use_rslora": True}))
    with pytest.raises(ConfigError, match="recipe"):
        music_ar.resume(model, tmp_path)


@pytest.mark.parametrize("fmt,key", [("arrietty-native-v1", "target_modules"),
                                     ("arrietty-original-diffsinger-lora-v1", "targets"),
                                     ("legacy", "matched_modules")])
@pytest.mark.parametrize("targets", ["missing", None, [], ["0", "0"], ["1"], [None]])
def test_required_projection_declarations(tmp_path, fmt, key, targets):
    cfg = config(tmp_path, "diffsinger")
    model = nn.Sequential(nn.Linear(4, 4))
    source = deepcopy(model)
    adapter = music_ar.inject(source, cfg)
    meta = adapter.metadata
    meta["format"] = fmt
    del meta["target_modules"]
    if targets != "missing":
        meta[key] = targets
    adapter.save(model=source, directory=tmp_path)
    with pytest.raises(ConfigError, match="declared targets"):
        music_ar.merge_one(model, "diffsinger", tmp_path)
    assert not model[0]._forward_hooks


@pytest.mark.parametrize("key,options", [
    ("p.lora_magnitude_vector.weight", {}), ("p.bias", {}), ("p.base_bias", {}),
    ("p.weight", {}), ("p.lora_A.weight", {"bias": "all"}), ("p.lora_A.weight", {"use_dora": True}),
])
def test_unsafe_safetensors_baseline(tmp_path, key, options):
    root = tmp_path / "peft"
    root.mkdir()
    (root / "adapter_config.json").write_text(json.dumps(options))
    save_file({key: torch.ones(2)}, root / "adapter_model.safetensors")
    with pytest.raises(ConfigError, match="frozen base"):
        materialize_zero_adapter(root, tmp_path / "working")


@pytest.mark.parametrize("damage", [None, "missing_layer", "count", "family", "inventory"])
def test_aria_projection_inventory(tmp_path, damage):
    from arrietty.training import aria

    cfg = config(tmp_path, "aria")
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(tmp_path),))
    model = nn.ModuleList(nn.ModuleDict({k: nn.Linear(2, 2) for k in aria.TARGET_FAMILIES}) for _ in range(16))
    trained = deepcopy(model)
    names = aria.inject_aria_lora(trained, rank=2, alpha=2, dropout=0)
    state = lora_utils.lora_state_dict(trained)
    state[names[0] + ".lora_B"].fill_(1)
    meta = dict(backend="aria", variant="tiny", rank=2, alpha=2, target_modules=list(aria.TARGET_FAMILIES),
                module_count=len(names), tensor_names=sorted(state), base_sha256="abc")
    if damage == "missing_layer":
        for field in ("lora_A", "lora_B"):
            del state[names[-1] + "." + field]
    elif damage == "count":
        meta["module_count"] -= 1
    elif damage == "family":
        meta["target_modules"].pop()
    elif damage == "inventory":
        meta["tensor_names"].pop()
    (tmp_path / aria.ADAPTER_CONFIG).write_text(json.dumps(meta))
    save_file(state, tmp_path / aria.ADAPTER_FILE)
    stack = lora_utils.inference_stack(model, cfg, "lm", base_hash="abc")
    if damage:
        with pytest.raises(ConfigError, match="declared targets"), stack:
            pytest.fail("invalid Aria adapter attached")
    else:
        with stack:
            assert all(model.get_submodule(name)._forward_hooks for name in names)
            x = torch.eye(2)
            torch.testing.assert_close(model.get_submodule(names[0])(x), trained.get_submodule(names[0])(x))
    assert not any(layer._forward_hooks for layer in model.modules())


@pytest.mark.parametrize("targets", [["q_proj"], "all-linear", r"0\.q_proj"])
def test_musicgen_peft_primary_and_stack(tmp_path, monkeypatch, targets):
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora import model as peft_lora

    monkeypatch.setattr(peft_lora, "dispatch_awq", lambda *a, **k: None)
    cfg = config(tmp_path, "musicgen")
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(tmp_path),))
    base = nn.Sequential(nn.ModuleDict({"q_proj": nn.Linear(2, 2, bias=False)}))
    primary = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj"])).eval()
    projection = base[0].q_proj
    with torch.no_grad():
        projection.lora_B.default.weight.fill_(1)
    x = torch.eye(2)
    before = projection(x).detach()
    prefix = "base_model.model.0.q_proj."
    save_file({prefix + "lora_A.weight": x, prefix + "lora_B.weight": x.clone()},
              tmp_path / "adapter_model.safetensors")
    (tmp_path / "adapter_config.json").write_text(json.dumps(
        dict(peft_type="LORA", r=2, lora_alpha=2, target_modules=targets)))
    with music_ar.stack(primary, cfg):
        torch.testing.assert_close(projection(x), before + x)
    torch.testing.assert_close(projection(x), before)


def test_legacy_diffsinger_safetensors_and_peft_suffixes(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    before = model[0].weight.detach().clone()
    file = tmp_path / "adapter_model.safetensors"
    meta = tmp_path / "adapter_config.json"
    save_file({"0.lora_A": torch.eye(2), "0.lora_B": torch.eye(2)}, file)
    meta.write_text(json.dumps({"format": "arrietty-original-diffsinger-lora-v1", "targets": ["0"],
                                "rank": 2, "alpha": 2, "base_sha256": "abc"}))
    controller = MultiLoraStack((MultiLoraSlot(tmp_path),)).controller()
    entries = controller.native_entries("diffsinger", base_hash="abc")
    with controller.attach(model, "dit", entries):
        assert model[0]._forward_hooks
    torch.testing.assert_close(model[0].weight, before)

    paired = nn.ModuleList([nn.ModuleDict({"proj": nn.Linear(2, 2)}) for _ in range(2)])
    save_file({"0.proj.lora_A.weight": torch.eye(2), "0.proj.lora_B.weight": torch.eye(2)}, file)
    meta.write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2, "target_modules": ["proj"]}))
    with pytest.raises(ConfigError, match="declared targets"):
        music_ar.merge_one(paired, "yue", tmp_path)
