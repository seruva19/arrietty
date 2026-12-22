"""Small, offline checks of ACE Music training options and adapter interchange."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch as st
import torch
from torch import nn
from torch.nn import functional as F

from arrietty.config_acemusic_flash import AceMusicFlashConfig, PEFT_FIELDS
from arrietty.config_base import ConfigError
from arrietty.training import acemusic_flash as flash
from arrietty.training import acemusic_flash_dit as dit
from arrietty.training import acemusic_flash_losses as losses
from arrietty.training import acemusic_flash_peft as peft
from test_acemusic_flash import _config, _tiny_loop_lm
import test_acemusic_flash as fixtures

small_encoder = fixtures.small_encoder
tiny_dit = fixtures.tiny_dit


@pytest.mark.parametrize("reentrant", [None, False, True])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_swapped_loop_visit_gradients(reentrant, device):
    from torch.utils.checkpoint import checkpoint
    from arrietty.training.block_swap import BlockSwapPlan, TransformerBlockSwap

    def run(swap, checkpoint_mode):
        layer = peft.LoRALinear(nn.Linear(1, 1, bias=False), rank=1, alpha=1).to(device)
        with torch.no_grad():
            layer.weight.fill_(1)
            layer.lora_A.fill_(1)
            layer.lora_B.fill_(1)
        x = torch.ones(1, 1, device=device, requires_grad=True)
        gates = nn.Parameter(torch.tensor([0.25], device=device))
        if swap:
            controller = TransformerBlockSwap([layer], BlockSwapPlan(1, 0, (0,)), device=device)
        if checkpoint_mode is not None:
            y = checkpoint(peft.loop_layer, layer, x, gates[0], use_reentrant=checkpoint_mode)
        else:
            y = peft.loop_layer(layer, x, gates[0])
        assert peft.active_gate.get() is None
        y.backward()
        assert peft.active_gate.get() is None
        if swap:
            controller.close()
        return y.item(), x.grad.item(), layer.lora_A.grad.item(), layer.lora_B.grad.item(), gates.grad.item()

    expected = run(False, None)
    assert expected == (1.25, 1.25, 0.25, 0.25, 1.0)
    assert run(False, reentrant) == expected
    assert run(True, reentrant) == expected


@pytest.mark.parametrize("kind", [*peft.ADAPTERS, "pissa", "lokr_dora", "dora_pissa"])
@pytest.mark.parametrize("target", ["lm", "dit"])
def test_adapter_round_trip_and_streamed_weight(kind, target, tmp_path):
    torch.manual_seed(8)
    base = nn.Linear(8, 6)
    x = torch.randn(4, 8)
    reference = base(x).detach()
    name = {"pissa": "lora", "dora_pissa": "dora_rows", "lokr_dora": "lokr"}.get(kind, kind)
    args = dict(rank=2, alpha=3, bias_mode="lora_only", use_rslora=True,
                init_mode="pissa" if "pissa" in kind else "default")
    if name == "lokr":
        args["lokr_dora"] = kind == "lokr_dora"
    layer = peft.ADAPTERS[name](deepcopy(base), **args)
    model = nn.Sequential(layer)
    torch.testing.assert_close(model(x), reference)
    torch.testing.assert_close(layer.compute_delta_weight(), torch.zeros_like(base.weight))
    model(x).square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() for p in layer.parameters(recurse=False))
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.02)
    with peft.adapters_disabled(model):
        torch.testing.assert_close(model(x), reference)
    merged = layer.compute_merged_weight()
    torch.testing.assert_close(model(x), F.linear(x, merged, layer.bias))
    if kind == "oft":
        torch.testing.assert_close(merged @ merged.T, base.weight @ base.weight.T)
    if kind == "dora_rows":
        torch.testing.assert_close(merged.norm(dim=1), layer.magnitude)
    if kind == "lora_xs":
        assert layer.core.numel() == 4 and not layer.basis_U.requires_grad
    metadata = {**args, "target": target, "adapter_type": name, "bias": "lora_only"}
    root = flash._save_final_adapter(torch, st, run_dir=tmp_path, model=model, metadata=metadata, trainer_state={})
    other = nn.Sequential(peft.ADAPTERS[name](deepcopy(base), **args))
    flash._load_adapter_parameters(torch, st, other, root, lora_linear_type=peft.LoRALinear)
    torch.testing.assert_close(other(x), model(x))
    directory = tmp_path / "source"
    directory.mkdir()
    prefix = "model.0." if target == "dit" else "0."
    st.save_file({prefix + k: v for k, v in base.state_dict().items()}, directory / "weights.safetensors")
    merge = dit.merge_acemusic_flash_dit_adapter if target == "dit" else flash.merge_acemusic_flash_adapter
    merge(directory, root, tmp_path / "merged", metadata)
    state = st.load_file(tmp_path / "merged/weights.safetensors")
    torch.testing.assert_close(state[prefix + "weight"], merged)
    torch.testing.assert_close(state[prefix + "bias"], layer.bias)


@pytest.mark.parametrize("kind", peft.ADAPTERS)
def test_fp16_master_parameters(kind):
    layer = peft.ADAPTERS[kind](nn.Linear(8, 6).half(), rank=2, alpha=3, bias_mode="all")
    layer(torch.randn(4, 8).half()).float().sum().backward()
    assert all(p.dtype == torch.float32 and p.grad is not None for p in layer.parameters() if p.requires_grad)


def test_filter_and_lr_groups():
    model = nn.Module()
    for name in ("cross_attn", "self_attn", "norm", "other"):
        model.add_module(name, nn.Module())
        getattr(model, name).q_proj = nn.Linear(4, 4)
    model.requires_grad_(False)
    lora = SimpleNamespace(target_modules=["q_proj"], rank=2, alpha=4, bias="none", dropout=0)
    section = AceMusicFlashConfig(adapter_type="dora_rows", attention_scope="self", use_rslora=True)
    assert peft.apply_adapters(model, lora, section, lora.target_modules) == ["self_attn.q_proj"]
    layer = model.self_attn.q_proj
    assert layer.scaling == pytest.approx(4 / 2**0.5)
    slow, fast = peft.optimizer_groups(model, 1e-4, 3)
    assert set(slow["params"]) == {layer.lora_A, layer.magnitude}
    assert set(fast["params"]) == {layer.lora_B}
    slow, fast = peft.optimizer_groups(model, 1e-4, 3, scope="all_b_factors")
    assert set(slow["params"]) == {layer.lora_A}
    assert set(fast["params"]) == {layer.lora_B, layer.magnitude}
    assert fast["lr"] == pytest.approx(3e-4)
    assert peft.matches_scope("layer.attn2.to_k", "cross")
    assert peft.matches_scope("plain", "both")


def test_storage_and_protected_weights(monkeypatch):
    base = nn.Linear(12, 8).requires_grad_(False)
    for key in ("embed_tokens", "lm_head", "layers.0.input_layernorm", "RMSNorm", "loop_gate", "loop.projection",
                "orthoinj.projection", "timestep_embed"):
        assert not peft.is_nf4_quantizable_linear(key, base)
    assert peft.is_nf4_quantizable_linear("model.layers.0.self_attn.q_proj", base)
    assert not peft.is_nf4_quantizable_linear("q_proj", nn.LayerNorm(4))
    model = nn.Sequential(base)
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    with pytest.raises(ConfigError, match="bitsandbytes"):
        peft.quantize_frozen(model, "nf4_dynamic", torch.device("cpu"))
    peft.quantize_frozen(model, "fp8_scaled", torch.device("cpu"))
    assert model[0].packed.element_size() == 1
    torch.testing.assert_close(model[0].weight, base.weight, atol=0.015, rtol=0)
    x = torch.randn(3, 12, requires_grad=True)
    model(x).sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("key,value", [
    ("flow_shift", 6.1), ("input_perturbation", 0.051), ("min_snr_gamma", 1.0), ("label_smoothing", 0.21),
    ("num_timestep_buckets", 1), ("optimizer_type", "unknown"), ("adapter_type", "bad"), ("padding_free", "true"),
    ("sample_every_n_steps", -1), ("z_loss_weight", float("nan")), ("exclude_patterns", "norm"),
])
def test_option_validation(key, value, tmp_path):
    with pytest.raises(ConfigError, match=key):
        AceMusicFlashConfig.from_dict({key: value}, base_dir=tmp_path)


@pytest.mark.parametrize("slug,adapter", [("colab-t4", "lora"), ("dora-dop", "dora_rows"), ("lokr-style", "lokr")])
def test_training_presets(slug, adapter, tmp_path):
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_compile import compile_graph_spec

    specs = _node_type_map(tmp_path)
    node = specs["acemusic_flash_peft"]
    assert node["backend"] == "acemusic_flash"
    assert {f["key"] for f in node["fields"]} == PEFT_FIELDS.keys()
    port = next(p for p in specs["trainer_acemusic_flash"]["inputs"] if p["key"] == "acemusic_peft")
    assert not port["required"] and port["allowed_source_backends"] == ["acemusic_flash"]
    path = Path(__file__).parents[1] / "configs/acemusic_flash" / f"workflow-training-{slug}.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.eval.style_prompt == "An instrumental electronic pop song"
    assert config.acemusic_flash.adapter_type == adapter
    if slug == "colab-t4":
        assert config.acemusic_flash.quantize_base == "nf4_dynamic" and config.trainer.precision == "bf16"


def test_chunked_regularization_and_packed_loop(tmp_path, monkeypatch):
    model, _ = _tiny_loop_lm(tmp_path)
    flash._install_lm_loop(model, tmp_path / "loop", 32, False)
    model.eval()
    sequences = [flash._LMExample([2, 4, 7, 9], 0), flash._LMExample([3, 5, 6], 0)]
    packed = flash._collate(torch, None, sequences, "cpu", padding_free=True, mask_prompt_loss=False)
    assert packed["cu_seqlens"].tolist() == [0, 4, 7] and packed["labels"][0, 4] == -100
    section = AceMusicFlashConfig(z_loss_weight=0.01, label_smoothing=0.1, use_liger_flce=True)
    monkeypatch.setitem(sys.modules, "liger_kernel", None)
    actual = flash._lm_training_loss(model, **packed, section=section)
    logits = torch.cat([model(input_ids=torch.tensor([seq.ids])).logits[0, :-1] for seq in sequences])
    reference = F.cross_entropy(logits, torch.tensor([4, 7, 9, 5, 6]), label_smoothing=0.1)
    reference = reference + 0.01 * logits.logsumexp(-1).square().mean()
    torch.testing.assert_close(actual, reference)
    actual.backward()
    assert torch.isfinite(model.lm_head.weight.grad).all()


def test_flow_sampling_and_masks():
    section = AceMusicFlashConfig(dit_timestep_sampling="uniform", num_timestep_buckets=4)
    for i in range(4):
        assert i / 4 <= losses.sample_timestep(section, "cpu", i) < (i+1) / 4
    torch.testing.assert_close(losses.flow_shift(torch.tensor(0.5), 3), torch.tensor(0.75))
    mask = torch.tensor([True, False])
    assert losses.masked_velocity_loss(torch.tensor([[1], [8]]), torch.zeros(2, 1), mask) == 1
    assert losses.dispersive_loss(torch.ones(1, 3)) == 0
    assert losses.dispersive_loss(torch.eye(3)) < losses.dispersive_loss(torch.ones(3, 3))
    assert sorted(losses.duration_bucket_order([4, 9, 3, 2, 7], 2)) == list(range(5))


def test_dit_training_preview_ema_and_cache_boundary(tiny_dit, tmp_path, monkeypatch):
    config = tiny_dit
    section = config.acemusic_flash
    section.adapter_type = "dora_rows"
    section.two_pass_offload = section.duration_bucketing = True
    section.dop_weight = section.anchor_alpha = section.dispersive_weight = 0.1
    section.edm2_ema_sigma = 0.05
    section.input_perturbation = 0.02
    section.sample_every_n_steps = 1
    section.quantize_base = "fp8_scaled"
    section.audio_prompt_dropout = section.drop_desc_p = section.drop_other_p = 1.0
    trainer = config.trainer
    trainer.device, trainer.precision, trainer.scheduler_type = "cpu", "fp32", "constant"
    trainer.batch_size, trainer.epochs, trainer.warmup_steps = 2, 1, 0
    trainer.save_every = 1
    from arrietty.acemusic_flash_assets import resolved_acemusic_flash_assets
    paths = resolved_acemusic_flash_assets(config)
    paths["spec encoder"].write_bytes(b"fixture")
    sample = tmp_path / "sample.safetensors"
    st.save_file(dict(latents=torch.rand(4, 128), music_tokens=torch.arange(4),
                      prompt_h=torch.zeros(1, 2, 16), lyric_h=torch.zeros(1, 1, 16)), sample)
    events = []
    metrics = []
    load = dit.load_dit

    def load_model(*args):
        assert events[-2:] == ["encode", "release"]
        return load(*args)

    def preview(*, model, step, seed, output_path):
        import soundfile as sf

        assert not model.training and step == 1
        sf.write(output_path, torch.zeros(32).numpy(), 48000)
        return {"seed": seed}

    monkeypatch.setattr(dit, "prepare_dit_cache", lambda *args: events.append("encode") or [sample, sample])
    monkeypatch.setattr(dit, "_release", lambda device: events.append("release"))
    monkeypatch.setattr(dit, "load_dit", load_model)
    flash.train_acemusic_flash(config, run_dir=tmp_path, log_event=lambda *a: events.append(a[1]),
                               update_metrics=lambda e, s, m: metrics.append(m), sample_callback=preview)
    assert "preview" in events
    assert (tmp_path / "samples/step-000001/metadata.json").is_file()
    assert all(f"dit_loss_t_bin_{i}" in metrics[-1] for i in range(4))
    ema = tmp_path / "final_adapter/ema"
    assert (ema / "adapter_model.safetensors").is_file()
    dit.merge_acemusic_flash_dit_adapter(paths["DiT"], ema, tmp_path / "merged",
                                         flash.load_acemusic_flash_adapter_metadata(ema))


def test_preview_gracefully_skips_missing_assets(tmp_path):
    config = _config(tmp_path)
    config.trainer.device = "cpu"
    config.acemusic_flash.sample_every_n_steps = 2
    events = []
    before = torch.get_rng_state()
    for step in (1, 2):
        flash.sample_preview(config, tmp_path, step, nn.Identity(), {"target": "lm"}, lambda *a: events.append(a[1]))
    assert events == ["preview_skipped"] and torch.equal(before, torch.get_rng_state())


def test_legacy_config_omits_optional_policy(tmp_path):
    config = _config(tmp_path)
    assert PEFT_FIELDS.keys().isdisjoint(config.to_dict()["acemusic_flash"])
    legacy = config.to_dict()["acemusic_flash"]
    config.acemusic_flash = AceMusicFlashConfig.from_dict({**legacy, "optimizer_type": "inherit"}, base_dir=tmp_path)
    assert config.to_dict()["acemusic_flash"] == legacy
    config.lora.target_modules = ["final_proj"]
    model = nn.Module()
    model.final_proj = nn.Linear(4, 4)
    assert peft.apply_adapters(deepcopy(model), config.lora, config.acemusic_flash, ["final_proj"]) == ["final_proj"]
    config.acemusic_flash = AceMusicFlashConfig.from_dict({"adapter_type": "lora"}, base_dir=tmp_path)
    serialized = config.to_dict()["acemusic_flash"]
    from arrietty.config_acemusic_flash import OPTIONAL_FIELDS

    assert PEFT_FIELDS.keys() - set(OPTIONAL_FIELDS) <= serialized.keys()
    assert set(OPTIONAL_FIELDS).isdisjoint(serialized)
    assert isinstance(serialized["exclude_patterns"], list)
    assert not peft.apply_adapters(model, config.lora, config.acemusic_flash, ["final_proj"])


def test_cache_silence_and_encoder_lifecycle(tiny_dit, tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    section = tiny_dit.acemusic_flash
    section.two_pass_offload = section.mask_trailing_silence = True
    section.use_closed_loop_encoder = False
    row = flash.AceMusicFlashRow("pop", "", tmp_path / "song.wav", tmp_path / "tokens.npy")
    wave = np.zeros(1920 * 4)
    wave[0] = wave[1920 * 2] = 1e-6
    sf.write(row.audio_path, wave, 48000, subtype="FLOAT")
    np.save(row.music_tokens_path, np.arange(4))
    events = []

    def encoder(name):
        return SimpleNamespace(to=lambda device: events.append((name, device)))

    def text(*args):
        return [torch.zeros(1, 1, 16, dtype=torch.bfloat16) for _ in range(2)]

    text.encoders = [encoder("caption"), encoder("lyrics")]
    monkeypatch.setattr(dit, "load_ace_spec_encoder_v2", lambda *a, **kw: encoder("spec"))
    monkeypatch.setattr(dit, "encode_audio_to_acemusic_latents", lambda *a, **kw: (torch.ones(4, 128), False))
    monkeypatch.setattr(dit, "_load_text", lambda *a: text)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("released"))

    def prepare():
        return dit.prepare_dit_cache(tiny_dit, [row], tmp_path, torch.device("cuda"), torch.float32, lambda *a: None)[0]

    path = prepare()
    assert st.load_file(path)["valid_frames"].item() == 3
    assert path == prepare()
    assert events == [("spec", "cpu"), "released", "released", ("caption", "cpu"), ("lyrics", "cpu"), "released"]
    cached = st.load_file(path)
    for invalid in (None, 0, 5, 2.0, True, [2]):
        cached.pop("valid_frames", None)
        if invalid is not None:
            cached["valid_frames"] = torch.tensor(invalid)
        st.save_file(cached, path)
        assert st.load_file(prepare())["valid_frames"].item() == 3
    section.mask_trailing_silence = False
    original = prepare()
    assert original != path and "valid_frames" not in st.load_file(original)


def test_perturbation_preserves_velocity_target(monkeypatch):
    section = AceMusicFlashConfig(input_perturbation=0.05, dit_timestep_sampling="uniform")
    sample = dict(latents=torch.zeros(3, 128), music_tokens=torch.arange(3),
                  prompt_h=torch.zeros(1, 1, 2), lyric_h=torch.zeros(1, 1, 2))
    monkeypatch.setattr(losses, "sample_timestep", lambda *a: torch.tensor([0.25]))
    noises = iter([1.0, 2.0])
    monkeypatch.setattr(torch, "randn_like", lambda x, **kw: torch.full_like(x, next(noises)))

    def predict(value, source, mask, *args):
        torch.testing.assert_close(value[:3], torch.full((3, 128), 0.35))
        assert mask.tolist() == [1, 1, 1, 0]
        return torch.where(mask[:, None].bool(), 1.0, 500.0)

    assert dit.flow_loss(predict, torch.zeros(4, 128), sample, section).item() == 0


def test_lm_packed_training_and_ema_resume(tmp_path, monkeypatch):
    import numpy as np
    import transformers
    from arrietty.acemusic_flash_assets import resolved_acemusic_flash_assets
    from test_acemusic_flash import _TinyTokenizer

    config = _config(tmp_path)
    _tiny_loop_lm(resolved_acemusic_flash_assets(config)["language model"])
    np.save(tmp_path / "tokens.npy", np.arange(6, dtype=np.int32))
    config.dataset.manifest_csv.write_text("caption,lyrics,music_tokens_path\npop,hello,tokens.npy\njazz,yo,tokens.npy\n")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _TinyTokenizer())
    trainer = config.trainer
    trainer.device, trainer.precision, trainer.scheduler_type = "cpu", "fp32", "constant"
    trainer.batch_size, trainer.epochs, trainer.warmup_steps = 2, 1, 0
    trainer.gradient_checkpointing = True
    section = config.acemusic_flash
    section.two_pass_offload = section.padding_free = section.use_rslora = True
    section.init_mode = "pissa"
    section.edm2_ema_sigma = 0.1
    section.label_smoothing = section.anchor_alpha = section.dop_weight = 0.05
    section.z_loss_weight = 1e-4
    section.lora_plus_lr_ratio = 2

    def train(directory):
        flash.train_acemusic_flash(config, run_dir=directory, log_event=lambda *a: None, update_metrics=lambda *a: None)
        return directory / "final_adapter"

    trainer.resume_from = train(tmp_path / "first")
    trainer.epochs = 2
    root = train(tmp_path / "second")
    result = flash.load_acemusic_flash_adapter_metadata(root / "ema")
    assert result["ema_step"] == result["step"] == 2
    assert result["loop_layout"] == [1, 1, 1] and result["loop_depth"] == 2
    assert result["use_rslora"] and result["init_mode"] == "pissa"
    state = torch.load(root / "trainer_state.pt", weights_only=True, map_location="cpu")
    assert all(v.dtype == torch.float32 for v in state["ema"]["shadow"].values())
    assert not any("initial" in key for key in state["ema"]["shadow"])


def test_reject_prepacked_checkpoint_before_loading(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"bits": 4}}))
    with pytest.raises(ConfigError, match="unquantized BF16"):
        flash._load_training_model(torch, None, st, tmp_path, device="cpu", dtype=torch.bfloat16)


def test_fused_loss_options_and_missing_paged_optimizer(tmp_path, monkeypatch):
    calls = []

    class Fused:
        def __init__(self, *, label_smoothing, lse_square_scale):
            calls.append((label_smoothing, lse_square_scale))

        def __call__(self, weight, x, labels):
            logits = F.linear(x, weight)
            return F.cross_entropy(logits, labels, label_smoothing=0.1) + 0.02 * logits.logsumexp(-1).square().mean()

    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", SimpleNamespace(LigerFusedLinearCrossEntropyLoss=Fused))
    head = nn.Linear(4, 8, bias=False)
    hidden = torch.randn(2, 5, 4, requires_grad=True)
    labels = torch.tensor([[-100, -100, 1, 2, 3], [3, 5, 4, 2, -100]])
    args = dict(z_loss_weight=0.02, label_smoothing=0.1, chunk_size=2)
    fused = flash._chunked_causal_loss(hidden, labels, head, use_liger_flce=True, **args)
    expected = flash._chunked_causal_loss(hidden, labels, head, **args)
    assert calls == [(0.1, 0.02)]
    torch.testing.assert_close(fused, expected)
    config = _config(tmp_path)
    config.acemusic_flash.optimizer_type = "paged_adamw_8bit"
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    with pytest.raises(ConfigError, match="bitsandbytes"):
        flash._optimizer(torch, config, list(head.parameters()))


def test_fp8_dora_identity_and_cpu_swap_fallback(tmp_path):
    model = nn.Module()
    model.layers = nn.ModuleList([peft.DoRARowsLinear(nn.Linear(4, 4), rank=2, alpha=2)])
    cpu = torch.device("cpu")
    peft.quantize_frozen(model, "fp8_scaled", cpu)
    layer = model.layers[0]
    torch.testing.assert_close(layer.compute_delta_weight(), torch.zeros(4, 4))
    x = torch.randn(3, 4, requires_grad=True)
    layer(x).sum().backward()
    torch.testing.assert_close(x.grad, layer.weight.sum(dim=0).expand_as(x))
    config = _config(tmp_path)
    config.acemusic_flash.block_swap = config.acemusic_flash.cpu_activation_offload = True
    events = []
    config.trainer.block_swap_fail_if_unsupported = True
    with pytest.raises(ConfigError, match="CUDA"):
        peft.place_model(model, model, config, cpu, lambda *args: None)
    config.trainer.block_swap_fail_if_unsupported = False
    with peft.place_model(model, model, config, cpu, lambda *args: events.append(args)), peft.activation_context(
        config.acemusic_flash, cpu
    ):
        assert layer(x).isfinite().all()
    assert any("CUDA" in event[2] for event in events)
    assert config.trainer.block_swap_count == 0


@pytest.mark.parametrize("kind", ["dora_rows", "lokr"])
@pytest.mark.parametrize("mode", ["fp8_scaled", "nf4_dynamic"])
def test_quantized_magnitude_merge_on_fresh_base(kind, mode, monkeypatch, tmp_path):
    base = nn.Linear(8, 6, bias=False)
    original = base.weight.detach().clone()
    model = nn.Sequential(peft.ADAPTERS[kind](base, rank=2, alpha=2, lokr_dora=True))
    device = torch.device("cpu")
    if mode == "nf4_dynamic":
        def fake_nf4(layer, device, bnb):
            with torch.no_grad():
                layer.weight.copy_((layer.weight * 16).round() / 16)
            return layer

        monkeypatch.setattr(peft, "_NF4Linear", fake_nf4)
        monkeypatch.setattr(peft, "bitsandbytes", lambda: object())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        device = torch.device("cuda")
    peft.quantize_frozen(model, mode, device)
    assert not torch.equal(original, model[0].weight)
    meta = dict(rank=2, alpha=2, adapter_type=kind, lokr_dora=True, quantize_base=mode)
    root = flash._save_final_adapter(torch, st, run_dir=tmp_path, model=model, metadata=meta,
                                     trainer_state={"step": 0}, intermediate=True)
    source = tmp_path / "source"
    source.mkdir()
    st.save_file({"0.weight": original}, source / "weights.safetensors")
    flash.merge_acemusic_flash_adapter(source, root, tmp_path / "merged", meta)
    assert torch.equal(st.load_file(tmp_path / "merged/weights.safetensors")["0.weight"], original)
    with torch.no_grad():
        model[0].magnitude.mul_(2)
    assert torch.equal(peft.merged_weight(original, peft.adapter_parts(model[0]), meta), original * 2)


def test_power_ema_integrated_profile():
    model = nn.Sequential(peft.LoRALinear(nn.Linear(1, 1), rank=1, alpha=1))
    ema = losses.PowerEMA(model, 0.28)
    with torch.no_grad():
        model[0].lora_B.fill_(1)
        ema.update()
        model[0].lora_B.zero_()
        ema.update()
    assert ema.shadow["0.lora_B"].item() == pytest.approx(0.5 ** (ema.gamma + 1))


def test_audio_dropout_keeps_only_trainable_projection_connected(tiny_dit):
    model, silence = dit.load_dit(tiny_dit.acemusic_flash.dit_dir, "cpu", torch.float32)
    model.requires_grad_(False)
    proj = model.embeddings.ace_music_token_proj.requires_grad_(True)
    tiny_dit.acemusic_flash.audio_prompt_dropout = 1.0
    sample = dict(latents=torch.rand(4, 128), music_tokens=torch.arange(4),
                  prompt_h=torch.zeros(1, 2, 16), lyric_h=torch.zeros(1, 1, 16))
    dit.flow_loss(model, silence, sample, tiny_dit.acemusic_flash).backward()
    assert proj.weight.grad is not None and not proj.weight.grad.any()


def test_optimizer_inheritance_and_resume(tmp_path):
    config = _config(tmp_path)
    config.trainer.optimizer_type = "adafactor"
    section = config.acemusic_flash
    section.padding_free = True
    section.flow_shift = 2
    assert "optimizer_type" not in config.to_dict()["acemusic_flash"]
    section.edm2_ema_sigma = 0.1
    params = [nn.Parameter(torch.ones(1))]
    assert type(flash._optimizer(torch, config, params)).__name__ == "Adafactor"
    meta = flash._metadata(config, epoch=1, step=1, target_modules=[])
    assert meta["optimizer_type"] == "adafactor"
    flash._check_resume_options(meta, config)
    section.optimizer_type = "adamw"
    assert isinstance(flash._optimizer(torch, config, params), torch.optim.AdamW)
    with pytest.raises(ConfigError, match="optimizer_type mismatch"):
        flash._check_resume_options(meta, config)


@pytest.mark.parametrize("swap", [False, True])
def test_paged_optimizer_rejects_cpu_group(tmp_path, swap):
    config = _config(tmp_path)
    config.acemusic_flash.optimizer_type = "paged_adamw_8bit"
    config.acemusic_flash.block_swap = swap
    with pytest.raises(ConfigError, match="block_swap.*CPU"):
        flash._optimizer(torch, config, [{"params": [nn.Parameter(torch.ones(1))]}])


@pytest.mark.parametrize("kind", ["pissa", "dora_rows", "lokr", "loha", "lora_xs"])
def test_final_requires_successful_step_and_effective_delta(kind, tmp_path):
    cls = peft.LoRALinear if kind == "pissa" else peft.ADAPTERS[kind]
    layer = cls(nn.Linear(4, 4), rank=2, alpha=2, init_mode="pissa" if kind == "pissa" else "default")
    model = nn.Sequential(layer)

    def save(step, resume_step=0):
        return flash._save_final_adapter(torch, st, run_dir=tmp_path, model=model, metadata={"step": step},
                                         trainer_state={"step": step}, resume_step=resume_step)

    with pytest.raises(ConfigError, match="no effective update"):
        save(1)
    with torch.no_grad():
        for param in layer.parameters(recurse=False):
            param.add_(0.1)
    with pytest.raises(ConfigError, match="successful optimizer step"):
        save(0)
    with pytest.raises(ConfigError, match="successful optimizer step"):
        save(3, resume_step=3)
    assert (save(1) / "adapter_model.safetensors").is_file()


def test_duration_buckets_keep_remainder_last(monkeypatch):
    monkeypatch.setattr(torch, "randperm", lambda n: torch.arange(n).flip(0))
    assert losses.duration_bucket_order([1, 2, 30, 31, 99], 2) == [2, 3, 0, 1, 4]


def test_preservation_chunks_during_forward_and_backward():
    class Encoder(nn.Embedding):
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=super().forward(input_ids))

    model = nn.Module()
    model.model = Encoder(8, 4)
    model.lm_head = nn.Linear(4, 8)
    sizes = []
    model.lm_head.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
    ids = torch.arange(260).remainder(8).unsqueeze(0)
    section = AceMusicFlashConfig(dop_weight=0.1, anchor_alpha=0.2)
    loss = flash._lm_training_loss(model, ids, None, ids, section=section)
    assert sizes == [128, 128, 128, 128, 3, 3]
    loss.backward()
    assert len(sizes) > 6 and max(sizes) == 128
    assert torch.isfinite(model.model.weight.grad).all()


@pytest.mark.parametrize("kind", ["dora_rows", "lokr"])
def test_initial_magnitude_survives_device_rounding(kind, monkeypatch):
    layer = peft.ADAPTERS[kind](nn.Linear(8, 8), rank=2, alpha=2, lokr_dora=True)
    norm = torch.Tensor.norm

    def rounded_norm(tensor, *args, **kwargs):
        value = norm(tensor, *args, **kwargs)
        return torch.nextafter(value, torch.full_like(value, float("inf")))

    monkeypatch.setattr(torch.Tensor, "norm", rounded_norm)
    with pytest.raises(ConfigError, match="no effective update"):
        peft.validate_effective_update(layer)
    with torch.no_grad():
        layer.magnitude[0].mul_(2)
    peft.validate_effective_update(layer)


@pytest.mark.parametrize("sigma", [0.285, 1 / 12 ** 0.5])
def test_shared_power_ema_upper_boundary(tmp_path, sigma):
    config = _config(tmp_path)
    config.lora.ema_mode = "power"
    config.lora.ema_power = sigma
    restored = type(config).from_dict(config.to_dict())
    assert restored.acemusic_flash.edm2_ema_sigma == restored.lora.ema_power == sigma
    assert flash._training_ema(restored, torch.nn.Linear(2, 2)).sigma == sigma


def test_shared_ema_modes_and_legacy_sigma(tmp_path):
    from arrietty.config_acemusic_flash import validate_acemusic_flash_config

    config = _config(tmp_path)
    model = torch.nn.Linear(2, 2)
    assert flash._training_ema(config, model) is None
    config.lora.ema_mode = "power"
    config.lora.ema_power = 0.12
    assert flash._training_ema(config, model).sigma == 0.12
    restored = type(config).from_dict(config.to_dict())
    assert restored.acemusic_flash.edm2_ema_sigma == 0.12
    config.acemusic_flash.edm2_ema_sigma = 0.17
    assert type(config).from_dict(config.to_dict()).acemusic_flash.edm2_ema_sigma == 0.17
    assert flash._training_ema(config, model).sigma == 0.17
    config.lora.ema_mode = "exp"
    with pytest.raises(ConfigError, match="edm2_ema_sigma"):
        validate_acemusic_flash_config(config)
    config.acemusic_flash.edm2_ema_sigma = 0
    assert flash._training_ema(config, model).mode == "exp"
