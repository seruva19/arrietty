from __future__ import annotations

import json
import inspect
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError
from arrietty.training import lumina_t2music as runtime
from arrietty.training import lumina_t2music_loader as source_loader


def _bind_tiny_vae_contract(monkeypatch: pytest.MonkeyPatch, released: dict[str, torch.Tensor]) -> None:
    component = {
        name.removeprefix(source_loader.VAE_COMPONENT_PREFIX): value
        for name, value in released.items()
        if name.startswith(source_loader.VAE_COMPONENT_PREFIX)
    }
    remainder = {
        name: value for name, value in released.items()
        if not name.startswith(source_loader.VAE_COMPONENT_PREFIX)
    }
    monkeypatch.setattr(source_loader, "VAE_RELEASED_TENSOR_COUNT", len(released))
    monkeypatch.setattr(source_loader, "VAE_RELEASED_SCHEMA_SHA256", source_loader._schema_sha256(source_loader._tensor_schema(released)))
    monkeypatch.setattr(source_loader, "VAE_COMPONENT_TENSOR_COUNT", len(component))
    monkeypatch.setattr(source_loader, "VAE_COMPONENT_SCHEMA_SHA256", source_loader._schema_sha256(source_loader._tensor_schema(component)))
    monkeypatch.setattr(source_loader, "VAE_NON_COMPONENT_TENSOR_COUNT", len(remainder))
    monkeypatch.setattr(source_loader, "VAE_NON_COMPONENT_SCHEMA_SHA256", source_loader._schema_sha256(source_loader._tensor_schema(remainder)))


def test_released_vae_loader_extracts_exact_prefixed_component(monkeypatch: pytest.MonkeyPatch) -> None:
    model = nn.Linear(2, 2)
    expected = {name: torch.full_like(value, 0.375) for name, value in model.state_dict().items()}
    released = {
        **{f"first_stage_model.{name}": value for name, value in expected.items()},
        "model.diffusion.weight": torch.ones(1),
        "cond_stage_model.weight": torch.ones(1, 2),
    }
    _bind_tiny_vae_contract(monkeypatch, released)
    source_loader.load_verified_lumina_vae(
        model, {"state_dict": released}, asset_sha256=source_loader.VAE_CHECKPOINT_SHA256,
    )
    assert all(torch.equal(model.state_dict()[name], value) for name, value in expected.items())


def test_released_vae_loader_rejects_schema_and_nonfinite_component(monkeypatch: pytest.MonkeyPatch) -> None:
    model = nn.Linear(1, 1)
    released = {
        "first_stage_model.weight": torch.ones_like(model.weight),
        "first_stage_model.bias": torch.full_like(model.bias, float("nan")),
        "model.diffusion.weight": torch.ones(1),
    }
    _bind_tiny_vae_contract(monkeypatch, released)
    with pytest.raises(ConfigError, match="non-finite"):
        source_loader.load_verified_lumina_vae(
            model, {"state_dict": released}, asset_sha256=source_loader.VAE_CHECKPOINT_SHA256,
        )
    released["unexpected"] = torch.ones(1)
    with pytest.raises(ConfigError, match="schema changed"):
        source_loader.load_verified_lumina_vae(
            model, {"state_dict": released}, asset_sha256=source_loader.VAE_CHECKPOINT_SHA256,
        )


def test_cfm_integer_t_objective_matches_independent_calculation() -> None:
    x1 = torch.tensor([[[2.0, -1.0]]])
    x0 = torch.tensor([[[0.5, 3.0]]])
    timesteps = torch.tensor([250], dtype=torch.long)
    seen = {}

    def predict(x_t, integer_t):
        seen["x_t"] = x_t.clone()
        seen["t"] = integer_t.clone()
        return torch.zeros_like(x_t)

    loss, x_t, target = runtime.cfm_training_loss(predict, x1, timesteps, noise=x0)
    tau = 0.25
    expected_target = x1 - (1.0 - 1e-4) * x0
    expected_xt = tau * x1 + (1.0 - (1.0 - 1e-4) * tau) * x0
    assert torch.equal(seen["t"], timesteps)
    assert torch.allclose(x_t, expected_xt)
    assert torch.allclose(seen["x_t"], expected_xt)
    assert torch.allclose(target, expected_target)
    assert torch.allclose(loss, expected_target.square().mean())


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in runtime.LORA_TARGETS:
            setattr(self, name, nn.Linear(2, 2, bias=False))


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = _Attention()


class _TinyFlagDiT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block() for _ in range(16)])


def test_flagdit_contract_requires_all_six_projections_in_sixteen_blocks() -> None:
    model = _TinyFlagDiT()
    runtime.validate_flagdit(model)
    del model.blocks[4].attention.wk_y
    with pytest.raises(ConfigError, match="block 4.*wk_y"):
        runtime.validate_flagdit(model)
    with pytest.raises(ConfigError, match="16 blocks"):
        runtime.validate_flagdit(SimpleNamespace(blocks=model.blocks[:15]))


def test_freeze_backbone_freezes_vae_and_text_encoder() -> None:
    model = nn.Module()
    model.first_stage_model = nn.Linear(2, 2)
    model.cond_stage_model = nn.Linear(2, 2)
    model.other = nn.Linear(2, 2)
    runtime.freeze_backbone(model)
    assert not any(parameter.requires_grad for parameter in model.parameters())
    assert not model.first_stage_model.training
    assert not model.cond_stage_model.training


def test_load_adapter_rejects_identity_before_reading_tensors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({
            "format": runtime.ADAPTER_FORMAT,
            "upstream_commit": "wrong",
            "targets": list(runtime.LORA_TARGETS),
            "peft": {},
        }), encoding="utf-8",
    )
    called = {"load": False}
    import safetensors.torch
    monkeypatch.setattr(safetensors.torch, "load_file", lambda *args: called.__setitem__("load", True))
    with pytest.raises(ConfigError, match="identity/target"):
        runtime.load_adapter(_TinyFlagDiT(), tmp_path)
    assert not called["load"]


def test_adapter_safetensors_round_trip_without_base_weights(tmp_path: Path) -> None:
    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model

    source = _TinyFlagDiT()
    peft = LoraConfig(r=1, lora_alpha=2, lora_dropout=0.0, bias="none", target_modules=list(runtime.LORA_TARGETS))
    runtime._inject_adapter_compat(inject_adapter_in_model, peft, source)
    with torch.no_grad():
        for parameter in source.parameters():
            if parameter.requires_grad:
                parameter.fill_(0.375)
    runtime.save_adapter(source, peft, tmp_path)

    restored = _TinyFlagDiT()
    runtime.load_adapter(restored, tmp_path)
    expected = get_peft_model_state_dict(source)
    actual = get_peft_model_state_dict(restored)
    assert expected.keys() == actual.keys()
    assert all(torch.equal(expected[name], actual[name]) for name in expected)


def test_adapter_injection_does_not_require_legacy_awq_availability_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from peft.tuners.lora import awq
    from peft.tuners.lora import model as lora_model

    monkeypatch.delattr(awq, "is_auto_awq_available", raising=False)
    original = lora_model.dispatch_awq
    calls = []

    def inject(peft, model):
        calls.append((peft, model))
        assert lora_model.dispatch_awq(model, "default") is None

    peft, model = object(), object()
    runtime._inject_adapter_compat(inject, peft, model)
    assert calls == [(peft, model)]
    assert lora_model.dispatch_awq is original


def test_adapter_injection_restores_peft_awq_dispatcher(monkeypatch: pytest.MonkeyPatch) -> None:
    from peft.tuners.lora import model as lora_model

    marker = object()
    prior_calls = []

    def prior_dispatch(*args, **kwargs):
        prior_calls.append((args, kwargs))
        return marker

    monkeypatch.setattr(lora_model, "dispatch_awq", prior_dispatch)
    runtime._inject_adapter_compat(lambda *_args: None, object(), object())
    assert lora_model.dispatch_awq is prior_dispatch
    assert lora_model.dispatch_awq("target", "adapter") is marker
    assert prior_calls == [(('target', 'adapter'), {})]


def test_verified_assets_delegates_to_failing_closed_verifier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import arrietty.lumina_t2music_assets as assets

    seen = {}
    def verify(root):
        seen["root"] = root
        return {"model_checkpoint": root / "music_generation" / "119.ckpt"}

    monkeypatch.setattr(assets, "verify_lumina_t2music_assets", verify)
    config = SimpleNamespace(trainer=SimpleNamespace(checkpoints_dir=tmp_path))
    assert runtime._verified_assets(config)["model_checkpoint"].is_absolute()
    assert seen["root"] == tmp_path


def test_precomputed_features_are_non_pickle_finite_and_padded(tmp_path: Path) -> None:
    import numpy as np

    path = tmp_path / "mel.npy"
    np.save(path, np.ones((80, 3), dtype=np.float32))
    feature = runtime._fit_frames(runtime._load_array(path), 80, 5)
    assert feature.shape == (80, 5)
    assert torch.equal(feature[:, 3:], torch.zeros(80, 2))
    with pytest.raises(ConfigError, match="non-pickle"):
        runtime._load_array(tmp_path / "unsafe.pt")


def test_native_entrypoints_match_runtime_dispatch_contract() -> None:
    for function in (runtime.train_lumina_t2music, runtime.generate_lumina_t2music):
        signature = inspect.signature(function)
        assert tuple(signature.parameters) == ("config", "run_dir", "log_event", "update_metrics")
        assert all(signature.parameters[name].kind == inspect.Parameter.KEYWORD_ONLY
                   for name in ("run_dir", "log_event", "update_metrics"))


def test_one_step_cosine_schedule_has_nonzero_training_lr() -> None:
    assert runtime.cosine_warmup_factor(0, 1, 0) == 1.0
    assert runtime.cosine_warmup_factor(1, 1, 0) == 0.0
    assert runtime.cosine_warmup_factor(0, 200, 100) == 0.01
    assert runtime.cosine_warmup_factor(99, 200, 100) == 1.0


def test_log_mel_padding_uses_silence_floor() -> None:
    mel = runtime._fit_frames(torch.ones(80, 2), 80, 4, pad_value=math.log(1e-5))
    assert torch.allclose(mel[:, 2:], torch.full((80, 2), math.log(1e-5)))


def test_native_train_loop_counts_optimizer_steps_and_saves_epochs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.diffusion_model = nn.Linear(1, 1, bias=False)
            self.first_stage_model = nn.Identity()
            self.cond_stage_model = nn.Identity()

        def apply_model(self, x, _t, _condition):
            return x * self.model.diffusion_model.weight[0, 0]

        def get_learned_conditioning(self, captions):
            return torch.zeros(len(captions), 1, 1)

    model = TinyModel()
    original_weight = model.model.diffusion_model.weight.detach().clone()
    monkeypatch.setattr(runtime, "load_lumina_t2music_model", lambda config: model)
    monkeypatch.setattr(runtime, "inject_lora", lambda config, diffusion: object())
    monkeypatch.setattr(runtime, "load_manifest_examples", lambda config: [(torch.ones(20, 4), "piano")] * 3)
    saved = []
    monkeypatch.setattr(runtime, "save_adapter", lambda diffusion, peft, path: saved.append(path) or path)
    events, metrics = [], []
    config = SimpleNamespace(
        trainer=SimpleNamespace(device="cpu", learning_rate=1e-3, weight_decay=0.01,
                                gradient_accumulation=2, batch_size=1, epochs=2, warmup_steps=1,
                                precision="fp32", max_grad_norm=1.0, save_every=1, model_variant="lumina-t2music"),
        lumina_t2music=SimpleNamespace(data_mode="latent"),
    )
    runtime.train_lumina_t2music(
        config, run_dir=tmp_path,
        log_event=lambda *items: events.append(items),
        update_metrics=lambda *items: metrics.append(items),
    )
    assert [item[0] for item in metrics] == [1, 2, 3, 4]
    assert all(item[1] == 4 for item in metrics)
    assert [path.name for path in saved] == ["checkpoint-epoch-0001", "checkpoint-epoch-0002", "final_adapter"]
    assert not torch.equal(model.model.diffusion_model.weight.detach(), original_weight)
    assert events[-1][1] == "complete"


def test_phase_switch_keeps_only_requested_component_on_execution_device(monkeypatch: pytest.MonkeyPatch) -> None:
    moves = []

    class Component:
        def __init__(self, name):
            self.name = name

        def to(self, device):
            moves.append((self.name, str(device)))
            return self

    model = SimpleNamespace(
        cond_stage_model=Component("text"),
        model=Component("dit"),
        first_stage_model=Component("vae"),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: moves.append(("cache", "empty")))
    runtime._activate_lumina_phase(model, "text", torch.device("cuda"))
    assert moves == [("dit", "cpu"), ("vae", "cpu"), ("cache", "empty"), ("text", "cuda")]


def test_offloaded_euler_uses_upstream_vector_field_time_grid() -> None:
    calls = []

    class Model:
        def ode_wrapper(self, condition):
            assert condition == "positive"

            def field(time, state, _args):
                calls.append(float(time))
                return 2 * state

            return field

    result = runtime._sample_euler_offloaded(
        Model(), "positive", None, torch.ones(1, 1, 1), steps=3, cfg_scale=1.0,
    )
    assert calls == [0.0, 0.5]
    assert torch.allclose(result, torch.tensor([[[4.0]]]))


@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("cfg_scale", [1.0, 2.0])
@pytest.mark.parametrize("phase_offload", [False, True])
def test_sampling_grid_runs_learned_field_for_valid_minimum_and_preserves_author_grid(
    steps: int, cfg_scale: float, phase_offload: bool,
) -> None:
    vendor = Path(__file__).resolve().parents[1] / "vendor" / "LuminaT2X"
    condition = torch.ones(1, 1, 1)
    negative = torch.zeros(1, 1, 1) if cfg_scale != 1.0 else None
    latent = torch.zeros(1, 1, 1)

    with source_loader.lumina_source_context(vendor):
        from models.diffusion.ddpm_audio import CFM

        class ConstantVelocityCFM(CFM):
            def __init__(self, velocity: float):
                nn.Module.__init__(self)
                self.velocity = nn.Parameter(torch.tensor(velocity))
                self.channels = self.mel_dim = self.mel_length = 1
                self.learned_field_calls = 0

            def apply_model(self, state, _time, _condition):
                self.learned_field_calls += 1
                return torch.ones_like(state) * self.velocity

        def integrate(velocity: float):
            model = ConstantVelocityCFM(velocity)
            endpoint = runtime._sample_lumina(
                model, condition, negative, latent.clone(), steps=steps,
                cfg_scale=cfg_scale, phase_offload=phase_offload,
            )
            assert model.learned_field_calls == max(2, steps) - 1
            torch.testing.assert_close(endpoint, torch.full_like(endpoint, velocity))
            return endpoint

        slower = integrate(0.25)
        faster = integrate(0.75)
        torch.testing.assert_close(faster - slower, torch.full_like(faster, 0.5))


def test_block_swap_initial_placement_skips_cpu_resident_flagdit_blocks() -> None:
    class Diffusion(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(1, 1) for _ in range(runtime.BLOCK_COUNT)])

    class DiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.diffusion_model = Diffusion()
            self.placement = None

        def to(self, *args, **kwargs):
            self.placement = tuple(isinstance(block, nn.Identity) for block in self.diffusion_model.blocks)
            return super().to(*args, **kwargs)

    dit = DiT()
    blocks = tuple(dit.diffusion_model.blocks)
    swapped = tuple(range(12, runtime.BLOCK_COUNT))
    runtime._move_lumina_dit_without_swapped_blocks(dit, blocks, swapped, "cpu")
    assert dit.placement == (False,) * 12 + (True,) * 4
    assert all(dit.diffusion_model.blocks[index] is blocks[index] for index in range(runtime.BLOCK_COUNT))


def test_block_swap_is_removed_when_training_setup_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.training import block_swap

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.diffusion_model = _TinyFlagDiT()
            self.first_stage_model = nn.Identity()
            self.cond_stage_model = nn.Identity()

    model = TinyModel()
    calls = []
    monkeypatch.setattr(runtime, "load_lumina_t2music_model", lambda config: model)
    monkeypatch.setattr(runtime, "inject_lora", lambda config, diffusion: object())
    monkeypatch.setattr(runtime, "_move_lumina_dit_without_swapped_blocks", lambda *args: calls.append("place"))
    monkeypatch.setattr(block_swap, "install_transformer_block_swap", lambda *args, **kwargs: object())
    monkeypatch.setattr(block_swap, "remove_transformer_block_swap", lambda target: calls.append(("remove", target)))
    monkeypatch.setattr(runtime, "load_manifest_examples", lambda config: (_ for _ in ()).throw(RuntimeError("setup")))
    config = SimpleNamespace(
        trainer=SimpleNamespace(
            device="cuda", block_swap_count=4, block_swap_resident_blocks=-1,
            block_swap_resident_fraction=1.0, learning_rate=1e-3, weight_decay=0.0,
            phase_offload_mode="none",
        ),
        lumina_t2music=SimpleNamespace(data_mode="latent"),
    )
    with pytest.raises(RuntimeError, match="setup"):
        runtime.train_lumina_t2music(
            config, run_dir=tmp_path, log_event=lambda *args: None,
            update_metrics=lambda *args: None,
        )
    assert calls == ["place", ("remove", model.model)]


def test_latent_training_cpu_offload_never_activates_vae(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.diffusion_model = nn.Linear(1, 1, bias=False)
            self.first_stage_model = nn.Identity()
            self.cond_stage_model = nn.Identity()

        def apply_model(self, x, _t, _condition):
            return x * self.model.diffusion_model.weight[0, 0]

        def get_learned_conditioning(self, captions):
            return torch.zeros(len(captions), 1, 1)

    model = TinyModel()
    phases = []
    monkeypatch.setattr(runtime, "load_lumina_t2music_model", lambda config: model)
    monkeypatch.setattr(runtime, "inject_lora", lambda config, diffusion: object())
    monkeypatch.setattr(runtime, "load_manifest_examples", lambda config: [(torch.ones(20, 4), "piano")])
    monkeypatch.setattr(runtime, "save_adapter", lambda diffusion, peft, path: path)
    real_activate = runtime._activate_lumina_phase

    def activate(current_model, phase, device):
        phases.append(phase)
        real_activate(current_model, phase, device)

    monkeypatch.setattr(runtime, "_activate_lumina_phase", activate)
    config = SimpleNamespace(
        trainer=SimpleNamespace(
            device="cpu", learning_rate=1e-3, weight_decay=0.0, gradient_accumulation=1,
            batch_size=1, epochs=1, warmup_steps=0, precision="fp32", max_grad_norm=1.0,
            save_every=1, phase_offload_mode="cpu",
        ),
        lumina_t2music=SimpleNamespace(data_mode="latent"),
    )
    runtime.train_lumina_t2music(
        config, run_dir=tmp_path, log_event=lambda *args: None, update_metrics=lambda *args: None,
    )
    assert phases == ["dit", "text", "dit"]
    assert "vae" not in phases


def test_generation_cpu_offload_runs_text_dit_vae_then_vocoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Identity()
            self.first_stage_model = nn.Identity()
            self.cond_stage_model = nn.Identity()

        def get_learned_conditioning(self, prompts):
            events.append(("condition", prompts[0]))
            return torch.ones(1, 1, 1)

        def sample_cfg(self, condition, scale, negative, batch_size, **kwargs):
            events.append(("sample", scale))
            return kwargs["x_latent"], None

        def ode_wrapper_cfg(self, condition, scale, negative):
            def field(_time, state, _args):
                events.append(("sample", scale))
                return torch.zeros_like(state)

            return field

        def decode_first_stage(self, sample):
            events.append(("decode", tuple(sample.shape)))
            return torch.zeros(1, runtime.N_MELS, sample.shape[-1] * 2)

    class Vocoder:
        def __init__(self, _directory, _device):
            events.append(("vocoder", "init"))

        def vocode(self, _mel):
            return torch.zeros(runtime.SAMPLE_RATE).numpy()

    model = TinyModel()
    real_activate = runtime._activate_lumina_phase

    def activate(current_model, phase, device):
        events.append(("phase", phase))
        real_activate(current_model, phase, device)

    monkeypatch.setattr(runtime, "load_lumina_t2music_model", lambda config, adapter=None: model)
    monkeypatch.setattr(runtime, "_activate_lumina_phase", activate)
    monkeypatch.setattr(runtime, "_verified_assets", lambda config: {"vocoder": tmp_path / "vocoder" / "model.pt"})
    monkeypatch.setattr(runtime, "_vendor_root", lambda config: tmp_path)
    monkeypatch.setattr(
        "arrietty.training.lumina_t2music_loader.lumina_source_context",
        lambda root: nullcontext(SimpleNamespace(VocoderBigVGAN=Vocoder)),
    )
    monkeypatch.setattr("soundfile.write", lambda *args: events.append(("write", "audio")))
    config = SimpleNamespace(
        trainer=SimpleNamespace(device="cpu", phase_offload_mode="cpu"),
        eval=SimpleNamespace(adapter_path=None, audio_output=str(tmp_path / "out.wav")),
        lumina_t2music=SimpleNamespace(
            solver="euler", seed=3, prompt="piano", negative_prompt="noise", duration_seconds=1.0,
            cfg_scale=2.0, num_inference_steps=2,
        ),
    )
    runtime.generate_lumina_t2music(
        config, run_dir=tmp_path, log_event=lambda *args: None, update_metrics=lambda *args: None,
    )
    assert events[:7] == [
        ("phase", "text"), ("condition", "piano"), ("condition", "noise"),
        ("phase", "dit"), ("sample", 2.0), ("phase", "vae"), ("decode", (1, 20, 31)),
    ]
    assert events[7:9] == [("vocoder", "init"), ("write", "audio")]
