import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training.heartlib import (
    _finish_heartlib_resume,
    _heartlib_resume_recipe,
    _optimizer,
    _prepare_heartlib_resume,
    _read_rows,
    _restore_training_state,
    _save_training_state,
    _scheduler_name,
    _validate_resume_metadata,
    get_scheduler,
)
from arrietty.training.lora_utils import (
    apply_lora_adapters, freeze_module, iter_trainable_parameters, save_lora_checkpoint,
)


class _Stateful:
    def __init__(self, state=None):
        self.state = state or {}

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        self.state = state


def test_full_training_state_restores_continuous_optimizer_and_scheduler_update(tmp_path: Path) -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    scaler = _Stateful({"scale": 128.0})
    parameter.grad = torch.tensor([0.25])
    optimizer.step()
    scheduler.step()
    torch.manual_seed(17)
    expected_rng = torch.get_rng_state().clone()

    _save_training_state(
        tmp_path, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        epoch=2, step=7, device="cpu",
    )
    saved_parameter = parameter.detach().clone()
    expected_parameter = torch.nn.Parameter(saved_parameter.clone())
    expected_optimizer = torch.optim.AdamW([expected_parameter], lr=0.1)
    expected_optimizer.load_state_dict(optimizer.state_dict())
    expected_scheduler = torch.optim.lr_scheduler.StepLR(expected_optimizer, step_size=1, gamma=0.5)
    expected_scheduler.load_state_dict(scheduler.state_dict())
    expected_parameter.grad = torch.tensor([0.5])
    expected_optimizer.step()
    expected_scheduler.step()

    resumed_parameter = torch.nn.Parameter(saved_parameter.clone())
    resumed_optimizer = torch.optim.AdamW([resumed_parameter], lr=0.1)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=1, gamma=0.5)
    scaler.state = {}
    torch.manual_seed(99)

    restored = _restore_training_state(
        tmp_path, optimizer=resumed_optimizer, scheduler=resumed_scheduler, scaler=scaler, device="cpu",
    )
    resumed_parameter.grad = torch.tensor([0.5])
    resumed_optimizer.step()
    resumed_scheduler.step()

    assert restored == (2, 7)
    assert torch.allclose(resumed_parameter, expected_parameter)
    assert resumed_scheduler.get_last_lr() == expected_scheduler.get_last_lr()
    assert scaler.state == {"scale": 128.0}
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_legacy_adapter_without_trainer_state_is_a_warm_start(tmp_path: Path) -> None:
    assert _restore_training_state(
        tmp_path, optimizer=_Stateful(), scheduler=_Stateful(), scaler=_Stateful(), device="cpu",
    ) is None


def test_invalid_progress_is_rejected_before_optimizer_is_mutated(tmp_path: Path) -> None:
    torch.save(
        {
            "optimizer": {"changed": True}, "scheduler": {}, "scaler": {},
            "epoch": -1, "step": 2, "rng": torch.get_rng_state(), "cuda_rng": None,
        },
        tmp_path / "trainer_state.pt",
    )
    optimizer = _Stateful({"original": True})

    with pytest.raises(ConfigError, match="non-negative"):
        _restore_training_state(
            tmp_path, optimizer=optimizer, scheduler=_Stateful(), scaler=_Stateful(), device="cpu",
        )

    assert optimizer.state == {"original": True}


def test_cpu_resume_does_not_apply_saved_cuda_rng(tmp_path: Path, monkeypatch) -> None:
    torch.save(
        {
            "optimizer": {}, "scheduler": {}, "scaler": {}, "epoch": 1, "step": 1,
            "rng": torch.get_rng_state(), "cuda_rng": torch.tensor([1], dtype=torch.uint8),
        },
        tmp_path / "trainer_state.pt",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "set_rng_state",
        lambda *_args, **_kwargs: pytest.fail("CPU resume attempted to restore CUDA RNG"),
    )

    assert _restore_training_state(
        tmp_path, optimizer=_Stateful(), scheduler=_Stateful(), scaler=_Stateful(), device="cpu",
    ) == (1, 1)


def test_resume_rejects_different_base_variant() -> None:
    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="heartlib", model_variant="heartmula_3b"),
        lora=SimpleNamespace(rank=2, alpha=2, dropout=0.0, bias="none", target_modules=["q_proj"]),
        heartlib=SimpleNamespace(token_source="exact"),
    )

    with pytest.raises(ConfigError, match="model_variant"):
        _validate_resume_metadata(config, {"model_variant": "heartmula_rl_3b"})


def test_exact_manifest_accepts_tokens_without_audio(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,split,tags,lyrics,heartcodec_tokens\n"
        'synthetic-1,train,pop,"[verse] hello",tokens.pt\n',
        encoding="utf-8",
    )
    config = SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest),
        heartlib=SimpleNamespace(
            token_source="exact", token_column="heartcodec_tokens",
            tags_column="tags", lyrics_column="lyrics",
        ),
    )

    rows = _read_rows(config)

    assert len(rows) == 1
    assert rows[0].audio_path is None
    assert rows[0].token_value == "tokens.pt"


class _TinyAdapterModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(2, 2, bias=False)


def _tiny_adapter():
    model = _TinyAdapterModel()
    freeze_module(model)
    apply_lora_adapters(model, target_modules=["q_proj"], rank=2, alpha=2, dropout=0.0, bias_mode="none")
    return model


def _explicit_config(path, mode):
    return SimpleNamespace(
        trainer=SimpleNamespace(
            backend="heartlib", model_variant="unit", resume_from=path, resume_mode=mode,
            device="cpu", precision="fp32", optimizer_type="adamw", scheduler_type="linear",
            warmup_steps=1, learning_rate=0.1, weight_decay=0.01, epochs=3,
            batch_size=1, gradient_accumulation=1,
        ),
        lora=SimpleNamespace(rank=2, alpha=2, dropout=0.0, bias="none", target_modules=["q_proj"]),
        heartlib=SimpleNamespace(token_source="exact"),
    )


def _objects(config, model, recipe):
    if getattr(config.lora, "loraplus_lr_ratio", 1) != 1:
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
    else:
        optimizer = _optimizer(config, list(iter_trainable_parameters(model)))
    scheduler = get_scheduler(
        _scheduler_name(config.trainer.scheduler_type), optimizer=optimizer,
        num_warmup_steps=config.trainer.warmup_steps, num_training_steps=recipe["total_steps"],
    )
    return optimizer, scheduler, torch.cuda.amp.GradScaler(enabled=False)


def _checkpoint(tmp_path, ratio=1):
    config = _explicit_config(tmp_path, "full")
    config.lora.loraplus_lr_ratio = ratio
    recipe = _heartlib_resume_recipe(config, batches=2)
    model = _tiny_adapter()
    with torch.no_grad():
        for index, parameter in enumerate(iter_trainable_parameters(model)):
            parameter.fill_(0.2 + index * 0.1)
    optimizer, scheduler, scaler = _objects(config, model, recipe)
    for _ in range(2):
        for parameter in iter_trainable_parameters(model):
            parameter.grad = torch.full_like(parameter, 0.25)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
    metadata = {
        "backend": "heartlib", "model_variant": "unit", "rank": 2, "alpha": 2,
        "dropout": 0.0, "bias": "none", "token_source": "exact",
        "target_modules": ["q_proj"], "epoch": 1, "step": 2,
    }
    checkpoint = save_lora_checkpoint(run_dir=tmp_path, model=model, step=2, metadata=metadata)
    config.trainer.resume_from = checkpoint
    _save_training_state(
        checkpoint, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        epoch=1, step=2, device="cpu", recipe=recipe,
    )
    return config, recipe, model, optimizer, scheduler, scaler


def _trainable(model):
    return [parameter.detach().clone() for parameter in iter_trainable_parameters(model)]


@pytest.mark.parametrize("ratio", [1, 3])
def test_explicit_full_consumes_preflight_state_and_restores_cpu_rng_and_updates(tmp_path, ratio):
    np = pytest.importorskip("numpy")
    config, recipe, source, source_optimizer, source_scheduler, source_scaler = _checkpoint(tmp_path, ratio)
    torch.manual_seed(81)
    random.seed(82)
    np.random.seed(83)
    _save_training_state(
        config.trainer.resume_from, optimizer=source_optimizer, scheduler=source_scheduler,
        scaler=source_scaler, epoch=1, step=2, device="cpu", recipe=recipe,
    )
    expected_torch = torch.rand(4)
    expected_python = random.random()
    expected_numpy = np.random.random(4)

    target = _tiny_adapter()
    prepared = _prepare_heartlib_resume(config, target, recipe=recipe)
    assert all(torch.equal(a, b) for a, b in zip(_trainable(source), _trainable(target)))
    optimizer, scheduler, scaler = _objects(config, target, recipe)
    torch.manual_seed(101)
    random.seed(102)
    np.random.seed(103)
    events = []
    assert _finish_heartlib_resume(
        prepared, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        device="cpu", epochs=3, log_event=lambda *event: events.append(event),
    ) == (1, 2)
    assert torch.equal(torch.rand(4), expected_torch)
    assert random.random() == expected_python
    np.testing.assert_array_equal(np.random.random(4), expected_numpy)
    assert events[-1][3]["classification"] == "full_state"
    assert events[-1][3]["compatibility"] == "unknown"

    for model in (source, target):
        for parameter in iter_trainable_parameters(model):
            parameter.grad = torch.full_like(parameter, 0.5)
    source_optimizer.step()
    source_scheduler.step()
    optimizer.step()
    scheduler.step()
    assert all(torch.allclose(a, b) for a, b in zip(_trainable(source), _trainable(target)))
    assert scheduler.get_last_lr() == source_scheduler.get_last_lr()


def test_explicit_weights_ignores_even_extra_rng_and_resets_progress(tmp_path):
    np = pytest.importorskip("numpy")
    config, recipe, source, _, _, _ = _checkpoint(tmp_path)
    config.trainer.resume_mode = "weights"
    torch.save(
        {"rng": torch.get_rng_state(), "cuda_rng": torch.tensor([1], dtype=torch.uint8)},
        config.trainer.resume_from / "trainer_state.pt",
    )
    target = _tiny_adapter()
    prepared = _prepare_heartlib_resume(config, target, recipe=recipe)
    assert prepared.metadata["step"] == 2
    assert all(torch.equal(a, b) for a, b in zip(_trainable(source), _trainable(target)))
    optimizer, scheduler, scaler = _objects(config, target, recipe)
    torch.manual_seed(51)
    random.seed(52)
    np.random.seed(53)
    cpu_rng, python_rng, numpy_rng = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
    scheduler_before = scheduler.state_dict()
    events = []
    assert _finish_heartlib_resume(
        prepared, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        device="cpu", epochs=3, log_event=lambda *event: events.append(event),
    ) == (0, 0)
    assert not optimizer.state
    assert scheduler.state_dict() == scheduler_before
    assert scaler.state_dict() == {}
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert random.getstate() == python_rng
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy_rng[0] and after_numpy[2:] == numpy_rng[2:]
    np.testing.assert_array_equal(after_numpy[1], numpy_rng[1])
    assert events[-1][3]["classification"] == "weights_warmstart"
    assert events[-1][3]["trainer_state_inspected"] is False


@pytest.mark.parametrize("bad", ["missing_rng", "bad_rng", "missing_python", "extra_cuda", "bool_step", "old_format", "scheduler", "optimizer"])
def test_full_rejects_incomplete_state_before_adapter_mutation(tmp_path, bad):
    config, recipe, _, _, _, _ = _checkpoint(tmp_path)
    state_file = config.trainer.resume_from / "trainer_state.pt"
    state = torch.load(state_file, map_location="cpu", weights_only=True)
    if bad == "missing_rng":
        del state["rng"]
    elif bad == "bad_rng":
        state["rng"] = torch.tensor([1], dtype=torch.uint8)
    elif bad == "missing_python":
        del state["python_rng"]
    elif bad == "extra_cuda":
        state["cuda_rng"] = torch.tensor([1], dtype=torch.uint8)
    elif bad == "bool_step":
        state["step"] = True
    elif bad == "old_format":
        del state["state_format"]
    elif bad == "scheduler":
        state["scheduler"] = {}
    else:
        state["optimizer"]["state"] = {}
    torch.save(state, state_file)
    target = _tiny_adapter()
    before = _trainable(target)
    with pytest.raises(ConfigError):
        _prepare_heartlib_resume(config, target, recipe=recipe)
    assert all(torch.equal(a, b) for a, b in zip(before, _trainable(target)))


def test_old_native_contract_remains_usable_but_is_not_classified_full(tmp_path):
    config, recipe, _, _, _, _ = _checkpoint(tmp_path)
    state_file = config.trainer.resume_from / "trainer_state.pt"
    state = torch.load(state_file, map_location="cpu", weights_only=True)
    torch.save({key: state[key] for key in ("optimizer", "scheduler", "scaler", "epoch", "step", "rng", "cuda_rng")}, state_file)
    config.trainer.resume_mode = "native"
    target = _tiny_adapter()
    prepared = _prepare_heartlib_resume(config, target, recipe=recipe)
    optimizer, scheduler, scaler = _objects(config, target, recipe)
    python_rng = random.getstate()
    events = []
    assert _finish_heartlib_resume(
        prepared, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        device="cpu", epochs=3, log_event=lambda *event: events.append(event),
    ) == (1, 2)
    assert random.getstate() == python_rng
    assert events[-1][3]["classification"] == "partial_state_not_full"


@pytest.mark.parametrize("mode", ["weights", "full"])
def test_explicit_modes_validate_adapter_metadata_before_loading(tmp_path, mode):
    config, recipe, _, _, _, _ = _checkpoint(tmp_path)
    config.trainer.resume_mode = mode
    metadata_file = config.trainer.resume_from / "metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["rank"] = 999
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    target = _tiny_adapter()
    before = _trainable(target)
    with pytest.raises(ConfigError, match="rank"):
        _prepare_heartlib_resume(config, target, recipe=recipe)
    assert all(torch.equal(a, b) for a, b in zip(before, _trainable(target)))


def _write_resume_marker(path):
    Path(path).write_text("executed", encoding="utf-8")
    return {}


class _UnsafeState:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return _write_resume_marker, (str(self.marker),)


def test_full_rejects_unsafe_pickle_without_executing_it_or_loading_adapter(tmp_path):
    config, recipe, _, _, _, _ = _checkpoint(tmp_path)
    marker = tmp_path / "executed"
    torch.save({"payload": _UnsafeState(marker)}, config.trainer.resume_from / "trainer_state.pt")
    target = _tiny_adapter()
    before = _trainable(target)
    with pytest.raises(ConfigError, match="safely load"):
        _prepare_heartlib_resume(config, target, recipe=recipe)
    assert not marker.exists()
    assert all(torch.equal(a, b) for a, b in zip(before, _trainable(target)))


def test_weights_resume_without_metadata(tmp_path):
    from arrietty.training.lora_utils import lora_state_dict

    model = _tiny_adapter()
    torch.save(lora_state_dict(model), tmp_path / "lora.pt")
    resume = _prepare_heartlib_resume(_explicit_config(tmp_path, "weights"), model, recipe={})
    assert not resume.metadata_present and resume.metadata == {}


@pytest.mark.parametrize("algo,overflow_step", [("kto", None), ("tkto", None), ("kto", 0), ("kto", 7)])
def test_scheduled_candidates_and_overflow(tmp_path, monkeypatch, algo, overflow_step):
    import sys
    from contextlib import nullcontext
    from arrietty.config import RunConfig
    from arrietty.config_music_policies import PreferencePolicy
    from arrietty.training import heartlib, heartlib_batch, peft_native
    from arrietty.training.preference_io import PreferencePair

    torch.manual_seed(7)
    cfg = RunConfig("heart", tmp_path)
    cfg.trainer.backend = "heartlib"
    cfg.trainer.device, cfg.trainer.precision = "cpu", "fp32"
    cfg.trainer.checkpoints_dir = cfg.trainer.vendor_repo = tmp_path
    cfg.trainer.epochs = cfg.trainer.batch_size = cfg.trainer.gradient_accumulation = 1
    cfg.trainer.warmup_steps = cfg.trainer.save_every = 0
    cfg.trainer.optimizer_type = "adamw"
    cfg.trainer.scheduler_type = "linear"
    cfg.lora.ema_mode = "power"
    cfg.lora.target_modules = ["q_proj"]
    cfg.heartlib.token_source = "exact"
    cfg.heartlib.scheduled_sampling_start_epoch = 1
    cfg.heartlib.scheduled_sampling_max_probability = 1.0
    cfg.preference_rl = PreferencePolicy(True, lm_preference_algo=algo)
    model = _TinyAdapterModel()
    model.config = SimpleNamespace(audio_num_codebooks=1)
    model.backbone = model.decoder = SimpleNamespace(layers=[])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "heartlib.heartcodec.modeling_heartcodec", SimpleNamespace(HeartCodec=object))
    factory = SimpleNamespace(from_pretrained=lambda *a, **k: model)
    monkeypatch.setitem(sys.modules, "heartlib.heartmula.modeling_heartmula", SimpleNamespace(HeartMuLa=factory))
    monkeypatch.setattr(heartlib, "Tokenizer", SimpleNamespace(from_file=lambda _: None))
    monkeypatch.setattr(heartlib, "expected_variant_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(heartlib, "heartmula_model_directory", lambda *a: tmp_path)
    monkeypatch.setattr(heartlib, "_read_json", lambda *a: {})
    monkeypatch.setattr(heartlib, "initialize_heartlib_rope_caches", lambda m: 1)
    monkeypatch.setattr(heartlib, "optimize_loaded_model", lambda *a, **k: nullcontext())
    pair = PreferencePair("folk", "", tmp_path / "a", tmp_path / "b")
    rows = [heartlib.HeartlibRow(name, tmp_path / name, "codes", "folk", "") for name in ("a", "b")]
    monkeypatch.setattr(heartlib.music_ar, "records", lambda cfg: [pair, pair])
    monkeypatch.setattr(heartlib, "_read_rows", lambda cfg: rows)
    cache = {row.example_id: dict(codes=torch.zeros(2, 1, dtype=torch.long), prompt_tokens=None,
                                  prompt_hidden=None, prompt_mask=None, muq_embed=None, muq_idx=0) for row in rows}
    monkeypatch.setattr(heartlib, "materialize_heartlib_cache", lambda *a, **k: cache)
    draws, inputs, steps, attempts = [], [], [], []

    def predictions(model, codes, **kwargs):
        draws.append(model.q_proj.adapters_enabled)
        return torch.full_like(codes, len(draws))

    def loss(model, input_codes, **kwargs):
        inputs.append((model.q_proj.adapters_enabled, input_codes[0, 0].item()))
        return model.q_proj(torch.eye(2))[:, 0]

    step = peft_native.optimizer_step

    def overflow_first(optimizer, *args):
        attempts.append(True)
        if overflow_step is not None or len(attempts) == 1:
            optimizer.zero_grad(set_to_none=True)
            return False
        return step(optimizer, *args)

    monkeypatch.setattr(heartlib_batch, "teacher_forcing_predictions", predictions)
    monkeypatch.setattr(heartlib_batch, "teacher_forcing_loss", loss)
    monkeypatch.setattr(peft_native, "optimizer_step", overflow_first)
    if overflow_step is not None:
        cfg.trainer.save_every = 1
        if overflow_step:
            previous = _TinyAdapterModel()
            apply_lora_adapters(previous, target_modules=["q_proj"], rank=cfg.lora.rank, alpha=cfg.lora.alpha,
                                dropout=cfg.lora.dropout, bias_mode=cfg.lora.bias)
            cfg.trainer.resume_from = save_lora_checkpoint(
                run_dir=tmp_path / "previous", model=previous, step=overflow_step, metadata={"step": overflow_step},
            )
        events = {}
        with pytest.raises(ConfigError, match="without a successful optimizer step"):
            heartlib.train_heartlib_lora(
                cfg, run_dir=tmp_path, log_event=lambda _, k, msg, data: events.update({k: data}),
                update_metrics=lambda current, *_: steps.append(current),
            )
        if overflow_step:
            assert events["resume"]["global_step"] == overflow_step
        assert len(attempts) == 2 and not steps and "complete" not in events
        assert not (tmp_path / "checkpoints").exists()
        assert not (tmp_path / "final_adapter").exists()
        return
    heartlib.train_heartlib_lora(cfg, run_dir=tmp_path, log_event=lambda *a: None,
                                update_metrics=lambda current, *_: steps.append(current))
    assert draws == [True] * 4
    assert inputs == [(enabled, index) for index in range(1, 5) for enabled in (False, True)]
    assert steps == [1] and len(attempts) == 2
    state = torch.load(tmp_path / "final_adapter/trainer_state.pt", weights_only=True)
    ema = torch.load(tmp_path / "final_adapter/power_ema.pt", weights_only=True)
    assert state["step"] == state["scheduler"]["last_epoch"] == ema["step"] == 1
