from __future__ import annotations

import os
import csv
import json
import zipfile
from pathlib import Path

import pytest

from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.training.musecontrollite import (
    _cuda_device_index, _finalize_checkpoints, _inference_payload, _prepare_dataset,
    _require_single_process_environment, _training_payload, _training_updates_per_epoch,
    _validate_feature_report, _validate_precomputed_inputs, _write_adapter_collection, generate_musecontrollite,
)
from arrietty.training.musecontrol_compat_entry import bounded_precompute_workers, install_llama_rotary_compat, resolve_stable_audio_source, select_cuda_device_from_environment
from arrietty.training.musecontrol_cache import MuseControlCache
from arrietty.musecontrol_runner import _configure_cuda, _execute_vendor_script, _with_final_checkpoint, _with_training_controls


def test_training_session_is_inserted_after_accelerator_prepare() -> None:
    from arrietty.musecontrol_runner import _with_optimization_session

    vendor = Path(__file__).parents[1] / "vendor" / "MuseControlLite"
    for path in vendor.glob("MuseControlLite_train*.py"):
        source = _with_optimization_session(path.read_text(encoding="utf-8"))
        assert source.count("arrietty_start_optimization(pipeline.transformer, accelerator.device)") == 1
        assert source.index("accelerator.prepare(") < source.index("arrietty_start_optimization(")
    with pytest.raises(RuntimeError, match="accelerator setup"):
        _with_optimization_session("pass\n")


def test_training_session_is_closed_on_vendor_error(monkeypatch, tmp_path: Path) -> None:
    from arrietty.training import model_optimization

    events = []

    class Session:
        def close(self):
            events.append("close")

    def optimize(model, config, **kwargs):
        assert model == "model" and kwargs["device"] == "device" and kwargs["mode"] == "train"
        assert config.trainer.block_swap_count == 2
        events.append("open")
        return Session()

    monkeypatch.setattr(model_optimization, "optimize_loaded_model", optimize)
    script = tmp_path / "probe.py"
    script.write_text('arrietty_start_optimization("model", "device")\nraise RuntimeError("failed")\n')
    with pytest.raises(RuntimeError, match="failed"):
        _execute_vendor_script(script, {"block_swap_count": 2})
    assert events == ["open", "close"]


def test_frozen_quantization_uses_shared_session_after_adapter_setup(monkeypatch) -> None:
    import sys
    import types
    import torch
    from arrietty import musecontrol_runner
    from arrietty.training import model_optimization

    events = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)

        def set_attn_processor(self, _processor):
            events.append("adapter")

    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(StableAudioDiTModel=Model))

    def optimize(_model, config, **kwargs):
        assert events == ["adapter"] and kwargs["mode"] == "train"
        assert config.trainer.quantization_mode == "convrot8" and config.trainer.quantize_frozen_only
        events.append("open")
        return types.SimpleNamespace(quantized_modules=1, close=lambda: events.append("close"))

    monkeypatch.setattr(model_optimization, "optimize_loaded_model", optimize)
    cleanup = musecontrol_runner._install_frozen_quantization({"quantization_mode": "convrot8"})
    model = Model()
    model.set_attn_processor(object())
    model.set_attn_processor(object())
    cleanup()
    assert events == ["adapter", "open", "adapter", "close"]


def test_musecontrol_templates_compile(tmp_path: Path) -> None:
    training = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    graph = _inference_template_graph(tmp_path, "musecontrollite")
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    inference = compile_graph_spec(graph, project_root=tmp_path).config
    assert training.trainer.backend == "musecontrollite"
    assert training.musecontrol.condition_types == ("melody",)
    assert inference.run_mode == "generate"


def test_musecontrol_generated_inference_template_binds_control_manifest(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "musecontrollite")
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert len(nodes) == len(graph["nodes"])
    assert nodes["dataset-source"]["type"] == "dataset_source"
    assert nodes["dataset-source"]["params"]["manifest_csv"] == ""
    edge = {"source": "dataset-source", "source_port": "dataset_source", "target": "inference", "target_port": "dataset_source"}
    assert graph["edges"].count(edge) == 1

    nodes["dataset-source"]["params"]["manifest_csv"] = "datasets/selected-control.csv"
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.trainer.backend == "musecontrollite"
    assert config.dataset.manifest_csv == tmp_path / "datasets" / "selected-control.csv"


def test_musecontrol_training_payload_saves_each_epoch(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    config.trainer.epochs, config.trainer.batch_size, config.trainer.gradient_accumulation = 10, 1, 4
    config.trainer.save_every = 1
    steps = _training_updates_per_epoch(rows=6, batch_size=1, accumulation=4)
    payload = _training_payload(config, tmp_path, steps_per_epoch=steps)
    assert (steps, payload["max_train_steps"], payload["num_train_epochs"], payload["checkpointing_steps"]) == (2, 20, 10, 2)
    assert payload["condition_type"] == ["melody"]
    assert payload["quantization_mode"] == config.trainer.quantization_mode
    assert payload["quantize_frozen_only"] is True
    assert payload["cuda_device_index"] == _cuda_device_index(config.trainer.device)
    assert payload["seed"] == config.eval.seed
    assert (payload["lr_scheduler"], payload["lr_warmup_steps"], payload["dataloader_num_workers"],
            payload["gradient_checkpointing"]) == ("cosine", 100, 0, True)
    config.trainer.save_every = 3
    assert (_training_payload(config, tmp_path, steps)["max_train_steps"],
            _training_payload(config, tmp_path, steps)["checkpointing_steps"]) == (20, 6)
    config.trainer.save_every = 0
    assert _training_payload(config, tmp_path, steps)["checkpointing_steps"] == 21


@pytest.mark.parametrize(("scheduler", "warmup", "expected"), [
    ("cosine", 100, "cosine"), ("linear", 7, "linear"), ("constant", 0, "constant"),
    ("constant", 3, "constant_with_warmup"), ("constant_with_warmup", 4, "constant_with_warmup"),
    ("cosine_with_restarts", 3, "cosine_with_restarts"), ("polynomial", 3, "polynomial"),
])
def test_musecontrol_payload_preserves_scheduler_and_warmup(tmp_path: Path, scheduler, warmup, expected) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    config.trainer.scheduler_type, config.trainer.warmup_steps = scheduler, warmup
    config.trainer.gradient_checkpointing, config.trainer.num_workers = False, 2
    payload = _training_payload(config, tmp_path, 2)
    assert (payload["lr_scheduler"], payload["lr_warmup_steps"], payload["gradient_checkpointing"],
            payload["dataloader_num_workers"]) == (expected, warmup, False, 2)


@pytest.mark.parametrize(("field", "value"), [("scheduler_type", "unknown"), ("warmup_steps", -1), ("num_workers", -1)])
def test_musecontrol_payload_rejects_invalid_controls(tmp_path: Path, field, value) -> None:
    from arrietty.config import ConfigError
    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    setattr(config.trainer, field, value)
    with pytest.raises(ConfigError):
        _training_payload(config, tmp_path, 2)


def test_musecontrol_vendor_training_anchors_are_unique_and_checked() -> None:
    import ast
    vendor = Path(__file__).resolve().parents[1] / "vendor/MuseControlLite"
    for name in ("MuseControlLite_train_all.py", "MuseControlLite_train_melody_mono.py",
                 "MuseControlLite_train_melody_stereo.py", "MuseControlLite_train_audio_only.py"):
        source = (vendor / name).read_text(encoding="utf-8")
        adapted = _with_training_controls(source)
        assert adapted.count("num_warmup_steps = config['lr_warmup_steps'],") == 1
        assert adapted.count('prefetch_factor=1 if config["dataloader_num_workers"] > 0 else None,') == 1
        assert adapted.count("transformer.enable_gradient_checkpointing()") == 1
        ast.parse(adapted)
    with pytest.raises(RuntimeError, match="warmup"):
        _with_training_controls("pass\n")


@pytest.mark.parametrize(("scheduler", "expected"), [
    ("constant_with_warmup", [0, 0.5, 1, 1, 1, 1]),
    ("linear", [0, 0.5, 1, 0.75, 0.5, 0.25]),
    ("cosine", [0, 0.5, 1, 0.8535533905932737, 0.5, 0.14644660940672627]),
])
def test_musecontrol_adapted_vendor_uses_real_cpu_scheduler_and_zero_worker_loader(scheduler, expected) -> None:
    import torch
    from diffusers.optimization import get_scheduler
    from torch.utils.data import DataLoader

    source = (
        "def setup(config, transformer, attn_procs, optimizer):\n"
        "    transformer.set_attn_processor(attn_procs)\n"
        "    loader = DataLoader([1, 2, 3], batch_size=1, num_workers=config['dataloader_num_workers'], prefetch_factor=1,)\n"
        "    scheduler = get_scheduler(config['lr_scheduler'], optimizer=optimizer, num_warmup_steps = 500, num_training_steps=6)\n"
        "    return loader, scheduler\n"
    )

    class Transformer:
        gradient_checkpointing = False
        def set_attn_processor(self, processors): self.processors = processors
        def enable_gradient_checkpointing(self): self.gradient_checkpointing = True
        def disable_gradient_checkpointing(self): self.gradient_checkpointing = False

    namespace = {"DataLoader": DataLoader, "get_scheduler": get_scheduler}
    exec(compile(_with_training_controls(source), "vendor-control-probe", "exec"), namespace)
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    transformer = Transformer()
    loader, actual = namespace["setup"]({"lr_scheduler": scheduler, "lr_warmup_steps": 2,
                                          "dataloader_num_workers": 0, "gradient_checkpointing": True},
                                         transformer, {}, optimizer)
    assert transformer.gradient_checkpointing is True
    assert [int(batch.item()) for batch in loader] == [1, 2, 3]
    rates = []
    for _ in range(6):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        actual.step()
    assert rates == pytest.approx(expected)


@pytest.mark.parametrize("condition_trainable", [False, True])
def test_musecontrol_compatible_transformer_checkpoint_keeps_condition_gradients(monkeypatch, condition_trainable) -> None:
    import copy
    import types
    import torch
    from diffusers import StableAudioDiTModel
    from arrietty.training.musecontrol_diffusers_compat import _model_forward

    class ConditionalBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.3))
        def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None,
                    encoder_hidden_states_con=None, encoder_attention_mask=None, rotary_embedding=None,
                    encoder_hidden_states_audio=None):
            return hidden_states + self.scale * encoder_hidden_states_con.mean(dim=1, keepdim=True)

    torch.manual_seed(13)
    original = StableAudioDiTModel(sample_size=6, in_channels=4, out_channels=4, num_layers=1,
                                   attention_head_dim=4, num_attention_heads=2, num_key_value_attention_heads=2,
                                   cross_attention_dim=8, cross_attention_input_dim=8, global_states_input_dim=8,
                                   time_proj_dim=8)
    original.transformer_blocks = torch.nn.ModuleList([ConditionalBlock()])
    hidden = torch.randn(1, 4, 6)
    text = torch.randn(1, 3, 8)
    global_states = torch.randn(1, 1, 8)
    condition = torch.randn(1, 3, 8)

    def run(checkpoint):
        model = copy.deepcopy(original)
        monkeypatch.setattr(model, "forward", types.MethodType(_model_forward, model))
        model.requires_grad_(False)
        model.transformer_blocks[0].scale.requires_grad_(True)
        model.train()
        if checkpoint:
            model.enable_gradient_checkpointing()
        else:
            model.disable_gradient_checkpointing()
        cond = condition.clone().requires_grad_(condition_trainable)
        output = model(hidden, torch.tensor([0.5]), encoder_hidden_states=text,
                       encoder_hidden_states_con=cond, global_hidden_states=global_states, return_dict=False)[0]
        output.square().mean().backward()
        return output.detach(), model.transformer_blocks[0].scale.grad, cond.grad

    normal, checkpointed = run(False), run(True)
    for left, right in zip(normal[:2], checkpointed[:2]):
        assert left is not None and right is not None
        assert torch.allclose(left, right, rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(checkpointed[1])
    if condition_trainable:
        assert torch.count_nonzero(checkpointed[2])
        assert torch.allclose(normal[2], checkpointed[2], rtol=1e-5, atol=1e-6)
    else:
        assert normal[2] is None and checkpointed[2] is None


@pytest.mark.parametrize(("workers", "requested", "expected"), [(1, 20, 1), (3, 20, 3), (30, 20, 20)])
def test_musecontrol_feature_pool_is_bounded(monkeypatch, workers, requested, expected) -> None:
    import multiprocessing
    called = []
    original = lambda processes, *args, **kwargs: called.append(processes) or object()
    monkeypatch.setattr(multiprocessing, "Pool", original)
    monkeypatch.setenv("ARRIETTY_MUSECONTROL_NUM_WORKERS", str(workers))
    vendor = Path(__file__).resolve().parents[1] / "vendor/MuseControlLite"
    for name in ("extract_musical_attribute_conditions.py", "extract_musical_attribute_conditions_melody_stereo.py"):
        with bounded_precompute_workers(vendor / name):
            multiprocessing.Pool(requested)
        assert multiprocessing.Pool is original
    assert called == [expected, expected]


def test_musecontrol_zero_feature_workers_process_serially(monkeypatch) -> None:
    import multiprocessing
    monkeypatch.setenv("ARRIETTY_MUSECONTROL_NUM_WORKERS", "0")
    def forbidden(*args, **kwargs):
        raise AssertionError("A zero-worker feature run must not create a pool")
    monkeypatch.setattr(multiprocessing, "Pool", forbidden)
    vendor = Path(__file__).resolve().parents[1] / "vendor/MuseControlLite"
    for name in ("extract_musical_attribute_conditions.py", "extract_musical_attribute_conditions_melody_stereo.py"):
        with bounded_precompute_workers(vendor / name):
            with multiprocessing.Pool(20) as pool:
                assert list(pool.imap(lambda value: value * 2, [1, 2, 3])) == [2, 4, 6]
        assert multiprocessing.Pool is forbidden


@pytest.mark.parametrize("workers", [0, 2])
def test_musecontrol_vae_loader_receives_configured_worker_count(monkeypatch, workers) -> None:
    import torch.utils.data
    monkeypatch.setenv("ARRIETTY_MUSECONTROL_NUM_WORKERS", str(workers))
    original = torch.utils.data.DataLoader
    vendor = Path(__file__).resolve().parents[1] / "vendor/MuseControlLite/stable_audio_VAE_encode.py"
    with bounded_precompute_workers(vendor):
        loader = torch.utils.data.DataLoader([1, 2], batch_size=1, num_workers=4)
        assert loader.num_workers == workers
    assert torch.utils.data.DataLoader is original


def test_musecontrol_precompute_worker_anchor_refuses_unknown_source(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ARRIETTY_MUSECONTROL_NUM_WORKERS", "0")
    script = tmp_path / "extract_musical_attribute_conditions.py"
    script.write_text("print('unknown source')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected pool location"):
        with bounded_precompute_workers(script):
            pass


@pytest.mark.parametrize("stereo", [False, True])
def test_musecontrol_feature_report_cannot_accept_stale_outputs(tmp_path: Path, stereo: bool) -> None:
    from arrietty.config import ConfigError
    work = tmp_path / "work"
    folder = "SDD_melody_condition_dir_v2" if stereo else "melody_condition_dir"
    (work / folder).mkdir(parents=True)
    (work / folder / "00000001.npy").write_bytes(b"existing curve")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps([{"path": "00000001.mp3", "Qwen_caption": "instrumental"}]), encoding="utf-8")
    report = tmp_path / "conditions.json"
    row = {"path": "00000001.mp3", "Qwen_caption": "instrumental", "melody_path": f"./{folder}/00000001.npy"}
    report.write_text(json.dumps([row]), encoding="utf-8")
    _validate_feature_report(report, metadata, work, condition_types={"melody"}, stereo=stereo)
    del row["melody_path"]
    report.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(ConfigError, match="feature extraction failed"):
        _validate_feature_report(report, metadata, work, condition_types={"melody"}, stereo=stereo)


def _musecontrol_precomputed_fixture(workspace: Path, conditions: set[str], stereo: bool) -> Path:
    import numpy as np
    import torch
    rows = [{"path": f"{index:08d}.mp3", "Qwen_caption": "instrumental"} for index in (1, 2)]
    (workspace / "latents").mkdir(parents=True)
    metadata = workspace / "metadata.json"
    metadata.write_text(json.dumps(rows), encoding="utf-8")
    for row in rows:
        name = row["path"]
        torch.save(torch.ones(64, 1024), workspace / "latents" / name.replace("mp3", "pth"))
        specs = {"melody": ("filtered_no_singer_melody_test_new_v4" if stereo else "filtered_no_singer_melody_test_new_v2",
                             (8, 4097) if stereo else (128, 4097)),
                 "rhythm": ("filtered_no_singer_rhythm_test", (4756, 2)),
                 "dynamics": ("filtered_no_singer_dynamics_test", (13108,))}
        for kind in conditions & set(specs):
            folder, shape = specs[kind]
            directory = workspace / "mtg_full_47s_conditions" / folder
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / name.replace(".mp3", ".npy"), np.ones(shape, dtype=np.float32))
    return metadata


@pytest.mark.parametrize(("conditions", "stereo"), [
    ({"audio"}, False), ({"melody"}, False), ({"melody"}, True),
    ({"melody", "rhythm", "dynamics", "audio"}, False),
])
def test_musecontrol_validates_only_consumed_curves_and_real_latent_geometry(tmp_path: Path, conditions, stereo) -> None:
    metadata = _musecontrol_precomputed_fixture(tmp_path, conditions, stereo)
    _validate_precomputed_inputs(tmp_path, metadata, condition_types=conditions, stereo=stereo)


@pytest.mark.parametrize("failure", ["missing_curve", "nonfinite_curve", "wrong_curve_shape", "missing_latent", "nonfinite_latent", "wrong_latent_shape"])
def test_musecontrol_rejects_missing_or_invalid_consumed_inputs(tmp_path: Path, failure) -> None:
    import numpy as np
    import torch
    from arrietty.config import ConfigError
    conditions = {"melody"}
    metadata = _musecontrol_precomputed_fixture(tmp_path, conditions, False)
    curve = tmp_path / "mtg_full_47s_conditions/filtered_no_singer_melody_test_new_v2/00000001.npy"
    latent = tmp_path / "latents/00000001.pth"
    if failure == "missing_curve": curve.rename(curve.with_suffix(".withheld"))
    elif failure == "nonfinite_curve":
        array = np.ones((128, 4097), dtype=np.float32); array[0, 0] = np.nan; np.save(curve, array)
    elif failure == "wrong_curve_shape": np.save(curve, np.ones((127, 4097), dtype=np.float32))
    elif failure == "missing_latent": latent.rename(latent.with_suffix(".withheld"))
    elif failure == "nonfinite_latent":
        value = torch.ones(64, 1024); value[0, 0] = float("inf"); torch.save(value, latent)
    elif failure == "wrong_latent_shape": torch.save(torch.ones(64, 1023), latent)
    with pytest.raises(ConfigError, match="MuseControlLite"):
        _validate_precomputed_inputs(tmp_path, metadata, condition_types=conditions, stereo=False)


@pytest.mark.parametrize(("rows", "batch", "accumulation", "expected"), [
    (2, 1, 4, 1), (6, 1, 4, 2), (9, 2, 4, 1), (10, 2, 4, 2),
])
def test_musecontrol_schedule_counts_training_batches_after_holdout(rows, batch, accumulation, expected) -> None:
    assert _training_updates_per_epoch(rows, batch, accumulation) == expected


@pytest.mark.parametrize(("rows", "batch", "accumulation"), [(0, 1, 1), (1, 1, 1), (2, 0, 1), (2, 1, 0)])
def test_musecontrol_schedule_rejects_invalid_inputs(rows, batch, accumulation) -> None:
    from arrietty.config import ConfigError
    with pytest.raises(ConfigError):
        _training_updates_per_epoch(rows, batch, accumulation)


def test_musecontrol_rejects_single_prepared_row_before_audio_processing(tmp_path: Path) -> None:
    from arrietty.config import ConfigError
    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    manifest = tmp_path / "one-row.csv"
    manifest.write_text("audio_path,caption\nmissing.wav,instrumental\n", encoding="utf-8")
    config.dataset.manifest_csv = manifest
    run = tmp_path / "run"
    with pytest.raises(ConfigError, match="at least two prepared manifest rows"):
        _prepare_dataset(config, run)
    assert not run.exists()


def test_musecontrol_rejects_distributed_environment_before_training(monkeypatch) -> None:
    from arrietty.config import ConfigError
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ConfigError, match="single process"):
        _require_single_process_environment()


@pytest.mark.parametrize(("steps", "interval", "expected"), [(20, 6, ["checkpoint-20"]), (18, 6, []), (20, 21, ["checkpoint-20"])])
def test_musecontrol_final_save_adds_only_missing_final_step(steps, interval, expected, tmp_path: Path) -> None:
    from types import SimpleNamespace
    saved = []
    accelerator = SimpleNamespace(
        is_main_process=True, wait_for_everyone=lambda: None, end_training=lambda: None,
        save_state=lambda path: saved.append(Path(path).name),
    )
    source = (
        "def main():\n"
        f"    global_step = {steps}\n"
        f"    config = {{'max_train_steps': {steps}, 'checkpointing_steps': {interval}, 'output_dir': {str(tmp_path)!r}}}\n"
        "    accelerator.wait_for_everyone()\n"
        "    accelerator.end_training()\n"
    )
    namespace = {"accelerator": accelerator, "os": os}
    exec(compile(_with_final_checkpoint(source), "vendor-example", "exec"), namespace)
    namespace["main"]()
    assert saved == expected


def test_musecontrol_final_save_refuses_unrecognized_vendor_source() -> None:
    with pytest.raises(RuntimeError, match="unexpected final checkpoint location"):
        _with_final_checkpoint("accelerator.end_training()")


def test_musecontrol_real_accelerate_final_save_contains_latest_weights(tmp_path: Path) -> None:
    import torch
    from accelerate import Accelerator
    from safetensors.torch import load_file

    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model, optimizer = accelerator.prepare(model, optimizer)
    for step in range(1, 21):
        optimizer.zero_grad()
        accelerator.backward(-model(torch.ones(1, 1)).sum())
        optimizer.step()
        if step % 6 == 0:
            accelerator.save_state(str(tmp_path / f"checkpoint-{step}"))
    latest = accelerator.unwrap_model(model).weight.detach().clone()
    source = (
        "def main():\n"
        "    global_step = 20\n"
        f"    config = {{'max_train_steps': 20, 'checkpointing_steps': 6, 'output_dir': {str(tmp_path)!r}}}\n"
        "    accelerator.wait_for_everyone()\n"
        "    accelerator.end_training()\n"
    )
    namespace = {"accelerator": accelerator, "os": os}
    exec(compile(_with_final_checkpoint(source), "vendor-example", "exec"), namespace)
    namespace["main"]()
    final = load_file(tmp_path / "checkpoint-20" / "model.safetensors")["weight"]
    earlier = load_file(tmp_path / "checkpoint-18" / "model.safetensors")["weight"]
    assert torch.equal(final, latest.cpu())
    assert not torch.equal(earlier, final)


def test_musecontrol_inference_maps_official_adapter_files(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    payload = _inference_payload(config, tmp_path / "adapter", tmp_path / "control.wav", tmp_path)
    assert payload["condition_type"] == ["melody_mono"]
    assert payload["transformer_ckpt_melody_mono"].endswith("model_1.safetensors")
    assert payload["extractor_ckpt_melody_mono"]["melody"].endswith("model.safetensors")
    assert payload["seed"] == config.eval.seed


def test_musecontrol_preserves_parent_visibility_and_selects_logical_device(monkeypatch) -> None:
    selected: list[int] = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    monkeypatch.setattr("torch.cuda.set_device", selected.append)
    config = {"GPU_id": "0", "cuda_device_index": 1}

    _configure_cuda(config)

    assert config["GPU_id"] == "4,7"
    assert selected == [1]


@pytest.mark.parametrize("disabled", ["", "   ", "-1"])
def test_musecontrol_never_enables_cuda_when_parent_disabled_it(monkeypatch, disabled: str) -> None:
    selected: list[int] = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", disabled)
    monkeypatch.setattr("torch.cuda.set_device", selected.append)
    config = {"GPU_id": "0", "cuda_device_index": 0}

    with pytest.raises(RuntimeError, match="disables all GPUs"):
        _configure_cuda(config)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == disabled
    assert config["GPU_id"] == "0"
    assert selected == []


def test_musecontrol_rejects_negative_cuda_index(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with pytest.raises(RuntimeError, match="cannot be negative"):
        _configure_cuda({"GPU_id": "0", "cuda_device_index": -1})


@pytest.mark.parametrize("disabled", ["", "   ", "-1"])
def test_musecontrol_compat_precompute_preserves_parent_cuda_disable(monkeypatch, disabled: str) -> None:
    selected: list[int] = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", disabled)
    monkeypatch.setenv("ARRIETTY_CUDA_DEVICE_INDEX", "0")
    monkeypatch.setattr("torch.cuda.set_device", selected.append)

    with pytest.raises(RuntimeError, match="disables all GPUs"):
        select_cuda_device_from_environment()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == disabled
    assert selected == []


def test_musecontrol_mock_vendor_execution_uses_requested_seed_and_preserved_visibility(
    monkeypatch, tmp_path: Path,
) -> None:
    output = tmp_path / "result.txt"
    script = tmp_path / "upstream.py"
    script.write_text(
        "import os, torch\n"
        "os.environ['CUDA_VISIBLE_DEVICES'] = config['GPU_id']\n"
        f"open({str(output)!r}, 'w').write(os.environ['CUDA_VISIBLE_DEVICES'] + ':' + str(torch.Generator().manual_seed(42).initial_seed()))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")

    _execute_vendor_script(script, {"GPU_id": "5", "seed": 1234})

    assert output.read_text(encoding="utf-8") == "5:1234"


def test_musecontrol_contract_is_trainable() -> None:
    from arrietty.model_backends.musecontrollite import ADAPTER_TARGETS, RUNTIME_CONTRACT
    assert RUNTIME_CONTRACT["train"][2] == "train_musecontrollite"
    assert set(ADAPTER_TARGETS.split(",")) == {"to_k_ip", "to_v_ip", "conv_out"}


def test_musecontrol_redirects_only_the_gated_base(monkeypatch) -> None:
    monkeypatch.delenv("MUSECONTROL_BASE_MODEL", raising=False)
    assert resolve_stable_audio_source("stabilityai/stable-audio-open-1.0") == "stabilityai/stable-audio-open-1.0"
    assert resolve_stable_audio_source("local/model") == "local/model"


def test_musecontrol_precompute_cache_reuses_conditions_and_latents(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "musecontrollite")
    cache_node = next(node for node in graph["nodes"] if node["id"] == "precompute-cache")
    cache_node["params"].update({"vae_latents": True, "conditioning_embeddings": True})
    config = compile_graph_spec(graph, project_root=tmp_path).config

    def workspace(name: str) -> tuple[Path, Path]:
        root = tmp_path / name
        (root / "audio").mkdir(parents=True)
        (root / "audio" / "clip.mp3").write_bytes(b"audio")
        metadata = root / "metadata.json"
        metadata.write_text('[{"path":"clip.mp3","Qwen_caption":"clean piano"}]', encoding="utf-8")
        return root, metadata

    first, first_metadata = workspace("first")
    (first / "mtg_full_47s_conditions").mkdir()
    (first / "mtg_full_47s_conditions" / "melody.npy").write_bytes(b"condition")
    (first / "latents").mkdir()
    (first / "latents" / "clip.pth").write_bytes(b"latent")
    MuseControlCache(config, first, first_metadata).store(conditions=True, latents=True)

    second, second_metadata = workspace("second")
    hits = MuseControlCache(config, second, second_metadata).restore()
    assert hits == (True, True)
    assert (second / "mtg_full_47s_conditions" / "melody.npy").read_bytes() == b"condition"
    assert (second / "latents" / "clip.pth").read_bytes() == b"latent"


def test_musecontrol_exports_a_standard_adapter_collection(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import load_file, save_file

    save_file({"weight": torch.ones(2, 3)}, tmp_path / "model.safetensors")
    save_file({"weight": torch.full((1,), 2.0)}, tmp_path / "model_1.safetensors")
    _write_adapter_collection(tmp_path)
    merged = load_file(tmp_path / "adapter_model.safetensors")
    assert set(merged) == {"model.weight", "model_1.weight"}
    metadata = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
    assert metadata["format"] == "musecontrollite-collection-v1"
    assert metadata["peft_lora"] is False
    assert metadata["model_files"] == ["model.safetensors", "model_1.safetensors"]


def test_musecontrol_checkpoints_are_complete_selectable_and_exportable(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import load_file, save_file
    from arrietty.adapter_quality import inspect_adapter_tree
    from arrietty.graph_runtime_bindings import bind_runtime_artifacts
    from arrietty.training.artifact_index import build_artifact_index
    from arrietty.training.checkpoint_evaluation import _saved_checkpoint_paths
    from arrietty.training.package_export import create_adapter_package

    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    run = tmp_path / "run"
    checkpoints = [run / "checkpoints" / "checkpoint-2", run / "checkpoints" / "checkpoint-4"]
    for index, checkpoint in enumerate(checkpoints, 1):
        checkpoint.mkdir(parents=True)
        save_file({"extractor": torch.tensor([float(index)])}, checkpoint / "model.safetensors")
        save_file({"processor": torch.tensor([float(index + 10)])}, checkpoint / "model_1.safetensors")
        (checkpoint / "optimizer.bin").write_bytes(b"original optimizer state")
    final = run / "final_adapter"
    _finalize_checkpoints(checkpoints, final, config)
    for checkpoint in checkpoints:
        assert (checkpoint / "optimizer.bin").read_bytes() == b"original optimizer state"
        assert inspect_adapter_tree(checkpoint, minimum_bytes=0)["ok"]
    assert not (final / "optimizer.bin").exists()
    for name in ("model.safetensors", "model_1.safetensors"):
        original, copied = load_file(checkpoints[-1] / name), load_file(final / name)
        assert original.keys() == copied.keys()
        assert all(torch.equal(original[key], copied[key]) for key in original)
    index = build_artifact_index(run)
    selected = {item["relative_path"]: item for item in index["artifacts"] if item["kind"] == "adapter"}
    assert set(selected) == {"checkpoints/checkpoint-2", "checkpoints/checkpoint-4", "final_adapter"}
    assert _saved_checkpoint_paths(run) == checkpoints
    graph = {"name": "MuseControlLite Inference", "nodes": [{"type": "checkpoint_index", "params": {
        "workflow_name": "MuseControlLite", "selected_checkpoint_id": selected["checkpoints/checkpoint-2"]["artifact_id"]
    }}]}
    runs = [{"run_id": "run-1", "workflow_name": "MuseControlLite", "output_dir": str(run), "started_at": "2026-11-11"}]
    bound = bind_runtime_artifacts(graph, runs)
    assert Path(bound["nodes"][0]["params"]["selected_checkpoint_path"]) == checkpoints[0]
    for source, dirname in (("final_adapter", "final_adapter"), ("checkpoints/checkpoint-2", "checkpoint-2")):
        exported = create_adapter_package(
            run, artifact_id=selected[source]["artifact_id"], package_name=dirname,
            source_run_id="run", workflow="BundleExport", sample_refs=[], sample_run_roots={},
        )
        with zipfile.ZipFile(exported["package_path"]) as archive:
            names = set(archive.namelist())
            assert {f"adapter/{dirname}/model.safetensors", f"adapter/{dirname}/model_1.safetensors",
                    f"adapter/{dirname}/adapter_config.json", f"adapter/{dirname}/adapter_model.safetensors"} <= names


def test_musecontrol_incomplete_checkpoint_fails_before_marking_any(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file
    from arrietty.config import ConfigError

    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    checkpoints = [tmp_path / "checkpoint-2", tmp_path / "checkpoint-4"]
    for checkpoint in checkpoints:
        checkpoint.mkdir()
        save_file({"weight": torch.ones(1)}, checkpoint / "model.safetensors")
    save_file({"weight": torch.ones(1)}, checkpoints[0] / "model_1.safetensors")
    with pytest.raises(ConfigError, match="missing a required model file"):
        _finalize_checkpoints(checkpoints, tmp_path / "final_adapter", config)
    assert not (checkpoints[0] / "adapter_config.json").exists()
    assert not (tmp_path / "final_adapter").exists()


def test_musecontrol_original_inference_graph_carries_control_manifest(tmp_path: Path) -> None:
    from arrietty.training.musecontrollite import _first_reference
    source = Path(__file__).resolve().parents[1] / "configs/musecontrollite/workflow-inference.json"
    graph = json.loads(source.read_text(encoding="utf-8"))
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"reference")
    manifest = tmp_path / "control.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path", "reference_audio_path", "caption"])
        writer.writeheader()
        writer.writerow({"audio_path": str(reference), "reference_audio_path": str(reference), "caption": "instrumental"})
    next(node for node in graph["nodes"] if node["id"] == "dataset-source")["params"]["manifest_csv"] = str(manifest)
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.dataset.manifest_csv == manifest
    assert _first_reference(config) == reference


def test_musecontrol_generation_uses_a_fresh_workspace_for_each_call(monkeypatch, tmp_path: Path) -> None:
    from arrietty.config import ConfigError

    config = compile_graph_spec(_template_graph(tmp_path, "musecontrollite"), project_root=tmp_path).config
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "MuseControlLite_setup.py").write_text("", encoding="utf-8")
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"reference")
    manifest = tmp_path / "control.csv"
    manifest.write_text(f"audio_path,caption\n{reference},instrumental\n", encoding="utf-8")
    config.dataset.manifest_csv = manifest
    config.trainer.vendor_repo = vendor
    config.eval.adapter_path = tmp_path / "adapter"
    config.eval.adapter_path.mkdir()
    for name in ("model.safetensors", "model_1.safetensors"):
        (config.eval.adapter_path / name).write_bytes(b"model")
    config.eval.audio_output = tmp_path / "output"
    workspaces = []

    def run(command, cwd, env, log_event, stage):
        workspaces.append(cwd)
        if len(workspaces) < 3:
            (cwd / "generated").mkdir()
            (cwd / "generated" / "test_0.wav").write_bytes(f"fresh-{len(workspaces)}".encode())

    monkeypatch.setattr("arrietty.training.musecontrollite._run", run)
    run_dir = tmp_path / "run"
    for expected in (b"fresh-1", b"fresh-2"):
        generate_musecontrollite(config, run_dir=run_dir, log_event=lambda *args: None, update_metrics=lambda *args: None)
        assert (tmp_path / "output" / "musecontrollite.wav").read_bytes() == expected
    with pytest.raises(ConfigError, match="did not produce test_0.wav"):
        generate_musecontrollite(config, run_dir=run_dir, log_event=lambda *args: None, update_metrics=lambda *args: None)
    assert len(set(workspaces)) == 3
    assert all((workspace / "inference.json").is_file() for workspace in workspaces)
    assert (workspaces[0] / "generated/test_0.wav").read_bytes() == b"fresh-1"
    assert (workspaces[1] / "generated/test_0.wav").read_bytes() == b"fresh-2"


def test_musecontrol_accepts_legacy_rotary_dimension() -> None:
    install_llama_rotary_compat()
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    rotary = LlamaRotaryEmbedding(dim=64)
    assert rotary.inv_freq.numel() == 32
