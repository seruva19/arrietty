from __future__ import annotations

from contextlib import nullcontext
import copy
import io
import sys
from collections import namedtuple
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.model_backends.registry import get_backend_module, iter_backend_modules
from arrietty.runtime_capabilities import enable_gradient_checkpointing
from arrietty.training.block_swap import BlockSwapPlan, TransformerBlockSwap
from arrietty.training.convrot8 import ConvRot8Linear
from arrietty.training.model_optimization import ModelOptimizationSession, optimize_loaded_model
from arrietty.training.optimization_capabilities import (
    BACKEND_OPTIMIZATION_EXCLUSIONS,
    BACKEND_OPTIMIZATIONS,
    optimization_capabilities,
    optimization_exclusion_reason,
)


BACKENDS = tuple(str(module.BACKEND) for module in iter_backend_modules())


SHARED_SESSION_MATRIX = {
    "anyaccomp": (("generate",), True, ("train", "generate")),
    "arranger": (("generate",), False, ()),
    "coconet": ((), True, ("train", "generate")),
    "composers_assistant": (("train", "generate"), True, ("train", "generate")),
    "dance_diffusion": (("train", "generate"), True, ("train", "generate")),
    "ddsp_piano": (("generate",), False, ()),
    "ddsp_svc": (("train", "generate"), True, ("train", "generate")),
    "ddsp_timbre": (("generate",), False, ()),
    "deepafx_st": (("train", "generate"), False, ()),
    "diffsinger": (("train", "generate"), True, ("train", "generate")),
    "espnet_svs": (("generate",), False, ()),
    "fish_diffusion": (("train", "generate"), True, ("train", "generate")),
    "folkrnn": ((), True, ("train", "generate")),
    "freesvc": (("generate",), False, ()),
    "gansynth": (("generate",), False, ()),
    "hq_svc": (("generate",), False, ()),
    "lada_band": (("train", "generate"), True, ("train", "generate")),
    "llambada": (("train", "generate"), True, ("train", "generate")),
    "magenta_rnn": (("generate",), False, ()),
    "melodyt5": ((), True, ()),
    "midi_ddsp": (("generate",), False, ()),
    "midigpt": ((), True, ("train", "generate")),
    "mlp_singer": (("train", "generate"), True, ("train", "generate")),
    "musicvae": (("generate",), False, ()),
    "musika": (("generate",), False, ()),
    "nnsvs": (("generate",), False, ()),
    "notochord": (("train", "generate"), False, ()),
    "nsynth": (("generate",), False, ("generate",)),
    "phraseldm": (("train", "generate"), True, ("train", "generate")),
    "pop2piano": (("train", "generate"), True, ("train", "generate")),
    "prompt_singer": (("train", "generate"), True, ("train", "generate")),
    "rift_svc": (("generate",), False, ()),
    "rule_guided_music": (("train", "generate"), True, ("train", "generate")),
    "samoye_svc": (("generate",), False, ()),
    "spectrogram_diffusion": (("train", "generate"), True, ("train", "generate")),
    "stylesinger": (("generate",), False, ()),
    "tcsinger": (("train", "generate"), False, ()),
    "text2score": (("train", "generate"), True, ("train", "generate")),
    "textune": (("train", "generate"), True, ("train", "generate")),
    "themetransformer": (("train", "generate"), True, ("train", "generate")),
    "tria": (("train", "generate"), True, ("train", "generate")),
    "tunesformer": (("train", "generate"), True, ("train", "generate")),
    "ultimate_drums": (("train", "generate"), True, ("train", "generate")),
    "yingmusic_singer_v1": (("train", "generate"), True, ("train", "generate")),
}
SHARED_SESSION_BACKENDS = tuple(SHARED_SESSION_MATRIX)

def test_priority_routes_report_runtime_optimization_coverage():
    priority = {
        "acestep", "diffrhythm2", "funmusic", "heartlib", "m2ugen", "minimax_music3",
        "muse", "musecontrollite", "musicldm", "openmusic", "shao", "songbloom",
        "songgen", "songgeneration", "stable_audio3", "stable_audio_open", "yue",
        "anticipatory", "aria", "audiox", "chatmusician", "ezaudio", "giantmusic",
        "jukebox", "lumina_t2music", "midi_llm", "ming_omni_tts", "moonbeam",
        "mupt", "musecoco", "musemorphose", "music_transformer", "musicon_gen",
        "notagen", "orpheus", "rave", "riffusion", "rvc", "seedvc", "songcomposer",
        "songecho", "sonicmaster", "tangoflux", "vampnet", "versband", "vidmuse",
        "yingmusic_singer",
        *SHARED_SESSION_BACKENDS,
    }
    assert priority <= BACKEND_OPTIMIZATIONS.keys()
    for backend in priority:
        caps = optimization_capabilities(backend)
        assert caps.frozen_quantization_modes or caps.gradient_checkpointing or caps.transformer_block_swap_modes, backend



@pytest.mark.parametrize(("backend", "weight_modes", "swap_modes"), [
    ("tangoflux", ("train", "generate"), ("train", "generate")),
    ("ezaudio", ("train", "generate"), ("train", "generate")),
    ("music_transformer", ("generate",), ("train",)),
    ("notagen", ("train", "generate"), ("train", "generate")),
    ("seedvc", ("train", "generate"), ("train", "generate")),
    ("rave", (), ()),
    ("stable_audio_open", ("train", "generate"), ("train", "generate")),
])
def test_individual_trainer_optimization_capabilities(backend, weight_modes, swap_modes):
    assert backend in BACKEND_OPTIMIZATIONS
    caps = optimization_capabilities(backend)
    assert caps.gradient_checkpointing
    assert caps.frozen_quantization_modes == weight_modes
    assert caps.transformer_block_swap_modes == swap_modes
    assert (caps.frozen_int8, caps.frozen_nf4, caps.frozen_convrot8) == (bool(weight_modes),) * 3


@pytest.mark.parametrize(("backend", "expected"), tuple(SHARED_SESSION_MATRIX.items()))
def test_shared_session_capability_matrix_is_exact(backend, expected):
    weight_modes, checkpointing, swap_modes = expected
    caps = optimization_capabilities(backend)
    assert caps.frozen_quantization_modes == weight_modes
    assert caps.gradient_checkpointing is checkpointing
    assert caps.transformer_block_swap_modes == swap_modes
    assert (caps.frozen_int8, caps.frozen_nf4, caps.frozen_convrot8) == (bool(weight_modes),) * 3


@pytest.mark.parametrize("backend", SHARED_SESSION_BACKENDS)
def test_shared_session_trainers_use_the_shared_session_source(backend):
    source = (Path(__file__).parents[1] / "src" / "arrietty" / "training" / f"{backend}.py").read_text(encoding="utf-8")
    assert "from arrietty.training.model_optimization import" in source
    assert "optimize_loaded_model(" in source
    weight_modes, checkpointing, swap_modes = SHARED_SESSION_MATRIX[backend]
    if weight_modes and "generate" in weight_modes:
        assert "freeze_loaded_model" in source or "requires_grad_(False)" in source
    if checkpointing or "train" in weight_modes or "train" in swap_modes:
        assert source.count("optimize_loaded_model(") >= 2, backend
    if swap_modes and backend != "phraseldm":
        assert "blocks=lambda" in source, backend


@pytest.mark.parametrize("backend", SHARED_SESSION_BACKENDS)
def test_shared_session_runtime_checkpointing_visibility_matches_capabilities(backend):
    from arrietty.runtime_capabilities import runtime_fields_for_backend

    fields = runtime_fields_for_backend(backend, [{"key": "gradient_checkpointing"}])
    assert bool(fields) is SHARED_SESSION_MATRIX[backend][1]


def test_shared_session_effective_coverage_is_complete():
    covered = {
        str(module.BACKEND) for module in iter_backend_modules()
        if (lambda caps: caps.frozen_quantization_modes or caps.gradient_checkpointing or caps.transformer_block_swap_modes)(optimization_capabilities(str(module.BACKEND)))
    }
    excluded = set(BACKEND_OPTIMIZATION_EXCLUSIONS)
    registered = set(BACKENDS)
    assert len(BACKENDS) == 172
    assert len(covered) == 153
    assert len(excluded) == 19
    assert covered.isdisjoint(excluded)
    assert (covered | excluded) == registered
    assert set(SHARED_SESSION_BACKENDS) <= covered
    valid_reasons = {"cpu_only", "non_pytorch_jax", "analysis_bridge", "external_subprocess"}
    for backend in excluded:
        assert optimization_exclusion_reason(backend) in valid_reasons
        caps = optimization_capabilities(backend)
        assert not (caps.frozen_quantization_modes or caps.gradient_checkpointing or caps.transformer_block_swap_modes)


@pytest.mark.parametrize("backend,swap", [
    ("tangoflux", False), ("ezaudio", False), ("music_transformer", False),
    ("notagen", False), ("seedvc", False), ("rave", False),
    ("stable_audio_open", False), ("stable_audio_open", True),
])
def test_individual_trainer_opens_optimization_on_loaded_model(backend, swap, monkeypatch, tmp_path):
    from importlib import import_module

    module = import_module(f"arrietty.training.{backend}")
    model = _Stack()
    # A fixture for each model-loading boundary. No datasets or weights leave the test process.
    config = _config(gradient_checkpointing=True, device="cpu", batch_size=1, model_variant="fixture")
    config.trainer.block_swap_count = int(swap)
    config.eval = SimpleNamespace(seed=42)
    config.lora = SimpleNamespace(rank=2, alpha=2, dropout=0.0, target_modules=["linear"])
    peft = ModuleType("peft")
    peft.LoraConfig = SimpleNamespace
    peft.get_peft_model = lambda candidate, _config: candidate
    monkeypatch.setitem(sys.modules, "peft", peft)
    if backend == "tangoflux":
        config.tangoflux = SimpleNamespace(caption_dropout=0.0)
        holder = nn.Module()
        holder.transformer = model
        monkeypatch.setattr(module, "build_model", lambda _config: holder)
        monkeypatch.setattr(module, "load_weights", lambda *_args: None)
        monkeypatch.setattr(module, "load_vae", lambda *_args: None)
        monkeypatch.setattr(module, "read_rows", lambda *_args: [])
        monkeypatch.setattr(module, "encode_corpus", lambda *_args: [])
    elif backend == "ezaudio":
        dit = nn.Module()
        dit.in_blocks, dit.mid_block, dit.out_blocks = model.layers, _Block(), nn.ModuleList([_Block()])
        model.model = dit
        config.ezaudio = SimpleNamespace(seed=0, max_steps=1)
        monkeypatch.setattr(module, "_training_controls", lambda _config: None)
        monkeypatch.setattr(module, "_assets", lambda _config: {})
        monkeypatch.setattr(module, "_rows", lambda _config: [])
        monkeypatch.setattr(module, "_load_components", lambda *_args: (model, None, None, None, None, {}, torch.device("cpu")))
        monkeypatch.setattr(module, "_inject_lora", lambda *_args: (model, []))
    elif backend == "music_transformer":
        from arrietty.training import music_transformer_data, music_transformer_runtime

        model.decoder = model.layers
        monkeypatch.setitem(music_transformer_runtime.SPECS, "fixture", SimpleNamespace(has_inputs=False))
        config.music_transformer = SimpleNamespace(
            max_target_length=8, max_input_length=8, augmentation=False, melody_replications=1, onset_grid_fps=1,
        )
        config.trainer.weight_decay = 0.0
        monkeypatch.setattr(music_transformer_data, "ExampleSource", lambda *_args, **_kwargs: type("Examples", (list,), {"skipped": []})([1]))
        monkeypatch.setattr(music_transformer_data, "read_midis", lambda _config: [])
        monkeypatch.setattr(module, "load_music_transformer", lambda *_args: model)
    elif backend == "notagen":
        monkeypatch.setattr(module, "upstream_context", lambda _config: nullcontext())
        monkeypatch.setattr(module, "load_base", lambda *_args: (model, tmp_path))
    elif backend == "seedvc":
        config.seedvc = SimpleNamespace(timbre_perturbation=False)
        monkeypatch.setattr(module, "vendor_root", lambda _config: tmp_path)
        monkeypatch.setattr(module, "_base_dir", lambda _config: tmp_path)
        monkeypatch.setattr(module, "upstream_context", lambda _config: nullcontext())
        monkeypatch.setattr(module, "build_dit", lambda *_args, **_kwargs: ({"cfm": model, "length_regulator": None}, {}))
        monkeypatch.setattr(module, "build_style_encoder", lambda *_args: None)
        monkeypatch.setattr(module, "build_content_encoder", lambda *_args: (None, None))
    elif backend == "rave":
        from safetensors import torch as safetensors_torch

        class DilatedUnit(_Block):
            pass

        model.decoder = nn.Sequential(DilatedUnit())
        config.rave = SimpleNamespace(phase_1_steps=1)
        config.trainer.checkpoints_dir = tmp_path
        monkeypatch.setattr(module, "vendor_root", lambda _config: tmp_path)
        monkeypatch.setattr(module, "load_vendor", lambda _path: None)
        monkeypatch.setattr(module, "build_model", lambda *_args, **_kwargs: (model, {}))
        monkeypatch.setattr(safetensors_torch, "load_file", lambda _path: {})
    else:
        dataset = ModuleType("stable_audio_tools.data.dataset")
        dataset.LocalDatasetConfig = SimpleNamespace
        dataset.SampleDataset = lambda *_args, **_kwargs: []
        dataset.collation_fn = None
        training = ModuleType("stable_audio_tools.training")
        model.model = _Stack()
        training.create_training_wrapper_from_config = lambda *_args: SimpleNamespace(diffusion=model)
        monkeypatch.setitem(sys.modules, dataset.__name__, dataset)
        monkeypatch.setitem(sys.modules, training.__name__, training)
        config.trainer.vendor_repo = tmp_path
        monkeypatch.setattr(module, "_materialize_dataset", lambda *_args: tmp_path)
        monkeypatch.setattr(module, "load_base_model", lambda _config: (model, {"sample_rate": 44100, "sample_size": 1024}))
        monkeypatch.setattr(module, "source_context", lambda _path: nullcontext())
        monkeypatch.setattr(module, "training_config", lambda *_args: {})
        if swap:
            lightning = ModuleType("pytorch_lightning")
            lightning.Callback = object
            monkeypatch.setitem(sys.modules, "pytorch_lightning", lightning)

            def fit_wrapper(*args):
                start = args[-1]
                assert start is not None
                callback = module._AdapterExportCallback(config, tmp_path, 1, None, start)
                callback.on_fit_start(None, None)

            monkeypatch.setattr(module, "_fit_wrapper", fit_wrapper)

    class OpenedSession(Exception):
        pass

    def optimize(candidate, received_config, *, device, **_kwargs):
        assert candidate is model and received_config is config
        assert device == torch.device("cpu")

        class Session(ModelOptimizationSession):
            def __enter__(self):
                raise OpenedSession

        return Session(model)

    monkeypatch.setattr(module, "optimize_loaded_model", optimize)
    names = {
        "tangoflux": "train_tangoflux_lora", "ezaudio": "train_ezaudio_lora",
        "music_transformer": "train_music_transformer", "notagen": "train_notagen_lora",
        "seedvc": "_train_seedvc_lora_inprocess", "rave": "train_rave", "stable_audio_open": "train_stable_audio_open_lora",
    }
    with pytest.raises(OpenedSession):
        getattr(module, names[backend])(config, run_dir=tmp_path, log_event=lambda *_args: None, update_metrics=lambda *_args: None)


@pytest.fixture(scope="module")
def definitions(project_root):
    return _node_type_map(project_root)


def _node(graph, node_id):
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def _config(**overrides):
    values = {
        "quantization_mode": "none",
        "quantize_frozen_only": True,
        "quantization_fail_if_unsupported": True,
        "gradient_checkpointing": False,
        "gradient_checkpointing_fail_if_unsupported": True,
        "block_swap_count": 0,
        "block_swap_resident_blocks": -1,
        "block_swap_resident_fraction": 1.0,
        "block_swap_pin_memory": False,
        "block_swap_fail_if_unsupported": True,
    }
    values.update(overrides)
    return SimpleNamespace(trainer=SimpleNamespace(**values))


def test_block_swap_device_policy():
    model = nn.Module()
    model.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(2))
    config = _config(block_swap_count=1)
    with pytest.raises(ConfigError, match="requires an available CUDA device"):
        optimize_loaded_model(model, config, device="cpu")
    config.trainer.block_swap_fail_if_unsupported = False
    events = []
    with optimize_loaded_model(model, config, device="cpu", log_event=lambda *event: events.append(event)) as session:
        assert session.block_swap is None
    assert events[0][0] == "warning"
    assert not hasattr(model, "_arrietty_block_swap")


def test_optimization_catalog_fields(definitions):
    assert len(BACKENDS) >= 165 and len(set(BACKENDS)) == len(BACKENDS)
    fields = {field["key"]: field for field in definitions["model_optimization"]["fields"]}
    assert fields["quantization_mode"]["options"] == ["none", "int8", "nf4", "convrot8", "fp8_scaled"]
    assert fields["gradient_checkpointing"]["default"] is False
    assert fields["offload_encoder"]["default"] is False


@pytest.mark.parametrize("backend", BACKENDS)
def test_optimization_connects_training_and_inference_templates(backend, project_root, definitions):
    module = get_backend_module(backend)
    defaults = {field["key"]: field.get("default") for field in definitions["model_optimization"]["fields"]}
    defaults.update(getattr(module, "OPTIMIZATION_OVERRIDES", {}))
    for role, graph in (
        ("trainer", _template_graph(project_root, backend, definitions)),
        ("inference", _inference_template_graph(project_root, backend, definitions)),
    ):
        sink = _node(graph, role)
        inputs = definitions[sink["type"]]["inputs"]
        port, = (item for item in inputs if item["key"] == "optimization")
        assert port["kind"] == "optimization"
        assert port.get("required") is False
        assert "optimization_policy" in port["allowed_source_roles"]
        assert _node(graph, "model-optimization")["params"] == defaults
        assert {
            "source": "model-optimization", "source_port": "optimization",
            "target": role, "target_port": "optimization",
        } in graph["edges"]


def test_compiler_preserves_legacy_runtime_and_quantization_controls(project_root):
    graph = _template_graph(project_root, "acestep")
    runtime = _node(graph, "runtime")["params"]
    runtime.update(gradient_checkpointing=True, offload_encoder=True)
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != "model-optimization"]
    graph["edges"] = [edge for edge in graph["edges"] if edge["source"] != "model-optimization"]
    graph["nodes"].append({
        "id": "legacy-quantization", "type": "frozen_model_quantization",
        "params": {"mode": "int8", "frozen_only": True, "fail_if_unsupported": True},
        "position": {"x": 1460, "y": 900},
    })
    graph["edges"].append({
        "source": "legacy-quantization", "source_port": "quantization",
        "target": "trainer", "target_port": "quantization",
    })
    trainer = compile_graph_spec(graph, project_root).config.trainer
    assert trainer.gradient_checkpointing is True
    assert trainer.offload_encoder is True
    assert trainer.quantization_mode == "int8"


def test_compiler_combines_new_and_legacy_activation_controls(project_root):
    graph = _template_graph(project_root, "acestep")
    runtime = _node(graph, "runtime")["params"]
    options = _node(graph, "model-optimization")["params"]
    runtime.update(gradient_checkpointing=True, offload_encoder=False)
    options.update(gradient_checkpointing=False, offload_encoder=True, fail_if_unsupported=False)
    trainer = compile_graph_spec(graph, project_root).config.trainer
    assert trainer.gradient_checkpointing is True
    assert trainer.offload_encoder is True
    assert trainer.offload_encoder_fail_if_unsupported is False


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        return torch.tanh(self.linear(inputs))


class _Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])

    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs


def test_plain_module_list_checkpointing_backward_and_reload():
    torch.manual_seed(29)
    model = _Stack()
    reference = copy.deepcopy(model)
    keys = tuple(model.state_dict())
    assert enable_gradient_checkpointing(model) is True
    assert enable_gradient_checkpointing(model) is True
    inputs = torch.randn(3, 4)  # Frozen embeddings need not require gradients.
    actual = model(inputs).square().mean()
    expected = reference(inputs).square().mean()
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    for parameter, other in zip(model.parameters(), reference.parameters()):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(parameter.grad, other.grad)
    assert all(block.calls == 2 for block in model.layers)
    assert tuple(model.state_dict()) == keys

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = _Stack()
    assert enable_gradient_checkpointing(restored) is True
    restored.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
    torch.testing.assert_close(restored(inputs), model(inputs))


_StructuredOutput = namedtuple("_StructuredOutput", ("hidden", "metadata"))


class _StructuredBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, inputs, *, scale):
        value = self.linear(inputs) * scale
        return _StructuredOutput(value.tanh(), {"aux": value.square(), "unused": value.cos(), "tag": "ok"})


def test_swapped_structured_outputs_preserve_autograd():
    torch.manual_seed(33)
    block = _StructuredBlock()
    reference = copy.deepcopy(block)
    keys = tuple(block.state_dict())
    controller = TransformerBlockSwap(
        [block], BlockSwapPlan(total_blocks=1, resident_blocks=0, swapped_indices=(0,)),
        device="cpu", pin_memory=False,
    )
    try:
        actual_input = torch.randn(2, 4, requires_grad=True)
        expected_input = actual_input.detach().clone().requires_grad_()
        actual = block(actual_input, scale=0.7)
        expected = reference(expected_input, scale=0.7)
        assert isinstance(actual, _StructuredOutput)
        assert actual.hidden is actual[0] and actual.metadata is actual[1]
        assert actual[1]["tag"] == expected[1]["tag"] == "ok"
        (actual[0].square().mean() + 0.1 * actual[1]["aux"].sum()).backward()
        (expected[0].square().mean() + 0.1 * expected[1]["aux"].sum()).backward()
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1]["aux"], expected[1]["aux"])
        torch.testing.assert_close(actual_input.grad, expected_input.grad)
        for parameter, other in zip(block.parameters(), reference.parameters()):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            torch.testing.assert_close(parameter.grad, other.grad)
        assert tuple(block.state_dict()) == keys
    finally:
        controller.close()
    assert "forward" not in block.__dict__


def test_swapped_dropout_recomputes_with_forward_rng():
    torch.manual_seed(36)
    block = nn.Sequential(nn.Linear(4, 4), nn.Dropout(p=0.4))
    reference = copy.deepcopy(block)
    controller = TransformerBlockSwap(
        [block], BlockSwapPlan(total_blocks=1, resident_blocks=0, swapped_indices=(0,)),
        device="cpu", pin_memory=False,
    )
    try:
        actual_input = torch.randn(4, 4, requires_grad=True)
        expected_input = actual_input.detach().clone().requires_grad_()
        state = torch.get_rng_state()
        actual = block(actual_input)
        after_forward = torch.get_rng_state()
        torch.set_rng_state(state)
        expected = reference(expected_input)
        assert torch.equal(torch.get_rng_state(), after_forward)
        actual.sum().backward()
        assert torch.equal(torch.get_rng_state(), after_forward)
        expected.sum().backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_input.grad, expected_input.grad)
        for parameter, other in zip(block.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, other.grad)
    finally:
        controller.close()


@pytest.mark.parametrize("swapped", [False, True])
def test_recomputation_replays_an_explicit_generator(swapped):
    class RandomBlock(_Block):
        def forward(self, inputs, *, generator):
            return self.linear(inputs) * torch.rand(inputs.shape, generator=generator)

    block = RandomBlock()
    reference = copy.deepcopy(block)
    if swapped:
        context = TransformerBlockSwap(
            [block], BlockSwapPlan(total_blocks=1, resident_blocks=0, swapped_indices=(0,)),
            device="cpu", pin_memory=False,
        )
    else:
        assert enable_gradient_checkpointing(nn.Sequential(block), blocks=(block,))
        context = nullcontext()
    generator = torch.Generator().manual_seed(7)
    expected_generator = torch.Generator().manual_seed(7)
    inputs = torch.randn(4, 4)
    with context:
        actual = block(inputs, generator=generator)
        expected = reference(inputs, generator=expected_generator)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(actual, expected)
        for parameter, other in zip(block.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, other.grad)
        assert torch.equal(generator.get_state(), expected_generator.get_state())


def test_swapped_shared_buffers_keep_their_alias():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            shared = torch.ones(4)
            self.register_buffer("first", shared)
            self.register_buffer("second", shared)

        def forward(self, inputs):
            assert self.first is self.second
            return inputs + self.first + self.second

    block = Block()
    controller = TransformerBlockSwap(
        [block], BlockSwapPlan(total_blocks=1, resident_blocks=0, swapped_indices=(0,)),
        device="cpu", pin_memory=False,
    )
    try:
        assert block.first is block.second
        torch.testing.assert_close(block(torch.zeros(4)), torch.full((4,), 2.0))
        assert block.first is block.second
    finally:
        controller.close()
    assert block.first is block.second


def test_swap_staging_failure_restores_already_patched_blocks():
    class BadBlock(nn.Module):
        def parameters(self, recurse=True):
            raise RuntimeError("synthetic staging failure")

        def forward(self, inputs):
            return inputs

    first = nn.Linear(4, 4)
    before = copy.deepcopy(first.state_dict())
    with pytest.raises(RuntimeError, match="synthetic staging failure"):
        TransformerBlockSwap(
            [first, BadBlock()], BlockSwapPlan(total_blocks=2, resident_blocks=0, swapped_indices=(0, 1)),
            device="cpu", pin_memory=False,
        )
    assert "forward" not in first.__dict__
    assert not hasattr(first, "_arrietty_block_swapped")
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, before[name])


def test_swap_logging_failure_removes_controller(monkeypatch):
    from arrietty.training import block_swap

    block = _Block()
    model = nn.Sequential(block)
    config = _config(block_swap_count=1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        block_swap, "TransformerBlockSwap",
        lambda blocks, plan, **_kwargs: TransformerBlockSwap(blocks, plan, device="cpu", pin_memory=False),
    )

    def report(*_args):
        raise RuntimeError("logger closed")

    with pytest.raises(RuntimeError, match="logger closed"):
        optimize_loaded_model(model, config, device="cuda", blocks=(block,), log_event=report)
    assert not hasattr(model, "_arrietty_block_swap")
    assert "forward" not in block.__dict__


class _QuantizedFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(16, 16)
        self.frozen.requires_grad_(False)
        self.adapter = nn.Linear(16, 2)

    def forward(self, inputs):
        return self.adapter(self.frozen(inputs))


def test_optimization_session_convrot8_cpu_save_and_reload():
    torch.manual_seed(45)
    config = _config(quantization_mode="convrot8")
    model = _QuantizedFixture()
    session = optimize_loaded_model(model, config, device=torch.device("cpu"), mode="train")
    assert isinstance(session, ModelOptimizationSession)
    assert session.quantized_modules == 1
    assert isinstance(model.frozen, ConvRot8Linear)
    inputs = torch.randn(2, 16)
    with session as active:
        assert active is session
        optimizer = torch.optim.SGD(model.adapter.parameters(), lr=0.01)
        model(inputs).square().mean().backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.adapter.parameters())
        optimizer.step()

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = _QuantizedFixture()
    with optimize_loaded_model(restored, config, device=torch.device("cpu"), mode="infer"):
        restored.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
        torch.testing.assert_close(restored(inputs), model(inputs))
    session.close()


def test_frozen_peft_projections_keep_their_weight_dtype():
    model = nn.Module()
    model.base_layer = nn.Linear(16, 16)
    model.lora_A = nn.ModuleDict({"default": nn.Linear(16, 16, bias=False)})
    model.lora_B = nn.ModuleDict({"default": nn.Linear(16, 16, bias=False)})
    model.requires_grad_(False)
    first, second = model.lora_A["default"], model.lora_B["default"]
    with optimize_loaded_model(model, _config(quantization_mode="convrot8"), device="cpu", mode="generate") as session:
        assert session.quantized_modules == 1
        assert isinstance(model.base_layer, ConvRot8Linear)
        assert model.lora_A["default"] is first and model.lora_B["default"] is second
        assert first.weight.dtype == second.weight.dtype == torch.float32


def test_optimization_session_mocked_nf4_and_swap_restores_forward(monkeypatch):
    from arrietty.training import block_swap, frozen_quantization

    torch.manual_seed(48)
    model = _Stack()
    model.layers[0].linear.requires_grad_(False)
    events = []

    def quantize(candidate, device):
        assert candidate is model and device == torch.device("cuda")
        replacement = copy.deepcopy(candidate.layers[0].linear)
        replacement._fixture_nf4 = True
        candidate.layers[0].linear = replacement
        events.append("quantize")
        return 1

    def install(candidate, blocks, config, *, device, log_event):
        assert candidate is model and device == torch.device("cuda")
        assert blocks[0].linear._fixture_nf4 is True
        events.append("swap")
        controller = TransformerBlockSwap(
            blocks, BlockSwapPlan(total_blocks=2, resident_blocks=1, swapped_indices=(0,)),
            device="cpu", pin_memory=False,
        )
        candidate._arrietty_block_swap = controller
        return controller

    monkeypatch.setattr(frozen_quantization, "_quantize_nf4", quantize)
    monkeypatch.setattr(block_swap, "install_transformer_block_swap", install)
    config = _config(quantization_mode="nf4", block_swap_count=1)
    with optimize_loaded_model(model, config, device=torch.device("cuda"), blocks=model.layers) as session:
        assert session.quantized_modules == 1
        assert events == ["quantize", "swap"]
        assert model.layers[0]._arrietty_block_swapped
        inputs = torch.randn(2, 4, requires_grad=True)
        model(inputs).square().mean().backward()
        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
        for parameter in model.layers[1].parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert not hasattr(model, "_arrietty_block_swap")
    assert "forward" not in model.layers[0].__dict__
    session.close()


def test_nf4_failed_conversion_does_not_mutate_original_model(monkeypatch):
    from arrietty.training.frozen_quantization import quantize_frozen_linears_with_policy

    conversions = []

    class FakeLinear4bit(nn.Module):
        def __init__(self, in_features, out_features, *, bias, **_kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(out_features, in_features))
            self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        def to(self, _device):
            conversions.append(1)
            if len(conversions) == 2:
                raise RuntimeError("synthetic conversion failure")
            # Stand in for a device transfer without requiring CUDA.
            return super().to(dtype=torch.float16)

    class FakeParams4bit(nn.Parameter):
        def __new__(cls, data, requires_grad=False, **_kwargs):
            return super().__new__(cls, data, requires_grad)

    bnb = ModuleType("bitsandbytes")
    bnb_nn = ModuleType("bitsandbytes.nn")
    bnb_nn.Linear4bit = FakeLinear4bit
    bnb_nn.Params4bit = FakeParams4bit
    bnb.nn = bnb_nn
    monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)
    monkeypatch.setitem(sys.modules, "bitsandbytes.nn", bnb_nn)
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)).requires_grad_(False)
    before = copy.deepcopy(model.state_dict())
    modules = tuple(model)
    count = quantize_frozen_linears_with_policy(
        model, mode="nf4", frozen_only=True, fail_if_unsupported=False,
        device=torch.device("cuda"), log_event=lambda *_args: None,
    )
    assert count == 0
    assert tuple(model) == modules
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], check_dtype=True, check_device=True)


@pytest.mark.parametrize("legacy_precision", ["int8", "nf4_4bit"])
@pytest.mark.parametrize("shared_mode", ["none", "int8", "nf4"])
def test_captioning_precision_bridge_and_training_session(
    monkeypatch, tmp_path, legacy_precision, shared_mode,
):
    from arrietty.training import music_captioning_native as native

    events = []
    loads = []

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(8, 4)

        def get_input_embeddings(self):
            return self.embedding

    class ModelLoader:
        @classmethod
        def from_pretrained(cls, _path, **kwargs):
            loads.append(kwargs)
            events.append("load")
            return Model()

    class Processor:
        tokenizer = object()

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = ModelLoader
    transformers.AutoProcessor = transformers.AutoTokenizer = Processor
    transformers.Qwen2_5OmniProcessor = Processor
    transformers.Qwen2_5OmniThinkerForConditionalGeneration = ModelLoader
    transformers.BitsAndBytesConfig = SimpleNamespace
    peft = ModuleType("peft")
    peft.LoraConfig = SimpleNamespace

    def prepare(model, **_kwargs):
        events.append("prepare")
        return model

    def add_adapter(model, _config):
        events.append("adapter")
        model.adapter = nn.Linear(4, 4)
        return model

    peft.prepare_model_for_kbit_training = prepare
    peft.get_peft_model = add_adapter
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setattr(native, "native_checkpoint", lambda _config: tmp_path)

    class Session:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *_args):
            events.append("close")

    def optimize(model, config, *, device, mode):
        assert hasattr(model, "adapter")
        assert config.trainer.quantization_mode == shared_mode
        assert device == torch.device("cuda") and mode == "train"
        events.append("optimize")
        return Session()

    def train(_config, _examples, _destination, _update_metrics, captioner):
        assert captioner.model.training
        assert events[-1] == "enter"
        events.append("train")

    monkeypatch.setattr(native, "optimize_loaded_model", optimize)
    monkeypatch.setattr(native, "_train_loaded_captioner", train)
    config = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="acestep_captioner", model_variant="acestep_captioner_11b",
            device="cuda", quantization_mode=shared_mode,
        ),
        music_captioning=SimpleNamespace(precision=legacy_precision),
        lora=SimpleNamespace(rank=2, alpha=2, dropout=0.0),
        eval=SimpleNamespace(adapter_path=None),
    )
    native.train_native(config, [], tmp_path, lambda *_args: None)

    assert loads[0]["torch_dtype"] == torch.bfloat16
    if shared_mode == "none":
        quantization = loads[0]["quantization_config"]
        assert quantization.load_in_8bit is (legacy_precision == "int8")
        assert quantization.load_in_4bit is (legacy_precision == "nf4_4bit")
        assert events == ["load", "prepare", "adapter", "optimize", "enter", "train", "close"]
    else:
        assert "quantization_config" not in loads[0]
        assert events == ["load", "adapter", "optimize", "enter", "train", "close"]


def test_audio_midi_separator_unwraps_nested_module_and_fails_closed():
    from arrietty.training.audio_midi import _resolve_separator_module, _separator_opt_context

    net = nn.Sequential(nn.Linear(4, 4))
    wrapped = SimpleNamespace(model_instance=SimpleNamespace(model=net))
    assert _resolve_separator_module(wrapped) is net

    direct = SimpleNamespace(model_instance=net)
    assert _resolve_separator_module(direct) is net

    missing = SimpleNamespace(model_instance=None)
    assert _resolve_separator_module(missing) is None

    strict_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="bs_roformer", device="cpu", quantization_mode="int8",
            quantization_fail_if_unsupported=True, block_swap_count=0,
            block_swap_resident_blocks=-1, block_swap_resident_fraction=1.0,
            block_swap_fail_if_unsupported=True,
        )
    )
    with pytest.raises(ConfigError, match="did not expose an nn.Module"):
        _separator_opt_context(missing, strict_cfg, "bs_roformer")

    strict_swap_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="bs_roformer", device="cpu", quantization_mode="none",
            quantization_fail_if_unsupported=True, block_swap_count=0,
            block_swap_resident_blocks=2, block_swap_resident_fraction=1.0,
            block_swap_fail_if_unsupported=True,
        )
    )
    with pytest.raises(ConfigError, match="transformer block swap is unsupported"):
        _separator_opt_context(missing, strict_swap_cfg, "bs_roformer")

    strict_frac_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="bs_roformer", device="cpu", quantization_mode="none",
            quantization_fail_if_unsupported=True, block_swap_count=0,
            block_swap_resident_blocks=-1, block_swap_resident_fraction=0.5,
            block_swap_fail_if_unsupported=True,
        )
    )
    with pytest.raises(ConfigError, match="transformer block swap is unsupported"):
        _separator_opt_context(missing, strict_frac_cfg, "bs_roformer")

    relaxed_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="bs_roformer", device="cpu", quantization_mode="int8",
            quantization_fail_if_unsupported=False, block_swap_count=0,
            block_swap_resident_blocks=-1, block_swap_resident_fraction=1.0,
            block_swap_fail_if_unsupported=False,
        )
    )
    with _separator_opt_context(missing, relaxed_cfg, "bs_roformer"):
        pass


def test_audio_midi_non_native_and_subprocess_fail_closed(tmp_path):
    import numpy as np
    import soundfile as sf
    from arrietty.training import audio_midi

    wav_in = tmp_path / "mix.wav"
    sf.write(wav_in, np.linspace(-0.3, 0.4, 800, dtype=np.float32)[:, None].repeat(2, axis=1), 16000)

    for backend in ("demucs", "bs_roformer", "sam_audio"):
        cfg_q = SimpleNamespace(
            trainer=SimpleNamespace(
                backend=backend, model_variant="default", device="cpu",
                quantization_mode="int8", quantization_fail_if_unsupported=True,
                block_swap_count=0, block_swap_resident_blocks=-1,
                block_swap_resident_fraction=1.0, block_swap_fail_if_unsupported=True,
            ),
            audio_midi=SimpleNamespace(engine="local", source_audio=wav_in, prompt="vocals"),
            eval=SimpleNamespace(adapter_path=None, audio_output=tmp_path / f"{backend}.wav"),
        )
        with pytest.raises(ConfigError, match="local CPU fallback engine"):
            audio_midi.generate_audio_midi(cfg_q, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)

        cfg_swap = SimpleNamespace(
            trainer=SimpleNamespace(
                backend=backend, model_variant="default", device="cpu",
                quantization_mode="none", quantization_fail_if_unsupported=True,
                block_swap_count=0, block_swap_resident_blocks=-1,
                block_swap_resident_fraction=0.5, block_swap_fail_if_unsupported=True,
            ),
            audio_midi=SimpleNamespace(engine="local", source_audio=wav_in, prompt="vocals"),
            eval=SimpleNamespace(adapter_path=None, audio_output=tmp_path / f"{backend}_s.wav"),
        )
        with pytest.raises(ConfigError, match="transformer block swap is unsupported"):
            audio_midi.generate_audio_midi(cfg_swap, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)

    # SCNet subprocess path rejects strict quantization & block swap
    scnet_src = tmp_path / "scnet_src"
    (scnet_src / "scnet").mkdir(parents=True)
    (scnet_src / "scnet" / "inference.py").write_text("print('noop')\n", encoding="utf-8")
    ckpt = tmp_path / "scnet.th"
    ckpt.write_bytes(b"ckpt")
    scnet_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="scnet", model_variant="scnet", device="cpu",
            quantization_mode="int8", quantization_fail_if_unsupported=True,
            block_swap_count=0, block_swap_resident_blocks=-1,
            block_swap_resident_fraction=1.0, block_swap_fail_if_unsupported=True,
        ),
        audio_midi=SimpleNamespace(
            engine="native", source_audio=wav_in, native_checkpoint=ckpt, upstream_source=scnet_src,
        ),
    )
    with pytest.raises(ConfigError, match="upstream SCNet runs in a separate subprocess"):
        audio_midi._native(scnet_cfg, tmp_path / "scnet_out.wav", {"gain": 1.0})

    # Apollo rejects strict block swap too
    apollo_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="apollo", model_variant="apollo", device="cpu",
            quantization_mode="none", quantization_fail_if_unsupported=True,
            block_swap_count=1, block_swap_resident_blocks=-1,
            block_swap_resident_fraction=1.0, block_swap_fail_if_unsupported=True,
        ),
        audio_midi=SimpleNamespace(engine="native", source_audio=wav_in, upstream_source=None),
    )
    with pytest.raises(ConfigError, match="upstream Apollo runs in a separate subprocess"):
        audio_midi._native(apollo_cfg, tmp_path / "apollo_out.wav", {"gain": 1.0})


def test_demucs_quantized_path_applies_shared_optimizer(monkeypatch, tmp_path):
    pytest.importorskip("torchao")
    import numpy as np
    import soundfile as sf
    from arrietty.training import audio_midi

    t = np.linspace(0.0, 1.0, 1600, dtype=np.float32)
    left = 0.2 + 0.3 * np.sin(2.0 * np.pi * 5.0 * t)
    right = 0.2 + 0.1 * np.cos(2.0 * np.pi * 3.0 * t)
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    wav_in = tmp_path / "mix.wav"
    sf.write(wav_in, stereo, 16000)
    repo = tmp_path / "demucs_repo"
    repo.mkdir()
    out_drums = tmp_path / "drums.wav"

    seen: dict[str, object] = {}

    class FakeDemucs(nn.Module):
        def __init__(self, channels: int = 2):
            super().__init__()
            self.proj = nn.Linear(4, 4)
            self.samplerate = 16000
            self.audio_channels = channels
            self.sources = ["drums", "bass", "other", "vocals"]

    fake_model = FakeDemucs(channels=2)
    demucs_mod = ModuleType("demucs")
    demucs_pretrained = ModuleType("demucs.pretrained")
    demucs_apply = ModuleType("demucs.apply")
    demucs_pretrained.get_model = lambda variant, repo=None: fake_model

    def fake_apply_model(model, mix, shifts=0, split=True, device=None):
        seen["requires_grad"] = [p.requires_grad for p in model.parameters()]
        seen["quantized"] = (
            type(model.proj).__name__ != "Linear"
            or type(model.proj.weight).__name__ != "Parameter"
            or type(model.proj.weight.data).__name__ != "Tensor"
        )
        seen["mix_ref_mean"] = float(mix[0].mean(0).mean())
        seen["mix_ref_std"] = float(mix[0].mean(0).std())
        seen["mix_channels"] = int(mix.shape[1])
        # Return distinct normalized stems: drums = +mix, vocals = -mix
        out = torch.stack([mix[0], torch.zeros_like(mix[0]), torch.zeros_like(mix[0]), -mix[0]], dim=0)
        return out.unsqueeze(0)

    demucs_apply.apply_model = fake_apply_model
    monkeypatch.setitem(sys.modules, "demucs", demucs_mod)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", demucs_pretrained)
    monkeypatch.setitem(sys.modules, "demucs.apply", demucs_apply)

    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="demucs", model_variant="htdemucs", checkpoints_dir=repo,
            device="cpu", quantization_mode="int8", quantize_frozen_only=True,
            quantization_fail_if_unsupported=True, gradient_checkpointing=False,
            block_swap_count=0, block_swap_resident_blocks=-1,
            block_swap_resident_fraction=1.0, block_swap_pin_memory=False,
            block_swap_fail_if_unsupported=True,
        ),
        audio_midi=SimpleNamespace(source_audio=wav_in, engine="native"),
    )
    audio_midi._native(cfg, out_drums, {"gain": 1.0})
    assert out_drums.is_file()
    assert (tmp_path / "vocals.wav").is_file()
    assert seen["requires_grad"] == [False, False]
    assert seen["quantized"] is True
    # Input normalization matches upstream Demucs (zero mean, unit std)
    assert abs(float(seen["mix_ref_mean"])) < 1e-4
    assert abs(float(seen["mix_ref_std"]) - 1.0) < 1e-3
    # Primary output drums.wav was NOT overwritten by vocals.wav, and scale was restored!
    drums_audio, _ = sf.read(out_drums, dtype="float32")
    vocals_audio, _ = sf.read(tmp_path / "vocals.wav", dtype="float32")
    assert np.allclose(drums_audio, stereo, atol=1e-3)
    assert not np.allclose(drums_audio, vocals_audio, atol=1e-2)

    # Mono model downmixes stereo input by averaging channels instead of slicing
    mono_model = FakeDemucs(channels=1)
    demucs_pretrained.get_model = lambda variant, repo=None: mono_model
    out_mono = tmp_path / "mono_out.wav"
    audio_midi._native(cfg, out_mono, {"gain": 1.0})
    assert seen["mix_channels"] == 1
    mono_drums, _ = sf.read(tmp_path / "drums.wav", dtype="float32")
    expected_mono = stereo.mean(axis=1)
    assert np.allclose(mono_drums, expected_mono, atol=1e-3)


def test_musegran_runtime_optimizes_before_device_transfer_and_resolves_blocks(monkeypatch, tmp_path):
    pytest.importorskip("torchao")
    from contextlib import contextmanager
    from arrietty.training import musegran

    class _MuseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)

        def forward(self, x):
            return self.linear(x)

    class _FakeMuseGran(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.blocks = nn.ModuleList([_MuseBlock(), _MuseBlock()])
            self.conditioner = nn.Linear(4, 4)
            self.pretransform = nn.Linear(4, 4)
            self.events: list[str] = []

        def to(self, *args, **kwargs):
            self.events.append("to_device")
            return super().to(*args, **kwargs)

    fake_model = _FakeMuseGran()
    monkeypatch.setattr(musegran, "_load_model", lambda config, adapter=None: (fake_model, {"sample_size": 16, "sample_rate": 16000}))
    monkeypatch.setattr(musegran, "_apply_lora", lambda config, model: model)
    orig_opt = musegran.optimize_loaded_model

    def _recording_opt(model, *args, **kwargs):
        model.events.append("optimize_start")
        return orig_opt(model, *args, **kwargs)

    monkeypatch.setattr(musegran, "optimize_loaded_model", _recording_opt)
    # Mark one param trainable (LoRA) and keep others frozen
    for p in fake_model.parameters():
        p.requires_grad_(False)
    fake_model.model.blocks[0].linear.bias.requires_grad_(True)

    seen: dict[str, object] = {}

    def _stop_after_opt(config, model):
        seen["events_before_train_loop"] = list(fake_model.events)
        seen["gc_installed"] = bool(getattr(model, "_arrietty_gc_installed", False))
        seen["quantized"] = (
            type(model.model.blocks[1].linear.weight).__name__ != "Parameter"
            or type(model.model.blocks[1].linear.weight.data).__name__ != "Tensor"
        )
        raise RuntimeError("stop-after-opt")

    monkeypatch.setattr(musegran, "_load_examples", _stop_after_opt)
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="musegran", device="cpu", quantization_mode="int8",
            quantize_frozen_only=True, quantization_fail_if_unsupported=True,
            gradient_checkpointing=True, gradient_checkpointing_fail_if_unsupported=True,
            block_swap_count=0, block_swap_resident_blocks=-1,
            block_swap_resident_fraction=1.0, block_swap_pin_memory=False,
            block_swap_fail_if_unsupported=True,
        ),
        musegran=SimpleNamespace(seed=7),
        eval=SimpleNamespace(adapter_path=None),
    )
    with pytest.raises(RuntimeError, match="stop-after-opt"):
        musegran.train_musegran(cfg, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)

    assert seen["gc_installed"] is True
    assert seen["quantized"] is True
    assert seen["events_before_train_loop"][0] == "optimize_start"

    # Also verify generate_musegran optimizes before device transfer
    fake_gen_model = _FakeMuseGran()
    gen_seen: dict[str, object] = {}
    monkeypatch.setattr(musegran, "_load_model", lambda config, adapter=None: (fake_gen_model, {"sample_size": 16, "sample_rate": 16000}))
    monkeypatch.setattr(musegran, "_verified_paths", lambda config: (tmp_path, tmp_path))

    @contextmanager
    def _noop_upstream(*_args):
        yield

    monkeypatch.setattr(musegran, "_upstream", _noop_upstream)
    gen_mod = ModuleType("musegran.inference.generation")

    def _fake_generate(model, **_kwargs):
        gen_seen["quantized"] = (
            type(model.model.blocks[0].linear.weight).__name__ != "Parameter"
            or type(model.model.blocks[0].linear.weight.data).__name__ != "Tensor"
        )
        gen_seen["events"] = list(model.events)
        return torch.zeros((1, 2, 16), dtype=torch.float32), 7

    gen_mod.generate_diffusion_cond = _fake_generate
    monkeypatch.setitem(sys.modules, "musegran.inference.generation", gen_mod)
    gen_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="musegran", device="cpu", quantization_mode="int8",
            quantize_frozen_only=True, quantization_fail_if_unsupported=True,
            gradient_checkpointing=False, block_swap_count=0,
            block_swap_resident_blocks=-1, block_swap_resident_fraction=1.0,
            block_swap_pin_memory=False, block_swap_fail_if_unsupported=True,
        ),
        musegran=SimpleNamespace(
            seed=7, steps=2, cfg_scale=1.0, duration_seconds=1.0, prompt="piano",
            bpm=120, music_key="C major", meter="4/4", negative_prompt="",
            sigma_min=0.1, sigma_max=1.0, sampler_type="dpmpp-3m-sde",
            caption_column="caption", bpm_column="bpm", key_column="key",
        ),
        eval=SimpleNamespace(adapter_path=None, audio_output=tmp_path / "musegran_out.wav"),
    )
    musegran.generate_musegran(gen_cfg, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)
    assert (tmp_path / "musegran_out.wav").is_file()
    assert gen_seen["quantized"] is True
    assert gen_seen["events"][0] == "optimize_start"

    caps = optimization_capabilities("musegran")
    assert caps.frozen_int8 and caps.frozen_nf4 and caps.frozen_convrot8
    assert caps.frozen_quantization_modes == ("train", "generate")
    assert caps.gradient_checkpointing is True
    assert caps.transformer_block_swap_modes == ("train", "generate")
