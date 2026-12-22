"""CPU-only coverage for real base selection in generation comparisons."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph
from arrietty.training import adapter_baseline, runtime_execute


def _run(tmp_path: Path, backend: str):
    output = tmp_path / "run"
    output.mkdir()
    config = RunConfig(project_name="base-comparison", output_dir=output)
    config.run_mode = "generate"
    config.trainer.backend = backend
    config.trainer.device = "cpu"
    config.eval.compare_base = True
    config.eval.seed = 23
    config.eval.audio_output = output / "samples" / "checkpoint"
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=output, sample_dir=output / "samples"),
                              stop_event=Event())
    return managed, config


def _no_zero_adapter(*args, **kwargs):
    raise AssertionError("A true base must not be made by zeroing the trained state")


@pytest.mark.parametrize("backend", ["musicvae", "espnet_svs"])
def test_full_state_comparison_loads_true_base_and_saved_state(tmp_path, monkeypatch, backend):
    import numpy as np
    import torch
    from safetensors.torch import save_file

    managed, config = _run(tmp_path, backend)
    config.eval.candidate_count = 2
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config.eval.adapter_path = adapter
    observed = []

    if backend == "musicvae":
        from arrietty.training import musicvae, musicvae_data, musicvae_runtime

        config.trainer.model_variant = "musicvae-cat-mel-2bar-big"
        config.trainer.checkpoints_dir = tmp_path / "checkpoints"
        root = config.trainer.checkpoints_dir / config.trainer.model_variant
        root.mkdir(parents=True)
        save_file({"weight": torch.tensor([3.0])}, str(root / "model.safetensors"))
        save_file({"weight": torch.tensor([7.0])}, str(adapter / musicvae.ADAPTER_FILE))
        (adapter / musicvae.ADAPTER_CONFIG).write_text(
            json.dumps({"variant": config.trainer.model_variant}), encoding="utf-8"
        )

        class TinyMusicVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def decode(self, z, max_seq_len, temperature, generator):
                observed.append((self.weight.item(), generator.initial_seed()))
                return torch.zeros((z.shape[0], 1, 1)), None

        def write_midi(sequences, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"tiny test MIDI")
            return 1.0

        def render_wav(soundfont, midi, wav):
            wav.write_bytes(b"tiny test WAV")
            return 1

        monkeypatch.setattr(musicvae_runtime, "build_model", lambda spec: TinyMusicVAE())
        monkeypatch.setattr(musicvae_data, "melody_from_tensors",
                            lambda values: [SimpleNamespace(notes=[1]) for _ in values])
        monkeypatch.setattr(musicvae_data, "sequences_to_midi", write_midi)
        monkeypatch.setattr(musicvae, "render_wav", render_wav)
        generate = musicvae.generate_musicvae
    else:
        from arrietty.training import espnet_svs

        class TinySVS(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.svs = torch.nn.Module()
                self.svs.generator = torch.nn.Linear(1, 1, bias=False)
                self.svs.discriminator = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.svs.generator.weight.fill_(3.0)

        save_file({"weight": torch.tensor([[7.0]])}, str(adapter / espnet_svs.ADAPTER_FILE))
        monkeypatch.setattr(espnet_svs, "build_runtime", lambda config, device:
                            SimpleNamespace(model=TinySVS(), token_list=[], singers={"9": 9}))
        monkeypatch.setattr(espnet_svs, "parse_score", lambda *args, **kwargs:
                            {"seconds": 1.0, "score": [None, [1]], "phones": [1], "label": None})
        monkeypatch.setattr(espnet_svs, "score_arrays", lambda *args: {})

        def sing(runtime, *args):
            weight = runtime.model.svs.generator.weight.item()
            observed.append((weight, torch.initial_seed()))
            return np.full(32, weight / 16, dtype=np.float32)

        monkeypatch.setattr(espnet_svs, "sing", sing)
        generate = espnet_svs.generate_espnet_svs

    generated, events = [], []

    def execute(managed, variant):
        generated.append(variant)
        generate(variant, run_dir=managed.record.output_dir,
                 log_event=lambda *args: None, update_metrics=lambda *args: None)

    monkeypatch.setattr(runtime_execute, "_execute_single_generate", execute)
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda managed, **event: events.append(event))
    monkeypatch.setattr(adapter_baseline, "materialize_zero_adapter", _no_zero_adapter)
    monkeypatch.setattr(runtime_execute, "TemporaryDirectory", _no_zero_adapter)

    runtime_execute._execute_generate(managed, config)

    assert observed == [(3.0, 23), (3.0, 24), (7.0, 23), (7.0, 24)]
    assert [variant.eval.adapter_path for variant in generated] == [None, None, adapter, adapter]
    assert all(not variant.eval.compare_base and variant.eval.candidate_count == 1 for variant in generated)
    root = config.eval.audio_output / "comparison"
    assert [variant.eval.audio_output for variant in generated] == [
        root / "base/candidate-01", root / "base/candidate-02",
        root / "lora/candidate-01", root / "lora/candidate-02",
    ]
    assert all((variant.eval.audio_output / f"{backend}.wav").is_file() for variant in generated)
    comparison_events = [event for event in events if event["kind"] == "comparison"]
    assert [event["payload"]["variant"] for event in comparison_events] == ["base", "lora"]
    assert "Trained model" in comparison_events[1]["message"]
    assert [event["payload"]["seed"] for event in events if event["kind"] == "candidate"] == [23, 24, 23, 24]
    assert config.eval.compare_base and config.eval.adapter_path == adapter


@pytest.mark.parametrize("backend", ["tria", "ultimate_drums", "midigpt"])
@pytest.mark.parametrize("selection", ["section-only", "both"])
def test_section_adapter_comparison_uses_loader_precedence(tmp_path, monkeypatch, backend, selection):
    managed, config = _run(tmp_path, backend)
    section_adapter = tmp_path / "section-adapter"
    getattr(config, backend).adapter_path = section_adapter
    config.eval.adapter_path = None if selection == "section-only" else tmp_path / "eval-adapter"
    generated, events = [], []
    monkeypatch.setattr(runtime_execute, "_execute_single_generate", lambda managed, variant: generated.append(variant))
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda managed, **event: events.append(event))
    monkeypatch.setattr(adapter_baseline, "materialize_zero_adapter", _no_zero_adapter)

    runtime_execute._execute_generate(managed, config)

    assert len(generated) == 2
    assert [item.eval.adapter_path for item in generated] == [None, section_adapter]
    assert [getattr(item, backend).adapter_path for item in generated] == [None, section_adapter]
    assert [item.eval.seed for item in generated] == [23, 23]
    assert [event["payload"]["variant"] for event in events] == ["base", "lora"]
    assert getattr(config, backend).adapter_path == section_adapter


def test_audiox_empty_stack_compiles_and_dispatches_base_candidates(tmp_path, monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import ModuleType

    import torch
    from arrietty.training import audiox

    graph = _inference_template_graph(tmp_path, "audiox")
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = ""
    nodes["inference"]["params"]["compare_base"] = True
    nodes["generation-prompt"]["params"].update(seed=11, candidate_count=2)
    nodes["sampling"]["params"]["seed"] = 41
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.eval.adapter_path is None and config.eval.compare_base is False
    assert config.eval.seed == 11 and config.eval.candidate_count == 2 and config.audiox.seed == 41
    config.trainer.vendor_repo = tmp_path
    fixture_output = tmp_path / "run" / "samples" / "audiox"
    # This direct scalar dispatch uses an explicit legacy destination, not a journal.
    config.eval.output_policy = "legacy_explicit"
    config.eval.audio_output = fixture_output
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=tmp_path / "run", sample_dir=tmp_path / "run/samples"),
                              stop_event=Event())
    generated, events, sampler_seeds = [], [], []
    sampler = ModuleType("audiox.inference.generation")

    def sample(model, *, seed, **kwargs):
        sampler_seeds.append(seed)
        return torch.zeros((1, audiox.AUDIO_CHANNELS, 8))

    from arrietty.training import runtime_io

    def save(path, *args, **kwargs):
        target = Path(path)
        assert target.is_absolute() and target.resolve().is_relative_to(tmp_path.resolve())
        target.write_bytes(b"WAV")

    sampler.generate_diffusion_cond = sample
    monkeypatch.setitem(sys.modules, "audiox", ModuleType("audiox"))
    monkeypatch.setitem(sys.modules, "audiox.inference", ModuleType("audiox.inference"))
    monkeypatch.setitem(sys.modules, "audiox.inference.generation", sampler)
    monkeypatch.setattr(runtime_io, "save_audio_tensor", save)
    monkeypatch.setattr(audiox, "_assets", lambda config: None)
    monkeypatch.setattr(audiox, "_load_model", lambda config, assets: (torch.nn.Linear(1, 1), None, torch.device("cpu")))
    monkeypatch.setattr(audiox, "_target_names", lambda model: [])
    monkeypatch.setattr(audiox, "empty_conditioning", lambda *args, **kwargs: {})
    monkeypatch.setattr(audiox, "_upstream", lambda path: nullcontext())
    monkeypatch.setattr(audiox, "OUTPUT_SAMPLES", 8)

    def execute(managed, variant):
        generated.append(variant)
        audiox.generate_audiox(variant, run_dir=managed.record.output_dir,
                               log_event=lambda *args: None, update_metrics=lambda *args: None)

    monkeypatch.setattr(runtime_execute, "_execute_single_generate", execute)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda managed, **event: events.append(event))
    monkeypatch.setattr(runtime_execute, "_execute_comparison", _no_zero_adapter)

    runtime_execute._execute_generate(managed, config)

    assert [item.eval.seed for item in generated] == [41, 42]
    assert [item.audiox.seed for item in generated] == sampler_seeds == [41, 42]
    assert all(item.eval.adapter_path is None and not item.eval.compare_base for item in generated)
    assert [item.eval.audio_output for item in generated] == [
        fixture_output / "candidate-01", fixture_output / "candidate-02",
    ]
    assert all((item.eval.audio_output / "audiox.wav").read_bytes() == b"WAV" for item in generated)
    assert [event["kind"] for event in events] == ["candidate", "candidate"]
    assert [event["payload"]["seed"] for event in events] == [41, 42]

    config.eval.candidate_count = 1
    runtime_execute._execute_generate(managed, config)
    assert sampler_seeds == [41, 42, 41]
    assert generated[-1].audiox.seed == 41
    assert generated[-1].eval.audio_output == fixture_output
    assert (fixture_output / "audiox.wav").read_bytes() == b"WAV"


def test_direct_optional_base_suppresses_comparison_without_losing_candidates(tmp_path, monkeypatch):
    managed, config = _run(tmp_path, "audiox")
    config.eval.adapter_path = None
    config.eval.candidate_count = 2
    config.audiox.seed = 23
    generated, events = [], []
    monkeypatch.setattr(runtime_execute, "_execute_single_generate", lambda managed, variant: generated.append(variant))
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda managed, **event: events.append(event))
    monkeypatch.setattr(runtime_execute, "_execute_comparison", _no_zero_adapter)
    runtime_execute._execute_generate(managed, config)
    assert [item.eval.seed for item in generated] == [23, 24]
    assert all(item.eval.adapter_path is None and not item.eval.compare_base for item in generated)
    assert [item.eval.audio_output for item in generated] == [
        config.eval.audio_output / "candidate-01", config.eval.audio_output / "candidate-02"
    ]
    assert config.eval.compare_base is True


def test_full_state_comparison_honors_stop_before_trained_variant(tmp_path, monkeypatch):
    managed, config = _run(tmp_path, "musicvae")
    config.eval.adapter_path = tmp_path / "adapter"
    generated = []

    def execute(managed, variant):
        generated.append(variant)
        managed.stop_event.set()

    monkeypatch.setattr(runtime_execute, "_execute_single_generate", execute)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(adapter_baseline, "materialize_zero_adapter", _no_zero_adapter)
    runtime_execute._execute_generate(managed, config)
    assert len(generated) == 1 and generated[0].eval.adapter_path is None


@pytest.mark.parametrize("backend,handler", [
    ("ezaudio", "_execute_ezaudio_comparison"),
    ("folkrnn", "_execute_folkrnn_comparison"),
    ("deepafx_st", "_execute_deepafx_st_comparison"),
    ("rift_svc", "_execute_rift_svc_comparison"),
])
def test_existing_special_comparison_handlers_remain_selected(tmp_path, monkeypatch, backend, handler):
    managed, config = _run(tmp_path, backend)
    config.eval.adapter_path = tmp_path / "adapter"
    journal = object()
    called = []

    def selected_handler(handler_managed, handler_config, *, journal):
        called.append((handler_managed, handler_config, journal))

    monkeypatch.setattr(runtime_execute, handler, selected_handler)
    monkeypatch.setattr(runtime_execute, "_execute_comparison", _no_zero_adapter)
    runtime_execute._execute_generate(managed, config, journal=journal)
    assert len(called) == 1
    assert called[0][0] is managed
    assert called[0][1] is config
    assert called[0][2] is journal


def test_midigpt_empty_stack_keeps_section_adapter_comparison(tmp_path):
    graph = _inference_template_graph(tmp_path, "midigpt")
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = ""
    nodes["prompt"]["params"]["adapter_path"] = str(tmp_path / "section-adapter")
    nodes["inference"]["params"]["compare_base"] = True
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.eval.adapter_path is None
    assert config.midigpt.adapter_path == tmp_path / "section-adapter"
    assert config.eval.compare_base is True


def test_required_comparison_still_materializes_zero_adapter(tmp_path, monkeypatch):
    managed, config = _run(tmp_path, "musecontrollite")
    config.eval.adapter_path = tmp_path / "adapter"
    baseline = tmp_path / "zero-adapter"
    materialized, generated = [], []
    monkeypatch.setattr(adapter_baseline, "materialize_zero_adapter",
                        lambda source, destination: materialized.append((source, destination)) or baseline)
    monkeypatch.setattr(runtime_execute, "_execute_single_generate", lambda managed, variant: generated.append(variant))
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    runtime_execute._execute_generate(managed, config)
    assert [item.eval.adapter_path for item in generated] == [baseline, config.eval.adapter_path]
    assert len(materialized) == 1 and materialized[0][0] == config.eval.adapter_path


@pytest.mark.parametrize("backend", ["musecontrollite", "yue2"])
def test_required_and_branch_specific_comparisons_still_reject_missing_adapter(tmp_path, backend):
    managed, config = _run(tmp_path, backend)
    config.eval.adapter_path = None
    with pytest.raises(ConfigError, match="requires a selected adapter"):
        runtime_execute._execute_generate(managed, config)


def test_required_backend_empty_checkpoint_stack_is_rejected(tmp_path):
    graph = _inference_template_graph(tmp_path, "musecontrollite")
    with pytest.raises(ConfigError, match="Checkpoint Stack has no selected checkpoint"):
        compile_graph_spec(graph, project_root=tmp_path)
