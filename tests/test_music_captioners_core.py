import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from arrietty.artifact_contracts import AnnotationRef, AudioRef, parse_reference
from arrietty.config import ConfigError, RunConfig, load_run_config
from arrietty.config_music_captioning import CLASSIC_CAPTIONERS, MODELS, SPECIALIZED_CAPTIONERS, MusicCaptioningConfig
from arrietty.graph_catalog import _node_type_map, _setup_descriptor
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_storage import load_graph_workflow, save_graph_workflow
from arrietty.music_captioning import audio_windows
from arrietty.training import music_captioning_native
from arrietty.training.music_captioning import (
    CPU_ADAPTER,
    generate_music_captioning,
    read_cpu_adapter,
    train_music_captioning,
)
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [(backend, variant) for backend, models in MODELS.items() if backend not in CLASSIC_CAPTIONERS | SPECIALIZED_CAPTIONERS
         for variant in models]
COLUMNS = (
    "id", "audio_path", "caption", "short_caption", "genre", "mood", "instruments",
    "bpm", "key", "vocals", "lyrics", "structure_json", "model_id",
)


def _graph(backend, mode="inference", variant=None):
    suffix = f"-{variant.replace('_', '-')}" if variant and variant != next(iter(MODELS[backend])) else ""
    return json.loads((ROOT / "configs" / backend / f"workflow-{mode}{suffix}.json").read_text(encoding="utf-8"))


def _nodes(graph):
    return {node["id"]: node for node in graph["nodes"]}


def _tone(path, *, seconds=1, frequency=220, level=0.25):
    rate = 8000
    time = np.arange(round(seconds * rate)) / rate
    sf.write(path, level * np.sin(2 * np.pi * frequency * time), rate)
    return path


def _manifest(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == COLUMNS
        return list(reader)


def _hooks(path, losses=None):
    def metrics(_step, _total, values):
        if losses is not None and "loss" in values:
            losses.append(values["loss"])

    return {"run_dir": path, "log_event": lambda *_: None, "update_metrics": metrics}


def _config(root, backend="acestep_captioner", variant="acestep_captioner_11b", *, source=None, output=None,
            adapter=None, training_csv=None, **settings):
    return RunConfig.from_dict({
        "project_name": backend, "output_dir": str(root), "run_mode": "train" if training_csv else "generate",
        "dataset": {"manifest_csv": str(training_csv) if training_csv else None},
        "trainer": {"backend": backend, "model_variant": variant, "device": "cpu", "precision": "fp32",
                    "epochs": 5, "learning_rate": 0.02, "checkpoints_dir": str(root / "checkpoints")},
        "lora": {"rank": 4, "alpha": 4},
        "eval": {"adapter_path": str(adapter) if adapter else None, "audio_output": str(output) if output else None},
        "music_captioning": {"source_audio": str(source) if source else None, **settings},
    }, base_dir=root)


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
@pytest.mark.parametrize("mode", ["training", "inference", "inference-review"])
def test_saved_workflow_setup_graph_round_trip(backend, variant, mode, tmp_path):
    graph = _graph(backend, mode, variant)
    nodes = _nodes(graph)
    if mode != "training":
        nodes["condition"]["params"]["source_audio"] = str(_tone(tmp_path / "source.wav"))
    if mode == "inference-review":
        assert nodes["inference"]["params"]["compare_base"] is True
        nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    baseline = compile_graph_spec(graph, ROOT).config
    assert (baseline.trainer.backend, baseline.trainer.model_variant) == (backend, variant)
    assert baseline.run_mode == ("train" if mode == "training" else "generate")
    assert baseline.eval.compare_base is (mode == "inference-review")

    condition = nodes["condition"]
    definition = _node_type_map(ROOT)[condition["type"]]
    fields = {field["key"]: field for field in definition["fields"]}
    assert fields["precision"]["options"] == ["bf16", "fp16", "int8", "nf4_4bit"]
    edits = {"precision": "int8", "window_sec": 12.0, "hop_sec": 8.0, "full_song_mode": False}
    assert edits.keys() <= set(_setup_descriptor(definition)["fields"])
    condition["params"].update(edits)
    saved = save_graph_workflow(graph, name=graph["name"], project_root=tmp_path)
    loaded = load_graph_workflow(saved.slug, tmp_path).graph
    assert loaded["edges"] == graph["edges"]
    assert _nodes(loaded)["condition"]["params"] == condition["params"]
    compiled = compile_graph_spec(loaded, ROOT)
    assert compiled.yaml_text == compile_graph_spec(graph, ROOT).yaml_text
    assert {key: getattr(compiled.config.music_captioning, key) for key in edits} == edits


def test_caption_batch_folder_and_single_file(tmp_path):
    folder = tmp_path / "audio"
    folder.mkdir()
    second = _tone(folder / "b.wav", frequency=440)
    first = _tone(folder / "a.wav")
    (folder / "readme.txt").write_text("skip", encoding="utf-8")
    for source, expected in ((folder, [first, second]), (second, [second])):
        output = tmp_path / ("batch" if source == folder else "single")
        config = _config(tmp_path, source=source, output=output)
        generate_music_captioning(config, **_hooks(tmp_path))
        rows = _manifest(output / "manifest.csv")
        assert [Path(row["audio_path"]) for row in rows] == expected
        assert len(list(output.glob("*.caption.json"))) == len(expected)
        for row in rows:
            sidecar = json.loads((output / f"{row['id']}.caption.json").read_text(encoding="utf-8"))
            assert row["model_id"] == MODELS["acestep_captioner"]["acestep_captioner_11b"]
            assert row["caption"] == sidecar["annotation"]["caption"] == sidecar["windows"][0]["raw"]["caption"]
            assert json.loads(row["structure_json"]) == []


@pytest.mark.parametrize("precision", ["bf16", "fp16", "int8", "nf4_4bit"])
def test_windowed_and_native_full_song_annotations(tmp_path, monkeypatch, precision):
    source = _tone(tmp_path / "long.wav", seconds=37.5)
    spans = []

    def annotate(self, path, window):
        assert self.precision == precision
        samples = music_captioning_native._waveform(path, window, 8000)
        assert len(samples) == window.end - window.start
        spans.append(tuple(window.times.values()))
        return {"caption": "A test recording", "lyrics": "la", "genre": "folk",
                "sections": [{"label": "verse", "start_sec": 0}]}

    def init(self, config):
        self.precision = config.music_captioning.precision

    monkeypatch.setattr(music_captioning_native, "NativeCaptioner", type(
        "FixtureNativeCaptioner", (), {"__init__": init, "annotate": annotate},
    ))
    for full_song, expected in ((False, [(0, 15), (10, 25), (20, 35), (30, 37.5)]), (True, [(0, 37.5)])):
        spans.clear()
        output = tmp_path / str(full_song)
        config = _config(tmp_path, source=source, output=output, engine="native", precision=precision,
                         window_sec=15, hop_sec=10, full_song_mode=full_song)
        assert [tuple(window.times.values()) for window in audio_windows(source, config.music_captioning)] == expected
        generate_music_captioning(config, **_hooks(tmp_path))
        assert spans == expected
        row, = _manifest(output / "manifest.csv")
        assert (row["caption"], row["lyrics"], row["genre"]) == ("A test recording", "la", "folk")
        structure = json.loads(row["structure_json"])
        assert [(part["start_sec"], part["end_sec"]) for part in structure] == expected
        sidecar = json.loads((output / f"{row['id']}.caption.json").read_text(encoding="utf-8"))
        assert (sidecar["engine"], sidecar["precision"]) == ("native", precision)
        assert len(sidecar["windows"]) == len(expected)


@pytest.mark.parametrize("settings", [
    {"precision": "fp32"},
    {"window_sec": 0},
    {"window_sec": float("inf")},
    {"hop_sec": 31},
    {"full_song_mode": "false"},
])
def test_invalid_captioning_settings(tmp_path, settings):
    with pytest.raises(ConfigError):
        MusicCaptioningConfig.from_dict(settings, base_dir=tmp_path)


def _fit(root, backend, variant):
    audio = _tone(root / "tone.wav")
    csv_path = root / "train.csv"
    csv_path.write_text("audio_path,caption,lyrics\ntone.wav,Learned folk caption,[verse] la\n", encoding="utf-8")
    losses = []
    train_music_captioning(_config(root, backend, variant, training_csv=csv_path), **_hooks(root, losses))
    assert len(losses) == 5 and losses[-1] < losses[0]
    return audio, root / "final_adapter" / CPU_ADAPTER


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_cpu_lora_fit_save_reload_and_caption(tmp_path, backend, variant):
    source, adapter = _fit(tmp_path, backend, variant)
    weights, labels = read_cpu_adapter(adapter, identity={"backend": backend, "variant": variant})
    assert weights.shape == (1, 6)
    assert np.any(weights)
    assert labels == [{"caption": "Learned folk caption", "lyrics": "[verse] la"}]
    with pytest.raises(ConfigError, match="adapter model mismatch"):
        read_cpu_adapter(adapter, identity={"variant": "different"})

    outputs = []
    for index, path in enumerate((None, adapter.parent, adapter)):
        output = tmp_path / f"output-{index}"
        config = _config(tmp_path, backend, variant, source=source, output=output, adapter=path)
        generate_music_captioning(config, **_hooks(tmp_path))
        row, = _manifest(output / "manifest.csv")
        assert row["model_id"] == MODELS[backend][variant]
        outputs.append(row)
    base, fitted, reloaded = outputs
    assert base["caption"] != fitted["caption"]
    assert (fitted["caption"], fitted["lyrics"]) == (labels[0]["caption"], labels[0]["lyrics"])
    assert reloaded == fitted


@pytest.mark.parametrize("backend", [backend for backend in MODELS if backend not in SPECIALIZED_CAPTIONERS])
def test_managed_audio_caption_and_prompt_manifest_chain(tmp_path, backend):
    _, adapter = _fit(tmp_path, backend, next(iter(MODELS[backend])))
    producer, captioner, downstream = _graph("melodyflow"), _graph(backend), _graph("melodyflow")
    _nodes(captioner)["condition"]["params"]["source_audio"] = ""
    _nodes(captioner)["dataset-source"]["params"]["manifest_csv"] = ""
    graph = {"name": "Managed music caption chain", "version": captioner["version"], "nodes": [], "edges": []}
    for prefix, stage in (("producer", producer), ("captioner", captioner), ("downstream", downstream)):
        stack = _nodes(stage)["checkpoint-stack"]["params"]
        stack["selected_checkpoint_path"] = str(adapter.parent) if prefix == "captioner" else ""
        graph["nodes"].extend({**node, "id": f"{prefix}-{node['id']}"} for node in stage["nodes"])
        graph["edges"].extend({**edge, "source": f"{prefix}-{edge['source']}", "target": f"{prefix}-{edge['target']}"}
                              for edge in stage["edges"])
    graph["edges"].extend([
        {"source": "producer-inference", "source_port": "audio", "target": "captioner-inference", "target_port": "audio"},
        {"source": "captioner-inference", "source_port": "annotation",
         "target": "downstream-inference", "target_port": "annotation"},
    ])
    compiled = compile_graph_spec(graph, tmp_path)
    config_path, graph_path = tmp_path / "chain.yaml", tmp_path / "chain.json"
    config_path.write_text(compiled.yaml_text, encoding="utf-8")
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config_path, graph_path=graph_path)
    status = manager.wait_for_run(record.run_id)
    assert status["status"] == "completed", status.get("error")
    lineage = json.loads((record.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    before, annotated, after = lineage["stages"]
    assert isinstance(parse_reference(before["output"]), AudioRef)
    assert annotated["input"] == before["output"]
    annotation = parse_reference(annotated["output"])
    assert isinstance(annotation, AnnotationRef)
    assert after["input"] == annotated["output"]
    row, = _manifest(Path(annotation.path))
    assert row["audio_path"] == before["output"]["path"]
    assert (annotation.prompt, annotation.lyrics, annotation.row_count) == ("Learned folk caption", "[verse] la", 1)
    downstream_config, = (tmp_path / "output").glob(f"*/{after['child_run_id']}/config.resolved.yaml")
    config = load_run_config(downstream_config)
    assert config.dataset.manifest_csv == Path(annotation.path)
    assert (config.audio_midi.prompt, config.audio_midi.lyrics) == (annotation.prompt, annotation.lyrics)
    output, = lineage["outputs"]
    assert sf.info(record.output_dir / output).frames > 0


@pytest.mark.parametrize("precision", ["bf16", "nf4_4bit"])
def test_native_peft_adapter_training_and_reload_with_small_local_model(tmp_path, monkeypatch, precision):
    from types import SimpleNamespace

    import torch

    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from peft.tuners.lora import awq
    from safetensors.torch import load_file
    from transformers import Qwen2Config, Qwen2ForCausalLM, WhisperFeatureExtractor

    source = _tone(tmp_path / "long.wav", seconds=31)
    checkpoint = tmp_path / "native"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    calls = []

    class LocalProcessor:
        feature_extractor = WhisperFeatureExtractor()
        tokenizer = SimpleNamespace(
            eos_token_id=2, encode=lambda *_args, **_kwargs: [4, 5],
            decode=lambda tokens, **_kwargs: f"Local caption ({len(tokens)} tokens)",
        )

        @classmethod
        def from_pretrained(cls, path, *, local_files_only):
            assert path == checkpoint and local_files_only
            return cls()

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            assert messages[0]["content"][-1] == {"type": "audio"}
            return "caption"

        def __call__(self, *, text, audio, return_tensors, audio_kwargs):
            samples, = audio
            assert text == "caption" and return_tensors == "pt"
            assert audio_kwargs["max_length"] == len(samples) == 31 * 16000
            inputs = self.feature_extractor(
                audio, sampling_rate=16000, return_attention_mask=True, return_tensors="pt", **audio_kwargs,
            )
            assert inputs.attention_mask.sum().item() == 3100
            return {"input_ids": torch.tensor([[1, 3, 5]])}

    class LocalModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert path == checkpoint and kwargs["local_files_only"]
            if precision == "nf4_4bit":
                quantization = kwargs["quantization_config"]
                assert quantization.load_in_4bit and quantization.bnb_4bit_quant_type == "nf4"
                assert quantization.bnb_4bit_use_double_quant
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                return Qwen2ForCausalLM(Qwen2Config(
                    vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=1, pad_token_id=0,
                    bos_token_id=1, eos_token_id=2,
                )).to(kwargs["torch_dtype"])

    prepare = peft.prepare_model_for_kbit_training

    def prepare_fixture(model, **kwargs):
        calls.append("prepare")
        return prepare(model, **kwargs)

    monkeypatch.setattr(transformers, "Qwen2_5OmniProcessor", LocalProcessor)
    monkeypatch.setattr(transformers, "Qwen2_5OmniThinkerForConditionalGeneration", LocalModel)
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", SimpleNamespace)
    monkeypatch.setattr(peft, "prepare_model_for_kbit_training", prepare_fixture)
    monkeypatch.setattr(awq, "is_auto_awq_available", lambda: False)
    config = _config(tmp_path, source=source, engine="native", precision=precision,
                     native_checkpoint=str(checkpoint))
    if precision == "nf4_4bit":
        # The local fixture supplies a floating-point CPU model to exercise PEFT without a CUDA kernel.
        config.trainer.device = "cuda"
    config.trainer.epochs = 1
    adapter = tmp_path / "native-adapter"
    losses = []
    music_captioning_native.train_native(
        config, [(source, {"caption": "Synthetic music"})], adapter, _hooks(tmp_path, losses)["update_metrics"],
    )
    assert np.isfinite(losses).all() and len(losses) == 1
    assert calls == (["prepare"] if precision == "nf4_4bit" else [])
    trained = load_file(adapter / "adapter_model.safetensors")
    assert any("lora_B" in key and tensor.count_nonzero() for key, tensor in trained.items())
    config.eval.adapter_path = adapter
    reloaded = music_captioning_native.NativeCaptioner(config)
    assert isinstance(reloaded.model, peft.PeftModel)
    assert all(torch.equal(value, peft.get_peft_model_state_dict(reloaded.model)[key])
               for key, value in trained.items())
    reloaded.max_tokens = 2
    window, = audio_windows(source, config.music_captioning)
    assert reloaded.annotate(source, window).startswith("Local caption")


def test_caption_manifest_link_supplies_input_to_a_second_captioner(tmp_path):
    source = _tone(tmp_path / "tone.wav")
    first = _graph("acestep_captioner")
    second = _graph("moss_music")
    _nodes(first)["condition"]["params"]["source_audio"] = str(source)
    graph = {"name": "Managed annotation inputs", "version": first["version"], "nodes": [], "edges": []}
    for prefix, stage in (("first", first), ("second", second)):
        _nodes(stage)["checkpoint-stack"]["params"]["selected_checkpoint_path"] = ""
        graph["nodes"].extend({**node, "id": f"{prefix}-{node['id']}"} for node in stage["nodes"])
        graph["edges"].extend({**edge, "source": f"{prefix}-{edge['source']}", "target": f"{prefix}-{edge['target']}"}
                              for edge in stage["edges"])
    link = {"source": "first-inference", "source_port": "annotation",
            "target": "second-inference", "target_port": "annotation"}
    graph["edges"].append(link)
    _, downstream = compile_graph_spec(graph, tmp_path).execution
    assert downstream.input_link.to_dict() == link
    receiver, = downstream.children
    assert receiver.config.dataset.manifest_csv is None
    assert receiver.config.music_captioning.source_audio is None
