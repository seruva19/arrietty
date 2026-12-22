import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from arrietty.artifact_contracts import AudioRef, VideoRef, parse_reference
from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.config import ConfigError, RunConfig, load_run_config
from arrietty.config_audio_midi import FOLEY_SVC_VARIANTS, VIDEO_INPUT
from arrietty.graph_catalog import _node_type_catalog
from arrietty.graph_compile import compile_graph_spec
from arrietty.tangoflux_assets import CHECKPOINT, VAE, missing_tangoflux_checkpoints
from arrietty.training import foley_svc, tangoflux
from arrietty.training.audio_midi import PRESET_FILE
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {key: values[0] for key, values in FOLEY_SVC_VARIANTS.items()}


def _graph(backend, mode="inference", suffix=""):
    return json.loads((ROOT / "configs" / backend / f"workflow-{mode}{suffix}.json").read_text(encoding="utf-8"))


@pytest.fixture
def wav(tmp_path):
    source = tmp_path / "source.wav"
    time = np.arange(8000) / 16000
    wave = 0.3 * np.sin(2 * np.pi * 440 * time)
    sf.write(source, wave, 16000)
    sf.write(tmp_path / "target.wav", wave * 0.25, 16000)
    return source


@pytest.fixture
def video(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "FFmpeg is required for the Foley CPU fixture."
    output = tmp_path / "clip.mp4"
    subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=0.5:size=64x64:rate=12",
         "-an", "-threads", "1", "-c:v", "mpeg4", str(output)],
        check=True, capture_output=True, timeout=30,
    )
    return output


@pytest.mark.parametrize("backend", [*VARIANTS, "tangoflux", "tangoflux-base"])
@pytest.mark.parametrize("mode", ["training", "inference", "inference-review"])
def test_saved_workflows_compile(backend, mode):
    suffix = "-" + backend if backend == "tangoflux-base" else ""
    name = "tangoflux" if suffix else backend
    variant = VARIANTS.get(backend, backend)
    graph = _graph(name, mode, suffix)
    nodes = {node["id"]: node for node in graph["nodes"]}
    if mode == "inference-review":
        assert nodes["inference"]["params"]["compare_base"] is True
        nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = "output/test/final_adapter"
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert (config.trainer.backend, config.trainer.model_variant) == (name, variant)
    assert config.run_mode == ("train" if mode == "training" else "generate")
    assert not config.trainer.auto_download_checkpoints
    if mode == "inference-review":
        assert config.eval.compare_base is True
    variant_path = ROOT / "configs" / name / f"variant-{variant}.yaml"
    yaml_path = variant_path if variant_path.is_file() else ROOT / "configs" / name / "example.yaml"
    assert load_run_config(yaml_path).trainer.model_variant == variant


@pytest.mark.parametrize("backend", VARIANTS)
def test_cpu_fit_reload_and_generate(backend, wav, request, tmp_path):
    is_foley = backend in VIDEO_INPUT
    source = request.getfixturevalue("video") if is_foley else wav
    column = "video_path" if is_foley else "source_audio_path"
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(f"{column},audio_path,caption\n{source.name},target.wav,Footsteps\n", encoding="utf-8")
    payload = {
        "project_name": backend,
        "output_dir": str(tmp_path),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": backend, "model_variant": VARIANTS[backend],
                    "checkpoints_dir": str(tmp_path), "device": "cpu", "learning_rate": 0.02, "epochs": 4},
        "lora": {"rank": 4, "alpha": 4},
        "audio_midi": {"source_video" if is_foley else "source_audio": str(source), "prompt": "Footsteps"},
    }
    losses = []
    hooks = {"run_dir": tmp_path, "log_event": lambda *_: None,
             "update_metrics": lambda _, __, values: losses.append(values["loss"]) if "loss" in values else None}
    foley_svc.train_foley_svc(RunConfig.from_dict(payload, base_dir=tmp_path), **hooks)
    assert len(losses) == 4 and losses[-1] < losses[0]
    adapter = tmp_path / "final_adapter" / PRESET_FILE

    def generate(selected):
        mapped = {**payload, "run_mode": "generate", "eval": {"adapter_path": selected}}
        foley_svc.generate_foley_svc(RunConfig.from_dict(mapped, base_dir=tmp_path), **hooks)
        path = tmp_path / "samples" / f"{backend}.wav"
        ref = AudioRef.from_wav(path, artifact_id="render", provenance=None)
        assert ref.sample_rate_hz == (44100 if is_foley else 16000)
        return path.read_bytes()

    base = generate(None)
    fitted = generate(str(adapter.parent))
    assert fitted != base
    assert generate(str(adapter)) == fitted


def test_video_ref_contract(video, wav):
    ref = VideoRef(path=str(video), width=64, height=64, frame_rate_hz=12)
    assert parse_reference(ref.to_json()) == ref
    assert ref.validate().valid
    assert not VideoRef(path=str(video), width=-1).validate().valid
    assert not ref.compatible_with(VideoRef(path=str(video), width=128)).compatible
    assert not ref.compatible_with(AudioRef(path=str(wav), sample_rate_hz=16000, channels=1)).compatible
    source = next(node for node in _node_type_catalog(ROOT) if node["type"] == "video_source")
    assert source["setup"]["fields"] == ["path"]
    assert source["outputs"][0]["kind"] == "video"


@pytest.mark.parametrize(("producer", "consumer", "port"), [("mmaudio", "apollo", "audio"),
                                                         ("demucs", "so_vits_svc", "vocals")])
def test_managed_wav_chain(producer, consumer, port, wav, request, tmp_path):
    graph = {"name": "WAV chain", "nodes": [], "edges": []}
    for backend in (producer, consumer):
        stage = _graph(backend)
        graph["version"] = stage["version"]
        for node in stage["nodes"]:
            if backend == "demucs" and node["id"] == "condition":
                node["params"]["source_audio"] = str(wav)
            graph["nodes"].append({**node, "id": f"{backend}-{node['id']}"})
        graph["edges"].extend({
            **edge, "source": f"{backend}-{edge['source']}", "target": f"{backend}-{edge['target']}",
        } for edge in stage["edges"])
    if producer == "mmaudio":
        video = request.getfixturevalue("video")
        graph["nodes"].append({"id": "clip", "type": "video_source", "params": {"path": str(video)}})
        graph["edges"].append({"source": "clip", "source_port": "video",
                               "target": "mmaudio-inference", "target_port": "video"})
    graph["edges"].append({"source": f"{producer}-inference", "source_port": port,
                           "target": f"{consumer}-inference", "target_port": "audio"})
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    assert len(compiled.execution) == 2
    if producer == "mmaudio":
        assert compiled.execution[0].children[0].config.audio_midi.source_video == video
    config_path, graph_path = tmp_path / "chain.yaml", tmp_path / "chain.json"
    config_path.write_text(compiled.yaml_text, encoding="utf-8")
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config_path, graph_path=graph_path)
    result = manager.wait_for_run(record.run_id)
    assert result["status"] == "completed", result.get("error")
    receipt = json.loads((record.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    assert receipt["stages"][1]["input"]["kind"] == "audio"
    if producer == "mmaudio":
        assert parse_reference(receipt["stages"][0]["input"]).path == str(video)
    assert len(receipt["outputs"]) == 1
    output = record.output_dir / next(iter(receipt["outputs"]))
    data, rate = sf.read(output)
    assert np.max(np.abs(data)) > 0.01
    assert rate == (44100 if producer == "mmaudio" else 16000)
    if consumer == "so_vits_svc":
        stem = Path(receipt["stages"][1]["input"]["path"])
        assert output.read_bytes() != stem.read_bytes()


def test_video_input_rejects_empty_and_conflicting_paths():
    graph = _graph("mmaudio")
    source = {"id": "clip", "type": "video_source", "params": {"path": ""}}
    graph["nodes"].append(source)
    graph["edges"].append({"source": "clip", "source_port": "video", "target": "inference", "target_port": "video"})
    with pytest.raises(ConfigError, match="provide a local video path"):
        compile_graph_spec(graph, project_root=ROOT)
    source["params"]["path"] = "clip.mp4"
    next(node for node in graph["nodes"] if node["id"] == "condition")["params"]["source_video"] = "other.mp4"
    with pytest.raises(ConfigError, match="clear the explicit source video"):
        compile_graph_spec(graph, project_root=ROOT)


def test_saved_foley_training_and_review(video, wav, tmp_path):
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(f"id,video_path,audio_path\n1,{video.name},{wav.name}\n", encoding="utf-8")
    manager = TrainerManager(tmp_path)

    def run(graph):
        compiled = compile_graph_spec(graph, project_root=tmp_path)
        record = manager.start_run(compiled.config)
        result = manager.wait_for_run(record.run_id)
        assert result["status"] == "completed", result.get("error")
        return record.output_dir

    training = _graph("mmaudio", "training")
    nodes = {node["id"]: node for node in training["nodes"]}
    nodes["dataset-source"]["params"]["manifest_csv"] = str(manifest)
    adapter = run(training) / "final_adapter"
    assert (adapter / PRESET_FILE).is_file()
    review = _graph("mmaudio", "inference-review")
    nodes = {node["id"]: node for node in review["nodes"]}
    nodes["condition"]["params"]["source_video"] = str(video)
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = str(adapter)
    output = run(review)
    wavs = list(output.rglob("*.wav"))
    assert len(wavs) == 2
    assert wavs[0].read_bytes() != wavs[1].read_bytes()


def test_native_runner_hook(wav, tmp_path):
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import argparse, shutil\n"
        "parser = argparse.ArgumentParser()\n"
        "for key in ('backend', 'variant', 'checkpoint', 'input', 'prompt', 'seed', 'device', 'output'):\n"
        "    parser.add_argument('--' + key, required=True)\n"
        "args = parser.parse_args()\n"
        "assert (args.backend, args.variant, args.device) == ('so_vits_svc', 'so_vits_svc_4_1', 'cpu')\n"
        "shutil.copyfile(args.input, args.output)\n",
        encoding="utf-8",
    )
    payload = {
        "project_name": "native-hook", "output_dir": str(tmp_path), "run_mode": "generate",
        "trainer": {"backend": "so_vits_svc", "model_variant": "so_vits_svc_4_1", "device": "cpu",
                    "checkpoints_dir": str(tmp_path)},
        "audio_midi": {"engine": "native", "source_audio": str(wav), "native_runner": str(runner),
                       "native_checkpoint": str(tmp_path)},
    }
    config = RunConfig.from_dict(payload, base_dir=tmp_path)
    foley_svc.generate_foley_svc(config, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)
    assert (tmp_path / "samples" / "so_vits_svc.wav").read_bytes() == wav.read_bytes()


def test_license_flags():
    for backend in (*VARIANTS, "tangoflux"):
        assert BACKEND_LICENSES[backend].status in {"standard", "conditional", "non_commercial"}
    for backend in ("mmaudio", "thinksound", "hunyuanvideo_foley", "so_vits_svc", "tangoflux"):
        assert BACKEND_LICENSES[backend].status == "conditional"
    for backend in ("mmaudio", "thinksound", "tangoflux"):
        assert BACKEND_LICENSES[backend].non_commercial


def test_tangoflux_offline_preflight(tmp_path):
    variant = tmp_path / "tangoflux"
    variant.mkdir()
    for name in (CHECKPOINT, VAE, "PROVENANCE.json"):
        (variant / name).write_bytes(b"partial")
    encoder = tmp_path / "flan-t5-large"
    encoder.mkdir()
    (encoder / "config.json").write_text("{}", encoding="utf-8")
    assert missing_tangoflux_checkpoints(tmp_path, "tangoflux") == [
        f"tangoflux/{CHECKPOINT}", f"tangoflux/{VAE}", "flan-t5-large/spiece.model or tokenizer.json",
        "flan-t5-large/model.safetensors or complete sharded weights",
    ]


def test_tangoflux_cpu_lora_lifecycle(monkeypatch, wav, tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    class TinyLoRA(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.down = torch.nn.Parameter(torch.full((2, 1), 0.1))
            self.up = torch.nn.Parameter(torch.zeros(1, 2))

        def forward(self, inputs):
            return self.base(inputs) + (inputs @ self.down) @ self.up

        def save_pretrained(self, directory):
            path = Path(directory)
            path.mkdir()
            (path / "adapter_config.json").write_text("{}", encoding="utf-8")
            save_file({"down": self.down, "up": self.up}, str(path / "adapter_model.safetensors"))

        @classmethod
        def from_pretrained(cls, base, directory):
            adapter = cls(base)
            tensors = load_file(str(Path(directory) / "adapter_model.safetensors"))
            with torch.no_grad():
                adapter.down.copy_(tensors["down"])
                adapter.up.copy_(tensors["up"])
            return adapter

    # Exercise TangoFlux's training and reload paths with a tiny local model
    # and a PEFT-shaped LoRA double, independent of upstream model libraries.
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        LoraConfig=SimpleNamespace, get_peft_model=lambda base, _: TinyLoRA(base), PeftModel=TinyLoRA,
    ))

    class TinyFlow(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
            self.transformer[0].weight.data.copy_(torch.eye(2) * 0.1)

        def forward(self, latents, captions, *, duration, sft):
            return (self.transformer(latents).square().mean(), None, None, None)

        def inference_flow(self, prompt, **kwargs):
            return self.transformer(torch.ones(1, 441, 2))

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"id,audio_path,caption\n1,{wav.name},A tone\n", encoding="utf-8")
    monkeypatch.setattr(tangoflux, "build_model", lambda _: TinyFlow())
    monkeypatch.setattr(tangoflux, "load_weights", lambda *_: {"tensors": 1})
    monkeypatch.setattr(tangoflux, "load_vae", lambda *_: SimpleNamespace(decode=lambda x: SimpleNamespace(sample=x)))
    monkeypatch.setattr(tangoflux, "encode_corpus", lambda *_: [
        {"latents": torch.ones(8, 2), "duration": 1.0, "caption": "A tone"},
    ])
    payload = {
        "project_name": "tangoflux-test",
        "output_dir": str(tmp_path),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": "tangoflux", "model_variant": "tangoflux", "device": "cpu", "precision": "fp32",
                    "checkpoints_dir": str(tmp_path), "epochs": 2, "learning_rate": 0.02,
                    "gradient_checkpointing": False},
        "lora": {"rank": 2, "alpha": 2, "target_modules": ["0"]},
    }
    hooks = {"run_dir": tmp_path, "log_event": lambda *_: None, "update_metrics": lambda *_: None}
    tangoflux.train_tangoflux_lora(RunConfig.from_dict(payload, base_dir=tmp_path), **hooks)

    def generate(adapter):
        config = RunConfig.from_dict({**payload, "run_mode": "generate", "eval": {"adapter_path": adapter}},
                                     base_dir=tmp_path)
        tangoflux.generate_tangoflux(config, **hooks)
        return (tmp_path / "tangoflux.wav").read_bytes()

    base = generate(None)
    fitted = generate(str(tmp_path / "final_adapter"))
    assert fitted != base
    assert generate(str(tmp_path / "final_adapter")) == fitted
