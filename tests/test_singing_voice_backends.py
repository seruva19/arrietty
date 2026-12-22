import json
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from arrietty.artifact_contracts import AudioRef, MidiRef, parse_reference
from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.backend_model_cards import backend_model_card
from arrietty.config import ConfigError, RunConfig, load_run_config
from arrietty.config_audio_midi import SOULX_SVC, VOCAL_VARIANTS
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import vocal_native
from arrietty.training.audio_midi import PRESET_FILE, read_preset
from arrietty.training.runtime import TrainerManager
from arrietty.training.vocal import generate_vocal, train_vocal
from arrietty.training.yingmusic_singer import generate_yingmusic_singer, train_yingmusic_singer

ROOT = Path(__file__).resolve().parents[1]
YING = "yingmusic_singer"
VARIANTS = {**VOCAL_VARIANTS, YING: ("yingmusic-singer-plus",)}
PAIRS = [(backend, variant) for backend, variants in VARIANTS.items() for variant in variants]


def _graph(backend, mode="inference", variant=None):
    suffix = "-" + variant.replace("_", "-") if variant and variant != VARIANTS[backend][0] else ""
    path = ROOT / "configs" / backend / f"workflow-{mode}{suffix}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _nodes(graph):
    return {node["id"]: node["params"] for node in graph["nodes"]}


@pytest.fixture
def vocal_inputs(tmp_path):
    time = np.arange(33075) / 16000
    data = 0.25 * np.sin(2 * np.pi * 440 * time)
    source, target = tmp_path / "source.wav", tmp_path / "target.wav"
    sf.write(source, data, 16000)
    sf.write(target, data * 0.4, 16000)
    midi = mido.MidiFile()
    track = midi.add_track()
    track.append(mido.Message("note_on", note=69))
    track.append(mido.Message("note_off", note=69, time=960))
    path = tmp_path / "score.mid"
    midi.save(path)
    return source, target, path


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
@pytest.mark.parametrize("mode", ["training", "inference", "inference-review"])
def test_saved_vocal_workflows_compile(backend, variant, mode, vocal_inputs, tmp_path):
    graph = _graph(backend, mode, variant)
    nodes = _nodes(graph)
    if backend == YING and mode != "training":
        nodes["song"].update(melody_path=str(vocal_inputs[0]), reference_text="la", target_text="la")
    if mode == "inference-review":
        assert nodes["inference"]["compare_base"] is True
        nodes["checkpoint-stack"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, ROOT).config
    assert (config.trainer.backend, config.trainer.model_variant) == (backend, variant)
    assert config.run_mode == ("train" if mode == "training" else "generate")
    if mode == "inference-review":
        assert config.eval.compare_base is True
    paths = next(v["paths"] for v in backend_model_card(backend)["variants"] if v["id"] == variant)
    assert load_run_config(ROOT / paths[0]).trainer.model_variant == variant


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_cpu_projection_fit_save_reload_and_generate(backend, variant, vocal_inputs, tmp_path):
    source, target, midi = vocal_inputs
    manifest = tmp_path / "train.csv"
    manifest.write_text(
        f"id,audio_path,source_audio_path,midi_path,lyrics,line_starts\n1,{target.name},{source.name},{midi.name},la,0\n",
        encoding="utf-8",
    )
    output = tmp_path / "render.wav"
    payload = {
        "project_name": backend, "output_dir": str(tmp_path),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": backend, "model_variant": variant, "device": "cpu",
                    "checkpoints_dir": str(tmp_path), "precision": "fp32", "epochs": 4, "learning_rate": 0.02},
        "lora": {"rank": 4, "alpha": 4},
        "audio_midi": {"source_audio": str(source), "midi_path": str(midi), "lyrics": "la"},
        YING: {"engine": "cpu", "melody_path": str(source), "target_text": "la", "reference_text": "la"},
    }
    losses = []
    hooks = {"run_dir": tmp_path, "log_event": lambda *_: None,
             "update_metrics": lambda _, __, m: losses.append(m["loss"]) if "loss" in m else None}
    train, generate = (train_yingmusic_singer, generate_yingmusic_singer) if backend == YING else (train_vocal, generate_vocal)
    train(RunConfig.from_dict(payload, base_dir=tmp_path), **hooks)
    assert len(losses) == 4 and losses[-1] < losses[0]
    adapter = tmp_path / "final_adapter" / PRESET_FILE
    assert read_preset(adapter, backend=backend, variant=variant)["engine"] == "cpu"
    with pytest.raises(ConfigError):
        read_preset(adapter, backend=backend, variant="wrong_variant")

    def render(path):
        config = RunConfig.from_dict({**payload, "run_mode": "generate", "eval": {
            "adapter_path": str(path) if path else None, "audio_output": str(output),
        }}, base_dir=tmp_path)
        generate(config, **hooks)
        ref = AudioRef.from_wav(output, artifact_id="render", provenance=None)
        assert ref.sample_rate_hz == (44100 if backend == YING else 16000)
        return output.read_bytes()

    base = render(None)
    fitted = render(adapter.parent)
    assert fitted != base
    assert fitted == render(adapter)


def _chain(stages):
    graph = {"version": 1, "name": "Managed vocal chain", "nodes": [], "edges": []}
    for tags, stage in stages:
        graph["version"] = stage["version"]
        graph["nodes"].extend({**node, "id": f"{tags}-{node['id']}"} for node in stage["nodes"])
        graph["edges"].extend({**edge, "source": f"{tags}-{edge['source']}", "target": f"{tags}-{edge['target']}"}
                              for edge in stage["edges"])
    return graph


def _edge(source, port, target, target_port):
    return {"source": f"{source}-inference", "source_port": port,
            "target": f"{target}-inference", "target_port": target_port}


def _run_chain(graph, tmp_path):
    compiled = compile_graph_spec(graph, tmp_path)
    config_path, graph_path = tmp_path / "chain.yaml", tmp_path / "chain.json"
    config_path.write_text(compiled.yaml_text, encoding="utf-8")
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config_path, graph_path=graph_path)
    result = manager.wait_for_run(record.run_id)
    assert result["status"] == "completed", result.get("error")
    lineage = json.loads((record.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    output, = lineage["outputs"]
    path = record.output_dir / output
    assert np.max(np.abs(sf.read(path)[0])) > 0.01
    return lineage, path


def test_managed_demucs_soulx_svc_apollo_chain(vocal_inputs, tmp_path):
    demucs, soulx, apollo = _graph("demucs"), _graph("soulx_singer", variant=SOULX_SVC), _graph("apollo")
    _nodes(demucs)["condition"]["source_audio"] = str(vocal_inputs[0])
    graph = _chain((("demucs", demucs), ("soulx", soulx), ("apollo", apollo)))
    graph["edges"].extend([_edge("demucs", "vocals", "soulx", "audio"), _edge("soulx", "audio", "apollo", "audio")])
    lineage, path = _run_chain(graph, tmp_path)
    assert len(lineage["stages"]) == 3
    for stage in lineage["stages"][1:]:
        assert isinstance(parse_reference(stage["input"]), AudioRef)
    assert path.suffix == ".wav"


def test_managed_midi_ref_vocalrender_chain(vocal_inputs, tmp_path):
    pitch, vocal = _graph("basic_pitch"), _graph("vocalrender")
    _nodes(pitch)["condition"]["source_audio"] = str(vocal_inputs[0])
    _nodes(vocal)["condition"]["lyrics"] = "la"
    graph = _chain((("pitch", pitch), ("vocal", vocal)))
    graph["edges"].append(_edge("pitch", "midi", "vocal", "midi"))
    lineage, path = _run_chain(graph, tmp_path)
    assert isinstance(parse_reference(lineage["stages"][1]["input"]), MidiRef)
    assert path.suffix == ".wav"


def test_vocalrender_native_inference_and_projection_use_upstream_cli(vocal_inputs, tmp_path):
    pytest.importorskip("torch")
    source, target, midi = vocal_inputs
    upstream = tmp_path / "upstream"
    runner = upstream / vocal_native.VOCALRENDER_SCRIPT
    runner.parent.mkdir(parents=True)
    checkpoint = tmp_path / "snapshot" / "VocalRender-Pro"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    runner.write_text(
        "import argparse, json, os, shutil\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "for key in ('ckpt_dir', 'device', 'json_file', 'item_name', 'prompt_audio', 'output'):\n"
        "    p.add_argument('--' + key, required=True)\n"
        "a = p.parse_args()\n"
        "assert Path(a.ckpt_dir).name == 'VocalRender-Pro' and os.environ['HF_HUB_OFFLINE'] == '1'\n"
        "item, = json.loads(Path(a.json_file).read_text(encoding='utf-8'))\n"
        "assert item['item_name'] == a.item_name and item['pitch'] == [69] and item['word'] == ['la']\n"
        "shutil.copyfile(a.prompt_audio, a.output)\n", encoding="utf-8",
    )
    manifest = tmp_path / "native.csv"
    manifest.write_text(f"audio_path\n{target.name}\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "Native VocalRender", "output_dir": str(tmp_path), "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": "vocalrender", "model_variant": "vocalrender_pro", "device": "cpu",
                    "checkpoints_dir": str(tmp_path)},
        "audio_midi": {"engine": "native", "upstream_source": str(upstream),
                       "native_checkpoint": str(checkpoint.parent), "midi_path": str(midi),
                       "reference_audio": str(source), "lyrics": "la"},
    }, base_dir=tmp_path)
    hooks = {"run_dir": tmp_path, "log_event": lambda *_: None, "update_metrics": lambda *_: None}
    train_vocal(config, **hooks)
    adapter = tmp_path / "final_adapter"
    assert read_preset(adapter)["engine"] == "native"
    config.eval.adapter_path = adapter
    config.run_mode = "generate"
    generate_vocal(config, **hooks)
    assert (tmp_path / "samples" / "vocalrender.wav").read_bytes() != source.read_bytes()


@pytest.mark.parametrize("backend", VOCAL_VARIANTS)
def test_native_training_exports_reload_through_generation(backend, vocal_inputs, tmp_path, monkeypatch):
    from arrietty.training import vocal_training

    source, _, midi = vocal_inputs
    base = tmp_path / "snapshot"
    base.mkdir()
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("model: {}\n", encoding="utf-8")
    runner = tmp_path / "external.py"
    runner.touch()
    for name in ("scripts/train_vocalrender_svs.py", "training/train.py", "runtime/base_infer.py", "runtime/native_cfg.py"):
        file = base / name
        file.parent.mkdir(exist_ok=True)
        file.touch()
    manifest = tmp_path / "train.csv"
    manifest.write_text(f"audio_path\n{source.name}\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": backend, "output_dir": str(tmp_path), "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": backend, "model_variant": VARIANTS[backend][0], "device": "cuda",
                    "checkpoints_dir": str(tmp_path)},
        "audio_midi": {"engine": "native", "native_checkpoint": str(base),
                       "native_runner": str(runner) if backend == "soulx_singer" else None,
                       "native_training_input": str(recipe if backend == "vocalrender" else base),
                       "midi_path": str(midi), "lyrics": "la"},
    }, base_dir=tmp_path)
    monkeypatch.setattr(vocal_training, "native_preflight", lambda _: (base, base))
    final = tmp_path / "final_adapter"

    def stage_checkpoint(command, cwd, env):
        assert cwd == base and env["HF_HUB_OFFLINE"] == "1"
        if backend == "soulx_singer":
            assert "--manifest" in command
            (final / "model.pt").touch()
            return
        if backend == "vocalrender":
            assert "model.lora=null" in command
            export = final / "checkpoints" / "latest"
        else:
            assert env["HSV_BASE_DIR"] == str(base)
            export = final / "exports" / "epoch_001"
        export.mkdir(parents=True)
        (export / "config.json").touch()
        (export / "model.safetensors").touch()

    def render(effective, _scratch):
        assert effective.audio_midi.native_checkpoint != base
        assert effective.audio_midi.native_checkpoint.is_relative_to(final)
        return source

    monkeypatch.setattr(vocal_training, "_launch_training", stage_checkpoint)
    monkeypatch.setattr(vocal_native, "native_render", render)
    hooks = {"run_dir": tmp_path, "log_event": lambda *_: None, "update_metrics": lambda *_: None}
    train_vocal(config, **hooks)
    assert read_preset(final)["kind"] == "native_vocal_checkpoint"
    config.eval.adapter_path = final
    generate_vocal(config, **hooks)
    assert (tmp_path / "samples" / f"{backend}.wav").is_file()
    config.audio_midi.engine = "cpu"
    with pytest.raises(ConfigError, match="requires the native engine"):
        generate_vocal(config, **hooks)


def test_yingmusic_native_adapter_selection_checks_variant(tmp_path):
    from arrietty.training import yingmusic_singer_runtime as runtime

    weights = tmp_path / runtime.ADAPTER_FILE
    weights.touch()
    metadata = tmp_path / runtime.ADAPTER_CONFIG
    metadata.write_text(json.dumps({"backend": YING, "variant": "yingmusic-singer-v1", "peft": {}}), encoding="utf-8")
    assert runtime.adapter_dir(weights) == tmp_path
    assert runtime.adapter_dir(metadata) == tmp_path
    with pytest.raises(ConfigError, match="incompatible YingMusic-Singer adapter"):
        runtime.load_adapter(None, tmp_path, variant="yingmusic-singer-plus")


def test_yingmusic_studio_cpu_train_and_review(vocal_inputs, tmp_path):
    source, _, _ = vocal_inputs
    manifest = tmp_path / "train.csv"
    manifest.write_text(f"id,audio_path,lyrics,line_starts\n1,{source.name},la,0\n", encoding="utf-8")
    manager = TrainerManager(tmp_path)
    training = _graph(YING, "training")
    nodes = _nodes(training)
    nodes["data"]["engine"] = "cpu"
    nodes["dataset-source"]["manifest_csv"] = str(manifest)
    nodes["runtime"].update(device="cpu", precision="fp32", epochs=1, auto_download_checkpoints=False)

    def run(graph):
        compiled = compile_graph_spec(graph, tmp_path)
        record = manager.start_run(compiled.config)
        result = manager.wait_for_run(record.run_id)
        assert result["status"] == "completed", result.get("error")
        return record.output_dir

    adapter = run(training) / "final_adapter"
    assert read_preset(adapter)["variant"] == "yingmusic-singer-plus"
    review = _graph(YING, "inference-review")
    nodes = _nodes(review)
    nodes["data"]["engine"] = "cpu"
    nodes["runtime"].update(device="cpu", precision="fp32", auto_download_checkpoints=False)
    nodes["song"].update(melody_path=str(source), target_text="la", reference_text="la")
    nodes["checkpoint-stack"]["selected_checkpoint_path"] = str(adapter)
    outputs = list(run(review).rglob("*.wav"))
    assert len(outputs) == 2 and outputs[0].read_bytes() != outputs[1].read_bytes()


def test_vocal_license_flags():
    assert "Apache-2.0" in BACKEND_LICENSES["soulx_singer"].note
    assert BACKEND_LICENSES["vocalrender"].status == "conditional"
    assert BACKEND_LICENSES["vocalrender"].non_commercial is True
    assert "CC BY 4.0" in BACKEND_LICENSES["humaneness_sv"].note
    assert "Stability AI Community License" in BACKEND_LICENSES[YING].note
    assert "CC BY 4.0" in BACKEND_LICENSES[YING].note
