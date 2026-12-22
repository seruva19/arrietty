import json
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.backend_model_card_data import _CARDS
from arrietty.config import ConfigError, RunConfig, load_run_config
from arrietty.config_audio_midi import MUSIC_VARIANTS, REPRESENTATION, TRANSCRIPTION
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import music_analysis
from arrietty.training.audio_midi import PRESET_FILE, _notes
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [(backend, variant) for backend, variants in MUSIC_VARIANTS.items() for variant in variants]


@pytest.fixture
def fixtures(tmp_path):
    wav = tmp_path / "source.wav"
    time = np.arange(6000) / 16000
    sf.write(wav, 0.3 * np.sin(2 * np.pi * 440 * time) + 0.2 * np.sin(2 * np.pi * 130.81 * time), 16000)
    midi = tmp_path / "source.mid"
    _notes(midi, [(60, 0, 480), (64, 0, 480)])
    manifest = tmp_path / "samples.csv"
    manifest.write_text("audio_path,midi_path,caption\nsource.wav,source.mid,Piano\n", encoding="utf-8")
    return wav, midi, manifest


def _graph(backend, mode, variant=None):
    slug = "-" + variant.replace("_", "-") if variant and variant != MUSIC_VARIANTS[backend][0] else ""
    path = ROOT / "configs" / backend / f"workflow-{mode}{slug}.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
@pytest.mark.parametrize("mode", ["training", "inference", "inference-review"])
def test_saved_workflows_compile(backend, variant, mode):
    graph = _graph(backend, mode, variant)
    if mode == "inference-review":
        nodes = {node["id"]: node for node in graph["nodes"]}
        assert nodes["inference"]["params"]["compare_base"] is True
        nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = "output/test/final_adapter"
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert (config.trainer.backend, config.trainer.model_variant) == (backend, variant)
    assert config.run_mode == ("train" if mode == "training" else "generate")
    if mode == "inference-review":
        assert config.eval.compare_base is True
    variant_path = ROOT / "configs" / backend / f"variant-{variant}.yaml"
    yaml_path = variant_path if variant_path.is_file() else ROOT / "configs" / backend / "example.yaml"
    assert load_run_config(yaml_path).trainer.model_variant == variant


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_cpu_fit_reload_and_generate(backend, variant, fixtures, tmp_path):
    wav, midi, manifest = fixtures
    settings = {"source_audio": str(wav), "prompt": "piano"}
    if backend == "clamp3":
        settings["midi_path"] = str(midi)
    payload = {
        "project_name": backend, "output_dir": str(tmp_path),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": backend, "model_variant": variant, "device": "cpu",
                    "checkpoints_dir": str(tmp_path), "learning_rate": 0.05, "epochs": 4},
        "lora": {"rank": 4, "alpha": 4},
        "audio_midi": settings,
    }
    metrics = []

    def update_metrics(step, total_steps, values):
        assert values["global_step"] == step <= total_steps
        metrics.append(values)

    hooks = {"run_dir": tmp_path, "log_event": lambda *_: None, "update_metrics": update_metrics}
    config = RunConfig.from_dict(payload, base_dir=tmp_path)
    music_analysis.train_music(config, **hooks)
    assert len(metrics) == 4
    assert metrics[-1]["loss"] < metrics[0]["loss"]
    adapter = tmp_path / "final_adapter" / PRESET_FILE
    assert np.any(json.loads(adapter.read_text(encoding="utf-8"))["right"])

    def generate(selected):
        mapped = {**payload, "run_mode": "generate", "eval": {"adapter_path": selected}}
        music_analysis.generate_music(RunConfig.from_dict(mapped, base_dir=tmp_path), **hooks)
        suffix = ".mid" if backend in TRANSCRIPTION else ".embedding.json"
        return (tmp_path / "samples" / f"{backend}{suffix}").read_bytes()

    base = generate(None)
    fitted = generate(str(adapter.parent))
    assert fitted != base
    assert generate(str(adapter)) == fitted
    if backend in TRANSCRIPTION:
        rendered = mido.MidiFile(tmp_path / "samples" / f"{backend}.mid")
        assert any(msg.type == "note_on" and msg.velocity for track in rendered.tracks for msg in track)
        if backend == "sheetsage2":
            assert "estimated_chord" in json.loads((tmp_path / "samples/sheetsage2.lead-sheet.json").read_bytes())
    else:
        data = json.loads(fitted)
        assert np.isclose(np.linalg.norm(data["embedding"]), 1)
        assert all(-1 <= value <= 1 for value in data["similarity"].values())
        if variant == "muq_mulan_large":
            assert "text" in data["similarity"]
    incompatible = {**payload, "run_mode": "generate", "eval": {"adapter_path": str(adapter)},
                    "audio_midi": {**settings, "engine": "native"}}
    with pytest.raises(ConfigError, match="same feature engine"):
        music_analysis.generate_music(RunConfig.from_dict(incompatible, base_dir=tmp_path), **hooks)


@pytest.mark.parametrize(("producer", "consumer", "source_port", "target_port"), [
    ("mt3", "fluidsynth", "midi", "midi"),
    ("text2midi", "clamp3", "midi", "midi"),
    ("demucs", "muq", "vocals", "audio"),
])
def test_managed_artifact_chain(producer, consumer, source_port, target_port, fixtures, tmp_path):
    wav, _, _ = fixtures
    combined = {"name": "Artifact chain", "nodes": [], "edges": []}
    for backend in (producer, consumer):
        graph = _graph(backend, "inference")
        combined["version"] = graph["version"]
        for node in graph["nodes"]:
            if node["id"] == "condition" and backend == producer:
                node["params"].update({"prompt": "Jazz piano"} if producer == "text2midi"
                                      else {"source_audio": str(wav)})
            combined["nodes"].append({**node, "id": f"{backend}-{node['id']}"})
        combined["edges"].extend({
            **edge, "source": f"{backend}-{edge['source']}", "target": f"{backend}-{edge['target']}",
        } for edge in graph["edges"])
    combined["edges"].append({
        "source": f"{producer}-inference", "source_port": source_port,
        "target": f"{consumer}-inference", "target_port": target_port,
    })
    graph_path = tmp_path / "chain.json"
    graph_path.write_text(json.dumps(combined), encoding="utf-8")
    compiled = compile_graph_spec(combined, project_root=tmp_path)
    assert len(compiled.execution) == 2
    config_path = tmp_path / "chain.yaml"
    config_path.write_text(compiled.yaml_text, encoding="utf-8")
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config_path, graph_path=graph_path)
    result = manager.wait_for_run(record.run_id)
    assert result["status"] == "completed", result.get("error")
    receipt = json.loads((record.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    assert receipt["stages"][1]["input"]["kind"] == target_port
    assert len(receipt["outputs"]) == 1
    output = record.output_dir / next(iter(receipt["outputs"]))
    if consumer in REPRESENTATION:
        assert json.loads(output.read_bytes())["modality"] == target_port
    else:
        samples, _ = sf.read(output)
        assert np.max(np.abs(samples)) > 0.01


@pytest.mark.parametrize("backend", ["muscriptor", "muq", "sheetsage2", "mert_v2"])
def test_noncommercial_checkpoint_terms(backend):
    license = BACKEND_LICENSES[backend]
    assert license.status == "conditional"
    assert license.non_commercial is True
    assert "CC BY-NC 4.0" in license.note


def test_catalog_variants():
    assert sum(len(_CARDS[backend]["variants"]) for backend in MUSIC_VARIANTS) == sum(
        len(variants) for variants in MUSIC_VARIANTS.values()
    )

