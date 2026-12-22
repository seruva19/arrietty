import json
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from arrietty.config import ConfigError, RunConfig
from arrietty.config_audio_midi import (
    FOLEY_SVC_VARIANTS,
    MIDI_OUTPUT,
    MUSIC_VARIANTS,
    OPEN_GENERATION_VARIANTS,
    VARIANTS,
    VOCAL_VARIANTS,
)
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import audio_midi
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]
_EXCLUDED = (
    MUSIC_VARIANTS.keys()
    | FOLEY_SVC_VARIANTS.keys()
    | OPEN_GENERATION_VARIANTS.keys()
    | VOCAL_VARIANTS.keys()
)
PROCESSING_BACKENDS = tuple(backend for backend in VARIANTS if backend not in _EXCLUDED)


@pytest.fixture
def fixtures(tmp_path):
    wav = tmp_path / "source.wav"
    t = np.arange(6000) / 16000
    sf.write(wav, 0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 110 * t), 16000)
    midi = tmp_path / "source.mid"
    audio_midi._notes(midi, [(60, 0, 480), (64, 0, 480)])
    manifest = tmp_path / "samples.csv"
    manifest.write_text("audio_path,midi_path,caption\nsource.wav,source.mid,Piano\n", encoding="utf-8")
    return wav, midi, manifest


@pytest.mark.parametrize("backend", PROCESSING_BACKENDS)
def test_cpu_fit_reload_and_generate(backend, fixtures, tmp_path):
    wav, midi, manifest = fixtures
    payload = {
        "project_name": backend, "output_dir": str(tmp_path),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": backend, "model_variant": VARIANTS[backend][0], "device": "cpu",
                    "checkpoints_dir": str(tmp_path)},
        "audio_midi": {"prompt": "vocals and piano", "source_audio": str(wav), "midi_path": str(midi)},
    }
    hooks = {"run_dir": tmp_path, "log_event": lambda *_: None, "update_metrics": lambda *_: None}
    audio_midi.train_audio_midi(RunConfig.from_dict(payload, base_dir=tmp_path), **hooks)
    adapter = tmp_path / "final_adapter" / audio_midi.PRESET_FILE
    assert adapter.is_file()
    config = RunConfig.from_dict({
        **payload, "run_mode": "generate", "eval": {"adapter_path": str(adapter)},
    }, base_dir=tmp_path)
    audio_midi.generate_audio_midi(config, **hooks)
    if backend in MIDI_OUTPUT:
        tracks = mido.MidiFile(tmp_path / "samples" / f"{backend}.mid").tracks
        assert any(msg.type == "note_on" and msg.velocity for track in tracks for msg in track)
    else:
        samples, _ = sf.read(tmp_path / "samples" / f"{backend}.wav")
        assert np.max(np.abs(samples)) > 0.01


@pytest.mark.parametrize("backend", PROCESSING_BACKENDS)
@pytest.mark.parametrize("mode", ["training", "inference", "inference-review"])
def test_saved_workflows_compile(backend, mode):
    path = ROOT / "configs" / backend / f"workflow-{mode}.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    compiled = compile_graph_spec(graph, project_root=ROOT)
    assert compiled.config.trainer.backend == backend
    assert compiled.config.run_mode == ("train" if mode == "training" else "generate")


def test_sam_gated_preflight(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(repo, *, local_files_only):
        assert local_files_only
        raise LocalEntryNotFoundError(repo)

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    config = RunConfig.from_dict({
        "project_name": "sam", "output_dir": str(tmp_path), "run_mode": "generate",
        "trainer": {"backend": "sam_audio", "model_variant": "sam_audio_base",
                    "checkpoints_dir": str(tmp_path)},
        "audio_midi": {"engine": "native"},
    }, base_dir=tmp_path)
    with pytest.raises(ConfigError, match="gated.*HF token"):
        audio_midi.sam_preflight(config)


@pytest.mark.parametrize(("producer", "consumer", "source_port", "target_port"), [
    ("demucs", "apollo", "vocals", "audio"),
    ("text2midi", "fluidsynth", "midi", "midi"),
    ("basic_pitch", "fluidsynth", "midi", "midi"),
])
def test_managed_artifact_chain(producer, consumer, source_port, target_port, fixtures, tmp_path):
    wav, _, _ = fixtures
    combined = {"version": 1, "name": "Artifact chain", "nodes": [], "edges": []}
    for backend in (producer, consumer):
        path = ROOT / "configs" / backend / "workflow-inference.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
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
    for rel in receipt["outputs"]:
        samples, _ = sf.read(record.output_dir / rel)
        assert np.max(np.abs(samples)) > 0.01
