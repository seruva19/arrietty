import csv
import json
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from arrietty.artifact_contracts import AudioRef, MidiRef, parse_reference
from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.config import ConfigError, load_run_config
from arrietty.config_audio_midi import OPEN_GENERATION_VARIANTS
from arrietty.data.dataset_validation import validate_canonical_dataset
from arrietty.graph_compile import compile_graph_spec
from arrietty.training.audio_midi import PRESET_FILE, _midi
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]


def graph_for(backend, mode="inference"):
    path = ROOT / "configs" / backend / f"workflow-{mode}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def nodes_by_id(graph):
    return {node["id"]: node["params"] for node in graph["nodes"]}


@pytest.fixture
def media(tmp_path):
    wav = tmp_path / "tone.wav"
    midi_path = tmp_path / "trio.mid"
    samples = np.arange(16000) / 16000
    sf.write(wav, 0.1 * np.sin(2 * np.pi * 330 * samples), 16000)
    midi = mido.MidiFile()
    for channel, pitch in enumerate((34, 29, 22)):
        track = midi.add_track()
        track.append(mido.Message("note_on", channel=channel, note=pitch, velocity=70))
        track.append(mido.Message("note_off", channel=channel, note=pitch, time=240))
    midi.save(midi_path)
    return wav, midi_path


@pytest.mark.parametrize("backend", OPEN_GENERATION_VARIANTS)
@pytest.mark.parametrize("mode", ["training", "inference", "inference-review"])
def test_saved_forms_compile(backend, mode):
    variant = OPEN_GENERATION_VARIANTS[backend][0]
    workflow = graph_for(backend, mode)
    if mode == "inference-review":
        nodes_by_id(workflow)["checkpoint-stack"]["selected_checkpoint_path"] = "output/test/final_adapter"
    config = compile_graph_spec(workflow, ROOT).config
    assert (config.trainer.backend, config.trainer.model_variant) == (backend, variant)
    assert config.run_mode == ("train" if mode == "training" else "generate")
    assert config.audio_midi.prompt
    lyrics_backends = {"jam_0_5", "open_qwen_music", "openbeats1", "groovamusic", "qwen3_tts", "voxcpm2"}
    assert bool(config.audio_midi.lyrics) == (backend in lyrics_backends)
    assert not config.trainer.auto_download_checkpoints
    if mode == "inference-review":
        assert nodes_by_id(workflow)["inference"]["compare_base"] is True
        assert config.eval.compare_base is True
    variant_path = ROOT / "configs" / backend / f"variant-{variant}.yaml"
    yaml_path = variant_path if variant_path.is_file() else ROOT / "configs" / backend / "example.yaml"
    variant_config = load_run_config(yaml_path)
    assert variant_config.trainer.model_variant == variant
    assert not variant_config.trainer.auto_download_checkpoints


def completed_run(manager, config, **kwargs):
    record = manager.start_run(config, **kwargs)
    status = manager.wait_for_run(record.run_id)
    assert status["status"] == "completed", status.get("error")
    return record.output_dir


@pytest.mark.parametrize(
    "backend",
    [b for b in OPEN_GENERATION_VARIANTS if b not in {
        "audio_omni", "open_qwen_music", "openbeats1", "groovamusic", "musicgen_stem", "stage", "qwen3_tts", "voxcpm2",
    }],
)
def test_saved_training_and_review_lifecycle(backend, media, tmp_path):
    wav, midi = media
    manager = TrainerManager(tmp_path)
    training = graph_for(backend, "training")
    settings = nodes_by_id(training)
    condition = settings["condition"]
    row = {"id": "test", "caption": condition["prompt"]}
    if backend == "mmt":
        row.update(midi_path=midi.name)
    else:
        row.update(audio_path=wav.name)
    if backend == "melodyflow":
        row.update(source_audio_path=wav.name)
        condition["source_audio"] = str(wav)
    if backend == "jam_0_5":
        row.update(lyrics=condition["lyrics"])
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, row)
        writer.writeheader()
        writer.writerow(row)
    settings["dataset-source"]["manifest_csv"] = str(manifest)
    config = compile_graph_spec(training, tmp_path).config
    output = completed_run(manager, config)
    adapter = output / "final_adapter" / PRESET_FILE
    preset = json.loads(adapter.read_text(encoding="utf-8"))
    assert preset["engine"] == "cpu"
    assert np.any(preset["right"])

    review = graph_for(backend, "inference-review")
    nodes = nodes_by_id(review)
    nodes["checkpoint-stack"]["selected_checkpoint_path"] = str(adapter.parent)
    nodes["condition"].update(condition)
    review_config = compile_graph_spec(review, tmp_path).config
    review_dir = completed_run(manager, review_config)
    suffix = "mid" if backend == "mmt" else "wav"
    samples = list(review_dir.rglob(f"*.{suffix}"))
    assert len(samples) == 2
    distinct = {file.read_bytes() for file in samples}
    assert len(distinct) == 2
    if backend == "mmt":
        assert all(len(_midi(file).tracks) == 3 for file in samples)
    else:
        assert all(np.max(np.abs(sf.read(file)[0])) > 0.01 for file in samples)

    # Reload the same projection via its explicit file, independently of review.
    inference = graph_for(backend)
    nodes = nodes_by_id(inference)
    nodes["condition"].update(condition)
    nodes["checkpoint-stack"]["selected_checkpoint_path"] = str(adapter)
    rendered = completed_run(manager, compile_graph_spec(inference, tmp_path).config)
    reloaded, = rendered.rglob(f"*.{suffix}")
    fitted, = (review_dir / "samples" / "inference" / "comparison" / "lora").rglob(f"*.{suffix}")
    assert reloaded.read_bytes() == fitted.read_bytes()


@pytest.mark.parametrize(("producer", "consumer", "port", "ref_type"), [
    ("mmt", "fluidsynth", "midi", MidiRef),
    ("melodyflow", "apollo", "audio", AudioRef),
])
def test_managed_artifact_chain(producer, consumer, port, ref_type, media, tmp_path):
    graph = {"name": "Generated artifact chain", "nodes": [], "edges": []}
    for backend in (producer, consumer):
        stage = graph_for(backend)
        graph["version"] = stage["version"]
        nodes = nodes_by_id(stage)
        if backend == "melodyflow":
            nodes["condition"]["source_audio"] = str(media[0])
        elif backend == "mmt":
            nodes["condition"].update(prompt="", midi_path=str(media[1]))
        graph["nodes"].extend({**node, "id": f"{backend}-{node['id']}"} for node in stage["nodes"])
        graph["edges"].extend({
            **edge, "source": f"{backend}-{edge['source']}", "target": f"{backend}-{edge['target']}",
        } for edge in stage["edges"])
    graph["edges"].append({
        "source": f"{producer}-inference", "source_port": port,
        "target": f"{consumer}-inference", "target_port": port,
    })
    compiled = compile_graph_spec(graph, tmp_path)
    assert len(compiled.execution) == 2
    config_path, graph_path = tmp_path / "chain.yaml", tmp_path / "chain.json"
    config_path.write_text(compiled.yaml_text, encoding="utf-8")
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    directory = completed_run(TrainerManager(tmp_path), config_path, graph_path=graph_path)
    receipt = json.loads((directory / "workflow.lineage.json").read_text(encoding="utf-8"))
    delivered = parse_reference(receipt["stages"][1]["input"])
    assert isinstance(delivered, ref_type) and delivered.validate().valid
    artifact, = receipt["outputs"]
    audio, rate = sf.read(directory / artifact)
    assert rate == (22050 if port == "midi" else 16000)
    assert np.max(np.abs(audio)) > 0.01


@pytest.mark.parametrize("backend", OPEN_GENERATION_VARIANTS)
def test_native_runner_receives_conditioning(backend, media, tmp_path):
    wav, midi = media
    fixture = midi if backend == "mmt" else wav
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import argparse, shutil\n"
        "p = argparse.ArgumentParser()\n"
        "for key in ('backend', 'variant', 'checkpoint', 'prompt', 'seed', 'device', 'output'):\n"
        "    p.add_argument('--' + key, required=True)\n"
        "p.add_argument('--lyrics')\n"
        "p.add_argument('--reference-audio')\n"
        "p.add_argument('--input')\n"
        "a = p.parse_args()\n"
        f"assert a.backend == {backend!r} and a.variant == {OPEN_GENERATION_VARIANTS[backend][0]!r}\n"
        "assert a.device == 'cuda' and a.prompt\n"
        "assert bool(a.lyrics) == (a.backend in {'jam_0_5', 'open_qwen_music', 'openbeats1', 'groovamusic', 'qwen3_tts', 'voxcpm2'})\n"
        "assert bool(a.input) == (a.backend in {'mmt', 'melodyflow'})\n"
        "shutil.copyfile(a.input or a.checkpoint, a.output)\n",
        encoding="utf-8",
    )
    graph = graph_for(backend)
    condition = nodes_by_id(graph)["condition"]
    condition.update(engine="native", native_runner=str(runner), native_checkpoint=str(fixture))
    if backend in {"mmt", "melodyflow"}:
        condition["midi_path" if backend == "mmt" else "source_audio"] = str(fixture)
    config = compile_graph_spec(graph, tmp_path).config
    config.eval.adapter_path = None
    config.trainer.device = "cuda"
    config.eval.audio_output = tmp_path / "native"
    from arrietty.training.open_generation import generate_open_generation

    generate_open_generation(config, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)
    assert (tmp_path / "native" / (backend + fixture.suffix)).read_bytes() == fixture.read_bytes()


def test_license_flags_and_missing_lyrics(tmp_path):
    melody = BACKEND_LICENSES["melodyflow"]
    assert melody.status == "conditional" and melody.non_commercial
    assert "CC BY-NC 4.0" in melody.note
    jam = BACKEND_LICENSES["jam_0_5"]
    assert jam.status == "conditional" and jam.non_commercial
    assert "Project Jamify" in jam.note and "Stability AI" in jam.note
    assert BACKEND_LICENSES["auffusion"].non_commercial
    assert "MIT" in BACKEND_LICENSES["mmt"].note

    from arrietty.training.open_generation import generate_open_generation

    graph = graph_for("jam_0_5")
    nodes_by_id(graph)["condition"]["lyrics"] = ""
    config = compile_graph_spec(graph, tmp_path).config
    with pytest.raises(ConfigError, match="Provide lyrics"):
        generate_open_generation(config, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)


@pytest.mark.parametrize("backend", OPEN_GENERATION_VARIANTS)
def test_training_preflight_rejects_missing_conditioning(backend, tmp_path):
    manifest = tmp_path / "manifest.csv"
    target = "midi_path" if backend == "mmt" else "audio_path"
    manifest.write_text(f"id,{target}\n1,fixture\n", encoding="utf-8")
    report = validate_canonical_dataset(manifest, target_backend=backend, check_files=False)
    assert not report["compatible"]
