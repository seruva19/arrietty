from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from arrietty import audio_dsp
from arrietty.artifact_contracts import AnnotationRef, AudioRef, parse_reference
from arrietty.config import ConfigError
from arrietty.data.audio_collection import collection_rows
from arrietty.data.manifest import validate_manifest
from arrietty.graph_catalog import _node_type_catalog
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_shared import GRAPH_VERSION
from arrietty.graph_storage import materialize_graph_run
from arrietty.training.artifact_index import load_artifact_index
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000


def _tone(seconds, *, amplitude=0.1, frequency=1000):
    return amplitude * np.sin(2 * np.pi * frequency * np.arange(round(seconds * RATE)) / RATE)


def _node(node_type, node_id=None, **params):
    return {"id": node_id or node_type, "type": node_type, "params": params}


def _link(source, target, port="annotation"):
    return {"source": source, "target": target, "source_port": port, "target_port": port}


def _graph(nodes, edges=()):
    return {"name": "Studio Audio", "version": GRAPH_VERSION, "nodes": nodes, "edges": list(edges)}


def _run(tmp_path, graph):
    compiled = compile_graph_spec(graph, tmp_path)
    config, snapshot = materialize_graph_run(compiled, tmp_path)
    manager = TrainerManager(tmp_path)
    run = manager.start_run(config, graph_path=snapshot)
    state = manager.wait_for_run(run.run_id)
    assert state["status"] == "completed", state.get("error")
    lineage = json.loads((run.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    return run, lineage


@pytest.fixture
def long_wav(tmp_path):
    note = _tone(2, frequency=220)
    note *= np.tile(np.repeat([1.0, 0.3], [RATE // 8, 3 * RATE // 8]), 4)
    track = np.concatenate((np.zeros(RATE // 2), note, np.zeros(RATE), note, np.zeros(RATE // 2)))
    source = tmp_path / "source.wav"
    sf.write(source, track, RATE, subtype="FLOAT")
    return source


def test_analyzer_reports_periodic_tempo_f0_and_peak(tmp_path, long_wav):
    run, lineage = _run(tmp_path, _graph([_node("audio_analyzer", path=str(long_wav))]))
    metadata, = run.sample_dir.rglob("*.analysis.json")
    analysis = json.loads(metadata.read_text(encoding="utf-8"))
    assert analysis["bpm"] == 120
    assert analysis["peak"] == pytest.approx(0.1, abs=1e-6)
    assert analysis["duration_sec"] == 6
    assert analysis["f0_hz"] == pytest.approx(220, abs=1)
    assert 0.02 < analysis["rms"] < 0.04
    ref = parse_reference(lineage["stages"][0]["audio"])
    assert isinstance(ref, AudioRef) and ref.sample_rate_hz == RATE
    row, = collection_rows(Path(lineage["stages"][0]["collection"]["path"]))
    assert float(row["bpm"]) == analysis["bpm"]
    chord = np.stack([_tone(2, frequency=f) for f in (261.626, 329.628, 391.995)]).sum(axis=0)
    assert audio_dsp.analyze(chord[:, None], RATE)["key"] == "C major"


def test_slicer_materializes_exact_silence_regions_and_beat_splits(tmp_path, long_wav):
    graph = _graph([_node("audio_slicer", path=str(long_wav), mode="silence")])
    run, lineage = _run(tmp_path, graph)
    collection = parse_reference(lineage["stages"][0]["output"])
    assert isinstance(collection, AnnotationRef) and collection.row_count == 2
    rows = list(collection_rows(Path(collection.path)))
    assert [(float(row["start_sec"]), float(row["end_sec"])) for row in rows] == [(0.5, 2.5), (3.5, 5.5)]
    assert len(list(run.sample_dir.rglob("*.wav"))) == 2
    for row in rows:
        assert float(row["duration_sec"]) == sf.info(row["audio_path"]).duration == 2
    samples, rate = audio_dsp.read_audio(long_wav)
    pulse = samples[RATE // 2:5 * RATE // 2]
    ranges = audio_dsp.slice_ranges(np.tile(pulse, (3, 1)), rate, mode="beat", min_sec=0.5,
                                    max_sec=2.2, silence_db=-45, min_silence_sec=0.35)
    assert ranges == [(0, 2 * RATE), (2 * RATE, 4 * RATE), (4 * RATE, 6 * RATE)]


@pytest.mark.parametrize(("mode", "first"), [("uniform", 0), ("onset", 0.5)])
def test_aligner_exports_valid_lrc_srt_and_json(tmp_path, long_wav, mode, first):
    graph = _graph([_node("lyrics_aligner", path=str(long_wav), lyrics="One line\nAnother line", mode=mode)])
    run, _ = _run(tmp_path, graph)
    lrc, = run.sample_dir.rglob("*.lrc")
    srt, = run.sample_dir.rglob("*.srt")
    alignment, = run.sample_dir.rglob("*.alignment.json")
    cues = json.loads(alignment.read_text(encoding="utf-8"))["cues"]
    assert cues[0]["start_sec"] == first
    assert cues[0]["end_sec"] == cues[1]["start_sec"]
    assert cues[1]["end_sec"] == 6
    assert re.fullmatch(r"\[00:0[0-5]\.\d{2}\]One line\n\[00:0[0-5]\.\d{2}\]Another line\n",
                        lrc.read_text(encoding="utf-8"))
    assert re.fullmatch(r"1\n00:00:\d{2},\d{3} --> 00:00:\d{2},\d{3}\nOne line\n\n"
                        r"2\n00:00:\d{2},\d{3} --> 00:00:06,000\nAnother line\n",
                        srt.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("filename", "content", "end"), [
    ("lyrics.lrc", "[00:01.25]Imported", 6),
    ("lyrics.srt", "1\n00:00:01,250 --> 00:00:03,000\nImported\n", 3),
])
def test_aligner_imports_timestamps(tmp_path, long_wav, filename, content, end):
    source = tmp_path / filename
    source.write_text(content, encoding="utf-8")
    graph = _graph([_node("lyrics_aligner", path=str(long_wav), lyrics_path=filename)])
    run, _ = _run(tmp_path, graph)
    result, = run.sample_dir.rglob("*.alignment.json")
    assert json.loads(result.read_text(encoding="utf-8"))["cues"] == [
        {"start_sec": 1.25, "end_sec": end, "text": "Imported"},
    ]


def test_optional_whisper_requires_local_weights_and_uses_cpu(tmp_path, long_wav, monkeypatch):
    node = _node("lyrics_aligner", path=str(long_wav), mode="whisper", lyrics="first\nsecond")
    graph = _graph([node])
    with pytest.raises(ConfigError, match=r"local .pt checkpoint"):
        compile_graph_spec(graph, tmp_path)
    checkpoint = tmp_path / "caller.pt"
    checkpoint.touch()
    node["params"]["whisper_checkpoint"] = str(checkpoint)

    def load_model(path, *, device):
        assert (Path(path), device) == (checkpoint, "cpu")

        def transcribe(path, **options):
            assert Path(path) == long_wav
            assert options == {"word_timestamps": True, "fp16": False, "temperature": 0}
            return {"segments": [{"words": [{"word": "first", "start": 1}, {"word": "second", "start": 4}]}]}

        return SimpleNamespace(transcribe=transcribe)

    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(load_model=load_model))
    run, _ = _run(tmp_path, graph)
    result, = run.sample_dir.rglob("*.alignment.json")
    assert [cue["start_sec"] for cue in json.loads(result.read_text(encoding="utf-8"))["cues"]] == [1, 4]


def test_inspector_measures_true_peak_clipping_silence_and_writes_svg(tmp_path):
    source = tmp_path / "meter.wav"
    samples = np.r_[np.zeros(RATE), _tone(3, amplitude=1)]
    sf.write(source, samples, RATE, subtype="FLOAT")
    run, _ = _run(tmp_path, _graph([_node("audio_inspector", path=str(source))]))
    metadata, = run.sample_dir.rglob("*.inspection.json")
    report = json.loads(metadata.read_text(encoding="utf-8"))
    assert report["sample_peak"] == 1
    assert 0 <= report["true_peak_dbtp"] < 0.2
    assert report["silence_fraction"] == pytest.approx(0.25)
    assert report["clipped_frames"] == 6000
    assert report["integrated_lufs"] == pytest.approx(-3.2, abs=0.5)
    assert len(report["waveform"]) == 256 and len(report["mel_db"][0]) == 32
    svg, = run.sample_dir.rglob("*.svg")
    assert ET.parse(svg).getroot().tag == "{http://www.w3.org/2000/svg}svg"
    index = load_artifact_index(run.output_dir)
    assert any(item["name"] == svg.name and item["kind"] == "sample" for item in index["artifacts"])


@pytest.mark.parametrize("extension", ["wav", "flac", "mp3"])
def test_postprocess_fades_and_normalizes_exports(tmp_path, extension):
    source = tmp_path / "quiet.wav"
    sf.write(source, _tone(3), RATE)
    graph = _graph([_node("audio_postprocess", path=str(source), target_lufs=-16, format=extension,
                          fade_in_sec=0.15, fade_out_sec=0.15)])
    run, lineage = _run(tmp_path, graph)
    ref = parse_reference(lineage["stages"][0]["audio"])
    assert isinstance(ref, AudioRef) and ref.path.endswith(f".{extension}")
    assert Path(ref.path).is_relative_to(run.sample_dir)
    samples, rate = audio_dsp.read_audio(Path(ref.path))
    assert audio_dsp.integrated_lufs(samples, rate, use_pyloudnorm=False) == pytest.approx(-16, abs=1.5)
    assert audio_dsp.true_peak(samples) <= 10 ** (-1 / 20) + 1e-4
    assert np.abs(samples[:20]).max() < 0.02
    assert np.abs(samples[-20:]).max() < 0.02


def test_silent_fallback_is_finite_and_limiter_bounds_overrange():
    silence = np.zeros((RATE, 1), dtype=np.float32)
    assert audio_dsp.integrated_lufs(silence, RATE, use_pyloudnorm=False) is None
    samples = _tone(3, amplitude=1.6)[:, None]
    processed = audio_dsp.postprocess(samples, RATE, target_lufs=0, peak_limit_dbtp=-3,
                                      fade_in_sec=0, fade_out_sec=0)
    assert audio_dsp.true_peak(processed) <= 10 ** (-3 / 20) + 1e-6


def test_manifest_merge_filter_dedupe_and_path_resolution(tmp_path, long_wav):
    first, second = tmp_path / "first.csv", tmp_path / "nested" / "second.csv"
    second.parent.mkdir()
    first.write_text("id,audio_path,genre,split\nfirst,source.wav,jazz,train\n", encoding="utf-8")
    second.write_text("id,audio_path,genre,custom\nsecond,../source.wav,jazz,x\n"
                      "skip,missing.wav,other,y\n", encoding="utf-8")
    graph = _graph([_node("audio_dataset_manifest", manifest_paths="first.csv\nnested/second.csv", match_column="genre",
                          match_mode="exact", include_pattern="jazz", dedupe="sha256")])
    run, _ = _run(tmp_path, graph)
    output, = run.sample_dir.rglob("manifest.csv")
    row, = collection_rows(output)
    assert row["id"] == "first" and Path(row["audio_path"]) == long_wav
    assert validate_manifest(output).summary.total_examples == 1


def test_managed_slicer_analyzer_caption_postprocess_manifest(tmp_path, long_wav, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    graph = json.loads((ROOT / "configs/laion_music_whisper/workflow-inference.json").read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["condition"]["params"].update(source_audio="", engine="cpu")
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = ""
    nodes["inference"]["params"]["compare_base"] = False
    graph["nodes"].extend([
        _node("audio_source", "source", path=str(long_wav)), _node("audio_slicer", "slice", mode="silence"),
        _node("audio_analyzer", "analyze"), _node("audio_postprocess", "normalize", target_lufs=-15),
        _node("audio_dataset_manifest", "manifest"),
    ])
    graph["edges"].extend([
        _link("source", "slice", "audio"), _link("slice", "analyze"), _link("analyze", "inference"),
        _link("inference", "normalize"), _link("normalize", "manifest"),
    ])
    run, lineage = _run(tmp_path, graph)
    assert [stage["node_id"] for stage in lineage["stages"]] == [
        "source", "slice", "analyze", "inference", "normalize", "manifest",
    ]
    assert len([stage for stage in lineage["stages"] if stage.get("child_run_id")]) == 1
    output = Path(lineage["stages"][-1]["output"]["path"])
    assert validate_manifest(output).summary.total_examples == 2
    for row, start in zip(collection_rows(output), (0.5, 3.5), strict=True):
        assert row["caption"].endswith("content.")
        assert row["model_id"] and float(row["f0_hz"]) == pytest.approx(220, abs=1)
        assert float(row["bpm"]) == 120 and float(row["start_sec"]) == start
        assert float(row["end_sec"]) == start + 2
        path = Path(row["audio_path"])
        assert path.is_relative_to(run.sample_dir) and path.suffix == ".wav"
        samples, rate = audio_dsp.read_audio(path)
        assert audio_dsp.integrated_lufs(samples, rate, use_pyloudnorm=False) == pytest.approx(-15, abs=1.5)


def test_utility_catalog_and_compile_validation(tmp_path, long_wav):
    definitions = {node["type"]: node for node in _node_type_catalog(ROOT)}
    for kind in ("audio_analyzer", "audio_slicer", "lyrics_aligner", "audio_inspector", "audio_postprocess"):
        assert definitions[kind]["role"] == "evaluation_sink"
    with pytest.raises(ConfigError, match="minimum clip duration"):
        compile_graph_spec(_graph([_node("audio_slicer", path=str(long_wav), min_sec=10, max_sec=1)]), tmp_path)
    with pytest.raises(ConfigError, match="either a local audio file or one connected"):
        compile_graph_spec(_graph([_node("audio_source", "source", path=str(long_wav)),
                                   _node("audio_analyzer", "analyze", path=str(long_wav))],
                                  [_link("source", "analyze", "audio")]), tmp_path)


def test_cpu_generator_hands_off_audio_to_utility(tmp_path):
    graph = json.loads((ROOT / "configs/melodyflow/workflow-inference.json").read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = ""
    graph["nodes"].append(_node("audio_inspector", "inspect"))
    graph["edges"].append(_link("inference", "inspect", "audio"))
    run, lineage = _run(tmp_path, graph)
    producer, utility = lineage["stages"]
    assert producer["output"] == utility["input"]
    assert isinstance(parse_reference(producer["output"]), AudioRef)
    report, = run.sample_dir.rglob("*.inspection.json")
    assert json.loads(report.read_text(encoding="utf-8"))["duration_sec"] > 0
