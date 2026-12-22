from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.graph_compile import compile_graph_spec


ROOT = Path(__file__).resolve().parents[1]


def _graph(backend: str) -> dict:
    path = ROOT / "configs" / backend / "workflow-inference.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _node(graph: dict, node_type: str) -> dict:
    return next(node for node in graph["nodes"] if node["type"] == node_type)


def _silent_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(b"\0\0" * 1_600)
    return path


def _video(path: Path) -> Path:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (16, 16))
    if not writer.isOpened():
        pytest.skip("OpenCV has no MP4 encoder")
    writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize(
    ("backend", "node_type", "empty", "message"),
    [
        ("lada_band", "lada_band_condition", {"vocal_tokens_path": ""}, "vocal_tokens_path"),
        ("musecoco", "musecoco_attributes", {"prompt": "", "instruments": "", "tempo": "", "time_signature": ""}, "prompt, or at least one attribute"),
        ("nsynth", "nsynth_reconstruction", {"source_audio": ""}, "source_audio"),
        ("prompt_singer", "prompt_singer_score", {"phones": "", "phone_durations": "", "notes": "", "prompt": "", "gender": ""}, "phones and phone_durations"),
        ("vidmuse", "vidmuse_video", {"video_path": ""}, "video_path"),
        ("yingmusic_singer", "yingmusic_singer_song", {"melody_path": "", "target_text": ""}, "melody_path and target_text"),
        ("yingmusic_singer_v1", "yingmusic_singer_v1_song", {"melody_path": "", "target_text": "", "reference_path": "", "reference_text": ""}, "melody_path and target_text"),
    ],
)
def test_unbound_special_inference_workflow_reports_required_input(
    backend: str, node_type: str, empty: dict[str, str], message: str
) -> None:
    graph = _graph(backend)
    _node(graph, node_type)["params"].update(empty)

    with pytest.raises(ConfigError, match=message):
        compile_graph_spec(graph, project_root=ROOT)


@pytest.mark.parametrize(
    ("backend", "node_type"),
    [
        ("lada_band", "lada_band_condition"),
        ("musecoco", "musecoco_attributes"),
        ("nsynth", "nsynth_reconstruction"),
        ("prompt_singer", "prompt_singer_score"),
        ("vidmuse", "vidmuse_video"),
        ("yingmusic_singer", "yingmusic_singer_song"),
        ("yingmusic_singer_v1", "yingmusic_singer_v1_song"),
    ],
)
def test_special_inference_workflow_compiles_after_binding_required_input(
    tmp_path: Path, backend: str, node_type: str, bind_lada_codec
) -> None:
    graph = _graph(backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    params = _node(graph, node_type)["params"]
    audio = _silent_wav(tmp_path / "conditioning.wav")
    tokens = tmp_path / "vocal_tokens.npy"
    np = pytest.importorskip("numpy")
    np.save(tokens, np.zeros(25, dtype=np.int64))

    bindings = {
        "lada_band": {"vocal_tokens_path": str(tokens)},
        "musecoco": {"prompt": "A slow minor-key waltz for piano and strings."},
        "nsynth": {"source_audio": str(audio)},
        "prompt_singer": {
            "phones": "n_zh i_zh",
            "phone_durations": "0.2 0.3",
            "notes": "60 62",
            "prompt": "a female singer with a high, clear voice",
        },
        "yingmusic_singer": {
            "melody_path": str(audio),
            "target_text": "la la",
            "reference_text": "la la",
        },
        "yingmusic_singer_v1": {
            "melody_path": str(audio),
            "target_text": "la la",
            "reference_path": str(audio),
            "reference_text": "la la",
        },
    }
    binding = (
        {"video_path": str(_video(tmp_path / "conditioning.mp4"))}
        if backend == "vidmuse"
        else bindings[backend]
    )
    params.update(binding)

    config = compile_graph_spec(graph, project_root=ROOT).config
    assert config.run_mode == "generate"
    assert config.trainer.backend == backend
