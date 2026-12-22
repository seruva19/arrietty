import json
import struct
import wave
from pathlib import Path

import mido
import pytest
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.api_magenta_rt import FRAME_BYTES, FRAME_SAMPLES, PcmRing
from arrietty.config import ConfigError, RunConfig
from arrietty.config_magenta_rt import VARIANTS
from arrietty.graph_compile import compile_graph_spec
from arrietty.model_backends.registry import get_backend_module
from arrietty.training.magenta_rt import PRESET_FILE, _midi_frames, generate_magenta_rt, train_magenta_rt
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("mode", ["training", "inference", "inference-review"])
def test_saved_workflows_compile(variant, mode):
    suffix = "" if variant == "mrt2_small" else f"-{variant}"
    graph = json.loads((ROOT / "configs/magenta_rt" / f"workflow-{mode}{suffix}.json").read_text(encoding="utf-8"))
    compiled = compile_graph_spec(graph, project_root=ROOT)
    assert compiled.config.trainer.backend == "magenta_rt"
    assert compiled.config.trainer.model_variant == variant
    assert compiled.config.run_mode == ("train" if mode == "training" else "generate")
    assert compiled.config.magenta_rt.frames == 100


def test_ring_roundtrip_and_backpressure():
    ring = PcmRing(capacity=2)
    frames = [bytes([index]) * FRAME_BYTES for index in range(3)]
    assert ring.pop() is None
    ring.push(frames[0])
    ring.push(frames[1])
    with pytest.raises(BufferError):
        ring.push(frames[2])
    assert ring.pop() == frames[0]
    with pytest.raises(ValueError):
        ring.push(b"partial")
    ring.push(frames[2])
    assert [ring.pop(), ring.pop(), ring.pop()] == [frames[1], frames[2], None]


def test_websocket_duplex_transport():
    route = "/api/magenta-rt/mock/stream"
    frame = struct.pack("<hh", 1200, -800) * FRAME_SAMPLES
    client = TestClient(create_app(ROOT, trusted_test_client=True))
    with client.websocket_connect(route) as socket:
        assert socket.receive_json() == {
            "type": "ready", "engine": "mock", "variant": "mrt3_base", "sample_rate": 48000,
            "channels": 2, "format": "pcm_s16le", "frame_ms": 40, "frame_bytes": 7680,
        }
        socket.send_bytes(b"partial")
        assert socket.receive_json()["type"] == "error"
        socket.send_bytes(frame)
        assert socket.receive_bytes() == struct.pack("<hh", 300, -200) * FRAME_SAMPLES
        socket.send_json({"type": "midi", "note": 60, "velocity": 100})
        assert socket.receive_json()["type"] == "midi_ack"
        socket.send_bytes(frame)
        socket.send_bytes(frame)
        assert socket.receive_bytes() == socket.receive_bytes() == struct.pack("<hh", 600, -400) * FRAME_SAMPLES
        socket.send_json({"type": "midi", "note": 60, "velocity": 0})
        assert socket.receive_json()["type"] == "midi_ack"
        socket.send_bytes(frame)
        assert socket.receive_bytes() == struct.pack("<hh", 300, -200) * FRAME_SAMPLES


def test_midi_frame_quantization(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=500)
    track = midi.add_track()
    track.append(mido.Message("note_on", note=64, velocity=100, time=0))
    track.append(mido.Message("note_off", note=64, time=80))
    path = tmp_path / "keys.mid"
    midi.save(path)
    assert [notes[64] for notes in _midi_frames(path, 3)] == [2, 1, 0]


def test_conditioning_fit_reload_and_generate(tmp_path):
    manifest = tmp_path / "captions.csv"
    manifest.write_text("caption\nFunk bass\nJazz piano\nJazz piano\n", encoding="utf-8")
    payload = {
        "project_name": "magenta-rt-contract",
        "output_dir": str(tmp_path),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {
            "backend": "magenta_rt", "model_variant": "mrt2_small",
            "device": "cpu", "checkpoints_dir": str(tmp_path / "assets"),
        },
        "magenta_rt": {"engine": "mock", "frames": 2},
    }
    callbacks = {"run_dir": tmp_path, "log_event": lambda *_: None, "update_metrics": lambda *_: None}
    config = RunConfig.from_dict(payload, base_dir=tmp_path)
    contract = get_backend_module("magenta_rt").RUNTIME_CONTRACT
    assert contract["train"][2] == train_magenta_rt.__name__
    assert contract["generate"][2] == generate_magenta_rt.__name__
    train_magenta_rt(config, **callbacks)
    preset = tmp_path / "final_adapter" / PRESET_FILE
    assert json.loads(preset.read_text(encoding="utf-8"))["prompt"] == "Jazz piano"
    config = RunConfig.from_dict({
        **payload, "run_mode": "generate", "eval": {"adapter_path": str(preset.parent)},
    }, base_dir=tmp_path)
    generate_magenta_rt(config, **callbacks)
    with wave.open(str(tmp_path / "magenta_rt.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (48000, 2, 2, 3840)
        assert any(wav.readframes(3840))
    preset.write_text('{"kind":"lora"}', encoding="utf-8")
    with pytest.raises(ConfigError, match="incompatible"):
        generate_magenta_rt(config, **callbacks)


def test_managed_workflow_lifecycle(tmp_path):
    manifest = tmp_path / "captions.csv"
    manifest.write_text("caption\nAmbient strings\n", encoding="utf-8")
    manager = TrainerManager(tmp_path)

    def run(mode, configure):
        graph = json.loads((ROOT / "configs/magenta_rt" / f"workflow-{mode}.json").read_text(encoding="utf-8"))
        nodes = {node["id"]: node["params"] for node in graph["nodes"]}
        configure(nodes)
        config = compile_graph_spec(graph, project_root=tmp_path).config
        config.output_dir = tmp_path / "runs"
        record = manager.start_run(config)
        receipt = manager.wait_for_run(record.run_id)
        assert receipt["status"] == "completed", receipt.get("error")
        return record.output_dir

    training = run("training", lambda nodes: nodes["dataset-source"].update(manifest_csv=str(manifest)))
    preset = training / "final_adapter" / PRESET_FILE
    assert preset.is_file()

    def configure_inference(nodes):
        nodes["condition"].update(engine="mock")
        nodes["checkpoint-stack"].update(selected_checkpoint_path=str(preset))

    generated = run("inference", configure_inference)
    assert list(generated.rglob("*.wav"))
