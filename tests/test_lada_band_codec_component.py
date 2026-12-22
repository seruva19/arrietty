from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import pytest

from arrietty import lada_band_codec_component as component
from arrietty.owned_process import OwnedProcessCancelled


def _write_tokens(path: Path, values: tuple[int, ...]) -> None:
    header = repr({"descr": "<i8", "fortran_order": False, "shape": (len(values),)}).encode("ascii")
    padding = (-10 - len(header) - 1) % 16
    header += b" " * padding + b"\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
                     + b"".join(struct.pack("<q", value) for value in values))


def _setup_run(tmp_path, monkeypatch):
    root = tmp_path / "component"
    repo = root / "mucodec"
    repo.mkdir(parents=True)
    source = tmp_path / "vocal.wav"
    source.write_bytes(b"input")
    python = tmp_path / "codec-python"
    python.write_bytes(b"python")
    predictor = tmp_path / "predictor-python"
    predictor.write_bytes(b"python")
    identity = {"prefix": str(tmp_path / "codec-env"), "source_revision": "source",
                "weights_revision": "weights"}
    monkeypatch.setattr(component, "codec_component_status", lambda root: {"metadata_ready": True})
    monkeypatch.setattr(component, "_manifest", lambda root: {"python": str(python), "repo": str(repo),
                        "identity": identity, "identity_sha256": "component-identity"})
    monkeypatch.setattr(component, "_prefix_probe", lambda *args: str(tmp_path / "predictor-env"))
    return root, source, predictor, identity


def _success(directory: Path, identity: dict, values=(0, 123), *, write_output=True) -> None:
    output = directory / "vocal.npy"
    if write_output:
        _write_tokens(output, values)
    envelope = {"protocol_version": component.PROTOCOL_VERSION, "ok": True, "operation": "encode-vocal",
                "result": {"outputs": {"output": str(output)}, "source_samples": 1920,
                           "sample_rate": 48000, "token_frames": 2,
                           "encoder_frame_policy": "floor(seconds*25)+1",
                           "source_revision": identity["source_revision"],
                           "weights_revision": identity["weights_revision"]}}
    (directory / "result.json").write_text(json.dumps(envelope), encoding="utf-8")
    (directory / "codec.process.json").write_text(json.dumps({"returncode": 0, "capture_errors": []}), encoding="utf-8")


def test_owned_run_requires_fresh_directory_and_valid_current_output(tmp_path, monkeypatch):
    root, source, predictor, identity = _setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(component, "_capture_command", lambda python, command, directory, name, cancel: _success(directory, identity))
    directory = tmp_path / "run"
    result = component.run_codec_component(root, "encode-vocal", {"input": str(source)},
                                           run_dir=directory, predictor_python=predictor)
    assert result["result"]["source_samples"] == 1920
    assert (directory / "request.json").is_file()
    with pytest.raises(FileExistsError):
        component.run_codec_component(root, "encode-vocal", {"input": str(source)},
                                      run_dir=directory, predictor_python=predictor)


@pytest.mark.parametrize("failure", ["nonzero", "missing", "out_of_range", "wrong_identity"])
def test_failed_child_or_invalid_output_never_returns_success(tmp_path, monkeypatch, failure):
    root, source, predictor, identity = _setup_run(tmp_path, monkeypatch)
    def capture(python, command, directory, name, cancel):
        _success(directory, identity, values=(0, 16384) if failure == "out_of_range" else (0, 123),
                 write_output=failure != "missing")
        if failure == "nonzero":
            raise subprocess.CalledProcessError(1, command)
        if failure == "wrong_identity":
            path = directory / "result.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["result"]["source_revision"] = "old"
            path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(component, "_capture_command", capture)
    directory = tmp_path / "run"
    with pytest.raises(component.CodecComponentError):
        component.run_codec_component(root, "encode-vocal", {"input": str(source)},
                                      run_dir=directory, predictor_python=predictor)
    assert (directory / "request.json").is_file()


def test_cancellation_propagates_and_preserves_request(tmp_path, monkeypatch):
    root, source, predictor, _ = _setup_run(tmp_path, monkeypatch)
    def cancel(*args):
        raise OwnedProcessCancelled("cancelled")
    monkeypatch.setattr(component, "_capture_command", cancel)
    directory = tmp_path / "run"
    with pytest.raises(OwnedProcessCancelled):
        component.run_codec_component(root, "encode-vocal", {"input": str(source)},
                                      run_dir=directory, predictor_python=predictor)
    assert (directory / "request.json").is_file()


def test_same_predictor_environment_is_rejected_before_codec(tmp_path, monkeypatch):
    root, source, predictor, identity = _setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(component, "_prefix_probe", lambda *args: identity["prefix"])
    monkeypatch.setattr(component, "_capture_command", lambda *args: pytest.fail("codec started"))
    with pytest.raises(component.CodecComponentError, match="separate"):
        component.run_codec_component(root, "encode-vocal", {"input": str(source)},
                                      run_dir=tmp_path / "run", predictor_python=predictor)


def test_duplicate_result_keys_are_rejected(tmp_path):
    path = tmp_path / "result.json"
    path.write_text('{"ok":true,"ok":false}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        component._read_json(path)


def test_pair_failure_retains_previously_written_output(tmp_path, monkeypatch):
    from arrietty import lada_band_codec as bridge
    monkeypatch.setattr(bridge, "_read_audio", lambda path: (object(), 1920))
    monkeypatch.setattr(bridge, "_encode_waveform", lambda codec, waveform, samples: __import__("numpy").zeros(2, dtype="int64"))
    original_save = bridge._save_npy_exclusive
    def fail_second(path, tokens):
        if path.name == "second.npy":
            raise OSError("cannot write second output")
        original_save(path, tokens)
    monkeypatch.setattr(bridge, "_save_npy_exclusive", fail_second)
    first, second, manifest = tmp_path / "first.npy", tmp_path / "second.npy", tmp_path / "pair.csv"
    with pytest.raises(OSError, match="second output"):
        bridge.encode_pair(object(), Path("v.wav"), Path("a.wav"), first, second, manifest)
    assert first.is_file()
    assert not manifest.exists()
