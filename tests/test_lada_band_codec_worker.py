"""Protocol regression tests; no codec imports, weights, audio or GPU required."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from arrietty import lada_band_codec_worker as worker


def request(tmp_path: Path, operation: str = "encode-vocal") -> dict:
    repo = tmp_path / "codec"
    repo.mkdir(exist_ok=True)
    audio = tmp_path / "vocal.wav"
    audio.write_bytes(b"protocol fixture; never decoded")
    common = {"protocol_version": 1, "operation": operation, "mucodec_repo": str(repo)}
    if operation == "encode-vocal":
        return {**common, "input": str(audio), "output": str(tmp_path / "vocal.npy")}
    tokens = tmp_path / "tokens.npy"
    tokens.write_bytes(b"protocol fixture; never loaded")
    return {**common, "tokens": str(tokens), "output": str(tmp_path / "decoded.wav"),
            "source_samples": 144_001}


@pytest.mark.parametrize("field,value", [
    ("protocol_version", True), ("protocol_version", 2),
    ("operation", "download-weights"), ("operation", []),
    ("device", "cuda:0; echo bad"), ("input", "relative.wav"),
    ("output", "relative.npy"), ("output", ""), ("unexpected", 1),
])
def test_rejects_invalid_fields_before_any_model_import(tmp_path, field, value):
    value_request = request(tmp_path)
    value_request[field] = value
    with pytest.raises((ValueError, FileExistsError)):
        worker.validate_request(value_request)


def test_paths_defaults_and_no_overwrite(tmp_path):
    value = request(tmp_path)
    validated = worker.validate_request(value)
    assert validated["device"] == "cuda:0"
    assert validated["output"] == tmp_path / "vocal.npy"
    validated["output"].write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        worker.validate_request(value)
    assert validated["output"].read_bytes() == b"keep"


def test_pair_rejects_output_alias_and_vendor_tree_output(tmp_path):
    base = request(tmp_path)
    value = {key: base[key] for key in ("protocol_version", "mucodec_repo")}
    second = tmp_path / "accompaniment.wav"
    second.write_bytes(b"fixture")
    value.update(operation="encode-pair", vocal=base["input"], accompaniment=str(second),
                 vocal_output=base["output"], accompaniment_output=base["output"],
                 manifest=str(tmp_path / "rows.csv"))
    with pytest.raises(ValueError, match="distinct"):
        worker.validate_request(value)
    value["accompaniment_output"] = str(Path(base["mucodec_repo"]) / "a.npy")
    with pytest.raises(ValueError, match="source tree"):
        worker.validate_request(value)


@pytest.mark.parametrize("changes", [
    {"source_samples": True}, {"source_samples": 0}, {"seed": -1}, {"seed": True},
    {"steps": 0}, {"steps": 1.5}, {"duration_seconds": 3},
])
def test_decode_rejects_invalid_or_ambiguous_length_options(tmp_path, changes):
    value = request(tmp_path, "decode-tokens")
    value.update(changes)
    with pytest.raises(ValueError):
        worker.validate_request(value)


@pytest.mark.parametrize("duration", [float("nan"), float("inf"), 0, -1, True, 1e-10, 1e308])
def test_decode_rejects_nonfinite_or_subsample_duration(tmp_path, duration):
    value = request(tmp_path, "decode-tokens")
    value.pop("source_samples")
    value["duration_seconds"] = duration
    with pytest.raises(ValueError):
        worker.validate_request(value)


def test_decode_preserves_exact_source_samples(tmp_path):
    value = worker.validate_request(request(tmp_path, "decode-tokens"))
    assert value["source_samples"] == 144_001
    assert value["seed"] == 0 and value["steps"] == 20


@pytest.mark.parametrize("payload", [
    '{"protocol_version":1,"protocol_version":1}', '{"duration_seconds":NaN}',
])
def test_json_parser_rejects_duplicates_and_nan(tmp_path, payload):
    path = tmp_path / "request.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        worker.read_request(path)


def test_worker_reports_failure_without_executing_codec(tmp_path, monkeypatch):
    path, result = tmp_path / "request.json", tmp_path / "result.json"
    value = request(tmp_path)
    value["operation"] = "download-weights"
    path.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(worker, "execute_request", lambda _: pytest.fail("model boundary reached"))
    assert worker.main(["--request", str(path), "--result", str(result)]) == 1
    envelope = json.loads(result.read_text(encoding="utf-8"))
    assert envelope["ok"] is False
    assert envelope["error"]["type"] == "ValueError"


@pytest.mark.parametrize("changes", [
    {"operation": "download-weights"}, {"protocol_version": 2},
    {"unknown": 1}, {"input": "missing-relative.wav"},
])
def test_invalid_request_cannot_publish_error_inside_declared_source_tree(tmp_path, monkeypatch, capsys, changes):
    value = request(tmp_path)
    value.update(changes)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    result = Path(value["mucodec_repo"]) / "error.json"
    monkeypatch.setattr(worker, "execute_request", lambda _: pytest.fail("model boundary reached"))
    assert worker.main(["--request", str(path), "--result", str(result)]) == 2
    assert not result.exists()
    assert "refused result publication" in capsys.readouterr().err


@pytest.mark.parametrize("changes", [{"protocol_version": 2}, {"unknown": 1}, {"input": "missing.wav"}])
def test_invalid_request_with_known_root_can_publish_external_error(tmp_path, monkeypatch, changes):
    value = request(tmp_path)
    value.update(changes)
    path, result = tmp_path / "request.json", tmp_path / "external-error.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(worker, "execute_request", lambda _: pytest.fail("model boundary reached"))
    assert worker.main(["--request", str(path), "--result", str(result)]) == 1
    assert json.loads(result.read_text(encoding="utf-8"))["ok"] is False


@pytest.mark.parametrize("payload", ['{"operation":"encode-vocal"}', '{broken',
                                        '{"mucodec_repo":"/a","mucodec_repo":"/b"}'])
def test_unestablished_source_root_fails_closed_without_any_receipt(tmp_path, monkeypatch, capsys, payload):
    path, result = tmp_path / "request.json", tmp_path / "result.json"
    path.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(worker, "execute_request", lambda _: pytest.fail("model boundary reached"))
    assert worker.main(["--request", str(path), "--result", str(result)]) == 2
    assert not result.exists()
    diagnostic = capsys.readouterr().err
    assert "refused result publication" in diagnostic
    assert len(diagnostic) < 700


def test_codec_root_cannot_traverse_symlink_parent(tmp_path, monkeypatch, capsys):
    value = request(tmp_path)
    actual = tmp_path / "actual"
    (actual / "codec").mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(actual, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlink creation unavailable")
    value["mucodec_repo"] = str(link / "codec")
    with pytest.raises(ValueError, match="symlink directory"):
        worker.validate_request(value)
    path, result = tmp_path / "request.json", tmp_path / "result.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(worker, "execute_request", lambda _: pytest.fail("model boundary reached"))
    assert worker.main(["--request", str(path), "--result", str(result)]) == 2
    assert not result.exists()
    assert "symlink directory" in capsys.readouterr().err


def test_worker_result_cannot_mutate_vendor_source_tree(tmp_path, monkeypatch):
    value = request(tmp_path)
    value["output"] = str(tmp_path / "output.npy")
    path = tmp_path / "request.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(worker, "execute_request", lambda _: pytest.fail("model boundary reached"))
    result = Path(value["mucodec_repo"]) / "result.json"
    assert worker.main(["--request", str(path), "--result", str(result)]) == 2
    assert not result.exists()


def test_worker_success_envelope_records_operation_and_outputs(tmp_path, monkeypatch):
    value = request(tmp_path)
    path, result = tmp_path / "request.json", tmp_path / "result.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    metadata = {"outputs": {"output": value["output"]}, "source_samples": 48_001,
                "encoder_frame_policy": "floor(seconds*25)+1"}
    monkeypatch.setattr(worker, "execute_request", lambda _: metadata)
    assert worker.main(["--request", str(path), "--result", str(result)]) == 0
    envelope = json.loads(result.read_text(encoding="utf-8"))
    assert envelope == {"protocol_version": 1, "operation": "encode-vocal", "ok": True, "result": metadata}


def test_compatibility_script_exports_installed_helpers():
    from arrietty import lada_band_codec as bridge

    spec = importlib.util.spec_from_file_location("compat_lada_codec", "scripts/prepare_lada_band_codec.py")
    assert spec and spec.loader
    compat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compat)
    assert compat.encode_pair is bridge.encode_pair
    assert compat._validated_tokens is bridge._validated_tokens
    assert compat.main is bridge.main
    args = compat._parser().parse_args(["--device", "cpu", "decode-tokens", "--tokens", "t.npy",
                                       "--output", "o.wav", "--duration-seconds", "3", "--steps", "2"])
    assert (args.duration_seconds, args.steps, args.seed) == (3, 2, 0)
