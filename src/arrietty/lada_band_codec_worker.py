"""One-request file protocol for an isolated authentic MuCodec interpreter.

Run ``python -m arrietty.lada_band_codec_worker --request /abs/request.json
--result /abs/result.json``. Protocol v1 is a flat JSON object with common
``protocol_version``, ``operation``, ``mucodec_repo`` and optional ``device``.
Operation fields match the compatibility CLI with underscores, except decode
requires exactly one of ``source_samples`` (48 kHz) or ``duration_seconds``.
No operation downloads assets or invokes a shell. Validate before model import.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 65_536
OPERATIONS = {
    "encode-pair": ({"vocal", "accompaniment", "vocal_output", "accompaniment_output", "manifest"},
                    {"preprocess_preset", "preprocess_seed"}),
    "encode-vocal": ({"input", "output"}, set()),
    "decode-tokens": ({"tokens", "output"}, {"steps", "seed", "source_samples", "duration_seconds"}),
}
COMMON_REQUIRED = {"protocol_version", "operation", "mucodec_repo"}
COMMON_OPTIONAL = {"device"}


def _path(value: Any, name: str, *, exists: bool, suffix: str | None = None) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be a non-empty absolute path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be an absolute path without parent traversal")
    if path.is_symlink():
        raise ValueError(f"{name} cannot be a symlink")
    if suffix and path.suffix.lower() != suffix:
        raise ValueError(f"{name} must have {suffix} extension")
    if exists and not path.is_file():
        raise ValueError(f"{name} must be an existing regular file")
    if not exists and path.exists():
        raise FileExistsError(f"refusing to overwrite existing {name}: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"{name} cannot traverse a symlink directory")
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"{name} parent must be a directory")
    return path.resolve()


def _integer(value: Any, name: str, *, minimum: int = 0, maximum: int = 2**63 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _declared_codec_root(value: Any) -> Path:
    """Establish the protected source root even when other fields are invalid."""
    repo_value = value.get("mucodec_repo") if type(value) is dict else None
    if not isinstance(repo_value, str) or not repo_value or "\x00" in repo_value:
        raise ValueError("mucodec_repo must be an absolute directory path")
    repo = Path(repo_value)
    if not repo.is_absolute() or ".." in repo.parts or repo.is_symlink() or not repo.is_dir():
        raise ValueError("mucodec_repo must be an existing absolute non-symlink directory")
    if any(parent.is_symlink() for parent in repo.parents):
        raise ValueError("mucodec_repo cannot traverse a symlink directory")
    return repo.resolve()


def validate_request(value: Any) -> dict[str, Any]:
    """Validate protocol, concrete paths, aliases and options without ML imports."""
    if type(value) is not dict or not all(isinstance(k, str) for k in value):
        raise ValueError("request must be a JSON object")
    if type(value.get("protocol_version")) is not int or value["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("unsupported codec protocol_version")
    operation = value.get("operation")
    if not isinstance(operation, str) or operation not in OPERATIONS:
        raise ValueError("unsupported codec operation (downloads are not supported)")
    required, optional = OPERATIONS[operation]
    missing = (COMMON_REQUIRED | required) - value.keys()
    extra = value.keys() - (COMMON_REQUIRED | COMMON_OPTIONAL | required | optional)
    if missing or extra:
        raise ValueError(f"invalid request fields: missing={sorted(missing)}, unknown={sorted(extra)}")
    result = dict(value)
    repo = _declared_codec_root(value)
    result["mucodec_repo"] = repo
    device = result.setdefault("device", "cuda:0")
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda:[0-9]+", device):
        raise ValueError("device must be cpu or cuda:<index>")
    if operation == "encode-pair":
        inputs = {"vocal": None, "accompaniment": None}
        outputs = {"vocal_output": ".npy", "accompaniment_output": ".npy", "manifest": ".csv"}
        if result.setdefault("preprocess_preset", "none") not in ("none", "s1", "s2"):
            raise ValueError("unknown preprocessing preset")
        _integer(result.setdefault("preprocess_seed", 0), "preprocess_seed")
    elif operation == "encode-vocal":
        inputs, outputs = {"input": None}, {"output": ".npy"}
    else:
        inputs, outputs = {"tokens": ".npy"}, {"output": ".wav"}
        _integer(result.setdefault("steps", 20), "steps", minimum=1)
        _integer(result.setdefault("seed", 0), "seed")
        if ("source_samples" in result) == ("duration_seconds" in result):
            raise ValueError("decode requires exactly one of source_samples or duration_seconds")
        if "source_samples" in result:
            _integer(result["source_samples"], "source_samples", minimum=1)
        else:
            duration = result["duration_seconds"]
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                raise ValueError("duration_seconds must be finite and positive")
            if not math.isfinite(duration * 48_000):
                raise ValueError("duration_seconds exceeds finite sample range")
            if round(duration * 48_000) <= 0:
                raise ValueError("duration_seconds must contain at least one sample")
    paths = []
    for name, suffix in inputs.items():
        result[name] = _path(result[name], name, exists=True, suffix=suffix)
        paths.append(result[name])
    for name, suffix in outputs.items():
        result[name] = _path(result[name], name, exists=False, suffix=suffix)
        paths.append(result[name])
        if result[name].is_relative_to(repo.resolve()):
            raise ValueError("outputs cannot be placed inside the verified codec source tree")
    if len(set(paths)) != len(paths):
        raise ValueError("input and output paths must be distinct")
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON request key: {key}")
        result[key] = value
    return result


def _read_request_document(path: Path) -> Any:
    path = _path(str(path), "request", exists=True, suffix=".json")
    if path.stat().st_size > MAX_REQUEST_BYTES:
        raise ValueError("codec request exceeds size limit")
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")
    return json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=_unique_object, parse_constant=reject_constant)


def read_request(path: Path) -> dict[str, Any]:
    return validate_request(_read_request_document(path))


def execute_request(request: dict[str, Any]) -> dict[str, Any]:
    """Run only a validated request; this is the sole model-import boundary."""
    from arrietty import lada_band_codec as bridge

    # Validate decode shape/range before loading the codec stack.
    if request["operation"] == "decode-tokens":
        ids = bridge.validate_token_array(bridge.np.load(request["tokens"], allow_pickle=False))
        target = request.get("source_samples") or bridge.requested_samples(request["duration_seconds"])
        if ids.size * bridge.SAMPLE_RATE // bridge.FRAME_RATE < target:
            raise ValueError("decode token sequence cannot cover requested output samples")
    codec = bridge.load_codec(request["mucodec_repo"], request["device"])
    operation = request["operation"]
    metadata: dict[str, Any] = {"encoder_frame_policy": bridge.ENCODER_FRAME_POLICY,
                                "source_revision": bridge.MUCODEC_SOURCE_REVISION,
                                "weights_revision": bridge.WEIGHTS_REVISION}
    if operation == "encode-pair":
        metadata.update(bridge.encode_pair(codec, request["vocal"], request["accompaniment"],
                        request["vocal_output"], request["accompaniment_output"], request["manifest"],
                        request["preprocess_preset"], request["preprocess_seed"]))
        names = ("vocal_output", "accompaniment_output", "manifest")
    elif operation == "encode-vocal":
        ids, samples = bridge.encode_audio(codec, request["input"])
        bridge._save_npy_exclusive(request["output"], ids)
        metadata.update({"source_samples": samples, "sample_rate": bridge.SAMPLE_RATE,
                         "token_frames": int(ids.size)})
        names = ("output",)
    else:
        source_samples = request.get("source_samples")
        duration = source_samples / bridge.SAMPLE_RATE if source_samples else request["duration_seconds"]
        metadata.update(bridge.decode_tokens(codec, request["tokens"], request["output"],
                        request["steps"], duration, request["seed"], source_samples=source_samples))
        names = ("output",)
    return {"outputs": {name: str(request[name]) for name in names}, **metadata}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result_path = _path(str(args.result), "result", exists=False, suffix=".json")
        document = _read_request_document(args.request)
        # Establish source-tree protection before full request validation. An
        # invalid version/operation/path must never turn its error receipt into
        # a write inside the declared codec tree.
        repo = _declared_codec_root(document)
        if result_path.is_relative_to(repo):
            raise ValueError("result cannot be placed inside the verified codec source tree")
    except Exception as exc:
        print(f"codec worker refused result publication: {type(exc).__name__}: {str(exc)[:512]}", file=sys.stderr)
        return 2
    envelope: dict[str, Any] = {"protocol_version": PROTOCOL_VERSION, "ok": False}
    unsafe_result = False
    try:
        request = validate_request(document)
        # Reject collisions before a codec can run or publish any artifact.
        if result_path in (value for value in request.values() if isinstance(value, Path)):
            unsafe_result = True
            raise ValueError("result path must be distinct from all request paths")
        envelope["operation"] = request["operation"]
        envelope["result"] = execute_request(request)
        envelope["ok"] = True
    except Exception as exc:
        envelope["error"] = {"type": type(exc).__name__, "message": str(exc)}
    if unsafe_result:
        # Publishing even an error envelope here would itself violate the
        # source-tree or output-alias restriction. No result is created.
        print("codec worker refused result publication: result aliases a request path", file=sys.stderr)
        return 2
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("x", encoding="utf-8") as handle:
        json.dump(envelope, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return 0 if envelope["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
