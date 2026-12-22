"""Managed, isolated LaDA-Band MuCodec companion.

Provision an independent virtual environment with the ``lada-band-codec`` extra
and the candidate CUDA profile, then use this module's ``stage-source`` and
``attach`` commands. Attachment verifies metadata and pinned bytes; it does not
prove imports, codec execution, or compatibility. See ``--help`` for arguments.
The environment, source tree and receipts are retained on failure.
"""

from __future__ import annotations

import argparse
import ast
import csv
import ctypes
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import sysconfig
import threading
import time
import uuid
import wave
import zipfile
from pathlib import Path
from typing import Any, Callable

from arrietty import __version__
from arrietty.lada_band_codec_worker import PROTOCOL_VERSION, validate_request
from arrietty.owned_process import _posix_group_has_live_members, run_owned_process

MANIFEST_NAME = "lada-band-codec-component.json"
MANIFEST_FORMAT = "arrietty.lada-band-codec-component/v1"
MAX_JSON_BYTES = 4 * 1024 * 1024
LOG_LIMIT = 1024 * 1024
REQUIRED_DISTRIBUTIONS = {
    "fairseq-fixed": "0.12.3.1",
    "torch": "2.8.0+cu128",
    "torchaudio": "2.8.0+cu128",
}
DEPENDENCY_PACKAGES = {"fairseq-fixed": "fairseq", "torch": "torch", "torchaudio": "torchaudio"}
PACKAGE_FILES = (
    "__init__.py", "assets/lada_band.py", "lada_band_codec.py",
    "lada_band_codec_worker.py", "lada_band_codec_component.py", "owned_process.py",
)
OUTPUT_NAMES = {
    "encode-vocal": {"output": "vocal.npy"},
    "encode-pair": {"vocal_output": "vocal.npy", "accompaniment_output": "accompaniment.npy", "manifest": "pair.csv"},
    "decode-tokens": {"output": "accompaniment.wav"},
}


class CodecComponentError(RuntimeError):
    """A component or owned invocation is unavailable or failed."""


def default_component_root() -> Path:
    from arrietty.backend_environments import default_environment_root

    return default_environment_root() / "components" / "lada-band-codec"


def _absolute(path: str | Path) -> Path:
    result = Path(path).expanduser()
    if not result.is_absolute() or ".." in result.parts:
        raise ValueError(f"path must be absolute without parent traversal: {result}")
    return result


def _no_symlinks(path: Path) -> None:
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"path cannot traverse symlinks: {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stat(path: Path) -> dict[str, int]:
    value = path.stat()
    return {"size": value.st_size, "mtime_ns": value.st_mtime_ns,
            "ctime_ns": value.st_ctime_ns, "dev": value.st_dev, "ino": value.st_ino}


def _file_identity(path: Path, *, digest: bool = True) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required file is missing: {path}")
    value: dict[str, Any] = {"path": str(path), "stat": _stat(path)}
    if digest:
        value["sha256"] = _sha256(path)
    return value


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path, *, limit: int = MAX_JSON_BYTES) -> Any:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > limit:
        raise ValueError(f"missing, unsafe, or oversized JSON document: {path}")
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=reject_constant)


def _source_candidate() -> Path:
    package = Path(__file__).resolve().parent
    for candidate in (package / "_vendor" / "MuCodec", package.parents[1] / "vendor" / "MuCodec"):
        if candidate.is_dir():
            return candidate
    raise CodecComponentError("MuCodec source is absent from the installed Arrietty package")


def stage_codec_source(root: str | Path, *, source: str | Path | None = None) -> Path:
    """Copy the pinned shipped snapshot into a new component source directory.

    Run this in the provisioned codec interpreter; it imports the bridge's numpy
    dependency but neither imports nor runs MuCodec, Torch, or fairseq.
    """
    from arrietty import lada_band_codec as bridge

    base = _absolute(root)
    _no_symlinks(base)
    origin = _absolute(source) if source is not None else _source_candidate()
    _no_symlinks(origin)
    bridge.verify_source(origin)
    base.mkdir(parents=True, exist_ok=True)
    target = base / "mucodec"
    target.mkdir()
    for name in (*sorted(bridge.SOURCE_SHA256), "LICENSE", "LICENSE_weights", "UPSTREAM_NOTICE.md"):
        src, dst = origin / name, target / name
        _no_symlinks(src)
        if not src.is_file():
            raise FileNotFoundError(f"missing MuCodec source or notice: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as source_file, dst.open("xb") as target_file:
            shutil.copyfileobj(source_file, target_file)
    bridge.verify_source(target)
    return target


def _normal_name(name: str) -> str:
    import re
    return re.sub(r"[-_.]+", "-", name).lower()


def _distribution_inventory() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inventory: list[dict[str, Any]] = []
    directories: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for dist in metadata.distributions():
        name = _normal_name(dist.metadata.get("Name", ""))
        files = list(dist.files or ())
        metadata_file = next((p for p in files if str(p).replace("\\", "/").endswith(".dist-info/METADATA")), None)
        record_file = next((p for p in files if str(p).replace("\\", "/").endswith(".dist-info/RECORD")), None)
        if not name or name in seen or metadata_file is None or record_file is None:
            raise CodecComponentError(f"incomplete or duplicate installed distribution: {name or 'unknown'}")
        seen.add(name)
        meta_path = Path(dist.locate_file(metadata_file)).absolute()
        record_path = Path(dist.locate_file(record_file)).absolute()
        if not meta_path.resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise CodecComponentError(f"distribution is outside the codec environment: {name}")
        parent = meta_path.parent.parent
        directories[str(parent)] = {"path": str(parent), "stat": _stat(parent)}
        identities = [_file_identity(meta_path), _file_identity(record_path)]
        direct = meta_path.parent / "direct_url.json"
        if direct.exists():
            identities.append(_file_identity(direct))
        inventory.append({"name": name, "version": dist.version, "files": identities})
    return sorted(inventory, key=lambda item: item["name"]), sorted(directories.values(), key=lambda item: item["path"])


def _inspect(repo: Path, output: Path) -> None:
    from arrietty import lada_band_codec as bridge

    if sys.prefix == sys.base_prefix:
        raise CodecComponentError("codec interpreter must be an isolated virtual environment")
    _no_symlinks(repo)
    bridge.verify_source(repo)
    for relative in bridge.WEIGHTS:
        _no_symlinks(repo / relative)
    bridge.verify_weights(repo)
    inventory, directories = _distribution_inventory()
    versions = {item["name"]: item["version"] for item in inventory}
    for name, version in REQUIRED_DISTRIBUTIONS.items():
        if versions.get(name) != version:
            raise CodecComponentError(f"expected {name}=={version}, found {versions.get(name, 'missing')}")
    dependency_entrypoints = {}
    for distribution, package_name in DEPENDENCY_PACKAGES.items():
        dist = metadata.distribution(distribution)
        relative = next((item for item in dist.files or ()
                         if str(item).replace("\\", "/") == f"{package_name}/__init__.py"), None)
        spec = importlib.util.find_spec(package_name)
        if relative is None or spec is None or not spec.origin:
            raise CodecComponentError(f"cannot identify {distribution}'s {package_name} package")
        entrypoint = Path(dist.locate_file(relative)).resolve()
        if Path(spec.origin).resolve() != entrypoint:
            raise CodecComponentError(f"{package_name} import is shadowed outside {distribution}")
        dependency_entrypoints[package_name] = _file_identity(entrypoint)
    package = Path(__file__).resolve().parent
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise CodecComponentError("Arrietty must be installed inside the codec environment, not editable")
    files = {name: _file_identity(package / name) for name in PACKAGE_FILES}
    source = {name: _file_identity(repo / name) for name in bridge.SOURCE_SHA256}
    weights = {name: {**_file_identity(repo / name, digest=False),
                       "sha256": bridge.AUXILIARY_ASSET_PINS[pin][1],
                       "expected_bytes": bridge.AUXILIARY_ASSET_PINS[pin][0]}
               for name, pin in bridge.WEIGHTS.items()}
    value = {
        "prefix": str(Path(sys.prefix).resolve()), "base_prefix": str(Path(sys.base_prefix).resolve()),
        "executable": _file_identity(Path(sys.executable).absolute()),
        "python_version": sys.version, "implementation": sys.implementation.name,
        "cache_tag": sys.implementation.cache_tag, "soabi": sysconfig.get_config_var("SOABI"),
        "package_version": versions.get("arrietty"), "package_files": files,
        "dependency_entrypoints": dependency_entrypoints,
        "distributions": inventory, "distribution_directories": directories,
        "resolution_sha256": _canonical_hash(inventory),
        "protocol_version": PROTOCOL_VERSION, "source_revision": bridge.MUCODEC_SOURCE_REVISION,
        "weights_revision": bridge.WEIGHTS_REVISION, "source": source, "weights": weights,
    }
    _write_json(output, value)


def _prefix_probe(python: Path, output: Path, cancel_requested: Callable[[], bool] | None) -> str:
    script = ("import json,sys; from pathlib import Path; "
              "p=Path(sys.argv[1]); p.open('x',encoding='utf-8').write("
              "json.dumps({'prefix':str(Path(sys.prefix).resolve())}))")
    run_owned_process([str(python), "-I", "-c", script, str(output)], cancel_requested=cancel_requested)
    result = _read_json(output)
    if type(result) is not dict or set(result) != {"prefix"} or not isinstance(result["prefix"], str):
        raise CodecComponentError("invalid predictor interpreter identity")
    return result["prefix"]


def _capture_command(python: Path, command: list[str], directory: Path, name: str,
                     cancel_requested: Callable[[], bool] | None) -> None:
    run_owned_process([str(python), "-I", "-m", "arrietty.lada_band_codec_component", "_capture",
                       "--parent-pid", str(os.getpid()),
                       "--stdout", str(directory / f"{name}.stdout.log"),
                       "--stderr", str(directory / f"{name}.stderr.log"),
                       "--status", str(directory / f"{name}.process.json"), "--", *command],
                      cancel_requested=cancel_requested)


def attach_codec_component(root: str | Path, *, python: str | Path, predictor_python: str | Path,
                           wheel: str | Path, lock: str | Path | None = None,
                           cancel_requested: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Attach a provisioned isolated interpreter to LaDA after full pin checks."""
    base, interpreter, predictor, wheel_path = map(_absolute, (root, python, predictor_python, wheel))
    _no_symlinks(base)
    if not interpreter.is_file() or not predictor.is_file() or not wheel_path.is_file():
        raise ValueError("codec Python, predictor Python, and wheel must exist")
    manifest = base / MANIFEST_NAME
    if manifest.exists():
        raise FileExistsError(f"component is already attached: {manifest}")
    repo = base / "mucodec"
    if not repo.is_dir():
        raise FileNotFoundError("stage the MuCodec source before attaching")
    receipts = base / "receipts" / uuid.uuid4().hex
    receipts.mkdir(parents=True)
    probe_path = receipts / "identity.json"
    run_owned_process([str(interpreter), "-I", "-m", "arrietty.lada_band_codec_component", "_inspect",
                       "--repo", str(repo), "--output", str(probe_path)], cancel_requested=cancel_requested)
    identity = _read_json(probe_path)
    if type(identity) is not dict or identity.get("package_version") != __version__:
        raise CodecComponentError("codec Arrietty version does not match the control package")
    predictor_prefix = _prefix_probe(predictor, receipts / "predictor.json", cancel_requested)
    if os.path.normcase(predictor_prefix) == os.path.normcase(identity["prefix"]):
        raise CodecComponentError("codec and predictor must use separate virtual environments")
    if wheel_path.suffix.lower() != ".whl":
        raise ValueError("wheel must be an Arrietty wheel")
    with zipfile.ZipFile(wheel_path) as archive:
        metadata_names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise CodecComponentError("wheel must contain exactly one distribution metadata file")
        from email.parser import BytesParser
        wheel_metadata = BytesParser().parsebytes(archive.read(metadata_names[0]))
        if (_normal_name(wheel_metadata.get("Name", "")) != "arrietty"
                or wheel_metadata.get("Version") != __version__):
            raise CodecComponentError("wheel distribution identity does not match Arrietty")
        for name, item in identity["package_files"].items():
            if hashlib.sha256(archive.read(f"arrietty/{name}")).hexdigest() != item["sha256"]:
                raise CodecComponentError(f"installed codec package differs from wheel: {name}")
            if _sha256(Path(__file__).resolve().parent / name) != item["sha256"]:
                raise CodecComponentError(f"control and codec package differ: {name}")
    _capture_command(interpreter, [str(interpreter), "-I", "-m", "pip", "check"], receipts,
                     "pip-check", cancel_requested)
    lock_identity = _file_identity(_absolute(lock)) if lock is not None else None
    payload = {"format": MANIFEST_FORMAT, "backend": "lada_band", "component": "mucodec",
               "python": str(interpreter), "repo": str(repo), "wheel": _file_identity(wheel_path),
               "lock": lock_identity, "identity": identity, "receipts": str(receipts),
               "runtime_compatible": None, "codec_proven": False}
    payload["identity_sha256"] = _canonical_hash(payload)
    _write_json(manifest, payload)
    return payload


def _manifest(root: str | Path) -> dict[str, Any]:
    base = _absolute(root)
    _no_symlinks(base)
    value = _read_json(base / MANIFEST_NAME)
    if (type(value) is not dict or value.get("format") != MANIFEST_FORMAT
            or value.get("backend") != "lada_band" or value.get("component") != "mucodec"):
        raise CodecComponentError("invalid LaDA codec component manifest")
    digest = value.get("identity_sha256")
    if not isinstance(digest, str) or digest != _canonical_hash({k: v for k, v in value.items() if k != "identity_sha256"}):
        raise CodecComponentError("LaDA codec component manifest changed")
    if value.get("repo") != str(base / "mucodec"):
        raise CodecComponentError("component source path does not match its root")
    return value


def _check_file_stat(item: dict[str, Any]) -> None:
    path = Path(item["path"])
    if not path.is_file() or _stat(path) != item["stat"]:
        raise CodecComponentError(f"component identity changed: {path}")


def codec_component_status(root: str | Path) -> dict[str, Any]:
    """Cheap metadata readiness; does not re-read model bodies or prove execution."""
    try:
        value = _manifest(root)
        identity = value["identity"]
        if identity["package_version"] != __version__ or identity["protocol_version"] != PROTOCOL_VERSION:
            raise CodecComponentError("package or bridge protocol changed")
        _check_file_stat(identity["executable"])
        _check_file_stat(value["wheel"])
        if value["lock"] is not None:
            _check_file_stat(value["lock"])
        for item in (*identity["package_files"].values(), *identity["source"].values(), *identity["weights"].values()):
            _check_file_stat(item)
        for item in identity["dependency_entrypoints"].values():
            _check_file_stat(item)
        for item in (*identity["source"].values(), *identity["weights"].values()):
            _no_symlinks(Path(item["path"]))
        for name, item in identity["package_files"].items():
            if _sha256(Path(__file__).resolve().parent / name) != item["sha256"]:
                raise CodecComponentError(f"control package changed: {name}")
        for directory in identity["distribution_directories"]:
            if _stat(Path(directory["path"])) != directory["stat"]:
                raise CodecComponentError("installed distribution directory changed")
        for dist in identity["distributions"]:
            for item in dist["files"]:
                _check_file_stat(item)
        return {"installed": True, "metadata_ready": True, "runtime_compatible": None,
                "codec_proven": False, "identity_sha256": value["identity_sha256"]}
    except (OSError, ValueError, KeyError, TypeError, CodecComponentError) as exc:
        return {"installed": (Path(root) / MANIFEST_NAME).is_file(), "metadata_ready": False,
                "runtime_compatible": None, "codec_proven": False, "reason": str(exc)}


def _require_capture_proc() -> None:
    if sys.platform != "linux":
        raise CodecComponentError("POSIX codec capture requires Linux with readable /proc")
    try:
        leader = os.getpid()
        if str(leader) not in os.listdir("/proc"):
            raise ValueError("capture PID missing from /proc")
        with open("/proc/self/stat", encoding="utf-8") as stream:
            value = stream.read()
        fields = value[value.rfind(")") + 2:].split()
        if int(value.split(" ", 1)[0]) != leader or int(fields[2]) != os.getpgrp():
            raise ValueError("capture process identity differs from /proc")
    except (OSError, ValueError, IndexError) as exc:
        raise CodecComponentError("POSIX codec capture requires Linux with readable /proc") from exc


def _arm_capture_parent(parent_pid: int, stopped: list[bool]) -> dict[int, Any]:
    if os.name == "nt":
        return {}  # The existing owning Windows Job kills the inherited tree.
    _require_capture_proc()
    if os.getpgrp() != os.getpid():
        raise CodecComponentError("capture must lead its owned process group")
    previous = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, lambda *_: stopped.__setitem__(0, True))
        if parent_pid <= 1 or os.getppid() != parent_pid:
            raise CodecComponentError("capture parent exited before startup")
        if sys.platform == "linux":
            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
            libc.prctl.restype = ctypes.c_int
            if libc.prctl(1, int(signal.SIGTERM), 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
                raise OSError(ctypes.get_errno(), "cannot bind capture parent lifetime")
        if os.getppid() != parent_pid or stopped[0]:
            raise CodecComponentError("capture parent exited during startup")
        return previous
    except BaseException:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        raise


def _stop_capture_group(seconds: float = 5.0) -> bool:
    """Keep our leader alive (and PGID reserved) until owned descendants stop."""
    if os.name == "nt":
        return False
    leader = os.getpid()
    if os.getpgrp() != leader:
        raise CodecComponentError("capture lost its owned process group")
    if not _posix_group_has_live_members(leader, exclude=leader):
        return False
    os.killpg(leader, signal.SIGTERM)
    deadline = time.monotonic() + seconds
    while _posix_group_has_live_members(leader, exclude=leader):
        if time.monotonic() >= deadline:
            # This also kills this leader: no success receipt can be published.
            os.killpg(leader, signal.SIGKILL)
            raise CodecComponentError("owned capture group survived SIGKILL")
        time.sleep(0.05)
    return True


def _capture(stdout: Path, stderr: Path, status: Path, command: list[str], *, parent_pid: int) -> int:
    if not command:
        raise ValueError("missing captured command")
    stopped = [False]  # Signal handlers must not acquire threading.Event locks.
    previous = _arm_capture_parent(parent_pid, stopped)
    totals = {"stdout": 0, "stderr": 0}
    errors: list[str] = []
    code = -1
    try:
        with stdout.open("xb") as out, stderr.open("xb") as err:
            if stopped[0] or (os.name != "nt" and os.getppid() != parent_pid):
                raise CodecComponentError("capture cancelled before child startup")
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            def drain(stream: Any, destination: Any, key: str) -> None:
                try:
                    while True:
                        block = stream.read(65536)
                        if not block:
                            break
                        remaining = max(0, LOG_LIMIT - totals[key])
                        if remaining and not errors:
                            try:
                                destination.write(block[:remaining])
                            except (OSError, ValueError) as exc:
                                errors.append(f"{key}: {exc}")
                        totals[key] += len(block)
                except (OSError, ValueError) as exc:
                    errors.append(f"{key}: {exc}")
            threads = [threading.Thread(target=drain, args=(process.stdout, out, "stdout"), daemon=True),
                       threading.Thread(target=drain, args=(process.stderr, err, "stderr"), daemon=True)]
            try:
                for thread in threads:
                    thread.start()
                while process.poll() is None:
                    time.sleep(0.05)
                    if stopped[0] or (os.name != "nt" and os.getppid() != parent_pid):
                        stopped[0] = True
                        break
            finally:
                if _stop_capture_group():
                    errors.append("owned descendants required termination")
            code = process.wait(timeout=5.0)
            deadline = time.monotonic() + 5.0
            for thread in threads:
                while thread.is_alive() and time.monotonic() < deadline:
                    thread.join(timeout=0.05)
                    if stopped[0] or (os.name != "nt" and os.getppid() != parent_pid):
                        stopped[0] = True
                if thread.is_alive():
                    errors.append("capture pipe did not close")
            for stream in (process.stdout, process.stderr):
                # A still-blocked daemon reader is released by process exit, not
                # by close(), which can wait indefinitely for its read lock.
                if not any(thread.is_alive() for thread in threads):
                    stream.close()
        if stopped[0] or (os.name != "nt" and os.getppid() != parent_pid):
            errors.append("capture cancelled or parent exited")
        _write_json(status, {"returncode": code, "stdout_bytes": totals["stdout"], "stderr_bytes": totals["stderr"],
                             "log_limit": LOG_LIMIT, "capture_errors": errors})
        return 0 if code == 0 and not errors and not stopped[0] else 1
    finally:
        _stop_capture_group()
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _verify_npy(path: Path, frames: int) -> None:
    with path.open("rb") as handle:
        if handle.read(6) != b"\x93NUMPY":
            raise CodecComponentError(f"invalid token output: {path}")
        major, minor = handle.read(2)
        if (major, minor) == (1, 0):
            length = struct.unpack("<H", handle.read(2))[0]
        elif (major, minor) in ((2, 0), (3, 0)):
            length = struct.unpack("<I", handle.read(4))[0]
        else:
            raise CodecComponentError("unsupported token output format")
        if length > 8192:
            raise CodecComponentError("oversized token header")
        header = ast.literal_eval(handle.read(length).decode("latin1"))
        if (type(header) is not dict or header.get("fortran_order") is not False
                or header.get("shape") != (frames,) or header.get("descr") not in ("<i8", ">i8", "=i8")):
            raise CodecComponentError("token output header does not match the result")
        if path.stat().st_size - handle.tell() != frames * 8:
            raise CodecComponentError("token output is truncated or has trailing data")
        byte_order = ">" if header["descr"].startswith(">") else "<"
        while block := handle.read(8 * 8192):
            if any(value[0] < 0 or value[0] >= 16384 for value in struct.iter_unpack(byte_order + "q", block)):
                raise CodecComponentError("token output contains an out-of-range ID")


def _validate_success(envelope: Any, request: dict[str, Any], directory: Path,
                      identity: dict[str, Any]) -> dict[str, Any]:
    operation = request["operation"]
    if (type(envelope) is not dict or set(envelope) != {"protocol_version", "ok", "operation", "result"}
            or type(envelope["protocol_version"]) is not int or envelope["protocol_version"] != PROTOCOL_VERSION
            or envelope["ok"] is not True or envelope["operation"] != operation or type(envelope["result"]) is not dict):
        raise CodecComponentError("codec child did not produce a valid success envelope")
    result = envelope["result"]
    common_fields = {"outputs", "encoder_frame_policy", "source_revision", "weights_revision", "sample_rate", "token_frames"}
    operation_fields = {
        "encode-vocal": {"source_samples"},
        "encode-pair": {"processed_samples", "crop_start_samples", "preprocess_preset", "preprocess_seed"},
        "decode-tokens": {"samples", "channels", "decoder_seed", "decoder_chunk_seconds"},
    }
    if set(result) != common_fields | operation_fields[operation]:
        raise CodecComponentError("codec result fields do not match the protocol")
    outputs = {name: str(directory / filename) for name, filename in OUTPUT_NAMES[operation].items()}
    if (result.get("outputs") != outputs or result.get("source_revision") != identity["source_revision"]
            or result.get("weights_revision") != identity["weights_revision"]
            or result.get("encoder_frame_policy") != "floor(seconds*25)+1"
            or result.get("sample_rate") != 48000):
        raise CodecComponentError("codec result identity, outputs, or sample rate do not match the request")
    frames = result.get("token_frames")
    if type(frames) is not int or frames <= 0:
        raise CodecComponentError("codec result has invalid token frame count")
    for name, value in outputs.items():
        path = Path(value)
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise CodecComponentError(f"codec output is absent or empty: {path}")
        if path.suffix == ".npy":
            _verify_npy(path, frames)
    if operation in ("encode-vocal", "encode-pair"):
        samples = result.get("source_samples" if operation == "encode-vocal" else "processed_samples")
        if type(samples) is not int or samples <= 0 or frames != samples * 25 // 48000 + 1:
            raise CodecComponentError("codec result sample count and frame count disagree")
        if operation == "encode-pair":
            crop = result["crop_start_samples"]
            if (type(crop) is not int or crop < 0
                    or result["preprocess_preset"] != request.get("preprocess_preset", "none")
                    or result["preprocess_seed"] != request.get("preprocess_seed", 0)):
                raise CodecComponentError("codec pair preprocessing metadata does not match the request")
            if Path(outputs["manifest"]).stat().st_size > 65536:
                raise CodecComponentError("codec pair manifest exceeds the size limit")
            with Path(outputs["manifest"]).open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if (len(rows) != 1 or rows[0].get("vocal_tokens_path") != outputs["vocal_output"]
                    or rows[0].get("accompaniment_tokens_path") != outputs["accompaniment_output"]
                    or rows[0].get("vocal_path") != str(Path(request["vocal"]).resolve())
                    or rows[0].get("accompaniment_path") != str(Path(request["accompaniment"]).resolve())
                    or rows[0].get("preprocess_preset") != result["preprocess_preset"]
                    or rows[0].get("preprocess_seed") != str(result["preprocess_seed"])
                    or rows[0].get("processed_samples") != str(samples)
                    or rows[0].get("crop_start_samples") != str(crop)):
                raise CodecComponentError("codec pair manifest does not identify both current outputs")
    else:
        target = request.get("source_samples")
        if target is None:
            target = round(request["duration_seconds"] * 48000)
        if (result.get("samples") != target or result.get("channels") != 2
                or result.get("decoder_seed") != request.get("seed", 0)
                or result.get("decoder_chunk_seconds") != 40.96):
            raise CodecComponentError("decoded audio metadata does not match the request")
        with wave.open(outputs["output"], "rb") as audio:
            if (audio.getnchannels(), audio.getframerate(), audio.getnframes()) != (2, 48000, target):
                raise CodecComponentError("decoded WAV header does not match the result")
    return result


def run_codec_component(root: str | Path, operation: str, fields: dict[str, Any], *,
                        run_dir: str | Path, predictor_python: str | Path,
                        cancel_requested: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Run one codec operation in a new owned directory and validate its result.

    ``fields`` contains worker inputs/options only; output paths are assigned in
    the new run directory. Failed and cancelled runs remain there as evidence.
    """
    status = codec_component_status(root)
    if not status["metadata_ready"]:
        raise CodecComponentError(f"LaDA codec component unavailable: {status.get('reason')}")
    if operation not in OUTPUT_NAMES or type(fields) is not dict:
        raise ValueError("unsupported codec operation or fields")
    if set(fields) & ({"operation", "protocol_version", "mucodec_repo"} | set(OUTPUT_NAMES[operation])):
        raise ValueError("codec operation, source and output paths are managed by the caller")
    if os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "").lower() in ("1", "y", "yes", "true"):
        raise CodecComponentError("global unsafe Torch weight loading is not supported")
    value = _manifest(root)
    directory, predictor = _absolute(run_dir), _absolute(predictor_python)
    _no_symlinks(directory)
    if directory.is_relative_to(_absolute(root)):
        raise ValueError("codec run directory must be outside the component root")
    directory.mkdir(parents=True, exist_ok=False)
    prefix = _prefix_probe(predictor, directory / "predictor.json", cancel_requested)
    if os.path.normcase(prefix) == os.path.normcase(value["identity"]["prefix"]):
        raise CodecComponentError("codec and predictor must use separate virtual environments")
    request = {"protocol_version": PROTOCOL_VERSION, "operation": operation, "mucodec_repo": value["repo"],
               **fields, **{name: str(directory / filename) for name, filename in OUTPUT_NAMES[operation].items()}}
    validate_request(request)
    request_path, result_path = directory / "request.json", directory / "result.json"
    _write_json(request_path, request)
    python = Path(value["python"])
    command = [str(python), "-I", "-m", "arrietty.lada_band_codec_worker",
               "--request", str(request_path), "--result", str(result_path)]
    try:
        _capture_command(python, command, directory, "codec", cancel_requested)
    except subprocess.CalledProcessError as exc:
        raise CodecComponentError(f"codec process failed; retained evidence: {directory}") from exc
    process = _read_json(directory / "codec.process.json")
    if type(process) is not dict or process.get("returncode") != 0 or process.get("capture_errors") != []:
        raise CodecComponentError(f"codec process did not exit successfully: {directory}")
    result = _validate_success(_read_json(result_path, limit=65536), request, directory, value["identity"])
    return {"result": result, "run_dir": str(directory), "component_identity": value["identity_sha256"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage-source", help="Copy the pinned installed MuCodec source into the component root.")
    stage.add_argument("--root", type=Path, required=True)
    stage.add_argument("--source", type=Path, default=None)
    attach = commands.add_parser("attach", help="Attach a separately provisioned codec virtual environment.")
    attach.add_argument("--root", type=Path, required=True)
    attach.add_argument("--python", type=Path, required=True)
    attach.add_argument("--predictor-python", type=Path, required=True)
    attach.add_argument("--wheel", type=Path, required=True)
    attach.add_argument("--lock", type=Path, default=None)
    status = commands.add_parser("status", help="Check metadata only; does not prove runtime compatibility.")
    status.add_argument("--root", type=Path, required=True)
    inspect = commands.add_parser("_inspect", help=argparse.SUPPRESS)
    inspect.add_argument("--repo", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    capture = commands.add_parser("_capture", help=argparse.SUPPRESS)
    capture.add_argument("--stdout", type=Path, required=True)
    capture.add_argument("--stderr", type=Path, required=True)
    capture.add_argument("--status", type=Path, required=True)
    capture.add_argument("--parent-pid", type=int, required=True)
    capture.add_argument("remainder", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "stage-source":
        print(stage_codec_source(args.root, source=args.source))
    elif args.command == "attach":
        attached = attach_codec_component(args.root, python=args.python, predictor_python=args.predictor_python,
                                          wheel=args.wheel, lock=args.lock)
        print(json.dumps({"component": str(args.root), "identity_sha256": attached["identity_sha256"],
                          "runtime_compatible": None}))
    elif args.command == "status":
        print(json.dumps(codec_component_status(args.root)))
    elif args.command == "_inspect":
        _inspect(args.repo, args.output)
    else:
        command = args.remainder[1:] if args.remainder[:1] == ["--"] else args.remainder
        return _capture(args.stdout, args.stderr, args.status, command, parent_pid=args.parent_pid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
