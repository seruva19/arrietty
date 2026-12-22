"""Automatic Coconet checkpoint download and isolated conversion.

Coconet's weights are TensorFlow. Arrietty runs a PyTorch conversion of them, produced
once by the installed `arrietty.coconet_port` module, so provisioning performs two stages:

* **the download is automatic** - the released checkpoint is a size/SHA-pinned zip on
  Google's CDN, and every extracted conversion input has its own pin;
* **the conversion is isolated.** It runs automatically in a temporary owned
  environment with exact dependencies, leaving TensorFlow outside the runtime environment.

"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable
from urllib.request import urlopen

SOURCE_URL = "https://storage.googleapis.com/download.magenta.tensorflow.org/models/coconet/checkpoint.zip"
SOURCE_BYTES = 93_122_683
SOURCE_SHA256 = "d5099d35a1fa44a51c62f504158285ad67d73d72e863403aef4d660c1d7c41a3"
SOURCE_REPO = ("magenta/magenta", "c15687ebd1c1cc12658cd468c737d3c24c02b918")
CHECKPOINT_NAME = "coconet-64layers-128filters"

VARIANTS = (CHECKPOINT_NAME,)

# What the runtime needs: the converted artefacts, not the TensorFlow original.
PORTED_FILES = ("model.safetensors", "config.json", "PROVENANCE.json")
# What the download provides, and what the conversion reads.
TENSORFLOW_FILES = ("best_model.ckpt.index", "best_model.ckpt.data-00000-of-00001", "config")
TENSORFLOW_FILE_PINS = {
    "best_model.ckpt.index": (29_792, "ba8d2bdec2d27161f3c1c8fb078405af7f397f9a86a673cbb24b184c78f3f4d4"),
    "best_model.ckpt.data-00000-of-00001": (109_117_584, "2f99a3188e160cdbada2c48eb27474c1bf7ab10c8ba1232b64e87b23c9283cd1"),
    "config": (641, "7f1a063f6f28b3f9293abff604b3859104cfdbba4f071e27cdeb73f883037d8b"),
}
CONVERSION_DEPENDENCIES = ("tensorflow-cpu==2.20.0", "numpy==2.2.6", "safetensors==0.8.0", "PyYAML==6.0.3")

# The reviewed conversion is deterministic for the pinned source files and exact
# conversion dependency set above.  These values bind both the serialized files
# and the tensor-name/value stream, so a different conversion cannot become a
# runtime checkpoint merely by describing itself in PROVENANCE.json.
CONVERTED_LOGICAL_SHA256 = "0af5eeb2a268f63f1550887294316671130dd1745871e5d5da0145cbfd38b45f"
CONVERTED_FILE_PINS = {
    "model.safetensors": (36_444_864, "ec5920edb6ecf53e1d776e55903c7dcbbedeb930ba128b90b262dfd9feb2942c"),
    "config.json": (397, "d571fbe0cfffece1b94132cf84c1518a0fd94707f60d4e3cb09f564bf59142f8"),
}
CONVERTED_TENSOR_COUNT = 320
CONVERTED_PARAMETER_COUNT = 9_103_888


def variant_dir(root: Path, variant: str) -> Path:
    return root / variant


def tensorflow_dir(root: Path, variant: str) -> Path:
    # Keep immutable conversion inputs outside the publish target so the converter
    # can atomically rename a complete sibling directory into place.
    return Path(root) / f".{variant}.tensorflow"


def conversion_command(root: Path, variant: str) -> str:
    return (
        f"python -m pip install {' '.join(CONVERSION_DEPENDENCIES)} && "
        "python -m arrietty.coconet_port "
        f"--checkpoint {tensorflow_dir(root, variant)} "
        f"--output {variant_dir(root, variant)}"
    )


def _digest(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _verified_tensorflow_files(source: Path) -> bool:
    return all(
        path.is_file() and (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()) == expected
        for name, expected in TENSORFLOW_FILE_PINS.items()
        for path in (source / name,)
    )


def validated_ported_provenance(target: Path) -> dict:
    """Return strict provenance only when it binds the actual converted files."""
    try:
        data = json.loads((target / "PROVENANCE.json").read_text(encoding="utf-8"))
        required = {
            "ported_from": "TensorFlow",
            "source_url": SOURCE_URL,
            "source_archive_bytes": SOURCE_BYTES,
            "source_archive_sha256": SOURCE_SHA256,
            "upstream_revision": SOURCE_REPO[1],
        }
        if any(data.get(key) != value for key, value in required.items()):
            return {}
        if data.get("source_files") != {
            name: {"bytes": size, "sha256": sha}
            for name, (size, sha) in TENSORFLOW_FILE_PINS.items()
        }:
            return {}
        for filename, bytes_key, sha_key in (
            ("model.safetensors", "model_safetensors_bytes", "model_safetensors_sha256"),
            ("config.json", "config_json_bytes", "config_json_sha256"),
        ):
            path = target / filename
            if not path.is_file():
                return {}
            actual = (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
            if actual != CONVERTED_FILE_PINS[filename]:
                return {}
            if (data.get(bytes_key), data.get(sha_key)) != actual:
                return {}
        hex_fields = ("sha256", "model_safetensors_sha256", "config_json_sha256")
        if any(
            not isinstance(data.get(key), str)
            or len(data[key]) != 64
            or any(character not in "0123456789abcdef" for character in data[key])
            for key in hex_fields
        ):
            return {}
        if not isinstance(data.get("tensorflow_version"), str) or not data["tensorflow_version"]:
            return {}
        if not isinstance(data.get("numpy_version"), str) or not data["numpy_version"]:
            return {}
        if data.get("sha256") != CONVERTED_LOGICAL_SHA256:
            return {}
        if data.get("tensor_count") != CONVERTED_TENSOR_COUNT:
            return {}
        if data.get("parameter_count") != CONVERTED_PARAMETER_COUNT:
            return {}
        config = json.loads((target / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("num_layers") != 64 or config.get("num_filters") != 128:
            return {}
        return data
    except (OSError, ValueError, TypeError):
        return {}


def missing_coconet_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    if validated_ported_provenance(target):
        return []
    source = tensorflow_dir(root, variant)
    if _verified_tensorflow_files(source):
        # The download is done; the automatic provisioner still needs to run conversion.
        return [
            "PyTorch conversion not yet run. The TensorFlow checkpoint is present; "
            f"convert it once with: {conversion_command(root, variant)}"
        ]
    return list(PORTED_FILES)


def download_coconet_checkpoints(
    root: Path, variant: str, *, cancel_requested: Callable[[], bool] | None = None,
) -> dict[str, str]:
    """Fetch the TensorFlow release and publish its verified PyTorch conversion."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Coconet variant: {variant}")
    target = variant_dir(root, variant)
    source = tensorflow_dir(root, variant)
    source_created = False
    if source.exists() and not _verified_tensorflow_files(source):
        raise RuntimeError(f"Refusing to replace unverified Coconet conversion inputs at {source}")
    if not source.exists():
        source.mkdir(parents=True)
        source_created = True

    try:
        if not _verified_tensorflow_files(source):
            with urlopen(SOURCE_URL, timeout=300) as response:  # noqa: S310 - fixed pinned URL
                payload = response.read()
            actual = _digest(payload)
            if actual != (SOURCE_BYTES, SOURCE_SHA256):
                raise RuntimeError(
                    f"Coconet checkpoint archive is {actual[0]} bytes with SHA-256 {actual[1]}; "
                    f"expected {SOURCE_BYTES} bytes and {SOURCE_SHA256}"
                )
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                for entry in archive.namelist():
                    name = Path(entry).name
                    if not name or entry.endswith("/"):
                        continue
                    if name in TENSORFLOW_FILE_PINS:
                        data = archive.read(entry)
                        if _digest(data) != TENSORFLOW_FILE_PINS[name]:
                            raise RuntimeError(f"Coconet archive member {name} failed its immutable size/SHA-256 pin")
                        (source / name).write_bytes(data)
            if not _verified_tensorflow_files(source):
                raise RuntimeError("Coconet checkpoint archive did not contain every pinned conversion input")

        if not validated_ported_provenance(target):
            _convert_downloaded_checkpoint(
                root, variant, source, target, cancel_requested=cancel_requested,
            )
    except BaseException:
        if source_created:
            _remove_owned_tree(source, "partial TensorFlow conversion inputs")
        raise

    ported = bool(validated_ported_provenance(target))
    if not ported:
        raise RuntimeError("Coconet conversion did not produce the pinned runtime checkpoint")
    if source_created:
        _remove_owned_tree(source, "downloaded TensorFlow conversion inputs")
    result = {
        "variant_dir": str(target),
        "tensorflow_dir": str(source),
        "source_url": SOURCE_URL,
        "source_bytes": str(SOURCE_BYTES),
        "source_sha256": SOURCE_SHA256,
        "ported": str(ported).lower(),
    }
    return result


def _remove_owned_tree(path: Path, label: str) -> None:
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except OSError as exc:
        raise RuntimeError(f"Could not remove owned Coconet {label} at {path}: {exc}") from exc
    if path.exists():
        raise RuntimeError(f"Owned Coconet {label} remains at {path}")


def _convert_downloaded_checkpoint(
    root: Path, variant: str, source: Path, target: Path, *,
    cancel_requested: Callable[[], bool] | None = None,
) -> None:
    """Run the installed converter in a temporary, exact-dependency environment."""
    from arrietty.backend_install_artifact import acquire_backend_install_artifact
    from arrietty.backend_installer import owned_uv_command
    from arrietty.owned_process import OwnedProcessCancelled, run_owned_process

    root = Path(root)
    token = uuid.uuid4().hex
    workspace = root / f".{variant}.converter-{token}"
    environment = workspace / "environment"
    artifact_cache = workspace / "artifacts"
    marker = workspace / ".arrietty-coconet-converter-owner"
    if workspace.exists():
        raise RuntimeError("Coconet converter temporary path already exists")
    workspace.mkdir()
    marker.write_text(token, encoding="ascii")
    def run(command: tuple[str, ...], seconds: float) -> None:
        deadline = time.monotonic() + seconds
        run_owned_process(
            command,
            cancel_requested=lambda: time.monotonic() >= deadline
            or bool(cancel_requested and cancel_requested()),
        )
    try:
        wheel = acquire_backend_install_artifact(cache_root=artifact_cache)
        run(owned_uv_command("venv", str(environment), "--python", sys.executable), 300)
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        run(owned_uv_command("pip", "install", "--python", str(python), "--no-deps", str(wheel)), 300)
        run(owned_uv_command("pip", "install", "--python", str(python), *CONVERSION_DEPENDENCIES), 1800)
        converter = (
            "import os,runpy,sys; os.environ['CUDA_VISIBLE_DEVICES']=''; "
            "sys.argv=['arrietty.coconet_port','--checkpoint',sys.argv[1],'--output',sys.argv[2]]; "
            "runpy.run_module('arrietty.coconet_port',run_name='__main__')"
        )
        run((str(python), "-c", converter, str(source), str(target)), 1800)
    except (OSError, subprocess.SubprocessError, OwnedProcessCancelled) as exc:
        raise RuntimeError(f"Automatic Coconet conversion failed: {exc}") from exc
    finally:
        try:
            if not marker.is_file() or marker.read_text(encoding="ascii") != token:
                raise RuntimeError(f"Refusing to remove unowned Coconet converter workspace at {workspace}")
        except OSError as exc:
            raise RuntimeError(f"Could not verify Coconet converter workspace ownership: {exc}") from exc
        _remove_owned_tree(workspace, "converter workspace")


def provenance(root: Path, variant: str) -> dict:
    """Validated identity of the complete converted release, or an empty dict."""
    return validated_ported_provenance(variant_dir(root, variant))
