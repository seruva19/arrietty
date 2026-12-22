"""Pinned, fail-closed provisioning boundary for the AudioX-MAF weights.

The conversion functions are deliberately offline primitives, not production
runtime loaders.  Run them in a disposable process with networking disabled,
credentials removed, and no unrelated writable data.  PyTorch pickle loading is
restricted to ``weights_only=True`` and has no unrestricted fallback.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from huggingface_hub import hf_hub_download

from arrietty.audiox_maf_contract import validate_maf_config


AUDIOX_MAF_REPO = "HKUSTAudio/AudioX-MAF"
AUDIOX_MAF_REVISION = "0a6575a6fd58039281584ad1c6f9e895233e8ca7"
SOURCE_ASSETS = {
    "config.json": {
        "size": 3_354,
        "sha256": "ef5aefb5b20da859dc6b8730cb1f763e68e9fbe7f2e4668c2e688f45176246e5",
    },
    "model.ckpt": {
        "size": 5_572_044_828,
        "sha256": "5b59a3b6d3e12bec0bd26b0e5ecae3035f5bccf6d88f839a5608f840e07a208d",
    },
    "synchformer_state_dict.pth": {
        "size": 950_058_171,
        "sha256": "8aff082f2df5c3bc52759db0c865c7ee772ae6400b860d1b7e90413f2defb67c",
    },
}
CONVERTED_FILES = {
    "model.ckpt": "model.safetensors",
    "synchformer_state_dict.pth": "synchformer.safetensors",
}
CONVERSION_MANIFEST = "audiox-maf.metadata.json"
CONVERSION_FORMAT = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file(path: Path, *, size: int, sha256: str, label: str) -> None:
    try:
        actual_size = path.stat().st_size
    except OSError as exc:
        raise RuntimeError(f"Missing AudioX-MAF {label}: {path}") from exc
    if actual_size != size:
        raise RuntimeError(
            f"AudioX-MAF {label} is {actual_size} bytes; expected exactly {size}."
        )
    actual_hash = sha256_file(path)
    if actual_hash != sha256:
        raise RuntimeError(
            f"AudioX-MAF {label} sha256 is {actual_hash}; expected {sha256}."
        )


def verify_audiox_maf_source(path: Path, filename: str) -> None:
    """Verify an upstream file against the immutable AudioX-MAF release."""
    try:
        expected = SOURCE_ASSETS[filename]
    except KeyError as exc:
        raise ValueError(f"Unknown AudioX-MAF source asset: {filename}") from exc
    path = Path(path)
    _verify_file(path, label=filename, **expected)
    if filename == "config.json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("top level is not an object")
            validate_maf_config(payload)
        except (OSError, json.JSONDecodeError, UnicodeError, ValueError) as exc:
            raise RuntimeError("AudioX-MAF config does not match the pinned architecture.") from exc


def download_audiox_maf_assets(root: Path) -> dict[str, Path]:
    """Download exactly the three pinned sources, verify, then publish them."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audiox-maf-download-", dir=root.parent) as raw:
        staging = Path(raw)
        downloaded: dict[str, Path] = {}
        for filename in SOURCE_ASSETS:
            downloaded[filename] = Path(hf_hub_download(
                repo_id=AUDIOX_MAF_REPO,
                filename=filename,
                revision=AUDIOX_MAF_REVISION,
                local_dir=staging,
                repo_type="model",
            ))
            verify_audiox_maf_source(downloaded[filename], filename)
        for filename, source in downloaded.items():
            partial = root / f".{filename}.partial"
            try:
                shutil.copyfile(source, partial)
                verify_audiox_maf_source(partial, filename)
                os.replace(partial, root / filename)
            finally:
                partial.unlink(missing_ok=True)
    return {name: root / name for name in SOURCE_ASSETS}


def _state_dict(loaded: Any, filename: str) -> dict[str, Any]:
    if not isinstance(loaded, dict):
        raise ValueError(f"AudioX-MAF {filename} must contain a mapping.")
    candidate = loaded.get("state_dict", loaded)
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError(f"AudioX-MAF {filename} state_dict must be a non-empty mapping.")
    return candidate


def _restricted_tensors(source: Path, filename: str) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    try:
        loaded = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"AudioX-MAF {filename} was rejected by the restricted PyTorch loader."
        ) from exc
    tensors: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    for key, value in _state_dict(loaded, filename).items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"AudioX-MAF {filename} keys must be non-empty strings.")
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"AudioX-MAF {filename} value for {key!r} is not a tensor.")
        if value.layout is not torch.strided:
            raise ValueError(f"AudioX-MAF tensor {key!r} has unsupported layout {value.layout}.")
        tensor = value.detach().cpu().contiguous()
        tensors[key] = tensor
        metadata[key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
    return tensors, metadata


def convert_audiox_maf_checkpoints(
    model_checkpoint: Path, synchformer_checkpoint: Path, output_dir: Path
) -> dict[str, Path]:
    """Hash-gate and convert both pinned pickle files to safetensors."""
    sources = {
        "model.ckpt": Path(model_checkpoint),
        "synchformer_state_dict.pth": Path(synchformer_checkpoint),
    }
    for filename, path in sources.items():
        verify_audiox_maf_source(path, filename)

    from safetensors.torch import save_file

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audiox-maf-convert-", dir=output_dir.parent) as raw:
        staging = Path(raw)
        outputs: dict[str, Any] = {}
        tensor_manifests: dict[str, Any] = {}
        for source_name, source_path in sources.items():
            tensors, tensor_metadata = _restricted_tensors(source_path, source_name)
            output_name = CONVERTED_FILES[source_name]
            staged = staging / output_name
            save_file(tensors, str(staged))
            outputs[source_name] = {
                "filename": output_name,
                "size": staged.stat().st_size,
                "sha256": sha256_file(staged),
            }
            tensor_manifests[source_name] = tensor_metadata

        manifest = {
            "format": CONVERSION_FORMAT,
            "repository": AUDIOX_MAF_REPO,
            "revision": AUDIOX_MAF_REVISION,
            "sources": {
                name: {"filename": name, **SOURCE_ASSETS[name]} for name in sources
            },
            "outputs": outputs,
            "tensors": tensor_manifests,
        }
        staged_manifest = staging / CONVERSION_MANIFEST
        staged_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        for data in outputs.values():
            os.replace(staging / data["filename"], output_dir / data["filename"])
        os.replace(staged_manifest, output_dir / CONVERSION_MANIFEST)

    return {
        "model": output_dir / CONVERTED_FILES["model.ckpt"],
        "synchformer": output_dir / CONVERTED_FILES["synchformer_state_dict.pth"],
        "manifest": output_dir / CONVERSION_MANIFEST,
    }


def verify_audiox_maf_assets(root: Path) -> dict[str, Path]:
    """Verify config and converted artifacts; raw pickle files are not runtime assets."""
    root = Path(root)
    config = root / "config.json"
    verify_audiox_maf_source(config, "config.json")
    manifest_path = root / CONVERSION_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise RuntimeError(f"Invalid AudioX-MAF conversion manifest: {manifest_path}") from exc

    expected_sources = {
        name: {"filename": name, **SOURCE_ASSETS[name]} for name in CONVERTED_FILES
    }
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != CONVERSION_FORMAT
        or manifest.get("repository") != AUDIOX_MAF_REPO
        or manifest.get("revision") != AUDIOX_MAF_REVISION
        or manifest.get("sources") != expected_sources
        or not isinstance(manifest.get("outputs"), dict)
        or not isinstance(manifest.get("tensors"), dict)
    ):
        raise RuntimeError("AudioX-MAF conversion manifest does not match the pinned release.")

    result = {"config": config, "manifest": manifest_path}
    from safetensors import safe_open

    for source_name, output_name in CONVERTED_FILES.items():
        output = manifest["outputs"].get(source_name)
        tensors = manifest["tensors"].get(source_name)
        if (
            not isinstance(output, dict)
            or output.get("filename") != output_name
            or not isinstance(output.get("size"), int)
            or not isinstance(output.get("sha256"), str)
            or not isinstance(tensors, dict)
            or not tensors
        ):
            raise RuntimeError("AudioX-MAF conversion manifest has invalid artifact fields.")
        path = root / output_name
        _verify_file(path, size=output["size"], sha256=output["sha256"], label=output_name)
        try:
            with safe_open(path, framework="pt", device="cpu") as handle:
                keys = set(handle.keys())
        except Exception as exc:
            raise RuntimeError(f"AudioX-MAF {output_name} is not readable safetensors.") from exc
        if keys != set(tensors):
            raise RuntimeError(f"AudioX-MAF {output_name} keys differ from its manifest.")
        result["model" if source_name == "model.ckpt" else "synchformer"] = path
    return result
