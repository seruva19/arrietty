from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any


TRACKED_PACKAGES = ("torch", "transformers", "peft", "accelerate", "diffusers", "lightning", "safetensors")


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    if path.is_file():
        return _sha256(path)
    if not path.is_dir():
        return None
    digest = hashlib.sha256()
    files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    for candidate in files:
        digest.update(candidate.relative_to(path).as_posix().encode("utf-8"))
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def build_provenance(config: Any) -> dict[str, Any]:
    versions: dict[str, str] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    dataset = config.dataset.manifest_csv or config.dataset.dataset_json or config.dataset.yue_jsonl
    payload = config.to_dict()
    result = {
        "run_mode": config.run_mode,
        "backend": config.trainer.backend,
        "model_variant": config.trainer.model_variant,
        "model": {
            "checkpoints_dir": str(config.trainer.checkpoints_dir),
            "vendor_repo": str(config.trainer.vendor_repo) if config.trainer.vendor_repo else None,
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "dataset": {"path": str(dataset) if dataset else None, "sha256": _sha256(dataset) if dataset else None},
        "config": {"path": str(config.source_path) if config.source_path else None, "sha256": _sha256(config.source_path) if config.source_path else None},
    }
    if config.run_mode == "generate":
        adapter = config.eval.adapter_path
        result["generation"] = {
            "recipe": payload["eval"],
            "backend_controls": payload.get(config.trainer.backend, {}),
            "adapter": {
                "path": str(adapter) if adapter else None,
                "sha256": _artifact_sha256(adapter),
            },
            "runtime": {
                "device": config.trainer.device,
                "precision": config.trainer.precision,
            },
        }
    return result


def write_provenance(config: Any, output: Path) -> None:
    output.write_text(json.dumps(build_provenance(config), indent=2), encoding="utf-8")
