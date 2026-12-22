"""Runtime helpers and compile integration for workspace control nodes."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import sys
import threading
from typing import Any

from arrietty.config import ConfigError, dump_run_config
from arrietty.graph_shared import CompiledGraph

SAFE_PACKAGE_SPEC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(?:[=<>!~]=?[A-Za-z0-9.*+-]+)?$")
WORKSPACE_NODE_TYPES = {
    "custom_nodes",
    "hardware_guard",
    "python_environment",
    "weights_cache",
    "seed_recipe",
    "watch_folder",
    "monitor_loudness",
}

_SEED_LOCK = threading.RLock()
_INCREMENT_SEEDS: dict[Path, int] = {}


def validate_extra_packages(value: str) -> list[str]:
    """Validate comma-separated package specifiers without invoking a shell or installer."""
    packages = [item.strip() for item in str(value or "").split(",") if item.strip()]
    invalid = [item for item in packages if not SAFE_PACKAGE_SPEC_RE.fullmatch(item)]
    if invalid:
        raise ConfigError(
            "Invalid extra package specifier(s): " + ", ".join(invalid)
            + ". Use simple PEP 508-style package names/version constraints only."
        )
    return packages


def apply_process_priority(priority: str) -> dict[str, Any]:
    """Best-effort process priority adjustment for the current local server process."""
    normalized = str(priority or "normal").strip().lower()
    if normalized not in {"normal", "below_normal"}:
        return {"requested": priority, "applied": False, "error": f"Unsupported priority: {priority}"}
    try:
        if os.name == "nt":
            import ctypes

            priority_class = 0x00000020 if normalized == "normal" else 0x00004000  # NORMAL / BELOW_NORMAL
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if not ctypes.windll.kernel32.SetPriorityClass(handle, priority_class):
                raise OSError(ctypes.GetLastError(), "SetPriorityClass failed")
        elif normalized == "below_normal":
            os.nice(10)
        return {"requested": normalized, "applied": True, "platform": platform.system().lower()}
    except (AttributeError, OSError, PermissionError) as exc:
        return {"requested": normalized, "applied": False, "platform": platform.system().lower(), "error": str(exc)}


def flush_vram(*, load_torch: bool = True) -> dict[str, Any]:
    """Release Python garbage and, when CUDA is available, cached device memory."""
    collected = gc.collect()
    cuda: dict[str, Any] = {"available": False, "cache_cleared": False}
    if not load_torch and "torch" not in sys.modules:
        return {"python_objects_collected": int(collected), "cuda": cuda}
    try:
        import torch  # noqa: PLC0415 - deliberately lazy: catalog/docs environments must not require torch

        cuda["available"] = bool(torch.cuda.is_available())
        if cuda["available"]:
            torch.cuda.empty_cache()
            cuda["cache_cleared"] = True
            cuda["device_count"] = int(torch.cuda.device_count())
    except Exception as exc:  # noqa: BLE001 - optional accelerator runtime must not break the API
        cuda["error"] = f"{type(exc).__name__}: {exc}"
    return {"python_objects_collected": int(collected), "cuda": cuda}


def hardware_status() -> dict[str, Any]:
    """Return a read-only CPU/CUDA memory summary without requiring torch at import time."""
    cuda: dict[str, Any] = {"available": False, "devices": []}
    try:
        import torch  # noqa: PLC0415

        cuda["available"] = bool(torch.cuda.is_available())
        if cuda["available"]:
            devices = []
            for index in range(int(torch.cuda.device_count())):
                props = torch.cuda.get_device_properties(index)
                item: dict[str, Any] = {
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                }
                try:
                    free, total = torch.cuda.mem_get_info(index)
                    item["free_memory_bytes"] = int(free)
                    item["total_memory_bytes"] = int(total)
                except Exception as exc:  # noqa: BLE001
                    item["memory_error"] = f"{type(exc).__name__}: {exc}"
                try:
                    item["allocated_memory_bytes"] = int(torch.cuda.memory_allocated(index))
                    item["reserved_memory_bytes"] = int(torch.cuda.memory_reserved(index))
                except Exception:
                    pass
                devices.append(item)
            cuda["devices"] = devices
    except Exception as exc:  # noqa: BLE001
        cuda["error"] = f"{type(exc).__name__}: {exc}"
    return {
        "platform": platform.system().lower(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "cuda": cuda,
    }


def _directory_size(root: Path) -> int:
    total = 0
    if not root.is_dir() or root.is_symlink():
        return 0
    for directory, subdirectories, files in os.walk(root, followlinks=False):
        subdirectories[:] = [
            name for name in subdirectories
            if not (Path(directory) / name).is_symlink()
        ]
        for name in files:
            path = Path(directory) / name
            try:
                if path.is_file() and not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                continue
    return total


def cache_status(root: Path) -> dict[str, Any]:
    """Inspect workspace checkpoint/cache usage without following symlinks."""
    workspace = Path(root).expanduser().resolve()
    checkpoints = workspace / "checkpoints"
    hf_cache = checkpoints / ".hf-cache"
    scoped_roots = []
    if checkpoints.exists():
        for child in sorted(checkpoints.iterdir(), key=lambda item: item.name.casefold()):
            if child.name.lower() in {"cache", ".cache", "temp", "tmp", ".hf-cache"}:
                scoped_roots.append(child)
    return {
        "workspace": str(workspace),
        "checkpoints_dir": str(checkpoints),
        "checkpoints_exists": checkpoints.is_dir(),
        "checkpoints_bytes": _directory_size(checkpoints),
        "hf_cache_dir": str(hf_cache),
        "hf_cache_bytes": _directory_size(hf_cache),
        "prune_scopes": [str(path) for path in scoped_roots if path.is_dir() and not path.is_symlink()],
    }


def _safe_prune_scope(root: Path) -> Path:
    workspace = Path(root).expanduser().resolve()
    checkpoints = (workspace / "checkpoints").resolve()
    try:
        checkpoints.relative_to(workspace)
    except ValueError as exc:
        raise ConfigError("Checkpoint cache must stay inside the workspace.") from exc
    return checkpoints


def prune_cache(root: Path, *, limit_gb: float, dry_run: bool = True) -> dict[str, Any]:
    """Plan or apply LRU cleanup strictly inside checkpoint temp/cache directories.

    Model weight directories are never pruning candidates. Only files below a
    first-level directory named cache/.cache/temp/tmp/.hf-cache are eligible.
    """
    checkpoints = _safe_prune_scope(root)
    limit_bytes = max(0.0, float(limit_gb)) * (1024 ** 3)
    candidates: list[dict[str, Any]] = []
    total_bytes = 0
    errors: list[str] = []
    allowed_names = {"cache", ".cache", "temp", "tmp", ".hf-cache"}
    if checkpoints.is_dir() and not checkpoints.is_symlink():
        for first in sorted(checkpoints.iterdir(), key=lambda item: item.name.casefold()):
            if first.name.lower() not in allowed_names or first.is_symlink() or not first.is_dir():
                continue
            for directory, subdirectories, files in os.walk(first, followlinks=False):
                subdirectories[:] = [
                    name for name in subdirectories
                    if not (Path(directory) / name).is_symlink()
                ]
                for name in files:
                    path = Path(directory) / name
                    try:
                        if path.is_symlink() or not path.is_file():
                            continue
                        stat = path.stat()
                        total_bytes += stat.st_size
                        candidates.append({
                            "path": str(path),
                            "relative_path": path.relative_to(checkpoints).as_posix(),
                            "size_bytes": int(stat.st_size),
                            "mtime_ns": int(stat.st_mtime_ns),
                        })
                    except OSError as exc:
                        errors.append(f"{path}: {exc}")
    candidates.sort(key=lambda item: (item["mtime_ns"], item["relative_path"]))
    selected: list[dict[str, Any]] = []
    if limit_bytes and total_bytes > limit_bytes:
        remaining = total_bytes
        for item in candidates:
            if remaining <= limit_bytes:
                break
            selected.append(item)
            remaining -= item["size_bytes"]
    removed_bytes = 0
    removed_files = 0
    if not dry_run:
        for item in selected:
            path = Path(item["path"]).resolve()
            try:
                path.relative_to(checkpoints)
                if path.is_symlink() or not path.is_file():
                    continue
                size = path.stat().st_size
                path.unlink()
                removed_files += 1
                removed_bytes += size
            except FileNotFoundError:
                continue
            except OSError as exc:
                errors.append(f"{path}: {exc}")
        # Remove only empty directories beneath the explicitly allowed scopes.
        for first_name in allowed_names:
            first = checkpoints / first_name
            if not first.is_dir() or first.is_symlink():
                continue
            for directory, subdirectories, _files in os.walk(first, topdown=False, followlinks=False):
                current = Path(directory)
                if current == first or current.is_symlink():
                    continue
                try:
                    current.rmdir()
                except OSError:
                    pass
    return {
        "dry_run": bool(dry_run),
        "limit_gb": float(limit_gb),
        "total_bytes": int(total_bytes),
        "candidate_count": len(selected),
        "candidate_bytes": int(sum(item["size_bytes"] for item in selected)),
        "candidates": selected,
        "removed_files": removed_files,
        "removed_bytes": int(removed_bytes),
        "errors": errors,
    }


def resolve_effective_seed(root: Path, *, seed_mode: str, master_seed: int) -> int:
    """Resolve a seed using a thread-safe per-workspace incrementing sequence."""
    master = max(0, min(2**31 - 1, int(master_seed)))
    mode = str(seed_mode or "fixed")
    if mode == "fixed":
        return master
    if mode == "random":
        return int(secrets.randbelow(2**31 - 1))
    if mode != "increment":
        raise ConfigError(f"Unsupported seed_mode: {seed_mode}")
    key = Path(root).expanduser().resolve()
    with _SEED_LOCK:
        current = _INCREMENT_SEEDS.get(key, master)
        _INCREMENT_SEEDS[key] = min(2**31 - 1, current + 1)
        return current


def reset_seed_recipe_state(root: Path | None = None) -> None:
    """Test helper for deterministic workspace seed state."""
    with _SEED_LOCK:
        if root is None:
            _INCREMENT_SEEDS.clear()
        else:
            _INCREMENT_SEEDS.pop(Path(root).expanduser().resolve(), None)


def write_recipe_metadata(output_dir: Path, recipe: dict[str, Any]) -> Path:
    """Write a JSON reproducibility recipe into a run output directory."""
    destination_dir = Path(output_dir).expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "arrietty.recipe",
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **recipe,
    }
    path = destination_dir / "recipe.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return path


def _node_params(graph: dict[str, Any], node_type: str) -> dict[str, Any] | None:
    node = next((item for item in graph.get("nodes", []) if item.get("type") == node_type), None)
    if node is None:
        return None
    params = node.get("params") or {}
    if not isinstance(params, dict):
        raise ConfigError(f"Node params must be a mapping: {node.get('id')}")
    return params


def _memory_explicit_overrides(graph: dict[str, Any], definitions: dict[str, dict[str, Any]]) -> set[str]:
    explicit: set[str] = set()
    watched = {
        "gradient_checkpointing",
        "offload_encoder",
        "block_swap_count",
        "block_swap_resident_blocks",
        "block_swap_resident_fraction",
    }
    for node in graph.get("nodes", []):
        definition = definitions.get(str(node.get("type", "")), {})
        if definition.get("role") not in {"runtime_policy", "optimization_policy"}:
            continue
        field_defaults = {
            str(field.get("key")): field.get("default")
            for field in (definition.get("fields") or [])
            if isinstance(field, dict) and field.get("key")
        }
        params = node.get("params") or {}
        if isinstance(params, dict):
            for key in watched:
                if key not in params:
                    continue
                if key in field_defaults and params[key] == field_defaults[key]:
                    continue
                explicit.add(key)
    return explicit


def _configs_for_workspace(compiled: CompiledGraph) -> list[Any]:
    configs = []
    seen: set[int] = set()
    for config in [compiled.config, *compiled.configs_for_execution()]:
        if id(config) not in seen:
            seen.add(id(config))
            configs.append(config)
    return configs


def _apply_seed_to_config(config: Any, seed: int) -> None:
    config.eval.seed = int(seed)
    for section in dataclass_fields(config):
        value = getattr(config, section.name, None)
        if value is config.eval or not hasattr(value, "seed"):
            continue
        try:
            setattr(value, "seed", int(seed))
        except (AttributeError, TypeError):
            continue


def apply_workspace_compilation(
    compiled: CompiledGraph,
    project_root: Path,
    definitions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Apply standalone workspace nodes to every config in a compiled workflow."""
    graph = compiled.graph
    present = {
        node_type: _node_params(graph, node_type)
        for node_type in sorted(WORKSPACE_NODE_TYPES)
        if _node_params(graph, node_type) is not None
    }
    if not present:
        return {}
    root = Path(project_root).expanduser().resolve()
    configs = _configs_for_workspace(compiled)
    workspace: dict[str, Any] = {}

    params = present.get("custom_nodes")
    if params is not None:
        from arrietty.custom_nodes import apply_environment_params
        from arrietty.graph_catalog import _builtin_node_type_map

        workspace["custom_nodes"] = apply_environment_params(
            root, params, builtin_types=set(_builtin_node_type_map(root))
        )

    params = present.get("hardware_guard")
    if params is not None:
        preferred = str(params.get("preferred_device", "auto") or "auto")
        budget = max(0.0, min(192.0, float(params.get("vram_budget_gb", 0) or 0)))
        priority = str(params.get("process_priority", "normal") or "normal")
        idle_unload = max(0, min(3600, int(float(params.get("idle_unload_seconds", 0) or 0))))
        explicit = _memory_explicit_overrides(graph, definitions)
        optimizations: dict[str, bool] = {}
        for config in configs:
            if preferred != "auto":
                config.trainer.device = preferred
            if 0 < budget <= 16:
                if "gradient_checkpointing" not in explicit:
                    config.trainer.gradient_checkpointing = True
                    config.trainer.gradient_checkpointing_fail_if_unsupported = False
                    optimizations["gradient_checkpointing"] = True
                if "offload_encoder" not in explicit:
                    config.trainer.offload_encoder = True
                    config.trainer.offload_encoder_fail_if_unsupported = False
                    optimizations["offload_encoder"] = True
                if budget <= 12 and not any(key.startswith("block_swap_") for key in explicit):
                    config.trainer.block_swap_count = max(1, int(config.trainer.block_swap_count or 0) or 4)
                    config.trainer.block_swap_fail_if_unsupported = False
                    optimizations["block_swap_enabled"] = True
        workspace["hardware_guard"] = {
            "preferred_device": preferred,
            "vram_budget_gb": budget,
            "idle_unload_seconds": idle_unload,
            "process_priority": priority,
            "auto_optimizations": optimizations,
            "explicitly_overridden": sorted(explicit),
        }

    params = present.get("python_environment")
    if params is not None:
        packages = validate_extra_packages(str(params.get("extra_packages", "") or ""))
        backend = str(params.get("backend", "auto") or "auto").strip() or "auto"
        resolved_backend = configs[0].trainer.backend if backend == "auto" and configs else backend
        workspace["python_environment"] = {
            "backend": backend,
            "resolved_backend": resolved_backend,
            "python_version": str(params.get("python_version", "auto") or "auto"),
            "auto_prepare": bool(params.get("auto_prepare", False)),
            "extra_packages": packages,
        }

    params = present.get("weights_cache")
    if params is not None:
        offline = bool(params.get("hf_hub_offline", False))
        transfer = bool(params.get("hf_transfer_enabled", True))
        if offline:
            for config in configs:
                config.trainer.asset_offline_mode = True
        workspace["weights_cache"] = {
            "hf_hub_offline": offline,
            "hf_transfer_enabled": transfer,
            "cache_limit_gb": max(0.0, min(2000.0, float(params.get("cache_limit_gb", 0) or 0))),
            "prefer_local_mirror": bool(params.get("prefer_local_mirror", True)),
            "offline_mode_propagated": offline,
            "env": {
                "HF_HUB_OFFLINE": "1" if offline else "0",
                "HF_HUB_ENABLE_HF_TRANSFER": "1" if transfer else "0",
            },
        }

    params = present.get("seed_recipe")
    if params is not None:
        mode = str(params.get("seed_mode", "fixed") or "fixed")
        raw_master_seed = params.get("master_seed", 42)
        master_seed = int(float(42 if raw_master_seed is None else raw_master_seed))
        master_seed = max(0, min(2**31 - 1, master_seed))
        effective_seed = resolve_effective_seed(root, seed_mode=mode, master_seed=master_seed)
        for config in configs:
            _apply_seed_to_config(config, effective_seed)
        deterministic = bool(params.get("deterministic_algorithms", False))
        raw_embed_mode = str(params.get("workflow_embed_mode", "inherit") or "inherit").strip().lower()
        if raw_embed_mode not in {"inherit", "full", "portable", "off"}:
            raw_embed_mode = "inherit"
        from arrietty.workflow_audio_metadata import resolve_embed_mode

        effective_embed_mode = resolve_embed_mode({"nodes": [{"type": "seed_recipe", "params": {
            "embed_recipe_metadata": bool(params.get("embed_recipe_metadata", True)),
            "workflow_embed_mode": raw_embed_mode,
        }}]})
        workspace["seed_recipe"] = {
            "seed_mode": mode,
            "master_seed": master_seed,
            "effective_seed": int(effective_seed),
            "deterministic_algorithms": deterministic,
            "embed_recipe_metadata": bool(params.get("embed_recipe_metadata", True)),
            "workflow_embed_mode": raw_embed_mode,
            "effective_workflow_embed_mode": effective_embed_mode,
            "env": {
                "ARRIETTY_DETERMINISTIC": "1" if deterministic else "0",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8" if deterministic else "",
            },
        }

    params = present.get("watch_folder")
    if params is not None:
        from arrietty.workspace_watch import configure_watch_folder

        workspace["watch_folder"] = configure_watch_folder(root, params)["config"]

    params = present.get("monitor_loudness")
    if params is not None:
        workspace["monitor_loudness"] = {
            "auto_preview": bool(params.get("auto_preview", True)),
            "target_lufs": max(-24.0, min(-1.0, float(params.get("target_lufs", -14.0) or -14.0))),
            "normalize_on_export": bool(params.get("normalize_on_export", False)),
            "export_format": str(params.get("export_format", "wav24") or "wav24"),
            "ab_level_match": bool(params.get("ab_level_match", True)),
        }

    compiled.workspace = workspace
    compiled.config_payload = compiled.config.to_dict()
    compiled.yaml_text = dump_run_config(compiled.config)
    return workspace


def recipe_payload(compiled: CompiledGraph, graph: dict[str, Any]) -> dict[str, Any]:
    """Build the persisted reproducibility recipe for a materialized graph run."""
    digest = hashlib.sha256(compiled.yaml_text.encode("utf-8")).hexdigest()
    seed = (compiled.workspace.get("seed_recipe") or {}).get("effective_seed")
    return {
        "graph": graph,
        "backend": compiled.config.trainer.backend,
        "effective_seed": seed,
        "config_sha256": digest,
        "workspace": compiled.workspace,
    }
