"""Workspace-scoped custom node loader and zero-restart hot-reload registry.

Security boundary:
    Custom Python node modules are ONLY scanned inside the fixed local
    ``<workspace>/custom_nodes/`` directory. Imported workflow JSON files can
    toggle ``auto_scan_custom_nodes`` / ``hot_reload_custom_nodes`` via the
    built-in ``environment`` node, but can NEVER supply an arbitrary filesystem
    path to execute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any

from arrietty.graph_shared import ROLE_CUSTOM_NODE

CUSTOM_NODES_DIRNAME = "custom_nodes"
_VALID_NODE_TYPE_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
_VALID_FIELD_KINDS = frozenset({"string", "number", "boolean", "select", "textarea", "path", "json"})


@dataclass
class EnvironmentControlConfig:
    auto_scan_custom_nodes: bool = True
    hot_reload_custom_nodes: bool = True
    poll_interval_seconds: float = 2.0
    strict_validation: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto_scan_custom_nodes": self.auto_scan_custom_nodes,
            "hot_reload_custom_nodes": self.hot_reload_custom_nodes,
            "poll_interval_seconds": self.poll_interval_seconds,
            "strict_validation": self.strict_validation,
        }


@dataclass
class _WorkspaceCustomNodesState:
    root: Path
    config: EnvironmentControlConfig = field(default_factory=EnvironmentControlConfig)
    fingerprint: tuple[tuple[str, int, int], ...] | None = None
    revision: int = 0
    definitions: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[dict[str, str]] = field(default_factory=list)
    loaded_module_names: list[str] = field(default_factory=list)
    last_scan_at: str | None = None


_LOCK = threading.RLock()
_WORKSPACES: dict[Path, _WorkspaceCustomNodesState] = {}


def custom_nodes_dir(root: Path) -> Path:
    """Return the fixed, canonical ``<workspace>/custom_nodes`` directory."""
    return Path(root).expanduser().resolve() / CUSTOM_NODES_DIRNAME


def _state_for(root: Path) -> _WorkspaceCustomNodesState:
    resolved = Path(root).expanduser().resolve()
    state = _WORKSPACES.get(resolved)
    if state is None:
        state = _WorkspaceCustomNodesState(root=resolved)
        _WORKSPACES[resolved] = state
    return state


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _discover_python_files(directory: Path) -> tuple[list[Path], list[dict[str, str]]]:
    """List safe ``*.py`` files inside ``directory``, rejecting symlinks escaping it."""
    errors: list[dict[str, str]] = []
    if not directory.exists():
        return [], errors
    if directory.is_symlink() or not directory.is_dir():
        errors.append({
            "file": CUSTOM_NODES_DIRNAME,
            "error": "custom_nodes must be a plain directory (symlinks are rejected).",
        })
        return [], errors
    root_resolved = directory.resolve()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            candidate = current / name
            relative_dir = candidate.relative_to(root_resolved).as_posix()
            if candidate.is_symlink():
                errors.append({"file": relative_dir, "error": "Refused symlinked custom node directory."})
                continue
            if name.startswith("_") or name.startswith("."):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            if not name.endswith(".py") or name.startswith("_") or name.startswith("."):
                continue
            path = current / name
            try:
                relative = path.relative_to(root_resolved)
            except ValueError:
                continue
            if any(part.startswith("_") or part.startswith(".") for part in relative.parts):
                continue
            if path.is_symlink():
                errors.append({
                    "file": relative.as_posix(),
                    "error": "Refused symlinked custom node module.",
                })
                continue
            try:
                resolved_file = path.resolve()
                if not _is_within(resolved_file, root_resolved):
                    errors.append({
                        "file": path.name,
                        "error": "Refused custom node path outside workspace custom_nodes directory.",
                    })
                    continue
                if resolved_file.is_file():
                    files.append(resolved_file)
            except OSError as exc:
                errors.append({"file": relative.as_posix(), "error": f"Could not inspect custom node module: {exc}"})
    return sorted(files), errors


def _compute_fingerprint(directory: Path, files: list[Path]) -> tuple[tuple[str, int, int], ...]:
    root_resolved = directory.resolve()
    items: list[tuple[str, int, int]] = []
    for path in files:
        try:
            stat = path.stat()
            items.append((path.relative_to(root_resolved).as_posix(), stat.st_mtime_ns, stat.st_size))
        except OSError:
            continue
    return tuple(items)


def _normalize_port(port: Any, *, strict: bool, direction: str) -> dict[str, Any]:
    if not isinstance(port, dict):
        raise ValueError(f"Custom node {direction} port must be a mapping.")
    key = str(port.get("key") or "").strip()
    if not key:
        raise ValueError(f"Custom node {direction} port is missing 'key'.")
    kind = str(port.get("kind") or "any").strip()
    label = str(port.get("label") or key).strip()
    result: dict[str, Any] = {
        "key": key,
        "label": label,
        "kind": kind,
        "required": bool(port.get("required", False)),
    }
    for opt in ("allowed_source_types", "allowed_source_roles", "allowed_source_backends"):
        if opt in port and isinstance(port[opt], (list, tuple)):
            result[opt] = [str(item) for item in port[opt]]
    if strict and direction == "input" and not isinstance(result["required"], bool):
        raise ValueError(f"Port '{key}' has invalid 'required' flag.")
    return result


def _normalize_field(field_spec: Any, *, strict: bool) -> dict[str, Any]:
    if not isinstance(field_spec, dict):
        raise ValueError("Custom node field must be a mapping.")
    key = str(field_spec.get("key") or "").strip()
    if not key:
        raise ValueError("Custom node field is missing 'key'.")
    kind = str(field_spec.get("kind") or "string").strip()
    if strict and kind not in _VALID_FIELD_KINDS:
        raise ValueError(f"Custom node field '{key}' has unsupported kind {kind!r}.")
    normalized: dict[str, Any] = {
        "key": key,
        "label": str(field_spec.get("label") or key),
        "kind": kind if kind in _VALID_FIELD_KINDS else "string",
        "section": str(field_spec.get("section") or "Custom"),
        "default": field_spec.get("default", "" if kind == "string" else None),
    }
    for opt in ("help", "placeholder", "min", "max", "step", "options", "required"):
        if opt in field_spec:
            normalized[opt] = field_spec[opt]
    return normalized


def _normalize_custom_node_spec(
    raw: Any,
    *,
    source_file: str,
    builtin_types: set[str],
    seen_types: set[str],
    strict: bool,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Node specification must be a dict.")
    node_type = str(raw.get("type") or "").strip()
    if not node_type or not _VALID_NODE_TYPE_RE.fullmatch(node_type):
        raise ValueError(
            f"Invalid custom node type {node_type!r}: must match {_VALID_NODE_TYPE_RE.pattern}."
        )
    if node_type in builtin_types:
        raise ValueError(f"Custom node type {node_type!r} collides with a built-in node.")
    if node_type in seen_types:
        raise ValueError(f"Duplicate custom node type {node_type!r}.")

    title = str(raw.get("title") or node_type).strip()
    description = str(raw.get("description") or f"Custom node loaded from {source_file}.").strip()
    category = str(raw.get("category") or "custom").strip() or "custom"
    # Never allow custom nodes to inject into strict internal execution-category split without mapping
    if category == "execution":
        category = "custom"
    inputs = [_normalize_port(p, strict=strict, direction="input") for p in (raw.get("inputs") or [])]
    outputs = [_normalize_port(p, strict=strict, direction="output") for p in (raw.get("outputs") or [])]
    fields = [_normalize_field(f, strict=strict) for f in (raw.get("fields") or [])]
    summary_fields = [str(k) for k in (raw.get("summary_fields") or [])]
    canvas = raw.get("canvas")
    if not isinstance(canvas, dict) or "x" not in canvas or "y" not in canvas:
        canvas = {"x": 200, "y": 200}

    return {
        "type": node_type,
        "title": title,
        "category": category,
        "description": description,
        "role": ROLE_CUSTOM_NODE,
        "singleton": bool(raw.get("singleton", False)),
        "canvas": {"x": float(canvas["x"]), "y": float(canvas["y"])},
        "inputs": inputs,
        "outputs": outputs,
        "summary_fields": summary_fields,
        "fields": fields,
        "source": "custom",
        "source_file": source_file,
    }


def _evict_modules(module_names: list[str]) -> None:
    if not module_names:
        return
    roots = set(module_names)
    for name in tuple(sys.modules):
        if name.partition(".")[0] in roots:
            sys.modules.pop(name, None)


def _scan_into_state(
    state: _WorkspaceCustomNodesState,
    *,
    builtin_types: set[str],
    force: bool = False,
) -> bool:
    """Scan ``<workspace>/custom_nodes`` if needed. Returns True if definitions/errors changed."""
    directory = custom_nodes_dir(state.root)
    if not state.config.auto_scan_custom_nodes:
        changed = bool(state.definitions or state.errors or state.fingerprint is not None)
        _evict_modules(state.loaded_module_names)
        state.loaded_module_names = []
        state.definitions = {}
        state.errors = []
        state.fingerprint = None
        if changed:
            state.revision += 1
            state.last_scan_at = _now_iso()
        return changed

    files, discovery_errors = _discover_python_files(directory)
    fingerprint = _compute_fingerprint(directory, files)
    if not force and state.fingerprint == fingerprint:
        # Already scanned this exact directory state (or hot_reload disabled after initial scan)
        return False
    if not force and state.fingerprint is not None and not state.config.hot_reload_custom_nodes:
        # Initial scan already done and hot-reload is explicitly turned off
        return False

    previous_signature = (
        sorted(state.definitions.keys()),
        [(k, v.get("title"), v.get("fields"), v.get("inputs"), v.get("outputs")) for k, v in sorted(state.definitions.items())],
        list(state.errors),
    )

    _evict_modules(state.loaded_module_names)
    importlib.invalidate_caches()
    new_module_names: list[str] = []
    new_definitions: dict[str, dict[str, Any]] = {}
    new_errors: list[dict[str, str]] = list(discovery_errors)
    seen_types: set[str] = set()
    root_resolved = directory.resolve()

    for path in files:
        rel = path.relative_to(root_resolved).as_posix()
        digest = hashlib.sha256(f"{state.root}:{rel}:{state.revision + 1}".encode("utf-8")).hexdigest()[:12]
        mod_name = f"_arrietty_custom_node_{digest}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, str(path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {rel}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            new_module_names.append(mod_name)
            # Same-size edits within one second can leave timestamp-based bytecode valid.
            code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
            exec(code, module.__dict__)

            raw_specs: list[Any] = []
            if callable(getattr(module, "register_nodes", None)):
                registered = module.register_nodes()
                if not isinstance(registered, (list, tuple)):
                    raise ValueError("register_nodes() must return a list of node spec dicts.")
                raw_specs.extend(registered)
            elif hasattr(module, "NODE_SPECS"):
                specs_attr = getattr(module, "NODE_SPECS")
                if not isinstance(specs_attr, (list, tuple)):
                    raise ValueError("NODE_SPECS must be a list of node spec dicts.")
                raw_specs.extend(specs_attr)
            elif hasattr(module, "NODE_SPEC"):
                raw_specs.append(getattr(module, "NODE_SPEC"))
            else:
                if state.config.strict_validation:
                    raise ValueError("Module exports none of register_nodes(), NODE_SPECS, or NODE_SPEC.")

            for raw in raw_specs:
                normalized = _normalize_custom_node_spec(
                    raw,
                    source_file=rel,
                    builtin_types=builtin_types,
                    seen_types=seen_types,
                    strict=state.config.strict_validation,
                )
                seen_types.add(normalized["type"])
                new_definitions[normalized["type"]] = normalized
        except Exception as exc:  # noqa: BLE001 - isolate broken custom node modules from crashing Studio
            new_errors.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})

    state.loaded_module_names = new_module_names
    state.definitions = new_definitions
    state.errors = new_errors
    state.fingerprint = fingerprint
    state.last_scan_at = _now_iso()

    new_signature = (
        sorted(state.definitions.keys()),
        [(k, v.get("title"), v.get("fields"), v.get("inputs"), v.get("outputs")) for k, v in sorted(state.definitions.items())],
        list(state.errors),
    )
    if force or new_signature != previous_signature or state.revision == 0:
        state.revision += 1
        return True
    return False


def get_environment_config(root: Path) -> dict[str, Any]:
    with _LOCK:
        return _state_for(root).config.to_dict()


def apply_environment_params(
    root: Path,
    params: dict[str, Any],
    *,
    builtin_types: set[str] | None = None,
) -> dict[str, Any]:
    """Update workspace Environment node settings live and rescan if needed."""
    with _LOCK:
        state = _state_for(root)
        prev_cfg = state.config.to_dict()
        if "auto_scan_custom_nodes" in params:
            state.config.auto_scan_custom_nodes = bool(params["auto_scan_custom_nodes"])
        if "hot_reload_custom_nodes" in params:
            state.config.hot_reload_custom_nodes = bool(params["hot_reload_custom_nodes"])
        if "poll_interval_seconds" in params:
            try:
                interval = float(params["poll_interval_seconds"])
            except (TypeError, ValueError):
                interval = state.config.poll_interval_seconds
            state.config.poll_interval_seconds = max(1.0, min(60.0, interval))
        if "strict_validation" in params:
            state.config.strict_validation = bool(params["strict_validation"])

        cfg_changed = state.config.to_dict() != prev_cfg
        rescan_force = (
            cfg_changed
            and state.config.auto_scan_custom_nodes
            and (
                not prev_cfg["auto_scan_custom_nodes"]
                or state.config.strict_validation != prev_cfg["strict_validation"]
            )
        )
        _scan_into_state(
            state,
            builtin_types=builtin_types or set(),
            force=rescan_force,
        )
        return _status_dict(state)


def reload_custom_nodes(
    root: Path,
    *,
    builtin_types: set[str] | None = None,
) -> dict[str, Any]:
    """Force an immediate zero-restart reload of ``<workspace>/custom_nodes``."""
    with _LOCK:
        state = _state_for(root)
        _scan_into_state(state, builtin_types=builtin_types or set(), force=True)
        return _status_dict(state)


def active_custom_node_definitions(
    root: Path,
    *,
    builtin_types: set[str],
) -> dict[str, dict[str, Any]]:
    """Return currently active custom node definitions (hot-reloading on mtime change)."""
    with _LOCK:
        state = _state_for(root)
        _scan_into_state(state, builtin_types=builtin_types, force=False)
        return {k: dict(v) for k, v in state.definitions.items()}


def custom_nodes_status(
    root: Path,
    *,
    builtin_types: set[str] | None = None,
) -> dict[str, Any]:
    """Return live status of ``<workspace>/custom_nodes`` (polling mtime if hot-reload is on)."""
    with _LOCK:
        state = _state_for(root)
        _scan_into_state(state, builtin_types=builtin_types or set(), force=False)
        return _status_dict(state)


def _status_dict(state: _WorkspaceCustomNodesState) -> dict[str, Any]:
    directory = custom_nodes_dir(state.root)
    return {
        "directory": str(directory),
        "directory_exists": directory.is_dir(),
        "revision": state.revision,
        "last_scan_at": state.last_scan_at,
        "config": state.config.to_dict(),
        "loaded_count": len(state.definitions),
        "loaded_nodes": [
            {
                "type": spec["type"],
                "title": spec["title"],
                "category": spec["category"],
                "source_file": spec.get("source_file", ""),
            }
            for spec in sorted(state.definitions.values(), key=lambda s: s["type"])
        ],
        "errors": list(state.errors),
    }


def reset_custom_nodes_registry(root: Path | None = None) -> None:
    """Test helper: clear cached workspace state and evict dynamic modules."""
    with _LOCK:
        if root is None:
            for st in _WORKSPACES.values():
                _evict_modules(st.loaded_module_names)
            _WORKSPACES.clear()
        else:
            st = _WORKSPACES.pop(Path(root).expanduser().resolve(), None)
            if st is not None:
                _evict_modules(st.loaded_module_names)
