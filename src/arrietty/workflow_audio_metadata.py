from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from arrietty import __version__
from arrietty._workflow_metadata_sanitize import (
    _is_sensitive_key,
    _sanitize_value,
)
from arrietty.audio_workflow_codecs import (
    SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS,
    WorkflowMetadataError,
    _check_safe_regular_file,
    decode_workflow_payload,
    encode_workflow_payload,
    read_embedded_payload,
    read_embedded_payload_bytes,
    write_embedded_payload,
    write_embedded_payload_bytes,
)

__all__ = [
    "ENVELOPE_FORMAT",
    "ENVELOPE_FORMAT_VERSION",
    "VALID_EMBED_MODES",
    "VALID_NODE_EMBED_MODES",
    "_is_sensitive_key",
    "build_workflow_envelope",
    "embed_workflow_in_file",
    "embed_workflow_in_run_outputs",
    "extract_workflow_from_bytes",
    "extract_workflow_from_file",
    "resolve_embed_mode",
    "rewrite_audio_workflow_bytes",
    "validate_workflow_envelope",
]

ENVELOPE_FORMAT = "arrietty-audio-workflow"
ENVELOPE_FORMAT_VERSION = 1
VALID_EMBED_MODES = ("full", "portable", "off")
VALID_NODE_EMBED_MODES = ("inherit", "full", "portable", "off")
_INTERNAL_RUN_AUDIO_DIRS = frozenset({"lada-audio", "audio-preparation"})


def _reject_non_finite_constant(token: str) -> Any:
    raise WorkflowMetadataError(f"Non-finite JSON constant not allowed: {token!r}")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise WorkflowMetadataError(f"Non-finite JSON float not allowed: {token!r}")
    return val


def _parse_strict_json(raw: bytes) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_non_finite_constant,
            parse_float=_parse_finite_float,
        )
    except WorkflowMetadataError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise WorkflowMetadataError("Embedded workflow metadata is not valid JSON.") from exc


def resolve_embed_mode(
    graph: dict[str, Any] | None, *, env: Mapping[str, str] | None = None,
) -> Literal["full", "portable", "off"]:
    if isinstance(graph, dict):
        for node in graph.get("nodes") or ():
            if isinstance(node, dict) and node.get("type") == "seed_recipe":
                params = node.get("params") if isinstance(node.get("params"), dict) else {}
                raw_mode = str(params.get("workflow_embed_mode") or "").strip().lower()
                if raw_mode in VALID_EMBED_MODES:
                    return raw_mode  # type: ignore[return-value]
                if params.get("embed_recipe_metadata") is False:
                    return "off"
                break
    source_env = os.environ if env is None else env
    env_mode = str(source_env.get("ARRIETTY_EMBED_WORKFLOW_METADATA") or "").strip().lower()
    if env_mode in VALID_EMBED_MODES:
        return env_mode  # type: ignore[return-value]
    return "full"


def build_workflow_envelope(
    graph: dict[str, Any],
    *,
    project_root: Path | None = None,
    mode: str = "full",
    backend: str = "",
    model_variant: str = "",
    effective_seed: int | None = None,
    config_sha256: str = "",
    created_at: str | None = None,
) -> dict[str, Any] | None:
    if mode not in VALID_EMBED_MODES:
        raise WorkflowMetadataError(f"Invalid workflow embed mode: {mode!r}")
    if mode == "off":
        return None
    if not isinstance(graph, dict):
        raise WorkflowMetadataError("Workflow graph must be a JSON object.")

    try:
        sanitized_graph = copy.deepcopy(graph)
        redacted_fields: set[str] = set()
        nodes = sanitized_graph.get("nodes")
        if isinstance(nodes, list):
            for idx, node in enumerate(nodes):
                if not isinstance(node, dict):
                    continue
                node_id = str(node.get("id") or f"node_{idx}")
                params = node.get("params")
                if isinstance(params, dict):
                    node["params"] = _sanitize_value(
                        params,
                        node_id=node_id,
                        param_path="",
                        key_name="",
                        mode=mode,
                        project_root=project_root,
                        redacted_fields=redacted_fields,
                    )
    except RecursionError as exc:
        raise WorkflowMetadataError("Workflow graph exceeds maximum nesting depth.") from exc

    timestamp = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    sorted_redacted = sorted(redacted_fields)
    return {
        "format": ENVELOPE_FORMAT,
        "format_version": ENVELOPE_FORMAT_VERSION,
        "arrietty_version": __version__,
        "embed_mode": mode,
        "created_at": timestamp,
        "backend": str(backend or ""),
        "model_variant": str(model_variant or ""),
        "effective_seed": effective_seed if isinstance(effective_seed, int) and not isinstance(effective_seed, bool) else None,
        "config_sha256": str(config_sha256 or ""),
        "portable_paths_redacted": bool(sorted_redacted),
        "redacted_path_fields": sorted_redacted,
        "graph": sanitized_graph,
    }


def validate_workflow_envelope(envelope: Any) -> dict[str, Any]:
    if not isinstance(envelope, dict):
        raise WorkflowMetadataError("Embedded workflow envelope must be a JSON object.")
    if envelope.get("format") != ENVELOPE_FORMAT:
        raise WorkflowMetadataError(f"Unsupported workflow envelope format: {envelope.get('format')!r}")
    ver = envelope.get("format_version")
    if type(ver) is not int or ver != ENVELOPE_FORMAT_VERSION:
        raise WorkflowMetadataError(f"Unsupported workflow envelope version: {ver!r}")
    if envelope.get("embed_mode") not in VALID_EMBED_MODES:
        raise WorkflowMetadataError(f"Invalid envelope embed_mode: {envelope.get('embed_mode')!r}")
    graph = envelope.get("graph")
    if not isinstance(graph, dict) or graph.get("version") != 8:
        raise WorkflowMetadataError("Embedded workflow graph must be GRAPH_VERSION = 8.")
    if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        raise WorkflowMetadataError("Embedded workflow graph must contain nodes and edges lists.")
    return envelope


def _serialize_envelope_payload(envelope: dict[str, Any]) -> str:
    validated = validate_workflow_envelope(envelope)
    try:
        raw = json.dumps(validated, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise WorkflowMetadataError(f"Workflow envelope cannot be serialized as strict JSON: {exc}") from exc
    return encode_workflow_payload(raw)


def embed_workflow_in_file(
    path: Path, envelope: dict[str, Any], *, allowed_root: Path | None = None,
) -> None:
    payload = _serialize_envelope_payload(envelope)
    write_embedded_payload(path, payload, allowed_root=allowed_root)


def extract_workflow_from_bytes(data: bytes, suffix: str) -> dict[str, Any] | None:
    payload = read_embedded_payload_bytes(data, suffix)
    if payload is None:
        return None
    raw = decode_workflow_payload(payload)
    return validate_workflow_envelope(_parse_strict_json(raw))


def extract_workflow_from_file(path: Path) -> dict[str, Any] | None:
    payload = read_embedded_payload(path)
    if payload is None:
        return None
    raw = decode_workflow_payload(payload)
    return validate_workflow_envelope(_parse_strict_json(raw))


def rewrite_audio_workflow_bytes(
    path: Path, *, mode: Literal["portable", "off"], project_root: Path | None = None,
) -> bytes:
    if mode not in ("portable", "off"):
        raise WorkflowMetadataError(f"Rewrite mode must be 'portable' or 'off', got {mode!r}.")
    resolved = _check_safe_regular_file(path)
    raw = resolved.read_bytes()
    if mode == "off":
        return write_embedded_payload_bytes(raw, resolved.suffix, None)
    existing = extract_workflow_from_bytes(raw, resolved.suffix)
    if existing is None:
        return write_embedded_payload_bytes(raw, resolved.suffix, None)
    rebuilt = build_workflow_envelope(
        existing["graph"],
        project_root=project_root,
        mode="portable",
        backend=str(existing.get("backend") or ""),
        model_variant=str(existing.get("model_variant") or ""),
        effective_seed=existing.get("effective_seed"),
        config_sha256=str(existing.get("config_sha256") or ""),
        created_at=str(existing.get("created_at") or "") or None,
    )
    assert rebuilt is not None
    prior_fields = existing.get("redacted_path_fields")
    merged_redacted = sorted(
        {*(f for f in prior_fields if isinstance(f, str)), *rebuilt["redacted_path_fields"]}
        if isinstance(prior_fields, list)
        else rebuilt["redacted_path_fields"]
    )
    rebuilt["redacted_path_fields"] = merged_redacted
    rebuilt["portable_paths_redacted"] = bool(merged_redacted) or bool(existing.get("portable_paths_redacted"))
    return write_embedded_payload_bytes(raw, resolved.suffix, _serialize_envelope_payload(rebuilt))


def embed_workflow_in_run_outputs(
    output_dir: Path,
    graph_path: Path,
    *,
    project_root: Path,
    config_path: Path | None = None,
    backend: str = "",
    model_variant: str = "",
    effective_seed: int | None = None,
    min_mtime_ns: int | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> int:
    def _warn(msg: str) -> None:
        if on_warning is not None:
            try:
                on_warning(msg)
            except BaseException:
                pass

    if not graph_path.is_file() or not output_dir.is_dir():
        return 0
    try:
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _warn(f"Skipped workflow embedding: could not read workflow graph ({exc}).")
        return 0

    mode = resolve_embed_mode(graph)
    if mode == "off":
        return 0

    seed = effective_seed
    if seed is None:
        recipe_file = graph_path.with_name("recipe.json")
        if recipe_file.is_file():
            try:
                recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
                raw_seed = recipe.get("effective_seed") if isinstance(recipe, dict) else None
                if type(raw_seed) is int:
                    seed = raw_seed
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                pass

    config_sha = ""
    if config_path is not None and config_path.is_file():
        try:
            config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
        except OSError:
            pass

    try:
        envelope = build_workflow_envelope(
            graph,
            project_root=project_root,
            mode=mode,
            backend=backend,
            model_variant=model_variant,
            effective_seed=seed,
            config_sha256=config_sha,
        )
    except WorkflowMetadataError as exc:
        _warn(f"Skipped workflow embedding: {exc}")
        return 0
    if envelope is None:
        return 0

    try:
        payload = _serialize_envelope_payload(envelope)
    except WorkflowMetadataError as exc:
        _warn(f"Skipped workflow embedding: {exc}")
        return 0

    out_resolved = output_dir.resolve()
    embedded_count = 0
    for dirpath, dirnames, filenames in os.walk(out_resolved, followlinks=False):
        current_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            child = current_dir / dname
            try:
                rel = child.relative_to(out_resolved)
            except ValueError:
                continue
            if rel.parts and rel.parts[0] in _INTERNAL_RUN_AUDIO_DIRS:
                continue
            if child.is_symlink():
                continue
            try:
                if not child.resolve().is_relative_to(out_resolved):
                    continue
            except OSError:
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            fpath = current_dir / fname
            if fpath.suffix.lower() not in SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS:
                continue
            if fpath.is_symlink():
                continue
            try:
                st = fpath.stat()
                if min_mtime_ns is not None and st.st_mtime_ns < min_mtime_ns:
                    continue
                write_embedded_payload(fpath, payload, allowed_root=out_resolved)
                embedded_count += 1
            except (WorkflowMetadataError, OSError, ValueError) as exc:
                _warn(f"Could not embed workflow metadata in {fpath.name}: {exc}")
    return embedded_count
