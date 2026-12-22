"""Unified Studio Run Preflight aggregator with canonical plan_digest and secret redaction."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

from huggingface_hub import get_token

from arrietty.assets.vendor import BUNDLED_VENDOR_DIRS
from arrietty.backend_environments import backend_environment, default_environment_root
from arrietty.backend_manifest import BACKEND_MANIFESTS, is_copyleft_license
from arrietty.config_base import ConfigError
from arrietty.contracts import ProjectPaths
from arrietty.upstream_prepare import resolve_upstream_pin

_HF_TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9_]{8,}")

# Heuristic minimum VRAM (GB) by Tier-1 / common backend when card has no explicit number
_DEFAULT_MIN_VRAM_GB: dict[str, float] = {
    "acestep": 12.0,
    "acemusic_flash": 12.0,
    "diffrhythm2": 10.0,
    "stable_audio3": 12.0,
    "heartlib": 16.0,
    "songgeneration": 16.0,
    "yue": 24.0,
    "yue2": 24.0,
    "musicgen_style": 10.0,
    "jasco": 10.0,
}


def redact_secret_text(text: str, secret: str | None) -> str:
    """Remove any occurrence of ``secret`` (raw or URL-encoded) and Hugging Face token patterns."""
    if not text:
        return text
    cleaned = str(text)
    if secret:
        raw = str(secret)
        if raw:
            cleaned = cleaned.replace(raw, "[REDACTED]")
            encoded = quote(raw, safe="")
            if encoded and encoded != raw:
                cleaned = cleaned.replace(encoded, "[REDACTED]")
    cleaned = _HF_TOKEN_PATTERN.sub("[REDACTED]", cleaned)
    return cleaned


def _infer_backend_from_graph(graph: Mapping[str, Any] | None) -> str | None:
    if not isinstance(graph, Mapping):
        return None
    nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        return None
    for node in nodes:
        if not isinstance(node, Mapping):
            continue
        params = node.get("params") if isinstance(node.get("params"), Mapping) else {}
        for key in ("backend", "model_backend"):
            candidate = str(params.get(key) or "").strip()
            if candidate in BACKEND_MANIFESTS:
                return candidate
        node_type = str(node.get("type") or "").strip()
        for prefix in ("trainer_", "model_", "infer_", "generate_"):
            if node_type.startswith(prefix):
                tail = node_type[len(prefix):]
                if tail in BACKEND_MANIFESTS:
                    return tail
        for suffix in ("_model", "_trainer", "_infer", "_generate"):
            if node_type.endswith(suffix):
                head = node_type[: -len(suffix)]
                if head in BACKEND_MANIFESTS:
                    return head
    return None


def _validate_graph_for_preflight(
    graph: Mapping[str, Any] | None,
    *,
    project_root: Path | None = None,
) -> list[str]:
    if graph is None:
        return []
    errors: list[str] = []
    if not isinstance(graph, Mapping):
        return ["Graph specification must be a JSON object."]
    nodes = graph.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        errors.append("Workflow graph has no nodes.")
        return errors
    try:
        from arrietty.graph_compile import compile_graph_spec
        from arrietty.graph_shared import SINK_NODE_TYPES
        from arrietty.graph_sink_select import select_graph_sink

        graph_dict = dict(graph)
        try:
            compile_graph_spec(graph_dict, project_root=project_root)
        except ConfigError as exc:
            if "Choose which trainer or inference node to run." not in str(exc):
                raise
            sinks = [
                node for node in nodes
                if isinstance(node, Mapping) and str(node.get("type", "")) in SINK_NODE_TYPES
            ]
            if not sinks:
                raise
            for sink in sinks:
                sink_id = str(sink.get("id", "")).strip()
                if not sink_id:
                    continue
                compile_graph_spec(select_graph_sink(graph_dict, sink_id), project_root=project_root)
    except Exception as exc:
        errors.append(f"Graph validation error: {exc}")
    return errors


def _vendor_dir_present(paths: ProjectPaths, backend_id: str) -> tuple[bool, str | None]:
    manifest = BACKEND_MANIFESTS[backend_id]
    contract = manifest.vendor_contract
    bundled_name = BUNDLED_VENDOR_DIRS.get(backend_id)
    if not contract.required_files:
        return True, bundled_name
    candidates: list[Path] = []
    if bundled_name:
        candidates.append(paths.root / "vendor" / bundled_name)
    candidates.append(paths.root / "vendor" / backend_id)
    for base in candidates:
        if base.is_dir() and all((base / rel).exists() for rel in contract.required_files):
            return True, str(base.relative_to(paths.root)).replace("\\", "/")
    return False, (f"vendor/{bundled_name}" if bundled_name else f"vendor/{backend_id}")


def _assess_vram(backend_id: str, vram_gb: float | None) -> dict[str, Any]:
    recommended = _DEFAULT_MIN_VRAM_GB.get(backend_id, 8.0)
    if vram_gb is None:
        return {
            "status": "unknown",
            "vram_gb": None,
            "recommended_gb": recommended,
            "hint": f"Recommended >= {recommended:.0f} GB VRAM (select GPU profile to check fit).",
        }
    if vram_gb >= recommended:
        return {
            "status": "ok",
            "vram_gb": float(vram_gb),
            "recommended_gb": recommended,
            "hint": f"{vram_gb:.0f} GB fits {backend_id} cleanly (recommended >= {recommended:.0f} GB).",
        }
    if vram_gb >= max(6.0, recommended * 0.6):
        return {
            "status": "tight",
            "vram_gb": float(vram_gb),
            "recommended_gb": recommended,
            "hint": f"{vram_gb:.0f} GB is tight for {backend_id} (recommended {recommended:.0f} GB); enable int8/nf4 or CPU offload.",
        }
    return {
        "status": "insufficient",
        "vram_gb": float(vram_gb),
        "recommended_gb": recommended,
        "hint": f"{vram_gb:.0f} GB is below {recommended:.0f} GB minimum for {backend_id}; consider offloading or a smaller variant.",
    }


def _compute_plan_digest(canonical_payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_studio_preflight(
    paths: ProjectPaths,
    *,
    graph: Mapping[str, Any] | None = None,
    backend_id: str | None = None,
    vram_gb: float | None = None,
) -> dict[str, Any]:
    """Read-only Unified Studio Run Preflight across graph, env, upstream pin, weights, license, and VRAM."""
    resolved_backend = (backend_id or "").strip() or _infer_backend_from_graph(graph)
    if not resolved_backend:
        raise ConfigError("Provide backend_id or a workflow graph with a recognizable backend node.")
    if resolved_backend not in BACKEND_MANIFESTS:
        raise ConfigError(f"Unknown backend_id: {resolved_backend!r}")

    manifest = BACKEND_MANIFESTS[resolved_backend]
    display_name = str(manifest.card.get("display_name") or resolved_backend)

    # 1. Graph validation
    graph_errors = _validate_graph_for_preflight(graph, project_root=paths.root)

    # 2. Isolated environment check (read-only)
    env_root = default_environment_root()
    env = backend_environment(resolved_backend, root=env_root)
    env_status = "installed" if (env is not None and env.valid) else ("invalid" if env is not None else "missing")
    env_error = env.error if env is not None else None

    # 3. Upstream pin & vendor tree check
    pin = resolve_upstream_pin(resolved_backend)
    vendor_present, vendor_rel_path = _vendor_dir_present(paths, resolved_backend)
    upstream_needs_prepare = bool(pin is not None and not vendor_present)
    upstream_info: dict[str, Any] | None = None
    if pin is not None:
        upstream_info = {
            "repo_url": pin.repo_url,
            "commit_sha": pin.commit_sha,
            "spdx_license": pin.spdx_license,
            "isolation_policy": pin.isolation_policy,
            "weight_access": pin.weight_access,
            "allow_auto_fetch": pin.allow_auto_fetch,
            "vendor_present": vendor_present,
            "vendor_path": vendor_rel_path,
        }

    # 4. Weights & HF token check (read-only, never leaks token)
    hf_token_present = bool(
        get_token()
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    supply_mode = str(manifest.weights.get("supply_mode") or "unknown")
    gated = bool(manifest.license.gated or (pin is not None and pin.weight_access == "gated_hf_token"))
    manual_weights = bool(
        supply_mode in ("manual", "manual_local", "user_supplied")
        or (pin is not None and pin.weight_access == "manual_local")
    )
    copyleft = bool(
        is_copyleft_license(manifest.license.note)
        or (pin is not None and is_copyleft_license(pin.spdx_license))
    )

    # 5. VRAM assessment
    vram_assessment = _assess_vram(resolved_backend, vram_gb)

    # 6. Planned actions
    actions: list[dict[str, Any]] = []
    if env_status != "installed":
        actions.append(
            {
                "kind": "prepare_environment",
                "backend_id": resolved_backend,
                "installer": manifest.install_policy.installer or "uv",
                "profile": manifest.install_policy.profile,
                "summary": f"Prepare isolated {manifest.install_policy.installer or 'uv'} environment for {display_name}",
            }
        )
    if upstream_needs_prepare and pin is not None:
        actions.append(
            {
                "kind": "prepare_upstream",
                "backend_id": resolved_backend,
                "repo_url": pin.repo_url,
                "commit_sha": pin.commit_sha,
                "target": vendor_rel_path,
                "summary": f"Clone pinned upstream {pin.commit_sha[:10]} into {vendor_rel_path}",
            }
        )
    if gated and not hf_token_present:
        actions.append(
            {
                "kind": "provide_hf_token",
                "backend_id": resolved_backend,
                "summary": f"Provide a Hugging Face token with accepted gated terms for {display_name}",
            }
        )
    if manual_weights:
        actions.append(
            {
                "kind": "manual_weights",
                "backend_id": resolved_backend,
                "summary": f"Supply local weights manually for {display_name} ({supply_mode})",
            }
        )

    # 7. Overall preflight status
    if graph_errors:
        status = "graph_error"
    elif manual_weights:
        status = "needs_manual_weights"
    elif gated and not hf_token_present:
        status = "needs_hf_token"
    elif env_status != "installed" or upstream_needs_prepare:
        status = "needs_prepare"
    else:
        status = "ready"

    # 8. Flat checklist for UI rendering
    checks = [
        {
            "id": "graph",
            "label": "Graph validation",
            "state": "error" if graph_errors else "ready",
            "detail": "; ".join(graph_errors) if graph_errors else "Workflow structure valid",
        },
        {
            "id": "environment",
            "label": "Isolated environment",
            "state": "ready" if env_status == "installed" else "warning",
            "detail": (
                f"Installed ({manifest.install_policy.profile or resolved_backend})"
                if env_status == "installed"
                else (env_error or f"Environment {env_status}; can be prepared with confirmation")
            ),
        },
        {
            "id": "upstream",
            "label": "Pinned upstream",
            "state": "ready" if (vendor_present or pin is None) else "warning",
            "detail": (
                f"Pinned {pin.commit_sha[:10]} ({pin.spdx_license}, {pin.isolation_policy})"
                if pin is not None
                else "Built-in / no separate upstream checkout required"
            ),
        },
        {
            "id": "weights",
            "label": "Weights & access",
            "state": (
                "error"
                if (manual_weights or (gated and not hf_token_present))
                else "ready"
            ),
            "detail": (
                "Manual local weights required"
                if manual_weights
                else (
                    "Gated weights — HF_TOKEN required"
                    if (gated and not hf_token_present)
                    else f"{supply_mode} ({'gated, token present' if gated else 'public'})"
                )
            ),
        },
        {
            "id": "vram",
            "label": "VRAM budget",
            "state": (
                "ready"
                if vram_assessment["status"] == "ok"
                else ("error" if vram_assessment["status"] == "insufficient" else "warning")
            ),
            "detail": vram_assessment["hint"],
        },
    ]

    graph_digest = (
        _compute_plan_digest(graph) if isinstance(graph, Mapping) else None
    )
    canonical_plan = {
        "project_root": str(paths.root.resolve()),
        "backend_id": resolved_backend,
        "graph_digest": graph_digest,
        "status": status,
        "env_status": env_status,
        "upstream_sha": pin.commit_sha if pin is not None else None,
        "vendor_present": vendor_present,
        "gated": gated,
        "hf_token_present": hf_token_present,
        "manual_weights": manual_weights,
        "actions": actions,
    }
    plan_digest = _compute_plan_digest(canonical_plan)

    return {
        "backend_id": resolved_backend,
        "display_name": display_name,
        "status": status,
        "plan_digest": plan_digest,
        "vram_gb": vram_gb,
        "vram_assessment": vram_assessment,
        "environment": {
            "status": env_status,
            "error": env_error,
            "installer": manifest.install_policy.installer,
            "profile": manifest.install_policy.profile,
        },
        "upstream": upstream_info,
        "weights": {
            "supply_mode": supply_mode,
            "gated": gated,
            "manual_weights": manual_weights,
            "hf_token_present": hf_token_present,
        },
        "license": {
            "status": manifest.license.status,
            "non_commercial": manifest.license.non_commercial,
            "gated": manifest.license.gated,
            "copyleft": copyleft,
            "note": manifest.license.note,
        },
        "graph_errors": graph_errors,
        "actions": actions,
        "checks": checks,
    }
