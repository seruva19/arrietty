from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.contracts import discover_project_paths
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_nodes import _graph_templates, _node_type_catalog
from arrietty.graph_templates import _template_by_id, _template_descriptors
from arrietty.graph_normalize import normalize_graph_spec
from arrietty.graph_shared import CompiledGraph, GRAPH_VERSION, SavedGraphWorkflow
from arrietty.graph_storage import (
    list_saved_graph_workflows,
    load_graph_workflow,
    materialize_graph_run,
    save_graph_workflow,
)
from arrietty.backend_readiness import BACKEND_RELEASE_READINESS
from arrietty.backend_summary import backend_summaries


def _custom_nodes_catalog_status(root: Path) -> dict[str, Any]:
    from arrietty.custom_nodes import custom_nodes_status
    from arrietty.graph_catalog import _builtin_node_type_map

    return custom_nodes_status(root, builtin_types=set(_builtin_node_type_map(root)))


def graph_catalog(project_root: Path | None = None) -> dict[str, Any]:
    paths = discover_project_paths(project_root)
    definitions = _node_type_map(paths.root)
    return {
        "version": GRAPH_VERSION,
        "backend_readiness": {
            backend: dict(descriptor)
            for backend, descriptor in BACKEND_RELEASE_READINESS.items()
        },
        "node_types": _node_type_catalog(paths.root, definitions),
        "custom_nodes": _custom_nodes_catalog_status(paths.root),
        "templates": _graph_templates(paths.root, definitions),
        "saved_workflows": [workflow.to_dict() for workflow in list_saved_graph_workflows(paths.root)],
    }


def graph_catalog_metadata(project_root: Path | None = None) -> dict[str, Any]:
    """Public catalog without template or saved-workflow graph bodies."""
    paths = discover_project_paths(project_root)
    definitions = _node_type_map(paths.root)
    saved = []
    for workflow in list_saved_graph_workflows(paths.root):
        payload = workflow.to_dict()
        saved.append({"name": payload["name"], "slug": payload["slug"]})
    return {
        "version": GRAPH_VERSION,
        "backend_summary": backend_summaries(),
        "backend_readiness": {
            backend: dict(descriptor)
            for backend, descriptor in BACKEND_RELEASE_READINESS.items()
        },
        "node_types": _node_type_catalog(paths.root, definitions),
        "custom_nodes": _custom_nodes_catalog_status(paths.root),
        "templates": _template_descriptors(paths.root, definitions),
        "saved_workflows": saved,
    }


def graph_template_by_id(template_id: str, project_root: Path | None = None) -> dict[str, Any] | None:
    paths = discover_project_paths(project_root)
    return _template_by_id(paths.root, template_id)


__all__ = [
    "CompiledGraph",
    "SavedGraphWorkflow",
    "compile_graph_spec",
    "graph_catalog",
    "graph_catalog_metadata",
    "graph_template_by_id",
    "list_saved_graph_workflows",
    "load_graph_workflow",
    "materialize_graph_run",
    "normalize_graph_spec",
    "save_graph_workflow",
]
