from __future__ import annotations

import json
import logging
import os
from tempfile import NamedTemporaryFile, mkdtemp
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.contracts import discover_project_paths
from arrietty.graph_normalize import normalize_graph_spec
from arrietty.graph_shared import CompiledGraph, SavedGraphWorkflow, _slugify

logger = logging.getLogger(__name__)


def materialize_graph_run(compiled: CompiledGraph, project_root: Path | None = None) -> tuple[Path, Path]:
    paths = discover_project_paths(project_root)
    normalized_graph = normalize_graph_spec(compiled.graph, paths.root)
    if getattr(compiled.config.eval, "prompt_suite", None) is not None:
        from arrietty.training.evaluation_grid_runtime import preflight_grid

        preflight_grid(compiled.config)
    slug = _slugify(compiled.config.project_name)
    graph_dir = paths.root / "output" / "graph-configs" / slug
    graph_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = Path(mkdtemp(prefix="run-", dir=graph_dir))
    config_path = snapshot_dir / "config.yaml"
    graph_path = snapshot_dir / "workflow.graph.json"
    config_path.write_text(compiled.yaml_text, encoding="utf-8")
    graph_path.write_text(json.dumps(normalized_graph, indent=2), encoding="utf-8")
    if ((getattr(compiled, "workspace", {}) or {}).get("seed_recipe") or {}).get("embed_recipe_metadata"):
        from arrietty.workspace_controls import recipe_payload, write_recipe_metadata

        write_recipe_metadata(snapshot_dir, recipe_payload(compiled, normalized_graph))
    return config_path, graph_path


def save_graph_workflow(
    graph: dict[str, Any], *, name: str, project_root: Path | None = None,
    workflow_id: str | None = None,
) -> SavedGraphWorkflow:
    paths = discover_project_paths(project_root)
    normalized = normalize_graph_spec(graph, paths.root)
    # Keep the structured editor value and its row ordering in the graph. An
    # empty new node may be saved as a draft; supplied suites must be valid.
    for node in normalized["nodes"]:
        if node["type"] == "prompt_suite":
            raw_suite = node["params"].get("prompt_suite")
            if raw_suite is not None:
                from arrietty.prompt_suites import PromptSuite

                PromptSuite.from_dict(raw_suite)
    normalized_name = name.strip() or str(normalized.get("name", "")).strip() or "workflow"
    normalized["name"] = normalized_name
    if workflow_id is not None:
        if not workflow_id or _slugify(workflow_id) != workflow_id:
            raise ConfigError("Invalid saved workflow ID.")
        load_graph_workflow(workflow_id, paths.root)
    base_slug = _slugify(normalized_name)[:100].rstrip("-")
    payload = {"name": normalized_name, "graph": normalized}
    serialized = json.dumps(payload, indent=2)
    paths.graph_configs.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=paths.graph_configs, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(serialized)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if workflow_id is not None:
            slug = workflow_id
            path = paths.graph_configs / f"{slug}.json"
            temp.replace(path)
        else:
            index = 1
            while True:
                slug = base_slug if index == 1 else f"{base_slug}-{index}"
                path = paths.graph_configs / f"{slug}.json"
                try:
                    os.link(temp, path)
                    break
                except FileExistsError:
                    index += 1
    finally:
        temp.unlink(missing_ok=True)
    return SavedGraphWorkflow(name=normalized_name, slug=slug, path=path, graph=normalized)


def load_graph_workflow(slug: str, project_root: Path | None = None) -> SavedGraphWorkflow:
    paths = discover_project_paths(project_root)
    path = paths.graph_configs / f"{_slugify(slug)}.json"
    if not path.is_file():
        raise ConfigError(f"Saved workflow not found: {slug}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = payload.get("graph")
    if not isinstance(graph, dict):
        raise ConfigError(f"Saved workflow is invalid: {path}")
    normalized = normalize_graph_spec(graph, paths.root)
    name = str(payload.get("name", normalized.get("name", path.stem))).strip() or path.stem
    normalized["name"] = name
    return SavedGraphWorkflow(name=name, slug=path.stem, path=path, graph=normalized)


def list_saved_graph_workflows(project_root: Path | None = None) -> list[SavedGraphWorkflow]:
    paths = discover_project_paths(project_root)
    if not paths.graph_configs.is_dir():
        return []
    workflows: list[SavedGraphWorkflow] = []
    for path in sorted(paths.graph_configs.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            graph = payload.get("graph")
            if not isinstance(graph, dict):
                raise ConfigError("Expected a workflow graph object.")
            normalized = normalize_graph_spec(graph, paths.root)
            name = str(payload.get("name", normalized.get("name", path.stem))).strip() or path.stem
            normalized["name"] = name
            workflows.append(SavedGraphWorkflow(name=name, slug=path.stem, path=path, graph=normalized))
        except Exception as exc:
            logger.warning("Skipping saved workflow %s: %s", path.name, exc)
    return workflows
