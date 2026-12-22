from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from arrietty.training.artifact_index import load_artifact_index


_CHECKPOINT_KINDS = {"checkpoint", "adapter", "weights"}


def bind_runtime_artifacts(
    graph: dict[str, Any],
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    bound = deepcopy(graph)
    graph_name = str(bound.get("name", "")).strip()
    ordered_runs = sorted(runs, key=lambda run: str(run.get("started_at") or ""), reverse=True)
    for node in bound.get("nodes", []):
        if node.get("type") != "checkpoint_index":
            continue
        params = node.setdefault("params", {})
        workflow_name = str(params.get("workflow_name") or graph_name).strip()
        matching_runs = [run for run in ordered_runs if _workflow_name(run) == workflow_name]
        selected_run_id = str(params.get("selected_run_id") or "").strip()
        if selected_run_id:
            matching_runs.sort(key=lambda run: str(run.get("run_id")) != selected_run_id)
        selected_artifact_id = str(params.get("selected_checkpoint_id") or "").strip()
        selected_path = str(params.get("selected_checkpoint_path") or "").strip()
        selection, rejected = _select_checkpoint(matching_runs, selected_artifact_id, selected_path)
        if rejected:
            params.update(selected_checkpoint_id="", selected_checkpoint_name="", selected_checkpoint_path="", selected_checkpoint_step="")
            continue
        if selection is None:
            continue
        run, artifact = selection
        params.update(
            {
                "workflow_name": workflow_name,
                "selected_run_id": str(run["run_id"]),
                "selected_checkpoint_id": str(artifact["artifact_id"]),
                "selected_checkpoint_name": str(artifact["name"]),
                "selected_checkpoint_path": str(artifact["path"]),
                "selected_checkpoint_step": artifact.get("step") or artifact.get("epoch") or "",
            }
        )
    return bound


def _workflow_name(run: dict[str, Any]) -> str:
    return str(run.get("workflow_name") or run.get("project_name") or "").strip()


def _select_checkpoint(
    runs: list[dict[str, Any]],
    selected_artifact_id: str,
    selected_path: str,
) -> tuple[tuple[dict[str, Any], dict[str, Any]] | None, bool]:
    fallback: tuple[dict[str, Any], dict[str, Any]] | None = None
    path_selection: tuple[dict[str, Any], dict[str, Any]] | None = None
    requested = Path(selected_path).resolve() if selected_path else None
    requested_lexical = Path(os.path.abspath(selected_path)) if selected_path else None
    rejected = False
    for run in runs:
        output_dir = Path(str(run.get("output_dir") or ""))
        if not output_dir.is_dir():
            continue
        index = load_artifact_index(output_dir)
        for raw in index.get("rejected_adapter_roots", []):
            root = Path(str(raw))
            if any(path is not None and (path == root or path.is_relative_to(root)) for path in (requested, requested_lexical)):
                rejected = True
        candidates = [
            item for item in index["artifacts"]
            if item.get("kind") in _CHECKPOINT_KINDS
            and Path(str(item.get("path") or "")).name.lower() != "trainer_state.pt"
        ]
        candidates.sort(
            key=lambda item: (
                {"adapter": 3, "checkpoint": 2, "weights": 1}.get(str(item.get("kind")), 0),
                float(item.get("modified_at") or 0),
                int(item.get("step") or item.get("epoch") or -1),
            ),
            reverse=True,
        )
        for artifact in candidates:
            if selected_artifact_id and artifact.get("artifact_id") == selected_artifact_id:
                return (run, artifact), False
            if requested is not None and Path(str(artifact.get("path") or "")).resolve() == requested:
                path_selection = path_selection or (run, artifact)
        if fallback is None and candidates:
            fallback = run, candidates[0]
    return (None, True) if rejected else (path_selection or fallback, False)
