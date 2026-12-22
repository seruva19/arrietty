"""Resolve review references to indexed media for training and the review API."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from arrietty.training.artifact_index import load_artifact_index
from arrietty.training.review_pairs import RecordedCandidate, recorded_grid
from arrietty.training.review_store import validate_workflow

_MEDIA = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".mid", ".midi"}


class _Problem(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


class _Resolver:
    def __init__(self, manager: Any, checked_output: Callable[[object], Path]):
        self.manager = manager
        self.checked_output = checked_output
        self.runs: dict[str, tuple[str, Path, list[Any]]] = {}
        self.indexed: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}

    def resolve(self, ref: tuple[str, str]) -> tuple[str, Path]:
        run_id, artifact_id = ref
        if run_id not in self.runs:
            try:
                state = self.manager.get_run(run_id)
            except KeyError:
                state = None
            if not isinstance(state, dict) or ("run_id" in state and state["run_id"] != run_id):
                raise _Problem(404, "Run not found.")
            raw_output = state.get("output_dir")
            if not isinstance(raw_output, (str, Path)) or not str(raw_output).strip():
                raise _Problem(404, "Run output not found.")
            try:
                output = self.checked_output(raw_output).resolve()
            except (ValueError, OSError, RuntimeError):
                raise _Problem(403, "Run output is outside the permitted scope.") from None
            if not output.is_dir():
                raise _Problem(404, "Run output not found.")
            workflow = state.get("workflow_name") or state.get("project_name")
            if not isinstance(workflow, str):
                raise _Problem(400, "Run has no workflow scope.")
            workflow = validate_workflow(workflow.strip())
            index = load_artifact_index(output)
            if not isinstance(index, dict) or not isinstance(index.get("artifacts"), list):
                raise _Problem(404, "Artifact index unavailable.")
            self.runs[run_id] = (workflow, output, index["artifacts"])
        workflow, output, artifacts = self.runs[run_id]
        matches = [item for item in artifacts if isinstance(item, dict) and item.get("artifact_id") == artifact_id]
        if len(matches) != 1 or matches[0].get("kind") != "sample":
            raise _Problem(404, "Media artifact not found.")
        item = matches[0]
        relative_text, stored_text = item.get("relative_path"), item.get("path")
        if not isinstance(relative_text, str) or not relative_text or not isinstance(stored_text, str) or not stored_text:
            raise _Problem(404, "Media artifact not found.")
        try:
            relative = Path(relative_text)
            if relative.is_absolute() or ".." in relative.parts or chr(92) in relative_text:
                raise ValueError("Invalid relative path")
            candidate = (output / relative).resolve()
            candidate.relative_to(output)
            stored = Path(stored_text)
            if not stored.is_absolute():
                stored = output / stored
            if stored.resolve() != candidate or candidate.suffix.lower() not in _MEDIA or not candidate.is_file():
                raise ValueError("Invalid indexed media")
        except (OSError, ValueError, RuntimeError):
            raise _Problem(404, "Media artifact not found.") from None
        self.indexed[ref] = (output, item)
        return workflow, candidate

    def resolve_paired(self, ref: tuple[str, str]) -> RecordedCandidate:
        workflow, _ = self.resolve(ref)
        output, item = self.indexed[ref]
        return RecordedCandidate(ref, workflow, recorded_grid(output, ref[0], item))
