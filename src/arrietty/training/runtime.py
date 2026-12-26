from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import uuid
from copy import deepcopy
from importlib import metadata
from pathlib import Path
from shutil import copyfile
from typing import Any, Iterator

from arrietty.checkpoints import (
    auto_download_supported,
    download_required_checkpoints,
    missing_checkpoints,
)
from arrietty.artifact_contracts import AnnotationRef, AudioRef, MidiRef, Provenance, VideoRef
from arrietty.configs.audio_midi import MIDI_OUTPUT, REPRESENTATION, VARIANTS as AUDIO_MIDI_VARIANTS
from arrietty.configs.music_captioning import MODELS as CAPTION_MODELS
from arrietty.graph_execution import AnnotationLink, AudioLink, MidiLink
from arrietty.music_captioning import MANIFEST_NAME, manifest_rows
from arrietty.config import ConfigError, RunConfig, dump_run_config, load_run_config
from arrietty.contracts import discover_project_paths
from arrietty.graph_execution import AudioStagePlan, MANAGED_WORKFLOW_MARKER, MAX_WORKFLOW_RUNS
from arrietty.training.events import utc_now_iso
from arrietty.training.events import RunEvent
from arrietty.training.runtime_execute import execute_backend_run
from arrietty.training.runtime_io import emit_run_event, write_json, write_text
from arrietty.training.runtime_prepare import validate_vendor_repo
from arrietty.training.gpu_lease import LeaseCancelled
from arrietty.training.run_queue import CooperativeRunStore, RunQueue
from arrietty.training.runtime_state import ManagedRun, RunRecord
from arrietty.training.run_store import read_persisted_events
from arrietty.yue_runner import default_yue_jsonl_path
from arrietty.acestep_runner import default_dataset_json_path, default_tensor_dir


class _PreparationCancelled(RuntimeError):
    pass


def is_managed_graph_config(path: str | Path) -> bool:
    candidate = Path(path)
    if not candidate.is_file():
        return False
    with candidate.open(encoding="utf-8") as handle:
        return any(line.startswith(f"{MANAGED_WORKFLOW_MARKER}:") for line in handle)


def _expects_audio_artifact(config: RunConfig) -> bool:
    if config.trainer.backend in CAPTION_MODELS:
        return False
    if config.trainer.backend in AUDIO_MIDI_VARIANTS:
        return config.run_mode == "generate" and config.trainer.backend not in MIDI_OUTPUT | REPRESENTATION
    if config.trainer.backend == "magenta_rt":
        return config.run_mode == "generate"
    if (config.run_mode == "train" and config.trainer.backend == "yingmusic_singer"
            and not config.yingmusic_singer.can_sample):
        return False
    sampling = (
        config.run_mode == "generate"
        or config.trainer.sample_every_n_epochs > 0
    )
    if not sampling:
        return False
    if config.trainer.backend == "rule_guided_music":
        return False
    if config.trainer.backend == "phraseldm":
        return config.phraseldm.soundfont_path is not None
    if config.trainer.backend == "lada_band":
        return config.lada_band.output_mode == "audio"
    from arrietty.model_backends.registry import get_backend_module

    backend = get_backend_module(config.trainer.backend)
    return not bool(getattr(backend, "SYMBOLIC_DATA_ONLY", False))


def _validate_rule_guided_midi_artifacts(config: RunConfig, output_dir: Path) -> dict[str, Any]:
    """Require playable symbolic output from Rule-Guided's native MIDI contract."""

    roots = [output_dir]
    configured = config.eval.audio_output
    if configured is not None:
        configured = Path(configured)
        roots.append(configured)
        if configured.suffix.lower() in {".mid", ".midi"}:
            roots.append(configured.parent / configured.stem)
    candidates: set[Path] = set()
    for root in roots:
        if root.is_file() and root.suffix.lower() in {".mid", ".midi"}:
            candidates.add(root)
        elif root.is_dir():
            candidates.update(path for path in root.rglob("*") if path.suffix.lower() in {".mid", ".midi"})
    return _validate_midi_candidates(candidates, "Rule-Guided")


def _validate_phraseldm_midi_artifacts(config: RunConfig, output_dir: Path, sample_dir: Path | None = None) -> dict[str, Any]:
    """Validate the exact native MIDI outputs, including generic candidate/comparison routes."""
    if config.run_mode != "generate":
        candidates = {path for path in output_dir.rglob("*") if path.suffix.lower() in {".mid", ".midi"}}
    else:
        from arrietty.training.runtime_execute import _candidate_output

        configured = config.eval.audio_output
        requested: list[Path | None] = [Path(configured) if configured is not None else None]
        if config.eval.compare_base and config.eval.adapter_path is not None:
            comparison = output_dir / "comparison"
            if configured is not None and (sample_dir or output_dir / "samples") in Path(configured).parents:
                comparison = Path(configured) / "comparison"
            requested = [comparison / "base", comparison / "lora"]
        if config.eval.candidate_count > 1:
            requested = [_candidate_output(path, output_dir, index) for path in requested
                         for index in range(1, config.eval.candidate_count + 1)]
        candidates = set()
        for path in requested:
            base = (path or output_dir / "phraseldm.mid").with_suffix(".mid")
            candidates.add(base)
            candidates.update(base.with_name(f"{base.stem}_{index}.mid")
                              for index in range(1, config.phraseldm.num_outputs))
    return _validate_midi_candidates(candidates, "PhraseLDM")


def _validate_midi_candidates(candidates: set[Path], label: str) -> dict[str, Any]:
    import pretty_midi

    rows: list[dict[str, Any]] = []
    for path in sorted(candidates):
        if path.is_symlink() or not path.is_file():
            raise ConfigError(f"{label} MIDI artifact is not a regular file: {path}")
        try:
            midi = pretty_midi.PrettyMIDI(str(path))
        except Exception as exc:
            raise ConfigError(f"{label} produced invalid MIDI: {path}: {exc}") from exc
        notes = [note for instrument in midi.instruments for note in instrument.notes]
        if not notes:
            raise ConfigError(f"{label} MIDI contains no notes: {path}")
        if any(
            not math.isfinite(note.start) or not math.isfinite(note.end)
            or note.start < 0 or note.end <= note.start
            or not 0 <= note.pitch <= 127 or not 1 <= note.velocity <= 127
            for note in notes
        ):
            raise ConfigError(f"{label} MIDI contains invalid note timing or values: {path}")
        rows.append({"path": str(path.resolve()), "notes": len(notes),
                     "duration_seconds": max(note.end for note in notes)})
    if not rows:
        raise ConfigError(f"{label} sampling completed without a valid MIDI artifact.")
    return {"ok": True, "format": "midi", "artifacts": rows}


def _installed_release_runtime() -> bool:
    """True for installed artifacts; False only for an explicit local checkout."""
    try:
        distribution = metadata.distribution("arrietty")
    except metadata.PackageNotFoundError:
        return False
    imported = (Path(__file__).resolve().parents[1] / "__init__.py").resolve()
    recorded = [
        Path(distribution.locate_file(item)).resolve()
        for item in (distribution.files or ())
        if str(item).replace("\\", "/").endswith("arrietty/__init__.py")
    ]
    if recorded != [imported]:
        return False
    raw = distribution.read_text("direct_url.json")
    if not raw:
        return True
    try:
        direct = json.loads(raw)
    except ValueError as exc:
        raise ConfigError("Installed Arrietty direct_url.json is invalid") from exc
    if not isinstance(direct, dict):
        raise ConfigError("Installed Arrietty direct_url.json must contain an object")
    # PEP 610 records local directory/editable and VCS developer installs explicitly.
    # Archive installs, including sdists, are installed artifacts and must never fall
    # through to the dependency-light base process.
    return not ("dir_info" in direct or "vcs_info" in direct)


def _preflight_prompt_suite(config: Any) -> None:
    if getattr(getattr(config, "eval", None), "prompt_suite", None) is not None:
        from arrietty.training.evaluation_grid_runtime import preflight_grid

        preflight_grid(config)


class TrainerManager:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self._runs: dict[str, ManagedRun] = {}
        self._lock = threading.Lock()
        self._store = CooperativeRunStore(self.project_root)
        self._queue = RunQueue(self.project_root)

    def _load_run_config(self, path: str | Path) -> RunConfig:
        config = load_run_config(path)
        if config.trainer.backend == "acemusic_flash":
            # Only the manager supplies the Studio trust boundary. Relative
            # config paths still resolve against the file that declares them.
            config.acemusic_flash._project_root = self.project_root
        return config

    def start_run(
        self,
        config_path: str | Path | RunConfig,
        *,
        workflow_name: str | None = None,
        graph_path: str | Path | None = None,
        sink_node_id: str | None = None,
        workflow_id: str | None = None,
    ) -> RunRecord:
        execution: list[AudioStagePlan] = []
        if not isinstance(config_path, RunConfig) and graph_path and is_managed_graph_config(config_path):
            from arrietty.graph_compile import compile_graph_spec

            compiled = compile_graph_spec(json.loads(Path(graph_path).read_text(encoding="utf-8")), self.project_root)
            if not compiled.execution or compiled.yaml_text != Path(config_path).read_text(encoding="utf-8"):
                raise ConfigError("Managed workflow snapshot differs from its compiled config. Compile the graph again.")
            execution = compiled.execution
            terminal = execution[-1].node_id
            if sink_node_id not in (None, terminal):
                raise ConfigError(f"Managed workflow must run from its terminal node '{terminal}'.")
            sink_node_id = terminal
            config = compiled.config
        else:
            config = config_path if isinstance(config_path, RunConfig) else self._load_run_config(config_path)
        _preflight_prompt_suite(config)
        run_id = uuid.uuid4().hex[:10]
        run_dir = config.output_dir / run_id
        if isinstance(config_path, RunConfig):
            run_dir.mkdir(parents=True, exist_ok=True)
            launch_config = run_dir / "config.launch.yaml"
            launch_config.write_text(dump_run_config(config), encoding="utf-8")
        else:
            launch_config = config.source_path or Path(config_path).resolve()
        sample_dir = run_dir / config.trainer.sample_subdir
        dataset_json = _default_dataset_path(config, run_dir)
        tensor_dir = config.dataset.tensor_dir or default_tensor_dir(run_dir)
        record = RunRecord(
            run_id=run_id,
            project_name=config.project_name,
            model_variant=config.trainer.model_variant,
            config_path=launch_config,
            output_dir=run_dir,
            sample_dir=sample_dir,
            dataset_json=dataset_json,
            tensor_dir=tensor_dir,
            workflow_name=workflow_name or config.project_name,
            graph_path=Path(graph_path).resolve() if graph_path else None,
            sink_node_id=sink_node_id,
            workflow_id=workflow_id,
            passport={
                "workflow": workflow_name or config.project_name,
                "variant": config.trainer.model_variant,
                "dataset": _run_dataset_passport(config),
                "sink": sink_node_id,
                "output": str(run_dir),
                "requested_output": str(requested) if (
                    (eval_cfg := getattr(config, "eval", None)) is not None
                    and (requested := (
                        getattr(eval_cfg, "_requested_audio_output", None)
                        if getattr(eval_cfg, "_output_bound", False)
                        else getattr(eval_cfg, "audio_output", None)
                    )) is not None
                ) else None,
                "dsp_standin": any(
                    child.config.trainer.backend in AUDIO_MIDI_VARIANTS
                    and getattr(child.config.audio_midi, "engine", None) == "cpu"
                    for stage in (execution or [])
                    for child in stage.children
                ) or (
                    not execution
                    and config.trainer.backend in AUDIO_MIDI_VARIANTS
                    and getattr(config.audio_midi, "engine", None) == "cpu"
                ),
            },
            backend=(execution[-1].utility.node_type if execution and execution[-1].utility
                     else config.trainer.backend),
            run_mode=config.run_mode,
            total_steps=sum(stage.step_count for stage in execution) if execution else config.trainer.epochs,
        )
        managed = ManagedRun(
            record=record,
            log_level=config.trainer.log_level,
            capture_system_stats=config.trainer.capture_system_stats,
            metric_emit_every=max(int(config.trainer.log_every), 1),
        )
        self._queue.register(managed, None if execution else config)
        managed.queue_observable = True
        managed.thread = threading.Thread(
            target=self._execute_run,
            args=(managed, execution) if execution else (managed,),
            daemon=True,
            name=f"arrietty-run-{run_id}",
        )
        try:
            with self._lock:
                self._runs[run_id] = managed
            emit_run_event(
                managed, level="info", kind="lifecycle", message="Run queued.",
                payload={"scheduling": record.to_dict()["scheduling"]},
            )
            self._publish(managed)
            managed.thread.start()
        except BaseException:
            with self._lock:
                self._runs.pop(run_id, None)
            if managed.run_guard is not None:
                managed.run_guard.close()
                managed.run_guard = None
            raise
        return record

    @staticmethod
    def _visible_run(managed: ManagedRun) -> dict[str, Any]:
        with managed.condition:
            payload = managed.record.to_dict()
            if not managed.finalized and payload["status"] not in {"queued", "running"}:
                payload["status"] = (
                    "queued" if payload["scheduling"].get("state") == "waiting"
                    and payload["started_at"] is None else "running"
                )
                payload["stage"] = "finalizing"
                payload["finished_at"] = None
            return payload

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            runs = list(self._runs.items())
        active = {run_id: self._visible_run(managed) for run_id, managed in runs}
        persisted = {record["run_id"]: record for record in self._store.list()}
        persisted.update(active)
        return sorted(persisted.values(), key=lambda item: item["started_at"] or "", reverse=True)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            managed = self._runs.get(run_id)
        return self._store.get(run_id) if managed is None else self._visible_run(managed)

    def get_events(self, run_id: str, *, after: int = -1, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            managed = self._runs.get(run_id)
        if managed is None:
            record = self._store.get(run_id)
            if record is None:
                raise KeyError(run_id)
            return read_persisted_events(record, after=after, limit=limit)
        with managed.condition:
            start = after + 1
            if limit is not None:
                start = max(start, len(managed.events) - limit)
            events = managed.events[start:]
            return [event.to_dict() for event in events]

    def stop_run(self, run_id: str) -> bool:
        with self._lock:
            managed = self._runs.get(run_id)
        if managed is None:
            return False
        with managed.condition:
            if managed.finalized:
                return False
            managed.stop_event.set()
            process = managed.process
            worker_active = managed.worker_active
            child_run_id = managed.active_child_run_id
            # The worker writes its own event stream. Avoid interleaving parent
            # events until it exits, so persisted event indexes remain contiguous.
            if not worker_active:
                emit_run_event(managed, level="warning", kind="control", message="Stop requested by user.")
        if process is not None and process.poll() is None:
            _terminate_process_tree(process)
            if worker_active:
                _kill_worker_group(getattr(process, "pid", None))
        if child_run_id is not None:
            self.stop_run(child_run_id)
        return True

    def wait_for_run(self, run_id: str) -> dict[str, Any]:
        managed = self._get_managed(run_id)
        if managed.thread is not None:
            managed.thread.join()
        return managed.record.to_dict()

    def iter_events(self, run_id: str, *, after: int = -1) -> Iterator[dict[str, Any]]:
        managed = self._get_managed(run_id)
        cursor = after + 1
        while True:
            with managed.condition:
                while cursor >= len(managed.events) and not managed.finalized:
                    managed.condition.wait(timeout=1.0)
                batch = managed.events[cursor:]
                cursor += len(batch)
                done = managed.finalized
            for event in batch:
                yield event.to_dict()
            if done:
                return

    def _get_managed(self, run_id: str) -> ManagedRun:
        with self._lock:
            managed = self._runs.get(run_id)
        if managed is None:
            raise KeyError(run_id)
        return managed

    def _execute_run(self, managed: ManagedRun, execution: list[AudioStagePlan] | None = None) -> None:
        try:
            if managed.run_guard is None:
                # Direct callers, including a worker with only a marker flag,
                # still need their own liveness guard and resource reservation.
                self._queue.register(managed, None)
            if execution:
                self._execute_graph_workflow(managed, execution)
            else:
                self._execute_run_body(managed)
            if (
                managed.queue_observable
                and managed.record.status in {"queued", "running"}
                and not managed.completion_ready
            ):
                self._finish_dispatch_failure(managed, RuntimeError("Run ended without a terminal status."))
        except (LeaseCancelled, _PreparationCancelled) as exc:
            if managed.run_guard is not None:
                if managed.record.status not in {"failed", "cancelled", "stopped", "interrupted"}:
                    self._finish_dispatch_cancellation(managed, str(exc))
            else:
                managed.record.status = managed.record.stage = "cancelled"
                managed.record.error = None
        except BaseException as exc:
            if managed.run_guard is not None:
                if managed.record.status not in {"failed", "cancelled", "stopped", "interrupted"}:
                    if managed.stop_event.is_set():
                        self._finish_dispatch_cancellation(managed, "Run cancelled.")
                    else:
                        self._finish_dispatch_failure(managed, exc)
            else:
                # Never overwrite a run directory whose guard we did not own.
                managed.record.status = managed.record.stage = "failed"
                managed.record.error = str(exc)
        finally:
            self._finalize_run(managed)

    def _execute_graph_workflow(self, managed: ManagedRun, stages: list[AudioStagePlan]) -> None:
        from arrietty import graph_control_flow
        from arrietty.configs.audio_midi import STEMS
        from arrietty.graph_execution import MULTI_INPUT_AUDIO_UTILITY_TYPES
        from arrietty.training.artifact_index import artifact_path, load_artifact_index

        record = managed.record
        count = sum(stage.step_count for stage in stages)
        if not 1 <= count <= MAX_WORKFLOW_RUNS or count != record.total_steps:
            raise ConfigError("Managed workflow exceeds its compiled child run budget.")
        record.status, record.stage = "running", "workflow"
        record.started_at = utc_now_iso()
        self._publish(managed)
        stage_outputs: dict[tuple[str, str], AudioRef | MidiRef | AnnotationRef] = {}
        skipped_ports: set[tuple[str, str]] = set()
        lineage: dict[str, Any] = {"version": 1, "run_id": record.run_id, "stages": [], "outputs": {}}
        report = record.output_dir / "workflow.lineage.json"
        run_budget = {"used": 0, "limit": MAX_WORKFLOW_RUNS}

        def _run_stage_list(
            sub_stages: list[AudioStagePlan],
            local_outputs: dict[tuple[str, str], AudioRef | MidiRef | AnnotationRef],
            local_skipped: set[tuple[str, str]],
            stage_root: Path,
            *,
            top_level: bool,
            item_label: str | None = None,
        ) -> list[dict[str, str]]:
            consumed: set[int] = set()
            terminal_outputs: list[dict[str, str]] = []
            stage_by_id = {item.node_id: item for item in sub_stages}
            for stage_index, stage in enumerate(sub_stages):
                if stage_index in consumed:
                    continue
                outgoing_links = [
                    link
                    for later in sub_stages[stage_index + 1:]
                    for link in later.input_links
                    if link.source == stage.node_id
                ]
                terminal = not outgoing_links
                should_skip, resolved_inputs = graph_control_flow.resolve_stage_inputs_with_skips(
                    stage,
                    local_outputs,
                    local_skipped,
                    multi_input_types=MULTI_INPUT_AUDIO_UTILITY_TYPES,
                )
                if should_skip:
                    graph_control_flow.mark_stage_skipped_ports(stage, local_skipped)
                    skip_entry: dict[str, Any] = {
                        "node_id": stage.node_id,
                        "backend": stage.utility.node_type if stage.utility else stage.children[0].config.trainer.backend,
                        "status": "skipped",
                        "reason": "unselected_branch",
                    }
                    if item_label:
                        skip_entry["batch_item"] = item_label
                    lineage["stages"].append(skip_entry)
                    if top_level:
                        record.current_step += stage.step_count
                    write_json(report, lineage)
                    emit_run_event(
                        managed,
                        level="info",
                        kind="progress",
                        message=f"Skipped {stage.node_id} (unselected branch).",
                        payload=skip_entry,
                    )
                    self._publish(managed)
                    continue

                upstream = resolved_inputs[0][1] if resolved_inputs else None

                if stage.utility:
                    out_map, out_skipped, meta = self._execute_audio_utility_stage(
                        managed,
                        stage,
                        stage_index,
                        resolved_inputs,
                        outgoing_links,
                        lineage,
                        stage_root=stage_root,
                        advance_step=top_level,
                        item_label=item_label,
                    )
                    local_outputs.update(out_map)
                    local_skipped.update(out_skipped)
                    if terminal:
                        if meta.get("audio_path"):
                            terminal_outputs.append({
                                "path": str(meta["audio_path"]),
                                "kind": "audio",
                                "node_id": stage.node_id,
                            })
                        for extra_art in meta.get("terminal_artifacts") or []:
                            if extra_art != meta.get("audio_path"):
                                terminal_outputs.append({
                                    "path": str(extra_art),
                                    "kind": "artifact",
                                    "node_id": stage.node_id,
                                })
                    write_json(report, lineage)

                    if stage.utility.node_type == "graph_batch_map":
                        if not top_level:
                            raise ConfigError(
                                f"Nested Batch/Map node '{stage.node_id}' inside an active batch is not supported."
                            )
                        downstream_indices = graph_control_flow.collect_batch_downstream_indices(sub_stages, stage_index)
                        if downstream_indices:
                            consumed.update(downstream_indices)
                            downstream_stages = [sub_stages[di] for di in downstream_indices]
                            batch_rows = list(meta.get("batch_rows") or [])
                            child_runs_per_item = sum(len(st.children) for st in downstream_stages)
                            projected_child_runs = len(batch_rows) * child_runs_per_item
                            if child_runs_per_item > 0 and run_budget["used"] + projected_child_runs > run_budget["limit"]:
                                raise ConfigError(
                                    f"Batch/Map '{stage.node_id}' would launch {projected_child_runs} backend child runs "
                                    f"({len(batch_rows)} items x {child_runs_per_item} stage(s)), exceeding the workflow "
                                    f"execution budget of {run_budget['limit']} runs. Reduce max_items or split the batch."
                                )
                            continue_on_error = bool(stage.utility.params.get("continue_on_error", True))
                            batch_root = stage_root / f"stage-{stage_index + 1:02d}-items"
                            item_results: list[dict[str, Any]] = []
                            for item_idx, brow in enumerate(batch_rows, 1):
                                if managed.stop_event.is_set():
                                    raise _PreparationCancelled("Workflow cancelled during Batch/Map execution.")
                                item_id = str(brow.get("id") or f"item_{item_idx:04d}")
                                emit_run_event(
                                    managed,
                                    level="info",
                                    kind="progress",
                                    message=f"Batch/Map {stage.node_id} [{item_idx}/{len(batch_rows)}]: {item_id}",
                                    payload={
                                        "node_id": stage.node_id,
                                        "item_index": item_idx,
                                        "total_items": len(batch_rows),
                                        "item_id": item_id,
                                    },
                                )
                                item_audio = AudioRef(
                                    path=str(brow["audio_path"]),
                                    sample_rate_hz=int(brow.get("sample_rate_hz") or 44100),
                                    channels=int(brow.get("channels") or 2),
                                    provenance=Provenance(source=record.run_id, transform=stage.node_id),
                                )
                                item_outputs = {**local_outputs, (stage.node_id, "audio"): item_audio}
                                item_skipped = set(local_skipped)
                                slug = (
                                    "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in item_id).strip("_")[:32]
                                    or f"item_{item_idx:04d}"
                                )
                                try:
                                    produced_outputs = _run_stage_list(
                                        downstream_stages,
                                        item_outputs,
                                        item_skipped,
                                        batch_root / f"{item_idx:04d}-{slug}",
                                        top_level=False,
                                        item_label=item_id,
                                    )
                                    audio_outs = [o["path"] for o in produced_outputs if o["kind"] == "audio"]
                                    item_status = "completed" if produced_outputs else "skipped"
                                    item_results.append({
                                        "index": item_idx,
                                        "id": item_id,
                                        "source_audio_path": str(brow["audio_path"]),
                                        "output_audio_path": audio_outs[-1] if audio_outs else (
                                            produced_outputs[-1]["path"] if produced_outputs else None
                                        ),
                                        "outputs": produced_outputs,
                                        "status": item_status,
                                        "error": None,
                                    })
                                    if produced_outputs:
                                        terminal_outputs.extend(produced_outputs)
                                except _PreparationCancelled:
                                    raise
                                except Exception as exc:
                                    if not continue_on_error:
                                        raise
                                    item_results.append({
                                        "index": item_idx,
                                        "id": item_id,
                                        "source_audio_path": str(brow["audio_path"]),
                                        "output_audio_path": None,
                                        "outputs": [],
                                        "status": "failed",
                                        "error": str(exc),
                                    })
                                    emit_run_event(
                                        managed,
                                        level="warning",
                                        kind="progress",
                                        message=f"Batch/Map item '{item_id}' failed (continue_on_error=True): {exc}",
                                        payload={"node_id": stage.node_id, "item_id": item_id, "error": str(exc)},
                                    )
                            for derr in meta.get("batch_errors") or []:
                                item_results.append({
                                    "index": int(derr.get("index") or 0),
                                    "id": str(derr.get("id") or "discovery_error"),
                                    "source_audio_path": str(derr.get("audio_path") or ""),
                                    "output_audio_path": None,
                                    "outputs": [],
                                    "status": "failed",
                                    "stage": "discovery",
                                    "error": str(derr.get("error") or "Discovery validation failed."),
                                })
                            summary_path, out_manifest_path = graph_control_flow.write_batch_summary_artifacts(
                                batch_root, stage.node_id, item_results,
                            )
                            succeeded_count = sum(1 for item in item_results if item["status"] == "completed")
                            failed_count = sum(
                                1 for item in item_results if item["status"] not in {"completed", "skipped"}
                            )
                            skipped_count = sum(1 for item in item_results if item["status"] == "skipped")
                            if top_level:
                                record.current_step += sum(st.step_count for st in downstream_stages)
                            if item_results and succeeded_count == 0:
                                write_json(report, lineage)
                                self._publish(managed)
                                raise ConfigError(
                                    f"Batch/Map '{stage.node_id}' produced no outputs across {len(item_results)} item(s) "
                                    f"(failed={failed_count}, skipped={skipped_count}); "
                                    f"see {summary_path.name} for item details."
                                )
                            for art_path in (summary_path, out_manifest_path):
                                if art_path is not None and art_path.is_file():
                                    rel = art_path.relative_to(record.output_dir).as_posix()
                                    lineage["outputs"][rel] = {"node_id": stage.node_id}
                            write_json(report, lineage)
                            self._publish(managed)
                        elif not (meta.get("batch_rows") or []) and (meta.get("batch_errors") or []):
                            batch_root = stage_root / f"stage-{stage_index + 1:02d}-items"
                            discovery_items = [
                                {
                                    "index": int(derr.get("index") or 0),
                                    "id": str(derr.get("id") or "discovery_error"),
                                    "source_audio_path": str(derr.get("audio_path") or ""),
                                    "output_audio_path": None,
                                    "outputs": [],
                                    "status": "failed",
                                    "stage": "discovery",
                                    "error": str(derr.get("error") or "Discovery validation failed."),
                                }
                                for derr in (meta.get("batch_errors") or [])
                            ]
                            summary_path, _ = graph_control_flow.write_batch_summary_artifacts(
                                batch_root, stage.node_id, discovery_items,
                            )
                            write_json(report, lineage)
                            self._publish(managed)
                            raise ConfigError(
                                f"Batch/Map '{stage.node_id}' discovered no valid audio items "
                                f"({len(discovery_items)} failed validation); see {summary_path.name} for details."
                            )
                    continue

                for child in stage.children:
                    config = deepcopy(child.config)
                    if resolved_inputs:
                        for link, ref in resolved_inputs:
                            if isinstance(link, MidiLink):
                                config.audio_midi.midi_path = Path(ref.path)
                            elif isinstance(ref, AnnotationRef):
                                config.dataset.manifest_csv = Path(ref.path)
                                config.dataset.audio_dir = None
                                if config.trainer.backend not in CAPTION_MODELS:
                                    config.eval.style_prompt = ref.prompt or config.eval.style_prompt
                                    config.eval.lyrics = ref.lyrics or config.eval.lyrics
                                    if config.trainer.backend in AUDIO_MIDI_VARIANTS:
                                        config.audio_midi.prompt = ref.prompt or config.audio_midi.prompt
                                        config.audio_midi.lyrics = ref.lyrics or config.audio_midi.lyrics
                            elif config.trainer.backend in CAPTION_MODELS:
                                config.music_captioning.source_audio = Path(ref.path)
                            elif config.trainer.backend in AUDIO_MIDI_VARIANTS:
                                config.audio_midi.source_audio = Path(ref.path)
                            elif config.trainer.backend == "rvc":
                                config.rvc.source_path = Path(ref.path)
                            else:
                                backend = getattr(config, config.trainer.backend)
                                backend.source_audio = Path(ref.path)
                        config.validate()
                    with managed.condition:
                        if managed.stop_event.is_set():
                            raise _PreparationCancelled("Workflow cancelled before the next child run.")
                        if run_budget["used"] >= run_budget["limit"]:
                            raise ConfigError(
                                f"Managed workflow exceeded its runtime child run budget ({run_budget['limit']} runs)."
                            )
                        run_budget["used"] += 1
                        label_suffix = f" [{item_label}]" if item_label else ""
                        result = self.start_run(
                            config, workflow_name=f"{record.workflow_name} · {child.label or stage.node_id}{label_suffix}",
                        )
                        managed.active_child_run_id = result.run_id
                    input_ref = upstream if resolved_inputs else None
                    if input_ref is None and config.audio_midi.source_video is not None:
                        input_ref = VideoRef(path=str(config.audio_midi.source_video))
                    entry: dict[str, Any] = {
                        "node_id": stage.node_id, "backend": config.trainer.backend, "child_id": child.id,
                        "child_run_id": result.run_id, "label": child.label, "values": child.values,
                        "input": input_ref.to_dict() if input_ref is not None else None,
                    }
                    if item_label:
                        entry["batch_item"] = item_label
                    if len(resolved_inputs) > 1:
                        entry["inputs"] = [
                            {
                                "source": link.source,
                                "source_port": link.source_port,
                                "target_port": getattr(link, "target_port", "audio"),
                                **ref.to_dict(),
                            }
                            for link, ref in resolved_inputs
                        ]
                    lineage["stages"].append(entry)
                    try:
                        outcome = self.wait_for_run(result.run_id)
                    finally:
                        with managed.condition:
                            managed.active_child_run_id = None
                    entry["status"] = outcome["status"]
                    if managed.stop_event.is_set():
                        raise _PreparationCancelled("Workflow cancelled while running a child.")
                    if outcome["status"] != "completed":
                        raise ConfigError(f"{stage.node_id} / {child.label or child.id}: {outcome.get('error') or outcome['status']}")
                    samples = [item for item in load_artifact_index(result.output_dir)["artifacts"]
                               if item["kind"] == "sample"]
                    if terminal:
                        for sample in samples:
                            source = artifact_path(result.output_dir, sample["artifact_id"])
                            if source is None:
                                continue
                            relative = source.relative_to(result.output_dir.resolve())
                            target = stage_root / child.id / relative
                            target.parent.mkdir(parents=True, exist_ok=True)
                            copyfile(source, target)
                            lineage["outputs"][target.relative_to(record.output_dir).as_posix()] = {
                                "child_run_id": result.run_id, "artifact_id": sample["artifact_id"],
                                "sweep_label": child.label, "sweep_id": child.id if child.label else None,
                                "seed": config.eval.seed, "prompt_id": config.eval.prompt_id,
                            }
                            suffix_low = target.suffix.lower()
                            out_kind = (
                                "audio" if suffix_low in {".wav", ".flac", ".mp3", ".ogg", ".opus"}
                                else "midi" if suffix_low in {".mid", ".midi"}
                                else "annotation" if suffix_low in {".csv", ".json"}
                                else "artifact"
                            )
                            terminal_outputs.append({
                                "path": str(target),
                                "kind": out_kind,
                                "node_id": stage.node_id,
                            })
                    else:
                        provenance = Provenance(
                            source=result.run_id, model=config.trainer.backend, transform=stage.node_id,
                            extra={"input": entry["input"]} if entry["input"] else {},
                        )
                        port_outputs: dict[str, AudioRef | MidiRef | AnnotationRef] = {}
                        for link in outgoing_links:
                            port = link.source_port
                            if port in port_outputs:
                                produced = port_outputs[port]
                                if isinstance(link, AudioLink) and isinstance(produced, AudioRef):
                                    produced.require_format(link.output, link=f"{stage.node_id}:{port} output")
                                    produced.require_format(link.required, link=f"{stage.node_id} -> {link.target}")
                                elif isinstance(link, AnnotationLink) and isinstance(produced, AnnotationRef):
                                    next_stage = stage_by_id[link.target]
                                    if (produced.row_count != 1 and not next_stage.utility
                                            and next_stage.children[0].config.trainer.backend not in CAPTION_MODELS):
                                        raise ConfigError(
                                            f"{stage.node_id}: a prompt handoff requires exactly one caption row."
                                        )
                                continue
                            midi = isinstance(link, MidiLink)
                            suffixes = {".mid", ".midi"} if midi else {".wav"}
                            if isinstance(link, AnnotationLink):
                                candidates = [sample for sample in samples if sample["name"] == MANIFEST_NAME]
                            else:
                                candidates = [sample for sample in samples if Path(sample["name"]).suffix.lower() in suffixes]
                            synthesized_source: Path | None = None
                            if not midi and not isinstance(link, AnnotationLink) and config.trainer.backend in STEMS:
                                stem = port if port != "audio" else "vocals"
                                matched = [sample for sample in candidates if Path(sample["name"]).stem == stem]
                                if not matched and stem == "instrumental":
                                    non_vocal = [sample for sample in candidates if Path(sample["name"]).stem != "vocals"]
                                    if len(non_vocal) == 1:
                                        matched = non_vocal
                                    elif len(non_vocal) > 1:
                                        from arrietty import audio_dsp

                                        stem_inputs = []
                                        for item in non_vocal:
                                            item_path = artifact_path(result.output_dir, item["artifact_id"])
                                            if item_path is None:
                                                raise ConfigError(f"{stage.node_id}: the upstream artifact is unavailable.")
                                            arr, sr = audio_dsp.read_audio(item_path)
                                            stem_inputs.append({"name": Path(item["name"]).stem, "samples": arr, "rate": sr})
                                        mixed, mixed_rate, _ = audio_dsp.mix_stems(stem_inputs)
                                        synthesized_source = (
                                            stage_root / f"stage-{stage_index + 1:02d}-inputs" / stage.node_id / "instrumental.wav"
                                        )
                                        synthesized_source.parent.mkdir(parents=True, exist_ok=True)
                                        audio_dsp.write_audio(synthesized_source, mixed, mixed_rate)
                                        matched = [non_vocal[0]]
                                candidates = matched
                            if len(candidates) != 1:
                                media = "caption manifest" if isinstance(link, AnnotationLink) else "MIDI" if midi else "WAV"
                                raise ConfigError(
                                    f"{stage.node_id}:{port}: handoff needs exactly one {media}, found {len(candidates)}."
                                )
                            sample = candidates[0]
                            source = synthesized_source if synthesized_source is not None else artifact_path(result.output_dir, sample["artifact_id"])
                            if source is None:
                                raise ConfigError(f"{stage.node_id}: the upstream artifact is unavailable.")
                            if isinstance(link, AnnotationLink):
                                rows = [row for _, row in manifest_rows(source)]
                                if not rows:
                                    raise ConfigError(f"{stage.node_id}: the caption manifest has no rows.")
                                next_stage = stage_by_id[link.target]
                                if (len(rows) != 1 and not next_stage.utility
                                        and next_stage.children[0].config.trainer.backend not in CAPTION_MODELS):
                                    raise ConfigError(f"{stage.node_id}: a prompt handoff requires exactly one caption row.")
                                row = rows[0]
                                produced = AnnotationRef(
                                    path=str(source), artifact_id=sample["artifact_id"], provenance=provenance,
                                    prompt=str(row.get("caption") or ""), lyrics=str(row.get("lyrics") or ""),
                                    row_count=len(rows),
                                )
                            elif midi:
                                produced = MidiRef(path=str(source), artifact_id=sample["artifact_id"], provenance=provenance)
                            else:
                                produced = AudioRef.from_wav(source, artifact_id=sample["artifact_id"], provenance=provenance)
                                produced.require_format(link.output, link=f"{stage.node_id}:{port} output")
                                produced.require_format(link.required, link=f"{stage.node_id} -> {link.target}")
                            port_outputs[port] = produced
                            local_outputs[(stage.node_id, port)] = produced
                        first_out = next(iter(port_outputs.values()))
                        entry["output"] = first_out.to_dict()
                        if len(port_outputs) > 1:
                            entry["outputs"] = {port: ref.to_dict() for port, ref in port_outputs.items()}
                    if top_level:
                        record.current_step += 1
                    write_json(report, lineage)
                    emit_run_event(managed, level="info", kind="progress",
                                   message=f"Completed {child.label or stage.node_id}.", payload=entry)
                    self._publish(managed)
            return terminal_outputs

        try:
            _run_stage_list(stages, stage_outputs, skipped_ports, record.sample_dir, top_level=True)
            if not lineage["outputs"]:
                raise ConfigError("The workflow completed without any reviewable samples.")
            managed.completion_ready = True
        finally:
            write_json(report, lineage)

    def _execute_audio_utility_stage(
        self,
        managed,
        stage,
        index,
        resolved_inputs,
        outgoing_links,
        lineage,
        *,
        stage_root: Path | None = None,
        advance_step: bool = True,
        item_label: str | None = None,
    ):
        from arrietty import graph_control_flow
        from arrietty.training.audio_utilities import execute_audio_utility

        def check_cancelled():
            if managed.stop_event.is_set():
                raise _PreparationCancelled("Workflow cancelled during an audio utility stage.")

        check_cancelled()
        record = managed.record
        upstream = resolved_inputs[0][1] if resolved_inputs else None
        input_ref = upstream.to_dict() if upstream is not None else None
        entry: dict[str, Any] = {"node_id": stage.node_id, "backend": stage.utility.node_type, "input": input_ref}
        if item_label:
            entry["batch_item"] = item_label
        if len(resolved_inputs) > 1:
            entry["inputs"] = [
                {
                    "source": link.source,
                    "source_port": link.source_port,
                    "target_port": getattr(link, "target_port", "audio"),
                    **ref.to_dict(),
                }
                for link, ref in resolved_inputs
            ]
        lineage["stages"].append(entry)
        provenance = Provenance(source=record.run_id, transform=stage.node_id,
                                extra={"input": input_ref} if input_ref else {})
        outputs_map: dict[tuple[str, str], AudioRef | AnnotationRef] = {}
        skipped_out: set[tuple[str, str]] = set()
        meta: dict[str, Any] = {}
        stage_dir = (stage_root or record.sample_dir) / f"stage-{index + 1:02d}"
        try:
            if stage.utility.node_type == "graph_if_switch":
                stage_dir.mkdir(parents=True, exist_ok=False)
                collection, audio, artifacts, decision = graph_control_flow.execute_if_switch(
                    stage.utility.params, stage_dir, upstream, provenance, check_cancelled,
                )
                entry["switch_decision"] = decision
                chosen_port = decision["chosen_branch"]
                skipped_port = decision["skipped_branch"]
                skipped_out.add((stage.node_id, skipped_port))
                outputs_map[(stage.node_id, chosen_port)] = audio
                outputs_map[(stage.node_id, "annotation")] = collection
            elif stage.utility.node_type == "graph_batch_map":
                stage_dir.mkdir(parents=True, exist_ok=False)
                collection, audio, artifacts, batch_rows, batch_errors = graph_control_flow.execute_batch_map(
                    stage.utility.params,
                    stage_dir,
                    upstream,
                    provenance,
                    check_cancelled,
                    allow_empty_on_errors=True,
                )
                meta["batch_rows"] = batch_rows
                meta["batch_errors"] = batch_errors
                entry["batch_discovered"] = len(batch_rows) + len(batch_errors)
                entry["batch_valid"] = len(batch_rows)
                entry["batch_discovery_errors"] = len(batch_errors)
                outputs_map[(stage.node_id, "annotation")] = collection
                if audio is not None:
                    outputs_map[(stage.node_id, "audio")] = audio
            else:
                collection, audio, artifacts = execute_audio_utility(
                    stage.utility,
                    stage_dir,
                    upstream,
                    provenance,
                    check_cancelled,
                    upstream_inputs=resolved_inputs,
                    all_input_links=stage.input_links,
                )
            check_cancelled()
            primary_output: AudioRef | AnnotationRef = collection
            for out_link in outgoing_links:
                if isinstance(out_link, AnnotationLink):
                    outputs_map[(stage.node_id, out_link.source_port)] = collection
                elif stage.utility.node_type == "graph_if_switch":
                    if (stage.node_id, out_link.source_port) in skipped_out:
                        continue
                    if audio is not None:
                        audio.require_format(out_link.output, link=f"{stage.node_id}:{out_link.source_port} output")
                        audio.require_format(out_link.required, link=f"{stage.node_id} -> {out_link.target}")
                        outputs_map[(stage.node_id, out_link.source_port)] = audio
                        primary_output = audio
                elif stage.utility.node_type == "graph_batch_map" and out_link.source_port == "audio":
                    continue
                else:
                    if audio is None:
                        raise ConfigError(f"{stage.node_id}: connect the collection port for multiple audio rows.")
                    audio.require_format(out_link.output, link=f"{stage.node_id}:audio output")
                    audio.require_format(out_link.required, link=f"{stage.node_id} -> {out_link.target}")
                    outputs_map[(stage.node_id, out_link.source_port)] = audio
                    primary_output = audio
            entry.update(status="completed", output=primary_output.to_dict(), collection=collection.to_dict())
            if audio is not None:
                entry["audio"] = audio.to_dict()
                meta["audio_path"] = audio.path
            entry["artifacts"] = [path.relative_to(record.output_dir).as_posix() for path in artifacts]
            if not outgoing_links:
                lineage["outputs"].update({path: {"node_id": stage.node_id} for path in entry["artifacts"]})
                meta["terminal_artifacts"] = [str(path) for path in artifacts]
        except _PreparationCancelled:
            entry["status"] = "cancelled"
            raise
        except Exception:
            entry["status"] = "failed"
            raise
        if advance_step:
            record.current_step += 1
        emit_run_event(managed, level="info", kind="progress",
                       message=f"Completed {stage.node_id}.", payload=entry)
        self._publish(managed)
        return outputs_map, skipped_out, meta

    @staticmethod
    def _close_run_lock(lock: Any) -> BaseException | None:
        try:
            lock.close()
            return None
        except BaseException as exc:
            fd = getattr(lock, "fd", None)
            if fd is None:
                return None
            if type(fd) is int:
                try:
                    os.close(fd)
                except OSError:
                    return exc
                lock.fd = None
                return None
            return exc

    @staticmethod
    def _final_scheduling_state(record: RunRecord) -> str:
        return (
            "finished" if record.status == "completed"
            else record.status if record.status not in {"queued", "running"}
            else "ended"
        )

    def _finalization_problem(
        self, managed: ManagedRun, exc: BaseException, context: str, *, artifact: bool = False,
    ) -> None:
        record = managed.record
        if managed.stop_event.is_set() and record.status in {"queued", "running"}:
            record.status = record.stage = "cancelled"
            record.error = None
            try:
                emit_run_event(managed, level="warning", kind="lifecycle", message="Run cancelled.")
            except BaseException:
                pass
        if record.status in {"failed", "cancelled", "stopped", "interrupted"}:
            kind = "artifact" if artifact else "failure"
            message = f"{context}: {exc}"
        else:
            record.status = record.stage = "failed"
            record.error = str(exc)
            kind = "failure"
            message = record.error
        try:
            emit_run_event(managed, level="error", kind=kind, message=message)
        except BaseException:
            pass

    def _correct_scheduling(self, managed: ManagedRun, *, message: str = "Scheduling updated.") -> None:
        record = managed.record
        if not record.scheduling:
            return
        record.scheduling["state"] = self._final_scheduling_state(record)
        if managed.queue_observable:
            try:
                emit_run_event(
                    managed, level="info", kind="lifecycle", message=message,
                    payload={"scheduling": record.to_dict()["scheduling"]},
                )
            except BaseException:
                pass

    @staticmethod
    def _discard_completion(managed: ManagedRun, count: int, size: int) -> None:
        if (
            len(managed.events) != count + 1
            or managed.events[-1].kind != "lifecycle"
            or managed.events[-1].message != "Run completed."
        ):
            return
        managed.events.pop()
        try:
            with (managed.record.output_dir / "events.jsonl").open("r+b") as handle:
                handle.truncate(size)
        except OSError:
            pass

    @staticmethod
    def _append_finalization_correction(managed: ManagedRun, message: str) -> None:
        # A terminal write may already have reached run.json. Append without a
        # second notification; the final notification releases the whole batch.
        try:
            from arrietty.training.runtime_io import append_jsonl

            event = RunEvent(
                index=len(managed.events), timestamp=utc_now_iso(), level="error",
                kind="failure", message=message,
                payload={"scheduling": managed.record.to_dict()["scheduling"]},
            )
            append_jsonl(managed.record.output_dir / "events.jsonl", event.to_dict())
        except BaseException:
            return
        managed.events.append(event)

    def _terminal_commit_problem(
        self, managed: ManagedRun, exc: BaseException, context: str,
        checkpoint: tuple[int, int] | None,
    ) -> None:
        if checkpoint is not None:
            self._discard_completion(managed, *checkpoint)
        record = managed.record
        if record.status not in {"failed", "cancelled", "stopped", "interrupted"}:
            record.status = record.stage = "failed"
            record.error = f"{context}: {exc}"
        if record.scheduling:
            record.scheduling["state"] = self._final_scheduling_state(record)
        self._append_finalization_correction(managed, f"{context}: {exc}")

    def _finalize_run(self, managed: ManagedRun) -> None:
        record = managed.record
        guard = managed.run_guard
        try:
            process = managed.process
            if process is not None and process.poll() is None:
                _terminate_process_tree(process)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        except BaseException as exc:
            self._finalization_problem(managed, exc, "Could not stop run process")

        child_phase = bool(
            guard is not None and managed.inherited_ownership
            and os.getppid() == guard.evidence["owner_pid"]
        )
        if guard is not None and not child_phase:
            try:
                from arrietty.training.artifact_index import materialize_declared_outputs, write_artifact_index
            except BaseException as exc:
                self._finalization_problem(managed, exc, "Could not load artifact finalization", artifact=True)
            else:
                if managed.finalization_config is not None:
                    try:
                        evaluation = getattr(managed.finalization_config, "eval", None)
                        materialize_declared_outputs(record.output_dir, getattr(evaluation, "audio_output", None))
                    except BaseException as exc:
                        self._finalization_problem(managed, exc, "Could not retain generated outputs", artifact=True)
                if (
                    record.graph_path is not None
                    and record.graph_path.is_file()
                    and managed.completion_ready
                    and not managed.stop_event.is_set()
                ):
                    try:
                        from arrietty.workflow_audio_metadata import embed_workflow_in_run_outputs

                        def _emit_embed_warning(message: str) -> None:
                            try:
                                emit_run_event(managed, level="warning", kind="artifact", message=message)
                            except BaseException:
                                pass

                        embed_workflow_in_run_outputs(
                            record.output_dir,
                            record.graph_path,
                            project_root=self.project_root,
                            config_path=record.config_path,
                            backend=record.backend,
                            model_variant=record.model_variant,
                            min_mtime_ns=max(0, managed.started_wall_ns - 2_000_000_000),
                            on_warning=_emit_embed_warning,
                        )
                    except BaseException as exc:
                        try:
                            emit_run_event(
                                managed, level="warning", kind="artifact",
                                message=f"Could not embed workflow metadata: {exc}",
                            )
                        except BaseException:
                            pass
                try:
                    write_artifact_index(record.output_dir)
                except BaseException as exc:
                    self._finalization_problem(managed, exc, "Could not write artifact index", artifact=True)

        with managed.condition:
            checkpoint: tuple[int, int] | None = None
            try:
                if managed.stop_event.is_set() and record.status in {"queued", "running", "completed"}:
                    record.status = record.stage = "cancelled"
                    record.error = None
                    try:
                        emit_run_event(managed, level="warning", kind="lifecycle", message="Run cancelled.")
                    except BaseException:
                        pass
                if managed.completion_ready and record.status == "running":
                    record.status = record.stage = "completed"
                if record.status in {"queued", "running"}:
                    record.status = record.stage = "failed"
                    record.error = "Run ended without a terminal status."
                    if managed.queue_observable:
                        try:
                            emit_run_event(managed, level="error", kind="failure", message=record.error)
                        except BaseException:
                            pass

                if child_phase:
                    # The result is a phase result, not a terminal publication.
                    # The parent still owns both lock descriptions and finalizes.
                    record.finished_at = None
                    if managed.gpu_lease is not None:
                        error = self._close_run_lock(managed.gpu_lease)
                        if error is None:
                            managed.gpu_lease = None
                        else:
                            self._finalization_problem(managed, error, "Could not close inherited GPU lease")
                    error = self._close_run_lock(guard)
                    if error is None:
                        managed.run_guard = None
                    else:
                        self._finalization_problem(managed, error, "Could not close inherited run guard")
                    if record.status == "completed":
                        # This private worker-result stage carries the suppressed
                        # validation-only completion event across the process boundary.
                        record.stage = "validation_only" if managed.validation_only else "completed"
                elif guard is None:
                    # Registration failed; do not write into an unowned directory.
                    record.finished_at = utc_now_iso()
                else:
                    try:
                        self._release_scheduling(managed)
                    except BaseException as exc:
                        lease = managed.gpu_lease
                        lease_info = record.scheduling.get("lease", {})
                        released = False
                        if lease is not None:
                            error = self._close_run_lock(lease)
                            if error is None:
                                managed.gpu_lease = None
                                lease_info.update(state="released", released_at=utc_now_iso())
                                released = True
                            else:
                                lease_info["state"] = "release_failed"
                        elif lease_info.get("state") in {"waiting", "pending"}:
                            lease_info["state"] = "not_acquired"
                        self._finalization_problem(managed, exc, "Could not finish scheduling")
                        self._correct_scheduling(
                            managed, message="GPU lease released." if released else "Scheduling updated.",
                        )

                    if (
                        record.status == "completed" and not managed.validation_only
                        and not any(event.kind == "lifecycle" and event.message == "Run completed."
                                    for event in managed.events)
                    ):
                        count = len(managed.events)
                        size = None
                        try:
                            try:
                                size = (record.output_dir / "events.jsonl").stat().st_size
                            except FileNotFoundError:
                                size = 0
                            emit_run_event(managed, level="info", kind="lifecycle", message="Run completed.")
                            checkpoint = (count, size)
                        except BaseException as exc:
                            if size is not None:
                                self._discard_completion(managed, count, size)
                            self._finalization_problem(managed, exc, "Could not record completion")
                            self._correct_scheduling(managed)

                    record.finished_at = utc_now_iso()
                    try:
                        self._publish(managed)
                    except BaseException:
                        try:
                            self._publish(managed)
                        except BaseException as exc:
                            self._terminal_commit_problem(managed, exc, "Could not persist final run state", checkpoint)
                            checkpoint = None
                            try:
                                self._publish(managed)
                            except BaseException:
                                pass
                    error = self._close_run_lock(guard)
                    if error is None:
                        managed.run_guard = None
                    else:
                        self._terminal_commit_problem(managed, error, "Could not close run guard", checkpoint)
                        checkpoint = None
                        try:
                            self._publish(managed)
                        except BaseException:
                            pass
            except BaseException as exc:
                if managed.stop_event.is_set() and record.status in {"queued", "running"}:
                    record.status = record.stage = "cancelled"
                    record.error = None
                if not child_phase and guard is not None:
                    lease = managed.gpu_lease
                    lease_info = record.scheduling.get("lease", {})
                    if lease is not None:
                        error = self._close_run_lock(lease)
                        if error is None:
                            managed.gpu_lease = None
                            lease_info.update(state="released", released_at=utc_now_iso())
                        else:
                            lease_info["state"] = "release_failed"
                    elif lease_info.get("state") in {"waiting", "pending"}:
                        lease_info["state"] = "not_acquired"
                    self._terminal_commit_problem(managed, exc, "Run finalization failed", checkpoint)
                    record.finished_at = record.finished_at or utc_now_iso()
                    try:
                        self._publish(managed)
                    except BaseException:
                        pass
                else:
                    if record.status not in {"failed", "cancelled", "stopped", "interrupted"}:
                        record.status = record.stage = "failed"
                        record.error = f"Run finalization failed: {exc}"
                    if not child_phase:
                        record.finished_at = record.finished_at or utc_now_iso()
            finally:
                if managed.gpu_lease is not None:
                    self._close_run_lock(managed.gpu_lease)
                    managed.gpu_lease = None
                if managed.run_guard is not None:
                    self._close_run_lock(managed.run_guard)
                    managed.run_guard = None
                managed.finalized = True
                managed.condition.notify_all()

    def _publish(self, managed: ManagedRun) -> None:
        payload = managed.record.to_dict()
        output = managed.record.output_dir
        output.mkdir(parents=True, exist_ok=True)
        temporary = output / f".run-{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            temporary.replace(output / "run.json")
        finally:
            temporary.unlink(missing_ok=True)
        self._store.upsert(payload)

    def _reserve(self, managed: ManagedRun, config: RunConfig) -> None:
        if not self._queue.reserve(managed, config):
            return
        if managed.queue_observable and not managed.inherited_ownership:
            message = (
                "GPU lease acquired."
                if managed.record.scheduling["resource"] == "gpu"
                else "CPU run admitted."
            )
            emit_run_event(
                managed, level="info", kind="lifecycle", message=message,
                payload={"scheduling": managed.record.to_dict()["scheduling"]},
            )
        self._publish(managed)

    def _release_scheduling(self, managed: ManagedRun) -> None:
        guard = managed.run_guard
        if guard is None:
            return
        orphaned_worker = managed.inherited_ownership and os.getppid() != guard.evidence["owner_pid"]
        finalize = not managed.inherited_ownership or orphaned_worker
        lease = managed.gpu_lease
        close_error = None
        if lease is not None:
            close_error = self._close_run_lock(lease)
            if close_error is not None:
                close_error = self._close_run_lock(lease)
            if close_error is None:
                managed.gpu_lease = None
        if not finalize:
            if close_error is not None:
                raise close_error
            return
        if close_error is not None:
            self._finalization_problem(managed, close_error, "Could not release GPU lease")
        record = managed.record
        scheduling = record.scheduling
        scheduling["state"] = self._final_scheduling_state(record)
        lease_info = scheduling.get("lease", {})
        if lease is not None:
            if close_error is None:
                lease_info.update(state="released", released_at=utc_now_iso())
            else:
                lease_info["state"] = "release_failed"
        elif lease_info.get("state") in {"waiting", "pending"}:
            lease_info["state"] = "not_acquired"
        if managed.queue_observable:
            emit_run_event(
                managed, level="info", kind="lifecycle",
                message="GPU lease released." if lease is not None and close_error is None else "Scheduling finished.",
                payload={"scheduling": record.to_dict()["scheduling"]},
            )

    def _execute_run_body(self, managed: ManagedRun) -> None:
        record = managed.record
        if not os.environ.get("ARRIETTY_BACKEND_WORKER"):
            try:
                dispatch_config = self._load_run_config(record.config_path)
                _preflight_prompt_suite(dispatch_config)
                from arrietty.backend_environments import backend_environment

                if managed.stop_event.is_set():
                    raise _PreparationCancelled("Backend dependency preparation was cancelled.")
                self._reserve(managed, dispatch_config)
                if managed.stop_event.is_set():
                    raise _PreparationCancelled("Backend dependency preparation was cancelled.")
                installed_release = _installed_release_runtime()
                if installed_release:
                    from arrietty.backend_preparation import (
                        PreparedEnvironmentIdentityError,
                        backend_environment_use,
                        ensure_backend_environment,
                        validate_prepared_backend_environment,
                    )

                    repaired = False
                    while True:
                        environment = backend_environment(dispatch_config.trainer.backend)
                        identity_error: Exception | None = None
                        if environment is not None and environment.valid:
                            with backend_environment_use(
                                environment.root.parent, dispatch_config.trainer.backend,
                            ):
                                current = backend_environment(
                                    dispatch_config.trainer.backend,
                                    root=environment.root.parent,
                                )
                                if current is None or not current.valid:
                                    identity_error = PreparedEnvironmentIdentityError(
                                        f"Backend environment for '{dispatch_config.trainer.backend}' "
                                        "changed before identity validation"
                                    )
                                else:
                                    try:
                                        current = validate_prepared_backend_environment(
                                            dispatch_config.trainer.backend,
                                            root=environment.root.parent,
                                        )
                                    except PreparedEnvironmentIdentityError as exc:
                                        identity_error = exc
                                    else:
                                        managed.finalization_config = dispatch_config
                                        self._execute_in_backend_environment(managed, current.python)
                                        return
                        elif environment is not None:
                            identity_error = PreparedEnvironmentIdentityError(
                                f"Backend environment for '{dispatch_config.trainer.backend}' "
                                f"is unusable: {environment.error}"
                            )
                        else:
                            identity_error = PreparedEnvironmentIdentityError(
                                f"Backend environment for '{dispatch_config.trainer.backend}' is not installed"
                            )

                        if dispatch_config.trainer.asset_offline_mode:
                            raise ConfigError(
                                f"{identity_error}. Model Assets offline mode forbids automatic dependency "
                                "preparation. Prepare it while online with `arrietty environments prepare "
                                f"--backend {dispatch_config.trainer.backend}`."
                            )
                        if repaired:
                            raise ConfigError(
                                f"Backend environment repair did not produce the requested identity: {identity_error}"
                            )
                        record.stage = "environment"
                        emit_run_event(
                            managed, level="info", kind="environment",
                            message=(f"Preparing dependencies for backend "
                                     f"'{dispatch_config.trainer.backend}'."),
                        )

                        def preparation_progress(message: str) -> None:
                            if managed.stop_event.is_set():
                                raise _PreparationCancelled(
                                    "Backend dependency preparation was cancelled."
                                )
                            emit_run_event(
                                managed, level="info", kind="environment", message=message,
                            )

                        try:
                            ensure_backend_environment(
                                dispatch_config.trainer.backend,
                                progress=preparation_progress,
                                cancel_requested=managed.stop_event.is_set,
                            )
                        except Exception as exc:
                            from arrietty.owned_process import OwnedProcessCancelled

                            if isinstance(exc, OwnedProcessCancelled):
                                raise _PreparationCancelled(str(exc)) from exc
                            raise
                        repaired = True
                        if managed.stop_event.is_set():
                            raise _PreparationCancelled(
                                "Backend dependency preparation was cancelled."
                            )
                environment = backend_environment(dispatch_config.trainer.backend)
                if environment is not None and not environment.valid:
                    raise ConfigError(
                        f"Backend environment for '{dispatch_config.trainer.backend}' is unusable: "
                        f"{environment.error}. Run `arrietty environments install --backend "
                        f"{dispatch_config.trainer.backend} --wheel /path/to/arrietty.whl`."
                    )
                if environment is not None:
                    from arrietty.backend_preparation import backend_environment_use

                    # The shared lease closes the gap between environment discovery
                    # and worker exit. Automatic repair takes its exclusive form.
                    with backend_environment_use(
                        environment.root.parent, dispatch_config.trainer.backend,
                    ):
                        current = backend_environment(
                            dispatch_config.trainer.backend, root=environment.root.parent,
                        )
                        if current is None or not current.valid:
                            raise ConfigError(
                                f"Backend environment for '{dispatch_config.trainer.backend}' "
                                "changed before worker dispatch."
                            )
                        managed.finalization_config = dispatch_config
                        self._execute_in_backend_environment(managed, current.python)
                    return
                emit_run_event(
                    managed, level="info", kind="log_scope",
                    message=("This development run executes in the server process. "
                             "Its shared stdout and stderr cannot be assigned to this run; "
                             "subprocess output and structured run events remain available."),
                )
            except (LeaseCancelled, _PreparationCancelled) as exc:
                self._finish_dispatch_cancellation(managed, str(exc))
                return
            except Exception as exc:
                if managed.stop_event.is_set():
                    self._finish_dispatch_cancellation(managed, "Run cancelled.")
                else:
                    self._finish_dispatch_failure(managed, exc)
                return
        config = None
        completion_ready = False
        validation_only = False
        try:
            config = self._load_run_config(record.config_path)
            _preflight_prompt_suite(config)
            self._reserve(managed, config)
            if managed.stop_event.is_set():
                raise _PreparationCancelled("Run cancelled before execution.")
            managed.finalization_config = config
            record.status = "running"
            if record.started_at is None:
                record.started_at = utc_now_iso()
            record.scheduling["state"] = "executing"
            record.scheduling["lineage"]["execution_pid"] = os.getpid()
            record.output_dir.mkdir(parents=True, exist_ok=True)
            record.sample_dir.mkdir(parents=True, exist_ok=True)
            emit_run_event(
                managed, level="info", kind="lifecycle", message="Run started.",
                payload={"execution_pid": os.getpid()},
            )
            self._publish(managed)
            from arrietty.data.manifest_paths import NATIVE_TRAIN_MANIFEST_BACKENDS, materialize_manifest_paths

            record.stage = "dataset"
            identity_manifest = config.dataset.manifest_csv
            path_report = materialize_manifest_paths(config, record.output_dir)
            if path_report:
                emit_run_event(
                    managed,
                    level="info",
                    kind="dataset",
                    message=f"Resolved {path_report['resolved_audio_paths']} dataset paths.",
                    payload=path_report,
                )
            if config.run_mode == "train" and config.dataset.preprocess_steps:
                from arrietty.data.pipeline import materialize_dataset_pipeline

                record.stage = "preprocess"
                if config.dataset.snapshot_cache_dir is None:
                    report = materialize_dataset_pipeline(config, record.output_dir)
                else:
                    report = materialize_dataset_pipeline(
                        config, record.output_dir, identity_manifest=identity_manifest,
                        cancel_check=managed.stop_event.is_set,
                    )
                emit_run_event(
                    managed,
                    level="info",
                    kind="dataset",
                    message=f"Materialized dataset pipeline with {report['output_examples']} examples.",
                    payload=report,
                )
                if report.get("validation_only"):
                    completion_ready = True
                    validation_only = True
                    emit_run_event(managed, level="info", kind="dataset", message="Dataset validation completed; training was not started.", payload=report)
                    return
            from arrietty.configs.music_policies import preference_training

            if (config.run_mode == "train" and config.trainer.backend in NATIVE_TRAIN_MANIFEST_BACKENDS
                    and not preference_training(config)):
                from arrietty.data.dataset_validation import validate_canonical_dataset

                manifest = config.dataset.manifest_csv
                if manifest is None:
                    raise ConfigError(f"{config.trainer.backend} training requires dataset.manifest_csv")
                preflight = validate_canonical_dataset(
                    manifest, target_backend=config.trainer.backend, check_files=True, config=config,
                )
                write_json(record.output_dir / "dataset.preflight.json", preflight)
                if not preflight["compatible"]:
                    first = next(iter(preflight["global_issues"]), None)
                    if first is None:
                        first = next(
                            (issue for item in preflight["backends"] for issue in item["issues"]
                             if issue["severity"] == "error"),
                            None,
                        )
                    detail = first["message"] if first else "unknown dataset error"
                    raise ConfigError(f"{config.trainer.backend} dataset preflight failed: {detail}")
            if config.run_mode == "train" and config.trainer.backend in {
                "deepafx_st", "diffsinger", "folkrnn", "rule_guided_music"
            }:
                from arrietty.data.noncanonical_validation import validate_noncanonical_dataset

                preflight = validate_noncanonical_dataset(config)
                write_json(record.output_dir / "dataset.preflight.json", preflight)
                if not preflight["compatible"]:
                    first = next(issue for issue in preflight["issues"] if issue["severity"] == "error")
                    raise ConfigError(f"{config.trainer.backend} dataset preflight failed: {first['message']}")
            if config.trainer.backend == "heartlib" and config.run_mode == "train":
                if config.heartlib.token_source == "bridge_experimental":
                    from arrietty.assets.heartlib import heartlib_bridge_path
                    from arrietty.training.heartlib_bridge import check_bridge_checkpoint

                    check_bridge_checkpoint(heartlib_bridge_path(config))
            if config.trainer.backend == "diffrhythm2":
                from arrietty.diffrhythm2_inputs import resolve_style, validate_lyrics

                if config.run_mode == "train":
                    from arrietty.training.diffrhythm2 import _read_rows

                    _read_rows(config)
                elif config.eval.prompt_suite is None:
                    validate_lyrics(config.eval.lyrics)
                    resolve_style(config.eval.reference_audio or config.eval.style_prompt)
            write_text(record.output_dir / "config.resolved.yaml", dump_run_config(config))
            if config.trainer.backend in {"ultimate_drums", "deepafx_st", "tria", "midigpt"}:
                self._ensure_checkpoints(config, managed)
                validate_vendor_repo(config)
            else:
                validate_vendor_repo(config)
                self._ensure_checkpoints(config, managed)
            caption_cpu = config.trainer.backend in CAPTION_MODELS and config.music_captioning.engine == "cpu"
            uses_tensor_adapter = not caption_cpu and config.trainer.backend not in AUDIO_MIDI_VARIANTS.keys() | {"magenta_rt"} and not (
                config.trainer.backend == "yingmusic_singer" and config.yingmusic_singer.engine == "cpu"
            )
            if config.run_mode == "generate" and config.eval.adapter_path is not None and uses_tensor_adapter:
                from arrietty.adapter_quality import inspect_adapter_tree

                adapter_report = inspect_adapter_tree(
                    config.eval.adapter_path,
                    minimum_bytes=config.quality.adapter_minimum_bytes,
                    require_tensors=config.quality.adapter_require_tensors,
                    require_nonzero=config.quality.adapter_require_nonzero,
                    require_finite=config.quality.adapter_require_finite,
                )
                write_json(record.output_dir / "adapter.validation.json", adapter_report)
                if config.quality.adapter_fail_run and not adapter_report["ok"]:
                    raise ConfigError("Generation requires a valid, finite, non-zero adapter artifact.")
            if managed.stop_event.is_set():
                raise _PreparationCancelled("Run cancelled before backend execution.")
            execute_backend_run(managed, config)
            if managed.stop_event.is_set() and record.status == "running":
                record.status = record.stage = "cancelled"
                emit_run_event(managed, level="warning", kind="lifecycle", message="Run cancelled.")
            if record.status == "running":
                if (
                    config.trainer.backend in {"rule_guided_music", "phraseldm"}
                    and (config.run_mode == "generate" or config.trainer.sample_every_n_epochs > 0)
                ):
                    midi_report = (
                        _validate_phraseldm_midi_artifacts(config, record.output_dir, record.sample_dir)
                        if config.trainer.backend == "phraseldm"
                        else _validate_rule_guided_midi_artifacts(config, record.output_dir)
                    )
                    write_json(record.output_dir / "midi.validation.json", midi_report)
                expects_audio = _expects_audio_artifact(config)
                if expects_audio:
                    from arrietty.audio_quality import inspect_audio_paths

                    # A run-relative request is a destination within the run, not
                    # an extra cwd-relative validation root. Standalone generation
                    # binds it; prompt grids leave the source request unchanged.
                    run_relative = getattr(config.eval, "output_policy", "legacy_explicit") == "run_relative"
                    audio_roots = [record.output_dir]
                    if not run_relative and config.eval.audio_output is not None:
                        audio_roots.append(config.eval.audio_output)
                    # Run-relative generation rejects explicit backend destinations
                    # or routes grid outputs under the run. Native training and
                    # legacy generation may still have real explicit outputs.
                    if not (run_relative and config.run_mode == "generate"):
                        if config.trainer.backend == "deepafx_st" and config.deepafx_st.output_path is not None:
                            audio_roots.append(config.deepafx_st.output_path)
                        if config.trainer.backend == "tria" and config.tria.output_wav is not None:
                            audio_roots.append(config.tria.output_wav)
                    mir_gate_kwargs = (
                        {
                            "verifiable_mir_enabled": True,
                            "max_true_peak_dbtp": config.quality.audio_max_true_peak_dbtp,
                            "min_phase_corr": config.quality.audio_min_phase_corr,
                            "target_lufs": config.quality.audio_target_lufs,
                            "max_vocal_per": config.quality.audio_max_vocal_per,
                            "vocal_per_provenance": config.quality.audio_vocal_per_provenance,
                            "lyrics": getattr(config.eval, "lyrics", ""),
                        }
                        if getattr(config.quality, "audio_verifiable_mir_enabled", False)
                        else {}
                    )
                    audio_report = inspect_audio_paths(
                        audio_roots,
                        minimum_seconds=config.quality.audio_minimum_seconds,
                        minimum_rms=config.quality.audio_minimum_rms,
                        maximum_peak=config.quality.audio_maximum_peak,
                        run_root=record.output_dir if config.trainer.backend == "lada_band" else None,
                        **mir_gate_kwargs,
                    )
                    write_json(record.output_dir / "audio.validation.json", audio_report)
                    if config.quality.audio_fail_run and not audio_report["ok"]:
                        raise ConfigError("Sampling completed without a valid, non-silent audio artifact.")
                if config.run_mode == "train" and uses_tensor_adapter:
                    from arrietty.adapter_quality import inspect_adapter_tree

                    adapter_report = inspect_adapter_tree(
                        record.output_dir,
                        minimum_bytes=config.quality.adapter_minimum_bytes,
                        require_tensors=config.quality.adapter_require_tensors,
                        require_nonzero=config.quality.adapter_require_nonzero,
                        require_finite=config.quality.adapter_require_finite,
                    )
                    write_json(record.output_dir / "adapter.validation.json", adapter_report)
                    if config.quality.adapter_fail_run and not adapter_report["ok"]:
                        raise ConfigError("Training completed without a valid, finite, non-zero adapter artifact.")
                from arrietty.provenance import write_provenance

                write_provenance(config, record.output_dir / "provenance.json")
                completion_ready = True
        except (LeaseCancelled, _PreparationCancelled) as exc:
            record.status = record.stage = "cancelled"
            record.error = None
            emit_run_event(managed, level="warning", kind="control", message=str(exc))
        except Exception as exc:
            if managed.stop_event.is_set():
                record.status = record.stage = "cancelled"
                record.error = None
                emit_run_event(managed, level="warning", kind="control", message="Run cancelled.")
            else:
                import traceback

                record.status = "failed"
                if isinstance(exc, (ImportError, ModuleNotFoundError)):
                    record.error = (
                        f"Backend '{record.backend}' is missing a runtime dependency: {exc}. "
                        f"Install the matching extra in this environment or provision an isolated one with "
                        f"`arrietty environments install --backend {record.backend} --wheel /path/to/arrietty.whl`."
                    )
                else:
                    record.error = str(exc)
                record.stage = "failed"
                emit_run_event(
                    managed,
                    level="error",
                    kind="failure",
                    message=record.error,
                    payload={"traceback": traceback.format_exc()},
                )
        finally:
            managed.completion_ready = completion_ready
            managed.validation_only = validation_only
            if not managed.worker_active:
                from arrietty.backend_environments import WORKER_MARKER

                if os.environ.get(WORKER_MARKER) != "1":
                    from arrietty.workspace_controls import flush_vram

                    flush_vram(load_torch=False)

    def _execute_in_backend_environment(self, managed: ManagedRun, python: Path) -> None:
        from arrietty.backend_preparation import backend_worker_lease_bootstrap

        record = managed.record
        record.output_dir.mkdir(parents=True, exist_ok=True)
        request = {
            "project_root": str(self.project_root),
            "record": record.to_dict(),
            "log_level": managed.log_level,
            "capture_system_stats": managed.capture_system_stats,
            "metric_emit_every": managed.metric_emit_every,
        }
        descriptors: list[int] = []
        if managed.run_guard is not None:
            request["run_liveness_delegation"] = managed.run_guard.delegation()
            descriptors.append(managed.run_guard.fd)
        if managed.gpu_lease is not None:
            request["gpu_lease_delegation"] = managed.gpu_lease.delegation()
            descriptors.append(managed.gpu_lease.fd)
        stderr_path = record.output_dir / "backend-worker.log"
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        environment_root = python.parent.parent
        lease_path = environment_root.parent / f".{record.backend}.use.lock"
        if not lease_path.is_file():
            raise RuntimeError(f"Backend environment lease file is missing: {lease_path}")
        with managed.condition:
            if managed.stop_event.is_set():
                raise _PreparationCancelled("Run cancelled before worker dispatch.")
            managed.worker_active = True
            request["prior_events"] = [event.to_dict() for event in managed.events]
        process = None
        job = None
        job_watcher = None
        job_errors: list[BaseException] = []
        result_received = False
        return_code = None
        try:
            if sys.platform == "win32":
                from arrietty.owned_process import WindowsJobPopen, WindowsProcessJob

                job = WindowsProcessJob()
            with stderr_path.open("w", encoding="utf-8") as stderr:
                # Windows workers duplicate and verify the parent's native lock
                # handles themselves; pass_fds is only supported on POSIX.
                extra = {"pass_fds": tuple(descriptors)} if descriptors and sys.platform != "win32" else {}
                process_factory = WindowsJobPopen if job is not None else subprocess.Popen
                job_options = {"job": job} if job is not None else {}
                process = process_factory(
                    [str(python), "-c", backend_worker_lease_bootstrap(), str(lease_path)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=sys.platform != "win32",
                    creationflags=creationflags,
                    env=_sanitized_worker_env(),
                    **extra,
                    **job_options,
                )
                if job is not None:
                    def stop_descendants_on_exit() -> None:
                        try:
                            process.wait()
                            job.terminate()
                        except BaseException as exc:
                            job_errors.append(exc)

                    job_watcher = threading.Thread(target=stop_descendants_on_exit, daemon=True)
                    job_watcher.start()
                with managed.condition:
                    managed.process = process
                    if managed.run_guard is not None:
                        record.scheduling["lineage"]["worker_pid"] = process.pid
                        record.scheduling["lineage"]["worker_parent_pid"] = os.getpid()
                        request["record"] = record.to_dict()
                    cancelled = managed.stop_event.is_set()
                if managed.run_guard is not None:
                    self._publish(managed)
                if cancelled:
                    raise _PreparationCancelled("Run cancelled before worker dispatch.")
                assert process.stdin is not None
                process.stdin.write(json.dumps(request) + "\n")
                process.stdin.close()
                assert process.stdout is not None
                for line in process.stdout:
                    if managed.stop_event.is_set() and process.poll() is None:
                        _terminate_process_tree(process)
                        _kill_worker_group(getattr(process, "pid", None))
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if message.get("type") == "event":
                        event_payload = message["event"]
                        event_payload["index"] = len(managed.events)
                        event = RunEvent(**event_payload)
                        started = event.kind == "lifecycle" and event.message == "Run started."
                        with managed.condition:
                            managed.events.append(event)
                            if started:
                                record.status = "running"
                                record.stage = "running"
                                if record.started_at is None:
                                    record.started_at = event.timestamp
                                if record.scheduling:
                                    record.scheduling["state"] = "executing"
                                    record.scheduling["lineage"]["execution_pid"] = event.payload.get("execution_pid")
                            if event.kind == "metric":
                                record.latest_metrics.update(event.payload)
                                prefix = event.message.removeprefix("Step ").split("/", 1)[0]
                                if prefix.isdigit():
                                    record.current_step = int(prefix)
                                record.total_steps = int(
                                    event.message.rsplit("/", 1)[-1]
                                    if event.message.rsplit("/", 1)[-1].isdigit()
                                    else record.total_steps
                                )
                            elif event.kind not in {"log", "raw_log", "lifecycle"}:
                                record.stage = event.kind
                            managed.condition.notify_all()
                        if started:
                            self._publish(managed)
                    elif message.get("type") == "result":
                        with managed.condition:
                            _update_record(record, message["record"])
                            if managed.run_guard is not None:
                                record.finished_at = None
                                if record.status == "completed":
                                    managed.completion_ready = True
                                    managed.validation_only = record.stage == "validation_only"
                                    record.status = "running"
                                    record.stage = "dataset" if managed.validation_only else "running"
                            result_received = True
                    elif message.get("type") == "worker_error":
                        raise RuntimeError(message.get("error", "backend worker failed"))
                return_code = process.wait()
        finally:
            try:
                if process is not None:
                    if process.poll() is None:
                        _terminate_process_tree(process)
                        _kill_worker_group(getattr(process, "pid", None))
                        process.wait()
                    # The worker owns this session; do not leave its descendants
                    # running after releasing the parent's GPU descriptor.
                    _kill_worker_group(getattr(process, "pid", None))
            finally:
                try:
                    if job is not None:
                        try:
                            job.terminate()
                        finally:
                            job.close()
                    if job_watcher is not None:
                        job_watcher.join(timeout=6)
                        if job_watcher.is_alive():
                            raise RuntimeError("Windows worker cleanup did not finish")
                    if job_errors:
                        raise RuntimeError("Failed to stop the Windows worker tree") from job_errors[0]
                finally:
                    with managed.condition:
                        managed.process = None
                        managed.worker_active = False
                        managed.condition.notify_all()
        if managed.stop_event.is_set():
            record.status = "cancelled"
            record.stage = "cancelled"
            record.error = None
            if managed.run_guard is None:
                record.finished_at = utc_now_iso()
            emit_run_event(managed, level="warning", kind="lifecycle", message="Run cancelled.")
        elif not result_received:
            if return_code != 0:
                with stderr_path.open("rb") as diagnostic:
                    diagnostic.seek(0, os.SEEK_END)
                    diagnostic.seek(max(0, diagnostic.tell() - 2000))
                    detail = diagnostic.read(2000).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Backend worker exited with code {return_code}: {detail or 'no diagnostic output'}")
            raise RuntimeError("Backend worker exited without reporting a result.")
        if managed.run_guard is None:
            self._publish(managed)
            with managed.condition:
                if record.finished_at is not None:
                    managed.finalized = True
                managed.condition.notify_all()

    def _finish_dispatch_failure(self, managed: ManagedRun, exc: BaseException) -> None:
        record = managed.record
        record.status = "failed"
        record.stage = "failed"
        record.error = str(exc)
        record.output_dir.mkdir(parents=True, exist_ok=True)
        emit_run_event(managed, level="error", kind="failure", message=str(exc))
        if managed.run_guard is None:
            with managed.condition:
                record.finished_at = utc_now_iso()
                self._publish(managed)
                managed.finalized = True
                managed.condition.notify_all()

    def _finish_dispatch_cancellation(self, managed: ManagedRun, message: str) -> None:
        record = managed.record
        record.status = "cancelled"
        record.stage = "cancelled"
        record.error = None
        record.output_dir.mkdir(parents=True, exist_ok=True)
        emit_run_event(managed, level="warning", kind="control", message=message)
        if managed.run_guard is None:
            with managed.condition:
                record.finished_at = utc_now_iso()
                self._publish(managed)
                managed.finalized = True
                managed.condition.notify_all()

    def _ensure_checkpoints(self, config, managed: ManagedRun) -> None:
        from arrietty.assets.runtime import download_runtime_assets
        from arrietty.assets.vendor import verify_vendor_source

        backend = config.trainer.backend
        checkpoints_dir = config.trainer.checkpoints_dir
        model_variant = config.trainer.model_variant

        # Asset provisioners validate their source after publishing the pinned assets.
        if backend not in {"ultimate_drums", "deepafx_st", "tria", "midigpt"}:
            verify_vendor_source(config)

        if backend in {"minimax_music3", "acemusic_flash"}:
            if backend == "minimax_music3":
                from arrietty.assets.minimax_music3 import missing_minimax_music3_assets as missing_backend_assets
            else:
                from arrietty.assets.acemusic_flash import missing_acemusic_flash_assets as missing_backend_assets

            missing = missing_backend_assets(config)
        else:
            missing = missing_checkpoints(checkpoints_dir, model_variant, backend=backend, config=config)
        if missing and config.trainer.asset_offline_mode:
            raise ConfigError(
                "Missing checkpoints in Model Assets offline mode: " + ", ".join(missing)
            )
        if not missing:
            # Everything required is already on disk; nothing to fetch. This runs even
            # when auto_download_checkpoints=true so that backends without an auto-download
            # implementation do not fail a run whose weights are present.
            # Offline mode must never reach the network, even with nothing missing.
            if backend in {"ultimate_drums", "deepafx_st", "tria", "midigpt"}:
                verify_vendor_source(config)
            if config.trainer.auto_download_checkpoints and not config.trainer.asset_offline_mode:
                downloaded_assets = download_runtime_assets(config)
                if downloaded_assets:
                    emit_run_event(managed, level="info", kind="download", message="Downloaded runtime assets.", payload=downloaded_assets)
            return

        if config.trainer.auto_download_checkpoints and auto_download_supported(backend):
            managed.record.stage = "download"
            downloaded = download_required_checkpoints(
                checkpoints_dir,
                model_variant,
                backend=backend,
                config=config,
                cancel_requested=managed.stop_event.is_set,
            )
            if downloaded:
                emit_run_event(
                    managed,
                    level="info",
                    kind="download",
                    message="Downloaded missing checkpoints.",
                    payload=downloaded,
                )
            if backend in {"minimax_music3", "acemusic_flash"}:
                if backend == "minimax_music3":
                    from arrietty.assets.minimax_music3 import missing_minimax_music3_assets as missing_backend_assets
                else:
                    from arrietty.assets.acemusic_flash import missing_acemusic_flash_assets as missing_backend_assets
                still_missing = missing_backend_assets(config)
            else:
                still_missing = missing_checkpoints(checkpoints_dir, model_variant, backend=backend, config=config)
            if still_missing:
                raise ConfigError(
                    "Missing checkpoints after auto-download: " + ", ".join(still_missing)
                )
            if backend in {"ultimate_drums", "deepafx_st", "tria", "midigpt"}:
                verify_vendor_source(config)
            if not config.trainer.asset_offline_mode:
                downloaded_assets = download_runtime_assets(config)
                if downloaded_assets:
                    emit_run_event(managed, level="info", kind="download", message="Downloaded runtime assets.", payload=downloaded_assets)
            return

        if config.trainer.auto_download_checkpoints and not auto_download_supported(backend):
            raise ConfigError(
                "Missing checkpoints: "
                + ", ".join(missing)
                + f". Auto-download is not implemented for backend '{backend}'; "
                + f"download the required checkpoints manually into {checkpoints_dir}."
            )

        raise ConfigError(
            "Missing checkpoints: "
            + ", ".join(missing)
            + f". Run `arrietty download-checkpoints --config {managed.record.config_path}` first."
        )


def _run_dataset_passport(config: RunConfig) -> dict[str, str]:
    dataset = {key: str(value) for key in (
        "manifest_csv", "dataset_json", "yue_jsonl", "tensor_dir", "audio_dir"
    ) if (value := getattr(config.dataset, key)) is not None}
    extras = {
        "muse": ("train_jsonl", "validation_jsonl"),
        "diffsinger": ("raw_data_dir",),
        "folkrnn": ("abc_corpus_path",),
        "yue2": ("ar_manifest_csv", "nar_manifest_csv"),
        "deepafx_st": ("paired_manifest_csv",),
    }
    backend = config.trainer.backend
    options = getattr(config, backend, None)
    for key in extras.get(backend, ()):
        value = getattr(options, key, None)
        if value is not None:
            dataset[f"{backend}.{key}"] = str(value)
    return dataset


def _default_dataset_path(config, run_dir: Path) -> Path:
    dataset_json = (
        config.dataset.yue_jsonl
        if config.trainer.backend == "yue"
        else (config.dataset.dataset_json or default_dataset_json_path(run_dir))
    )
    return dataset_json or default_yue_jsonl_path(run_dir)


def _update_record(record: RunRecord, payload: dict[str, Any]) -> None:
    path_fields = {"config_path", "output_dir", "sample_dir", "dataset_json", "tensor_dir", "graph_path"}
    for key, value in payload.items():
        if key not in {"run_ref", "passport"} and hasattr(record, key):
            setattr(record, key, Path(value) if key in path_fields and value is not None else value)


def _kill_worker_group(pid: int | None) -> None:
    if sys.platform == "win32" or not isinstance(pid, int):
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _proc_identity(pid: int) -> tuple[int, str]:
    text = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
    fields = text[text.rfind(")") + 2:].split()
    return int(fields[1]), fields[19]


def _descendants(pid: int) -> list[tuple[int, str]]:
    if not sys.platform.startswith("linux"):
        return []
    rows: dict[int, tuple[int, str]] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                rows[int(entry.name)] = _proc_identity(int(entry.name))
            except (OSError, ValueError, IndexError):
                continue
    result: list[tuple[int, str]] = []
    frontier = {pid}
    seen = {pid}
    while frontier:
        next_frontier: set[int] = set()
        for child, (parent, start) in rows.items():
            if parent in frontier and child not in seen:
                seen.add(child)
                next_frontier.add(child)
                result.append((child, start))
        frontier = next_frontier
    return result


def _signal_descendant(pid: int, start: str, sig: int) -> None:
    try:
        if _proc_identity(pid)[1] != start:
            return
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            descriptor = os.pidfd_open(pid, 0)
            try:
                if _proc_identity(pid)[1] == start:
                    signal.pidfd_send_signal(descriptor, sig)
            finally:
                os.close(descriptor)
        elif _proc_identity(pid)[1] == start:
            os.kill(pid, sig)
    except (OSError, ValueError, IndexError):
        pass


def _sanitized_worker_env(source: dict[str, str] | os._Environ[str] | None = None) -> dict[str, str]:
    """Strip host Python import overrides so isolated backend venvs stay self-contained."""
    base = os.environ if source is None else source
    env = {
        key: value
        for key, value in base.items()
        if key not in {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    # Prevent host Jupyter/Colab inline matplotlib backends (e.g. module://matplotlib_inline...)
    # from crashing isolated backend venvs that do not install matplotlib-inline.
    env["MPLBACKEND"] = "Agg"
    return env


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        job = getattr(process, "_arrietty_job", None)
        if job is not None:
            job.terminate()
            return
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    try:
        group = os.getpgid(process.pid)
    except ProcessLookupError:
        return
    if group == process.pid:
        try:
            os.killpg(group, signal.SIGTERM)
        except ProcessLookupError:
            return
        _kill_worker_group(group)
        return
    # Source-runtime subprocesses may share the server's process group.
    # Signal only their observed descendants, not the server's group.
    children = _descendants(process.pid)
    for child, start in reversed(children):
        _signal_descendant(child, start, signal.SIGTERM)
    try:
        process.terminate()
    except ProcessLookupError:
        pass
    for child, start in reversed(children):
        _signal_descendant(child, start, signal.SIGKILL)
    if process.poll() is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass


_MANAGERS: dict[Path, TrainerManager] = {}
_MANAGERS_LOCK = threading.Lock()


def get_trainer_manager(project_root: Path | None = None) -> TrainerManager:
    root = discover_project_paths(project_root).root.resolve()
    with _MANAGERS_LOCK:
        manager = _MANAGERS.get(root)
        if manager is None:
            manager = TrainerManager(root)
            _MANAGERS[root] = manager
        return manager
