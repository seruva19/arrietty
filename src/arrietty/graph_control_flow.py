"""Control-flow primitives for Studio graphs: Batch/Map and deterministic If/Switch routing."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Callable

from arrietty.artifact_contracts import AnnotationRef, AudioRef, MidiRef, Provenance
from arrietty.config_base import ConfigError
from arrietty.data.audio_collection import collection_rows, write_collection


CONTROL_FLOW_TYPES = ("graph_batch_map", "graph_if_switch")
SWITCH_METRICS = ("duration_sec", "lufs", "channels", "sample_rate_hz", "bpm", "selector")
SWITCH_OPERATORS = (">", ">=", "<", "<=", "==", "!=")
SWITCH_OUTPUT_PORTS = ("true_branch", "false_branch")
MAX_BATCH_ITEMS = 1000
DEFAULT_BATCH_GLOB = "*.wav;*.flac;*.mp3;*.ogg"


def __getattr__(name: str) -> Any:
    if name == "audio_dsp":
        from arrietty import audio_dsp as mod

        globals()["audio_dsp"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _safe_slug(text: str, fallback: str) -> str:
    clean = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text).strip("_")
    return clean[:48] or fallback


def conditional_branch_endpoints(
    nodes: dict[str, dict[str, Any]] | list[dict[str, Any]],
    links: list[dict[str, Any]],
) -> set[str] | None:
    """Return terminal endpoint IDs when a graph fans out into multiple conditional branches via `graph_if_switch`."""
    node_map = {n["id"]: n for n in nodes} if isinstance(nodes, list) else nodes
    switch_ids = [nid for nid, node in node_map.items() if node.get("type") == "graph_if_switch"]
    if not switch_ids or not links:
        return None
    outgoing_edges: dict[str, list[dict[str, Any]]] = {}
    sources: set[str] = set()
    targets: set[str] = set()
    for edge in links:
        src, dst = str(edge["source"]), str(edge["target"])
        outgoing_edges.setdefault(src, []).append(edge)
        sources.add(src)
        targets.add(dst)
    endpoints = targets - sources
    if len(endpoints) <= 1:
        return None

    def _reach_from(start_nodes: list[str]) -> set[str]:
        seen: set[str] = set(start_nodes)
        stack = list(start_nodes)
        while stack:
            cur = stack.pop()
            for edge in outgoing_edges.get(cur, ()):
                nxt = str(edge["target"])
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    # Every switch branch (`true_branch` / `false_branch`) must reach at most one terminal endpoint
    # unless subdivided by a nested switch, and all terminal endpoints must be explained by switch branches.
    explained_endpoints: set[str] = set()
    for sw_id in switch_ids:
        sw_edges = outgoing_edges.get(sw_id, ())
        branch_endpoints: dict[str, set[str]] = {}
        for branch in SWITCH_OUTPUT_PORTS:
            seeds = [str(e["target"]) for e in sw_edges if str(e.get("source_port", "")) == branch]
            if not seeds:
                continue
            reached = _reach_from(seeds)
            branch_eps = reached & endpoints
            nested_switches = [nid for nid in reached if nid in switch_ids and nid != sw_id]
            if len(branch_eps) > 1 and not nested_switches:
                return None
            branch_endpoints[branch] = branch_eps
            explained_endpoints.update(branch_eps)
        if len(branch_endpoints) < 2 and len(switch_ids) == 1:
            return None

    # Disallow unrelated non-switch fanout producing multiple endpoints outside switch control.
    if endpoints <= explained_endpoints and len(explained_endpoints) >= 2:
        return endpoints
    return None


def _split_glob_patterns(raw: str) -> list[str]:
    patterns = [item.strip() for chunk in raw.split(";") for item in chunk.split(",") if item.strip()]
    resolved_patterns = patterns or ["*.wav", "*.flac", "*.mp3", "*.ogg"]
    for pat in resolved_patterns:
        normalized = pat.replace("\\", "/")
        p = Path(normalized)
        if p.is_absolute() or normalized.startswith("/") or ":" in pat or ".." in p.parts:
            raise ConfigError(
                f"Batch/Map glob_pattern {pat!r} must be relative and cannot contain parent traversal ('..')."
            )
    return resolved_patterns


def _load_json_manifest(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot read JSON batch manifest {path}: {exc}") from exc
    if isinstance(payload, dict):
        items = payload.get("items") or payload.get("tracks") or payload.get("rows")
    else:
        items = payload
    if not isinstance(items, list):
        raise ConfigError(f"JSON batch manifest {path} must contain a list of paths or objects.")
    rows: list[dict[str, Any]] = []
    base = path.parent
    for idx, entry in enumerate(items, 1):
        if isinstance(entry, str) and entry.strip():
            raw_path = Path(entry.strip())
            resolved = raw_path if raw_path.is_absolute() else (base / raw_path).resolve()
            rows.append({"id": resolved.stem or f"item_{idx:04d}", "audio_path": str(resolved)})
        elif isinstance(entry, dict):
            candidate = entry.get("audio_path") or entry.get("path") or entry.get("file")
            if not isinstance(candidate, str) or not candidate.strip():
                raise ConfigError(f"JSON batch manifest {path} item #{idx} is missing 'audio_path'.")
            raw_path = Path(candidate.strip())
            resolved = raw_path if raw_path.is_absolute() else (base / raw_path).resolve()
            row = {k: v for k, v in entry.items() if k != "path"}
            row["audio_path"] = str(resolved)
            row.setdefault("id", resolved.stem or f"item_{idx:04d}")
            rows.append(row)
        else:
            raise ConfigError(f"JSON batch manifest {path} item #{idx} has unsupported type.")
    return rows


def discover_batch_items(
    params: dict[str, Any],
    upstream: AudioRef | AnnotationRef | None,
    *,
    check_cancelled: Callable[[], None] | None = None,
    allow_empty_on_errors: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Discover and validate batch audio items from an upstream manifest, CSV/JSON file, or directory glob."""
    continue_on_error = bool(params.get("continue_on_error", True))
    max_items = max(1, min(int(params.get("max_items", 64)), MAX_BATCH_ITEMS))
    sort_order = str(params.get("sort_order") or "name")

    raw_rows: list[dict[str, Any]] = []
    if isinstance(upstream, AnnotationRef) and upstream.path:
        raw_rows = list(collection_rows(Path(upstream.path)))
    elif params.get("manifest_path"):
        manifest_file = Path(str(params["manifest_path"]))
        if manifest_file.suffix.lower() == ".json":
            raw_rows = _load_json_manifest(manifest_file)
        else:
            raw_rows = list(collection_rows(manifest_file))
    elif params.get("input_dir"):
        folder = Path(str(params["input_dir"]))
        if not folder.is_dir():
            raise ConfigError(f"Batch/Map folder does not exist: {folder}")
        folder_resolved = folder.resolve()
        patterns = _split_glob_patterns(str(params.get("glob_pattern") or DEFAULT_BATCH_GLOB))
        recursive = bool(params.get("recursive", False))
        found: dict[Path, Path] = {}
        scanned = 0
        for pattern in patterns:
            iterator = folder_resolved.rglob(pattern) if recursive else folder_resolved.glob(pattern)
            for path in iterator:
                scanned += 1
                if check_cancelled is not None and scanned % 64 == 0:
                    check_cancelled()
                try:
                    resolved = path.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if not resolved.is_file() or not resolved.is_relative_to(folder_resolved):
                    continue
                found[resolved] = resolved
        paths = list(found.values())
        if sort_order == "mtime":
            paths.sort(key=lambda p: (p.stat().st_mtime, p.as_posix().lower()))
        else:
            paths.sort(key=lambda p: p.as_posix().lower())
        raw_rows = [{"id": p.stem, "audio_path": str(p)} for p in paths]
    else:
        raise ConfigError("Batch/Map requires a connected manifest, a manifest_path, or an input_dir.")

    raw_rows = raw_rows[:max_items]
    valid_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for idx, row in enumerate(raw_rows, 1):
        if check_cancelled is not None:
            check_cancelled()
        audio_path = Path(str(row.get("audio_path") or ""))
        item_id = str(row.get("id") or audio_path.stem or f"item_{idx:04d}")
        unique_id = item_id
        suffix = 2
        while unique_id in used_ids:
            unique_id = f"{item_id}_{suffix}"
            suffix += 1
        used_ids.add(unique_id)
        import soundfile as sf

        try:
            if not audio_path.is_file():
                raise ConfigError(f"Audio file not found: {audio_path}")
            info = sf.info(audio_path)
            if info.frames <= 0 or info.samplerate <= 0:
                raise ConfigError(f"Audio file is empty: {audio_path}")
            enriched = {
                **row,
                "id": unique_id,
                "audio_path": str(audio_path.resolve()),
                "duration_sec": round(info.frames / info.samplerate, 6),
                "sample_rate_hz": int(info.samplerate),
                "channels": int(info.channels),
            }
            valid_rows.append(enriched)
        except (OSError, sf.LibsndfileError, ConfigError) as exc:
            if not continue_on_error:
                raise ConfigError(f"Batch/Map item '{unique_id}' failed validation: {exc}") from exc
            errors.append({
                "index": idx,
                "id": unique_id,
                "audio_path": str(audio_path),
                "error": str(exc),
            })

    if not valid_rows and not (allow_empty_on_errors and continue_on_error and errors):
        raise ConfigError(
            f"Batch/Map discovered no valid audio items ({len(errors)} failed validation)."
        )
    return valid_rows, errors


def execute_batch_map(
    params: dict[str, Any],
    output: Path,
    upstream: AudioRef | AnnotationRef | None,
    provenance: Provenance,
    check_cancelled: Callable[[], None],
    *,
    allow_empty_on_errors: bool = False,
) -> tuple[AnnotationRef, AudioRef | None, list[Path], list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute the discovery & manifest phase of a `graph_batch_map` node."""
    check_cancelled()
    valid_rows, errors = discover_batch_items(
        params,
        upstream,
        check_cancelled=check_cancelled,
        allow_empty_on_errors=allow_empty_on_errors,
    )
    check_cancelled()
    manifest_path = output / "manifest.csv"
    write_collection(manifest_path, valid_rows)
    report_path = output / "batch.report.json"
    _write_json(report_path, {
        "discovered_count": len(valid_rows) + len(errors),
        "valid_count": len(valid_rows),
        "error_count": len(errors),
        "continue_on_error": bool(params.get("continue_on_error", True)),
        "items": valid_rows,
        "errors": errors,
    })
    annotation = AnnotationRef(
        path=str(manifest_path),
        row_count=len(valid_rows),
        provenance=provenance,
        prompt=str(valid_rows[0].get("caption") or "") if valid_rows else "",
        lyrics=str(valid_rows[0].get("lyrics") or "") if valid_rows else "",
    )
    single_audio: AudioRef | None = None
    if len(valid_rows) == 1:
        first = valid_rows[0]
        single_audio = AudioRef(
            path=str(first["audio_path"]),
            sample_rate_hz=int(first["sample_rate_hz"]),
            channels=int(first["channels"]),
            provenance=provenance,
        )
    return annotation, single_audio, [report_path, manifest_path], valid_rows, errors


def collect_batch_downstream_indices(stages: list[Any], batch_index: int) -> list[int]:
    """Return sorted stage indices downstream of `stages[batch_index]` reached through its per-item `audio` port."""
    batch_id = stages[batch_index].node_id
    seed_ids = {
        stage.node_id
        for stage in stages[batch_index + 1:]
        for link in stage.input_links
        if link.source == batch_id and getattr(link, "source_port", "audio") == "audio"
    }
    if not seed_ids:
        return []
    reachable = set(seed_ids)
    changed = True
    while changed:
        changed = False
        for stage in stages[batch_index + 1:]:
            if stage.node_id in reachable:
                continue
            if any(link.source in reachable for link in stage.input_links):
                reachable.add(stage.node_id)
                changed = True
    return [idx for idx in range(batch_index + 1, len(stages)) if stages[idx].node_id in reachable]


def measure_switch_metric(
    samples: Any,
    rate: int,
    metric: str,
    selector_value: str = "true",
) -> float | str | None:
    """Measure the selected deterministic metric from decoded 2D audio samples."""
    metric_key = metric.strip().lower()
    if metric_key == "selector":
        return selector_value.strip().lower()
    if metric_key == "duration_sec":
        return round(len(samples) / rate, 6)
    if metric_key == "channels":
        return float(samples.shape[1] if samples.ndim == 2 else 1)
    if metric_key == "sample_rate_hz":
        return float(rate)
    if metric_key == "lufs":
        from arrietty import audio_dsp

        lufs = audio_dsp.integrated_lufs(samples, rate)
        return round(float(lufs), 3) if lufs is not None else -120.0
    if metric_key == "bpm":
        from arrietty import audio_dsp

        analysis = audio_dsp.analyze(samples, rate)
        bpm = analysis.get("bpm")
        if bpm is None:
            bpm = analysis.get("estimated_bpm")
        return float(bpm) if bpm is not None else None
    raise ConfigError(f"Unsupported If/Switch metric: {metric!r}")


def evaluate_switch_condition(
    measured: float | str | None,
    *,
    metric: str,
    operator: str,
    threshold: float,
    selector_value: str = "true",
) -> bool:
    """Deterministically evaluate an If/Switch predicate."""
    if metric.strip().lower() == "selector":
        return selector_value.strip().lower() == "true"
    if measured is None or isinstance(measured, str) or not math.isfinite(float(measured)):
        return False
    val = float(measured)
    thr = float(threshold)
    if operator == ">":
        return val > thr
    if operator == ">=":
        return val >= thr
    if operator == "<":
        return val < thr
    if operator == "<=":
        return val <= thr
    if operator == "==":
        return abs(val - thr) <= 1e-6
    if operator == "!=":
        return abs(val - thr) > 1e-6
    raise ConfigError(f"Unsupported If/Switch operator: {operator!r}")


def execute_if_switch(
    params: dict[str, Any],
    output: Path,
    upstream: AudioRef | AnnotationRef | None,
    provenance: Provenance,
    check_cancelled: Callable[[], None],
) -> tuple[AnnotationRef, AudioRef, list[Path], dict[str, Any]]:
    """Evaluate a deterministic `graph_if_switch` node and return routing metadata without mutating audio."""
    check_cancelled()
    if isinstance(upstream, AnnotationRef) and upstream.path:
        rows = list(collection_rows(Path(upstream.path)))
        if not rows:
            raise ConfigError("If/Switch received an empty audio collection.")
        if len(rows) > 1:
            raise ConfigError(
                f"If/Switch requires a single audio item, but received a {len(rows)}-row collection. "
                "Connect Batch/Map's per-item 'audio' port instead of its 'annotation' port."
            )
        source_path = Path(rows[0]["audio_path"])
        base_row = dict(rows[0])
    elif isinstance(upstream, AudioRef) and upstream.path:
        source_path = Path(upstream.path)
        base_row = {"id": source_path.stem, "audio_path": str(source_path)}
    elif params.get("path"):
        source_path = Path(str(params["path"]))
        base_row = {"id": source_path.stem, "audio_path": str(source_path)}
    else:
        raise ConfigError("If/Switch requires a connected audio input or local audio file.")

    metric = str(params["metric"])
    operator = str(params["operator"])
    threshold = float(params["threshold"])
    selector_value = str(params.get("selector_value") or "true")

    if metric == "selector":
        import soundfile as sf

        info = sf.info(source_path)
        sr, ch = int(info.samplerate), int(info.channels)
        measured: float | str | None = selector_value.strip().lower()
    else:
        from arrietty import audio_dsp

        samples, sr = audio_dsp.read_audio(source_path)
        ch = int(samples.shape[1])
        measured = measure_switch_metric(samples, sr, metric, selector_value)

    check_cancelled()
    matched = evaluate_switch_condition(
        measured,
        metric=metric,
        operator=operator,
        threshold=threshold,
        selector_value=selector_value,
    )
    chosen_branch = "true_branch" if matched else "false_branch"
    skipped_branch = "false_branch" if matched else "true_branch"

    decision = {
        "metric": metric,
        "operator": operator,
        "threshold": threshold,
        "selector_value": selector_value,
        "measured_value": measured,
        "matched": matched,
        "chosen_branch": chosen_branch,
        "skipped_branch": skipped_branch,
        "audio_path": str(source_path),
    }
    decision_path = output / "switch.decision.json"
    _write_json(decision_path, decision)

    row = {
        **base_row,
        "audio_path": str(source_path),
        "chosen_branch": chosen_branch,
        "switch_matched": matched,
    }
    manifest_path = output / "manifest.csv"
    write_collection(manifest_path, [row])

    annotation = AnnotationRef(
        path=str(manifest_path),
        row_count=1,
        provenance=provenance,
        prompt=str(base_row.get("caption") or ""),
        lyrics=str(base_row.get("lyrics") or ""),
    )
    audio_ref = AudioRef(
        path=str(source_path),
        sample_rate_hz=sr,
        channels=ch,
        provenance=provenance,
    )
    return annotation, audio_ref, [decision_path, manifest_path], decision


def resolve_stage_inputs_with_skips(
    stage: Any,
    stage_outputs: dict[tuple[str, str], AudioRef | MidiRef | AnnotationRef],
    skipped_ports: set[tuple[str, str]],
    *,
    multi_input_types: frozenset[str],
) -> tuple[bool, list[tuple[Any, AudioRef | MidiRef | AnnotationRef]]]:
    """Resolve upstream inputs for a stage, returning `(should_skip, resolved_inputs)`."""
    if not stage.input_links:
        return False, []
    active: list[tuple[Any, AudioRef | MidiRef | AnnotationRef]] = []
    skipped_count = 0
    for link in stage.input_links:
        key = (link.source, link.source_port)
        if key in skipped_ports:
            skipped_count += 1
            continue
        ref = stage_outputs.get(key)
        if ref is None or ref.path is None:
            raise ConfigError(
                f"{stage.node_id}: no upstream artifact is available from {link.source}:{link.source_port}."
            )
        active.append((link, ref))

    is_multi = stage.utility is not None and stage.utility.node_type in multi_input_types
    if not active or (skipped_count > 0 and not is_multi):
        return True, []
    return False, active


def mark_stage_skipped_ports(stage: Any, skipped_ports: set[tuple[str, str]]) -> None:
    """Propagate branch skip markers to all outgoing ports of a skipped stage."""
    for port in (*stage.output_ports, "audio", "annotation", *SWITCH_OUTPUT_PORTS):
        skipped_ports.add((stage.node_id, port))


def write_batch_summary_artifacts(
    output_dir: Path,
    batch_node_id: str,
    item_results: list[dict[str, Any]],
) -> tuple[Path, Path | None]:
    """Write `batch-summary.json` and aggregated `batch-output-manifest.csv` after per-item subgraph execution."""
    output_dir.mkdir(parents=True, exist_ok=True)
    succeeded = [item for item in item_results if item["status"] == "completed"]
    skipped = [item for item in item_results if item["status"] == "skipped"]
    failed = [item for item in item_results if item["status"] not in {"completed", "skipped"}]
    if not succeeded:
        batch_status = "failed" if failed else "skipped"
    elif failed or skipped:
        batch_status = "partial_success"
    else:
        batch_status = "completed"
    summary_path = output_dir / f"{_safe_slug(batch_node_id, 'batch')}.summary.json"
    _write_json(summary_path, {
        "batch_node_id": batch_node_id,
        "status": batch_status,
        "total_items": len(item_results),
        "succeeded": len(succeeded),
        "skipped": len(skipped),
        "failed": len(failed),
        "items": item_results,
    })

    manifest_path: Path | None = None
    manifest_rows: list[dict[str, Any]] = []
    for item in succeeded:
        outputs = item.get("outputs") or []
        if outputs:
            for out_entry in outputs:
                manifest_rows.append({
                    "id": item["id"],
                    "source_audio_path": item["source_audio_path"],
                    "audio_path": out_entry.get("path") or "",
                    "output_kind": out_entry.get("kind") or "artifact",
                    "node_id": out_entry.get("node_id") or "",
                    "status": item["status"],
                })
        elif item.get("output_audio_path"):
            manifest_rows.append({
                "id": item["id"],
                "source_audio_path": item["source_audio_path"],
                "audio_path": item["output_audio_path"],
                "output_kind": "audio",
                "node_id": "",
                "status": item["status"],
            })
    if manifest_rows:
        manifest_path = output_dir / f"{_safe_slug(batch_node_id, 'batch')}.output-manifest.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["id", "source_audio_path", "audio_path", "output_kind", "node_id", "status"],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)
    return summary_path, manifest_path
