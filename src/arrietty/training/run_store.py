from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Any

from arrietty.artifact_contracts import ContractError, RunRef, run_ref_from_record


def _with_run_ref(record: dict[str, Any]) -> dict[str, Any]:
    result = dict(record)
    if 'run_ref' not in result:
        ref = run_ref_from_record(result)
    else:
        try:
            ref = RunRef.from_dict(result['run_ref'])
        except ContractError:
            # Preserve malformed and future contracts for inspection.
            return result
    result['run_ref'] = ref.to_dict()
    return result


class RunStore:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.registry_path = self.project_root / "output" / "run-registry.json"
        self._lock = Lock()
        self._records = self._load_records()

    def _load_records(self) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if self.registry_path.is_file():
            try:
                payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
                for record in payload.get("runs", []):
                    if isinstance(record, dict) and record.get("run_id"):
                        records[str(record["run_id"])] = record
            except (OSError, ValueError, TypeError):
                pass
        output_root = self.project_root / "output"
        if output_root.is_dir():
            for run_path in output_root.rglob("run.json"):
                try:
                    record = json.loads(run_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    continue
                if isinstance(record, dict) and record.get("run_id"):
                    records[str(record["run_id"])] = record
        for record in records.values():
            if record.get("status") in {"queued", "running"}:
                record["status"] = "interrupted"
                record["stage"] = "interrupted"
        return {run_id: _with_run_ref(record) for run_id, record in records.items()}

    def _write(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "runs": list(self._records.values())}
        temporary = self.registry_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.registry_path)

    def upsert(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._records[str(record["run_id"])] = _with_run_ref(record)
            self._write()

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._records.get(run_id)
            return dict(record) if record is not None else None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            records = [dict(record) for record in self._records.values()]
        return sorted(records, key=lambda item: item.get("started_at") or "", reverse=True)


def read_persisted_events(
    record: dict[str, Any],
    *,
    after: int = -1,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    path = Path(str(record.get("output_dir") or "")) / "events.jsonl"
    if not path.is_file():
        return []
    events: deque[dict[str, Any]] = deque(maxlen=limit)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                event = json.loads(line)
                if int(event.get("index", -1)) > after:
                    events.append(event)
            except (ValueError, TypeError, AttributeError):
                continue
    return list(events)
