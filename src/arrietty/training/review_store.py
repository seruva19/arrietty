"""Project-local append-only reviews; checkpoint paths are declarations, not media bytes."""
from __future__ import annotations

import json
import re
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from arrietty.training.review_pairs import RecordedCandidate, canonical_json, make_decision, make_pair, public_decision

SCHEMA_VERSION = 3
_ASSIGNMENT = re.compile(r"b-[0-9a-f]{32}\Z")
_LABEL = re.compile(r"l-[0-9a-f]{32}\Z")


class ReviewConflict(Exception):
    def __init__(self, current_version: int):
        super().__init__("Review version conflict; reload before saving.")
        self.current_version = current_version


class AssignmentMismatch(Exception):
    pass


class ReviewNotFound(Exception):
    pass


class UnsupportedReviewSchema(RuntimeError):
    pass


def _text(value: object, name: str, limit: int, *, allow_path: bool = False) -> str:
    if (not isinstance(value, str) or not value or value != value.strip() or len(value) > limit
            or any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise ValueError(f"Invalid {name}.")
    if not allow_path and ("/" in value or chr(92) in value or value in {".", ".."}):
        raise ValueError(f"Invalid {name}.")
    return value


def validate_ref(run_id: object, artifact_id: object) -> tuple[str, str]:
    return _text(run_id, "run_id", 256), _text(artifact_id, "artifact_id", 256)


def validate_workflow(value: object) -> str:
    return _text(value, "workflow", 512, allow_path=True)


def validate_assignment_id(value: object) -> str:
    if not isinstance(value, str) or _ASSIGNMENT.fullmatch(value) is None:
        raise ValueError("Invalid blind assignment id.")
    return value


def validate_label(value: object) -> str:
    if not isinstance(value, str) or _LABEL.fullmatch(value) is None:
        raise ValueError("Invalid blind label.")
    return value


def validate_expected_version(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2_147_483_647:
        raise ValueError("expected_version must be a nonnegative integer.")
    return value


def _source(value: object, expected: int) -> str:
    if not isinstance(value, str) or value not in {"user", "legacy"}:
        raise ValueError("Invalid review source.")
    if value == "legacy" and expected != 0:
        raise ValueError("Legacy import requires an absent record.")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_TABLES = {
    "rating_events": "CREATE TABLE rating_events (run_id TEXT NOT NULL, artifact_id TEXT NOT NULL, workflow TEXT NOT NULL, version INTEGER NOT NULL CHECK(version > 0), value INTEGER CHECK(value IS NULL OR value BETWEEN 1 AND 5), source TEXT NOT NULL CHECK(source IN ('user','legacy')), created_at TEXT NOT NULL, PRIMARY KEY(run_id, artifact_id, version))",
    "best_events": "CREATE TABLE best_events (workflow TEXT NOT NULL, version INTEGER NOT NULL CHECK(version > 0), run_id TEXT, artifact_id TEXT, source TEXT NOT NULL CHECK(source IN ('user','legacy')), created_at TEXT NOT NULL, CHECK((run_id IS NULL AND artifact_id IS NULL) OR (run_id IS NOT NULL AND artifact_id IS NOT NULL)), PRIMARY KEY(workflow, version))",
    "blind_assignments": "CREATE TABLE blind_assignments (assignment_id TEXT PRIMARY KEY, candidates TEXT NOT NULL, mapping_version INTEGER NOT NULL CHECK(mapping_version = 1), created_at TEXT NOT NULL)",
    "blind_labels": "CREATE TABLE blind_labels (assignment_id TEXT NOT NULL, position INTEGER NOT NULL, label TEXT NOT NULL, run_id TEXT NOT NULL, artifact_id TEXT NOT NULL, PRIMARY KEY(assignment_id, label), UNIQUE(assignment_id, position), UNIQUE(assignment_id, run_id, artifact_id), FOREIGN KEY(assignment_id) REFERENCES blind_assignments(assignment_id))",
    "blind_events": "CREATE TABLE blind_events (assignment_id TEXT NOT NULL, version INTEGER NOT NULL CHECK(version > 0), mapping_version INTEGER NOT NULL CHECK(mapping_version = 1), event_type TEXT NOT NULL CHECK(event_type IN ('created','decision','reveal')), revealed INTEGER NOT NULL CHECK(revealed IN (0,1)), choice_label TEXT, choice_version INTEGER, created_at TEXT NOT NULL, PRIMARY KEY(assignment_id, version), FOREIGN KEY(assignment_id) REFERENCES blind_assignments(assignment_id), FOREIGN KEY(assignment_id, choice_label) REFERENCES blind_labels(assignment_id, label))",
}


_PAIRED_TABLES = {
    'paired_assignments': 'CREATE TABLE paired_assignments (assignment_id TEXT PRIMARY KEY, input_json TEXT NOT NULL, snapshot_json TEXT NOT NULL, created_at TEXT NOT NULL, FOREIGN KEY(assignment_id) REFERENCES blind_assignments(assignment_id))',
    'paired_workflows': 'CREATE TABLE paired_workflows (assignment_id TEXT NOT NULL, workflow TEXT NOT NULL, PRIMARY KEY(assignment_id, workflow), FOREIGN KEY(assignment_id) REFERENCES paired_assignments(assignment_id))',
    'paired_decisions': 'CREATE TABLE paired_decisions (assignment_id TEXT NOT NULL, event_version INTEGER NOT NULL, decision_id TEXT NOT NULL UNIQUE, record_json TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(assignment_id, event_version), FOREIGN KEY(assignment_id, event_version) REFERENCES blind_events(assignment_id, version))',
}


def _stored_object(value: str) -> dict[str, Any]:
    try:
        result = json.loads(value)
        if not isinstance(result, dict):
            raise ValueError('Expected an object.')
        return result
    except (TypeError, ValueError, RecursionError):
        raise RuntimeError('Invalid stored paired review record.') from None


class ReviewStore:
    """One database per project root; version zero denotes no record, not a clear."""

    def __init__(self, project_root: Path):
        self.root = Path(project_root).resolve()
        state = self.root / ".arrietty"
        if state.is_symlink():
            raise OSError("Review state directory must not be a symlink.")
        state.mkdir(parents=True, exist_ok=True)
        if not state.resolve().is_relative_to(self.root):
            raise OSError("Review state must stay inside the project.")
        self.path = state / "reviews.sqlite3"
        self._initialize()

    def _raw_connection(self) -> sqlite3.Connection:
        if (self.path.parent.is_symlink() or self.path.is_symlink()
                or not self.path.parent.resolve().is_relative_to(self.root)):
            raise OSError("Review state must stay inside the project.")
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 10000")
        return db

    @staticmethod
    def _install_tables(db: sqlite3.Connection, tables: dict[str, str]) -> None:
        for name, statement in tables.items():
            db.execute(statement)
            for operation in ('UPDATE', 'DELETE'):
                db.execute(f"CREATE TRIGGER {name}_no_{operation.lower()} BEFORE {operation} ON {name} BEGIN SELECT RAISE(ABORT, 'Review history is append-only'); END")

    def _initialize(self) -> None:
        with closing(self._raw_connection()) as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                version = db.execute('PRAGMA user_version').fetchone()[0]
                if version == 0:
                    existing = db.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
                    if existing:
                        raise UnsupportedReviewSchema('Unversioned review database is not empty.')
                    self._install_tables(db, _TABLES)
                    self._install_tables(db, _PAIRED_TABLES)
                    db.execute(f'PRAGMA user_version = {SCHEMA_VERSION}')
                elif version == 1:
                    objects = {row['name']: row['type'] for row in db.execute("SELECT name, type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")}
                    required = {name: 'table' for name in _TABLES}
                    required.update({f'{name}_no_{operation}': 'trigger' for name in _TABLES for operation in ('update', 'delete')})
                    reserved = set(_PAIRED_TABLES)
                    reserved.update(f'{name}_no_{operation}' for name in _PAIRED_TABLES for operation in ('update', 'delete'))
                    if any(objects.get(name) != kind for name, kind in required.items()) or any(name in objects for name in reserved):
                        raise UnsupportedReviewSchema('Version 1 review database has an unexpected layout.')
                    self._install_tables(db, _PAIRED_TABLES)
                    db.execute(f'PRAGMA user_version = {SCHEMA_VERSION}')
                elif version != SCHEMA_VERSION:
                    raise UnsupportedReviewSchema(f'Unsupported review schema version: {version}')
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(self._raw_connection()) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise UnsupportedReviewSchema(f"Unsupported review schema version: {version}")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def _rating(db: sqlite3.Connection, run_id: str, artifact_id: str, workflow: str) -> dict[str, Any]:
        row = db.execute("SELECT version, value, source, created_at FROM rating_events WHERE run_id = ? AND artifact_id = ? ORDER BY version DESC LIMIT 1", (run_id, artifact_id)).fetchone()
        return {"run_id": run_id, "artifact_id": artifact_id, "workflow": workflow,
                "version": row["version"] if row else 0, "value": row["value"] if row else None,
                "source": row["source"] if row else None, "updated_at": row["created_at"] if row else None}

    @staticmethod
    def _best(db: sqlite3.Connection, workflow: str) -> dict[str, Any]:
        row = db.execute("SELECT version, run_id, artifact_id, source, created_at FROM best_events WHERE workflow = ? ORDER BY version DESC LIMIT 1", (workflow,)).fetchone()
        return {"workflow": workflow, "version": row["version"] if row else 0,
                "run_id": row["run_id"] if row else None, "artifact_id": row["artifact_id"] if row else None,
                "source": row["source"] if row else None, "updated_at": row["created_at"] if row else None}

    @staticmethod
    def _check(current: int, expected: int) -> None:
        if current != expected:
            raise ReviewConflict(current)

    def query(self, refs: list[tuple[str, str, str]]) -> dict[str, Any]:
        checked = [(*validate_ref(run, artifact), validate_workflow(workflow)) for run, artifact, workflow in refs]
        with self._transaction() as db:
            return {"scope": "project-local", "ratings": [self._rating(db, *ref) for ref in checked],
                    "bests": [self._best(db, workflow) for workflow in dict.fromkeys(ref[2] for ref in checked)]}

    def rate(self, run_id: object, artifact_id: object, workflow: object, value: object,
             expected_version: object, source: object = "user") -> dict[str, Any]:
        run, artifact = validate_ref(run_id, artifact_id)
        scope = validate_workflow(workflow)
        expected = validate_expected_version(expected_version)
        origin = _source(source, expected)
        if value is not None and (type(value) is not int or not 1 <= value <= 5):
            raise ValueError("Rating must be an integer from 1 to 5, or null to clear.")
        with self._transaction(write=True) as db:
            self._check(self._rating(db, run, artifact, scope)["version"], expected)
            db.execute("INSERT INTO rating_events VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (run, artifact, scope, expected + 1, value, origin, _now()))
            return self._rating(db, run, artifact, scope)

    def mark_best(self, workflow: object, run_id: object, artifact_id: object, selected: object,
                  expected_version: object, source: object = "user") -> dict[str, Any]:
        scope = validate_workflow(workflow)
        run, artifact = validate_ref(run_id, artifact_id)
        expected = validate_expected_version(expected_version)
        origin = _source(source, expected)
        if type(selected) is not bool:
            raise ValueError("selected must be a boolean.")
        with self._transaction(write=True) as db:
            current = self._best(db, scope)
            self._check(current["version"], expected)
            if not selected and (current["run_id"], current["artifact_id"]) != (run, artifact):
                raise ValueError("Only the currently selected best can be cleared.")
            db.execute("INSERT INTO best_events VALUES (?, ?, ?, ?, ?, ?)",
                       (scope, expected + 1, run if selected else None, artifact if selected else None, origin, _now()))
            return self._best(db, scope)

    @staticmethod
    def _assignment(db: sqlite3.Connection, assignment_id: str) -> dict[str, Any]:
        assignment = db.execute("SELECT mapping_version FROM blind_assignments WHERE assignment_id = ?", (assignment_id,)).fetchone()
        if assignment is None:
            raise ReviewNotFound("Blind assignment not found.")
        event = db.execute("SELECT version, revealed, choice_label, choice_version FROM blind_events WHERE assignment_id = ? ORDER BY version DESC LIMIT 1", (assignment_id,)).fetchone()
        if event is None:
            raise RuntimeError("Incomplete blind assignment.")
        items = [dict(row) for row in db.execute("SELECT label, run_id, artifact_id FROM blind_labels WHERE assignment_id = ? ORDER BY position", (assignment_id,))]
        result = {'assignment_id': assignment_id, 'mapping_version': assignment['mapping_version'],
                  'version': event['version'], 'revealed': bool(event['revealed']),
                  'choice_label': event['choice_label'], 'choice_version': event['choice_version'], 'items': items}
        paired = db.execute('SELECT snapshot_json FROM paired_assignments WHERE assignment_id = ?', (assignment_id,)).fetchone()
        if paired is not None:
            result['paired_snapshot'] = _stored_object(paired['snapshot_json'])
            result['decision_record'] = None
            if event['choice_version'] is not None:
                decision = db.execute('SELECT record_json FROM paired_decisions WHERE assignment_id = ? AND event_version = ?', (assignment_id, event['choice_version'])).fetchone()
                if decision is None:
                    raise RuntimeError('Incomplete paired decision.')
                result['decision_record'] = _stored_object(decision['record_json'])
        return result

    def create_assignment(self, assignment_id: object | None, candidates: object) -> dict[str, Any]:
        identifier = validate_assignment_id(assignment_id) if assignment_id is not None else "b-" + secrets.token_hex(16)
        if not isinstance(candidates, list) or not 2 <= len(candidates) <= 64:
            raise ValueError("Blind assignments require 2 to 64 distinct candidates.")
        pairs: list[tuple[str, str]] = []
        for candidate in candidates:
            if not isinstance(candidate, (list, tuple)) or len(candidate) != 2:
                raise ValueError("Invalid blind candidate.")
            pairs.append(validate_ref(candidate[0], candidate[1]))
        if len(set(pairs)) != len(pairs):
            raise ValueError("Blind candidates must be distinct.")
        canonical = json.dumps([list(pair) for pair in sorted(pairs)], separators=(",", ":"), ensure_ascii=True)
        with self._transaction(write=True) as db:
            existing = db.execute("SELECT candidates FROM blind_assignments WHERE assignment_id = ?", (identifier,)).fetchone()
            if existing is not None:
                if existing['candidates'] != canonical:
                    raise AssignmentMismatch('Assignment id already has different candidates.')
                if db.execute('SELECT 1 FROM paired_assignments WHERE assignment_id = ?', (identifier,)).fetchone() is not None:
                    raise AssignmentMismatch('Assignment id already belongs to paired mode.')
                return self._assignment(db, identifier)
            self._insert_blind(db, identifier, pairs, canonical)
            return self._assignment(db, identifier)

    @staticmethod
    def _insert_blind(db: sqlite3.Connection, identifier: str, pairs: list[tuple[str, str]], canonical: str) -> None:
        db.execute('INSERT INTO blind_assignments VALUES (?, ?, 1, ?)', (identifier, canonical, _now()))
        shuffled = list(pairs)
        secrets.SystemRandom().shuffle(shuffled)
        labels: set[str] = set()
        for position, (run, artifact) in enumerate(shuffled):
            label = 'l-' + secrets.token_hex(16)
            while label in labels:
                label = 'l-' + secrets.token_hex(16)
            labels.add(label)
            db.execute('INSERT INTO blind_labels VALUES (?, ?, ?, ?, ?)', (identifier, position, label, run, artifact))
        db.execute("INSERT INTO blind_events VALUES (?, 1, 1, 'created', 0, NULL, NULL, ?)", (identifier, _now()))

    def create_paired_assignment(self, assignment_id: object | None, candidates: object) -> dict[str, Any]:
        identifier = validate_assignment_id(assignment_id) if assignment_id is not None else 'b-' + secrets.token_hex(16)
        if not isinstance(candidates, list) or len(candidates) != 2:
            raise ValueError('Paired assignments require exactly two candidates.')
        checked: list[RecordedCandidate] = []
        for candidate in candidates:
            if type(candidate) is not RecordedCandidate or not isinstance(candidate.ref, tuple) or len(candidate.ref) != 2:
                raise ValueError('Invalid resolved paired candidate.')
            checked.append(RecordedCandidate(validate_ref(*candidate.ref), validate_workflow(candidate.workflow), candidate.lineage))
        prepared = make_pair(checked)
        pairs = [candidate.ref for candidate in checked]
        canonical = json.dumps([list(pair) for pair in sorted(pairs)], separators=(',', ':'), ensure_ascii=True)
        input_json = canonical_json(prepared)
        with self._transaction(write=True) as db:
            existing = db.execute('SELECT candidates FROM blind_assignments WHERE assignment_id = ?', (identifier,)).fetchone()
            if existing is not None:
                paired = db.execute('SELECT input_json FROM paired_assignments WHERE assignment_id = ?', (identifier,)).fetchone()
                if existing['candidates'] != canonical or paired is None or paired['input_json'] != input_json:
                    raise AssignmentMismatch('Assignment id already has different paired provenance or mode.')
                return self._assignment(db, identifier)
            self._insert_blind(db, identifier, pairs, canonical)
            by_ref = {(item['sample_ref']['run_id'], item['sample_ref']['artifact_id']): item for item in prepared['candidates']}
            labels = db.execute('SELECT label, run_id, artifact_id FROM blind_labels WHERE assignment_id = ? ORDER BY position', (identifier,)).fetchall()
            snapshot = {
                'common_axes': prepared['common_axes'],
                'scope': prepared['scope'],
                'candidates': [{'label': row['label'], **by_ref[(row['run_id'], row['artifact_id'])]} for row in labels],
            }
            db.execute('INSERT INTO paired_assignments VALUES (?, ?, ?, ?)', (identifier, input_json, canonical_json(snapshot), _now()))
            for workflow in prepared['scope']['workflows']:
                db.execute('INSERT INTO paired_workflows VALUES (?, ?)', (identifier, workflow))
            return self._assignment(db, identifier)

    def get_assignment(self, assignment_id: object) -> dict[str, Any]:
        identifier = validate_assignment_id(assignment_id)
        with self._transaction() as db:
            return self._assignment(db, identifier)

    def reveal(self, assignment_id: object, expected_version: object) -> dict[str, Any]:
        identifier = validate_assignment_id(assignment_id)
        expected = validate_expected_version(expected_version)
        with self._transaction(write=True) as db:
            current = self._assignment(db, identifier)
            self._check(current["version"], expected)
            if not current["revealed"]:
                db.execute("INSERT INTO blind_events VALUES (?, ?, 1, 'reveal', 1, ?, ?, ?)",
                           (identifier, expected + 1, current["choice_label"], current["choice_version"], _now()))
            return self._assignment(db, identifier)

    def decide(self, assignment_id: object, label: object, expected_version: object) -> dict[str, Any]:
        identifier = validate_assignment_id(assignment_id)
        expected = validate_expected_version(expected_version)
        choice = validate_label(label) if label is not None else None
        with self._transaction(write=True) as db:
            current = self._assignment(db, identifier)
            self._check(current["version"], expected)
            if choice is not None and not any(item["label"] == choice for item in current["items"]):
                raise ValueError("Unknown blind label.")
            version = expected + 1
            created_at = _now()
            db.execute("INSERT INTO blind_events VALUES (?, ?, 1, 'decision', ?, ?, ?, ?)",
                       (identifier, version, int(current['revealed']), choice, version, created_at))
            if 'paired_snapshot' in current:
                record = make_decision(identifier, current['mapping_version'], version, choice, current['paired_snapshot'], created_at)
                db.execute('INSERT INTO paired_decisions VALUES (?, ?, ?, ?, ?)',
                           (identifier, version, record['decision_id'], canonical_json(record), created_at))
            return self._assignment(db, identifier)

    def selected_decisions(self) -> list[dict[str, Any]]:
        """Snapshot current choices without exposing an unrevealed mapping."""
        with self._transaction() as db:
            ids = db.execute("SELECT assignment_id FROM paired_assignments ORDER BY assignment_id")
            decisions = []
            for row in ids:
                current = self._assignment(db, row["assignment_id"])
                if current["revealed"] and current["choice_label"]:
                    decisions.append(public_decision(current["decision_record"], True))
            return decisions

    def alias_ref(self, assignment_id: object, label: object) -> tuple[str, str]:
        identifier = validate_assignment_id(assignment_id)
        checked_label = validate_label(label)
        with self._transaction() as db:
            row = db.execute("SELECT run_id, artifact_id FROM blind_labels WHERE assignment_id = ? AND label = ?", (identifier, checked_label)).fetchone()
            if row is None:
                raise ReviewNotFound("Blind content not found.")
            return validate_ref(row["run_id"], row["artifact_id"])

    def alias_access(self, assignment_id: object, label: object) -> tuple[tuple[str, str], bool]:
        identifier = validate_assignment_id(assignment_id)
        checked_label = validate_label(label)
        with self._transaction() as db:
            row = db.execute('SELECT b.run_id, b.artifact_id, CASE WHEN p.assignment_id IS NULL THEN 0 ELSE 1 END AS paired FROM blind_labels b LEFT JOIN paired_assignments p ON p.assignment_id = b.assignment_id WHERE b.assignment_id = ? AND b.label = ?', (identifier, checked_label)).fetchone()
            if row is None:
                raise ReviewNotFound('Blind content not found.')
            return validate_ref(row['run_id'], row['artifact_id']), bool(row['paired'])

    def blind_history(self, assignment_id: object) -> dict[str, Any]:
        identifier = validate_assignment_id(assignment_id)
        with self._transaction() as db:
            current = self._assignment(db, identifier)
            paired = 'paired_snapshot' in current
            records = {row['event_version']: _stored_object(row['record_json']) for row in db.execute('SELECT event_version, record_json FROM paired_decisions WHERE assignment_id = ?', (identifier,))} if paired else {}
            events = []
            for row in db.execute("SELECT version, mapping_version, event_type, revealed, choice_label, choice_version, created_at FROM blind_events WHERE assignment_id = ? ORDER BY version", (identifier,)):
                event = dict(row)
                event['revealed'] = bool(event['revealed'])
                if paired and event['event_type'] == 'decision':
                    if event['version'] not in records:
                        raise RuntimeError('Incomplete paired decision history.')
                    event['decision_record'] = records[event['version']]
                events.append(event)
            result = {'assignment_id': identifier, 'mapping_version': current['mapping_version'], 'events': events}
            if paired:
                result['_paired_revealed'] = current['revealed']
            return result

    def latest_paired(self, workflow: object) -> dict[str, Any]:
        scope = validate_workflow(workflow)
        with self._transaction() as db:
            assignment = db.execute('SELECT p.assignment_id FROM paired_assignments p JOIN paired_workflows w ON w.assignment_id = p.assignment_id WHERE w.workflow = ? ORDER BY p.rowid DESC LIMIT 1', (scope,)).fetchone()
            decision = db.execute('SELECT d.assignment_id, d.record_json FROM paired_decisions d JOIN paired_workflows w ON w.assignment_id = d.assignment_id WHERE w.workflow = ? ORDER BY d.rowid DESC LIMIT 1', (scope,)).fetchone()
            return {
                'scope': 'project-local',
                'workflow': scope,
                'latest_assignment': self._assignment(db, assignment['assignment_id']) if assignment else None,
                'latest_decision': _stored_object(decision['record_json']) if decision else None,
                '_decision_revealed': self._assignment(db, decision['assignment_id'])['revealed'] if decision else False,
            }
