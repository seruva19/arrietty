from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from arrietty.training.artifact_index import write_artifact_index
from arrietty.training.run_comparison import ComparisonError, create_comparison, download_report, prepare_evidence
from arrietty.training.run_store import RunStore


class Manager:
    def __init__(self, project: Path) -> None:
        self.store = RunStore(project)

    def get_run(self, run_id: str):
        return self.store.get(run_id)

    def list_runs(self):
        return self.store.list()


def checked(project: Path):
    def check(raw: object) -> Path:
        path = Path(str(raw)).resolve()
        path.relative_to(project.resolve())
        return path
    return check


def make_run(project: Path, run_id: str, steps: list[int], other_seed: int, *, unknown: bool = False) -> Path:
    root = project / 'output' / run_id
    root.mkdir(parents=True)
    (root / 'run.json').write_text(json.dumps({'run_id': run_id, 'output_dir': str(root), 'status': 'completed'}), encoding='utf-8')
    (root / 'config.resolved.yaml').write_text(
        'dataset:\n  manifest_csv: ' + run_id + '.csv\ntrainer:\n  learning_rate: ' +
        ('0.01' if run_id == 'run-a' else '0.02') + '\n  model_variant: ' + run_id + '\nlora:\n  rank: 4\n', encoding='utf-8')
    sample_dir = root / 'samples'
    sample_dir.mkdir()
    names = ['same.wav', 'different.wav'] + (['unknown.wav'] if unknown else [])
    for name in names:
        (sample_dir / name).write_bytes(b'RIFF fixture')
    index = write_artifact_index(root)
    ids = {item['name']: item['artifact_id'] for item in index['artifacts'] if item['kind'] == 'sample'}
    events = []
    for step in steps:
        events.append({'index': len(events), 'kind': 'metric', 'timestamp': 't', 'message': '',
                       'payload': {'step': step, 'metrics': {'loss': step / 100}}})
    for name, prompt, seed in [('same.wav', 'a real prompt', 7), ('different.wav', 'another prompt', other_seed)]:
        events.append({'index': len(events), 'kind': 'sample', 'timestamp': 't', 'message': '',
                       'payload': {'artifact_id': ids[name], 'step': 30, 'prompt': prompt, 'seed': seed}})
    if unknown:
        events.append({'index': len(events), 'kind': 'sample', 'timestamp': 't', 'message': '',
                       'payload': {'artifact_id': ids['unknown.wav'], 'step': 30, 'prompt': 'a real prompt', 'seed': None}})
    (root / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    return root


def fixture_runs(tmp_path: Path):
    project = tmp_path / 'project'
    first = make_run(project, 'run-a', [10, 30], 8)
    second = make_run(project, 'run-b', [20, 30], 9, unknown=True)
    return project, first, second


def prepared(project: Path):
    manager = Manager(project)
    check = checked(project)
    ids = ['run-a', 'run-b']
    revisions = {run_id: prepare_evidence(project, manager, check, run_id)['revision'] for run_id in ids}
    return manager, check, ids, revisions


def _force_no_deserialize(monkeypatch, after_execute=None):
    real_connect = sqlite3.connect
    opened = []
    closed = []

    class NoDeserialize(sqlite3.Connection):
        @property
        def deserialize(self):
            raise AttributeError('simulate Python 3.10')

        def execute(self, sql, parameters=()):
            cursor = super().execute(sql, parameters)
            return after_execute(self, sql, cursor) if after_execute else cursor

        def close(self):
            closed.append(self)
            return super().close()

    def connect(database, *args, **kwargs):
        kwargs['factory'] = NoDeserialize
        connection = real_connect(database, *args, **kwargs)
        connection._readonly_uri_for_test = bool(kwargs.get('uri'))
        opened.append((database, bool(kwargs.get('uri')), connection))
        return connection

    monkeypatch.setattr(sqlite3, 'connect', connect)
    return opened, closed


def _run_tree(root: Path):
    paths = list(root.rglob('*'))
    return (
        {path.relative_to(root).as_posix() for path in paths},
        {path.relative_to(root).as_posix(): path.read_bytes() for path in paths if path.is_file()},
    )


def test_readonly_fallback_reads_two_metrics_without_writing(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / ('project #?% space' if os.name != 'nt' else 'project #% space')
    first = make_run(project, 'run-a', [10, 30], 8)
    second = make_run(project, 'run-b', [20, 30], 9, unknown=True)
    for root in (first, second):
        path = root / 'events.jsonl'
        events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        for event in events:
            if event['kind'] == 'metric':
                event['payload']['metrics']['quality'] = event['payload']['step'] + 1
        path.write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    manager, check, ids, revisions = prepared(project)
    originals = {root: _run_tree(root) for root in (first, second)}
    observed = []

    def inspect(connection, sql, cursor):
        if connection._readonly_uri_for_test and sql.startswith('SELECT '):
            assert sqlite3.Connection.execute(connection, 'PRAGMA query_only').fetchone() == (1,)
            assert sqlite3.Connection.execute(connection, 'PRAGMA trusted_schema').fetchone() == (0,)
            assert sqlite3.Connection.execute(connection, 'PRAGMA temp_store').fetchone() == (2,)
            observed.append(sql)
        return cursor

    opened, closed = _force_no_deserialize(monkeypatch, inspect)
    report = create_comparison(project, manager, check, ids, revisions)['report']
    rows = {(row['metric'], row['step']): row for row in report['metrics']['rows']}
    assert {name for name, _ in rows} == {'loss', 'quality'}
    assert rows['loss', 30]['runs']['run-a']['value'] == 0.3
    assert rows['loss', 30]['runs']['run-b']['value'] == 0.3
    assert rows['quality', 30]['runs']['run-a']['value'] == 31
    assert rows['quality', 30]['runs']['run-b']['value'] == 31
    assert observed
    uris = [str(database) for database, is_uri, _ in opened if is_uri]
    assert uris == [(root / '.metrics-lineage' / 'index.sqlite3').as_uri() + '?mode=ro&immutable=1'
                    for root in (first, second)]
    assert all('%23' in uri and '%25' in uri and '%20' in uri for uri in uris)
    assert all(connection in closed for database, is_uri, connection in opened if database == ':memory:' or is_uri)
    assert all(_run_tree(root) == originals[root] for root in (first, second))
    assert not any((root / '.metrics-lineage' / ('index.sqlite3' + suffix)).exists()
                   for root in (first, second) for suffix in ('-journal', '-wal', '-shm'))


def test_readonly_fallback_rejects_mutation_even_if_bytes_are_restored(tmp_path: Path, monkeypatch) -> None:
    project, first, _ = fixture_runs(tmp_path)
    manager, check, ids, revisions = prepared(project)
    index = first / '.metrics-lineage' / 'index.sqlite3'
    original = index.read_bytes()
    prior = index.stat()
    assert original
    mutated = []

    def write_last(value: bytes) -> None:
        with index.open('r+b', buffering=0) as handle:
            handle.seek(-1, os.SEEK_END)
            handle.write(value)
            os.fsync(handle.fileno())

    def intercept(connection, sql, cursor):
        if (connection._readonly_uri_for_test and not mutated
                and sql.startswith('SELECT position, data_json FROM items')):
            mutated.append(True)
            write_last(bytes([original[-1] ^ 1]))

            class RestoringCursor:
                def fetchall(self):
                    try:
                        return cursor.fetchall()
                    finally:
                        write_last(original[-1:])
                        os.utime(index, ns=(prior.st_atime_ns, max(0, prior.st_mtime_ns - 2_000_000_000)))

            return RestoringCursor()
        return cursor

    opened, closed = _force_no_deserialize(monkeypatch, intercept)
    with pytest.raises(ComparisonError) as changed:
        create_comparison(project, manager, check, ids, revisions)
    assert mutated and index.read_bytes() == original
    assert changed.value.code in {'evidence_changed', 'stale_evidence', 'corrupt_store', 'corrupt_evidence'}
    assert not (project / 'output' / 'run-comparisons').exists()
    assert all(connection in closed for database, is_uri, connection in opened if database == ':memory:' or is_uri)


@pytest.mark.parametrize(('case', 'status', 'code'), [
    ('revision', 409, 'stale_evidence'),
    ('corrupt', 503, 'corrupt_store'),
    ('malformed', 422, 'corrupt_evidence'),
    ('source_symlink', 403, 'unsafe_file'),
    ('index_symlink', 403, 'unsafe_file'),
    ('hardlink', 403, 'unsafe_file'),
    ('sidecar', 409, 'store_busy'),
    ('too_large', 413, 'source_too_large'),
    ('scope', 403, 'unsafe_run'),
])
def test_readonly_fallback_keeps_fail_closed_guards(tmp_path: Path, monkeypatch, case: str, status: int, code: str) -> None:
    project, first, _ = fixture_runs(tmp_path)
    manager, check, ids, revisions = prepared(project)
    index = first / '.metrics-lineage' / 'index.sqlite3'
    outside = tmp_path / ('outside-' + case)
    preserved = None
    if case == 'revision':
        revisions = {**revisions, 'run-a': revisions['run-a'] + 1}
    elif case == 'corrupt':
        index.write_bytes(b'not sqlite')
    elif case == 'malformed':
        (first / 'run.json').write_text('{broken', encoding='utf-8')
    elif case == 'source_symlink':
        outside.write_bytes(b'private')
        preserved = outside.read_bytes()
        source = first / 'events.jsonl'
        source.unlink()
        try:
            source.symlink_to(outside)
        except OSError:
            pytest.skip('Symlinks are unavailable')
    elif case == 'index_symlink':
        outside.write_bytes(index.read_bytes())
        preserved = outside.read_bytes()
        index.unlink()
        try:
            index.symlink_to(outside)
        except OSError:
            pytest.skip('Symlinks are unavailable')
    elif case == 'hardlink':
        try:
            os.link(index, outside)
        except OSError:
            pytest.skip('Hard links are unavailable')
        preserved = outside.read_bytes()
    elif case == 'sidecar':
        outside = first / '.metrics-lineage' / 'index.sqlite3-wal'
        outside.write_bytes(b'preserve sidecar')
        preserved = outside.read_bytes()
    elif case == 'too_large':
        (first / 'config.launch.yaml').write_bytes(b'x' * (1024 * 1024 + 1))
    elif case == 'scope':
        outside.mkdir()
        original_manager = manager

        class OutsideManager:
            def get_run(self, run_id):
                if run_id == 'run-a':
                    return {'run_id': run_id, 'output_dir': str(outside)}
                return original_manager.get_run(run_id)

        manager = OutsideManager()
    opened, closed = _force_no_deserialize(monkeypatch)
    with pytest.raises(ComparisonError) as failure:
        create_comparison(project, manager, check, ids, revisions)
    assert (failure.value.status, failure.value.code) == (status, code)
    assert not (project / 'output' / 'run-comparisons').exists()
    assert all(connection in closed for database, is_uri, connection in opened if database == ':memory:' or is_uri)
    if preserved is not None:
        assert outside.read_bytes() == preserved


def test_real_runs_align_exact_steps_samples_and_recorded_lineage(tmp_path: Path) -> None:
    project, first, second = fixture_runs(tmp_path)
    manager, check, ids, revisions = prepared(project)
    names = ('run.json', 'events.jsonl', 'artifacts.json', 'config.resolved.yaml', '.metrics-lineage/index.sqlite3')
    originals = {(root, name): (root / name).read_bytes() for root in (first, second) for name in names}
    result = create_comparison(project, manager, check, ids, revisions)
    report = result['report']
    rows = {row['step']: row for row in report['metrics']['rows'] if row['metric'] == 'loss'}
    assert set(rows) == {10, 20, 30}
    assert rows[10]['runs']['run-a']['value'] == 0.1
    assert rows[10]['runs']['run-b']['state'] == 'missing' and rows[10]['runs']['run-b']['value'] is None
    assert rows[20]['runs']['run-a']['state'] == 'missing' and rows[20]['runs']['run-a']['value'] is None
    assert rows[30]['runs']['run-a']['value'] == rows[30]['runs']['run-b']['value'] == 0.3
    sample_rows = report['samples']['rows']
    same = next(row for row in sample_rows if row['key'] == {'prompt': 'a real prompt', 'seed': 7, 'step': 30})
    assert same['state'] == 'matched'
    assert all(row['state'] == 'unpaired' for row in sample_rows if row['key']['prompt'] == 'another prompt')
    assert any('seed' in item['reason'] for item in report['samples']['unpaired'])
    assert ['trainer', 'learning_rate'] in [item['path'] for item in report['config_differences']]
    assert ['dataset', 'manifest_csv'] in [item['path'] for item in report['config_differences']]
    assert report['runs'][0]['lineage']['dataset']['state'] == 'recorded'
    assert report['runs'][0]['lineage']['base']['state'] == 'recorded'
    assert report['runs'][0]['lineage']['adapter']['state'] == 'recorded'
    assert report['runs'][0]['sources']['events.jsonl']['sha256'] == hashlib.sha256((first / 'events.jsonl').read_bytes()).hexdigest()
    assert all((root / name).read_bytes() == data for (root, name), data in originals.items())
    saved = download_report(project, result['report_id'])
    assert json.loads(saved) == report and hashlib.sha256(saved).hexdigest() == result['report_id']
    temp = project / 'output' / 'run-comparisons' / 'previous.tmp'
    temp.write_bytes(b'preserve')
    second_report = create_comparison(project, manager, check, ids, revisions)
    assert second_report['report_id'] != result['report_id']
    assert download_report(project, result['report_id']) == saved and temp.read_bytes() == b'preserve'
    assert all((root / name).read_bytes() == data for (root, name), data in originals.items())


def test_duplicate_points_and_unplaced_metric_keep_sources(tmp_path: Path) -> None:
    project, first, _ = fixture_runs(tmp_path)
    path = first / 'events.jsonl'
    events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    events.extend([
        {'index': len(events), 'kind': 'metric', 'payload': {'step': 30, 'metrics': {'loss': 0.9}}},
        {'index': len(events) + 1, 'kind': 'metric', 'payload': {'metrics': {'loss': 0.4}, 'epoch': 3}},
    ])
    path.write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    manager, check, ids, revisions = prepared(project)
    report = create_comparison(project, manager, check, ids, revisions)['report']
    cell = next(row for row in report['metrics']['rows'] if row['metric'] == 'loss' and row['step'] == 30)['runs']['run-a']
    assert cell['state'] == 'conflicting' and cell['value'] is None
    assert [point['value'] for point in cell['points']] == [0.3, 0.9]
    assert all(point['event']['line_sha256'] for point in cell['points'])
    assert any(item['metric'] == 'loss' and item['step_state'] == 'missing' for item in report['metrics']['unplaced'])
    assert not any(row['step'] == 3 and row['metric'] == 'loss' for row in report['metrics']['rows'])


def test_stale_missing_corrupt_and_traversal_are_refused(tmp_path: Path) -> None:
    project, first, _ = fixture_runs(tmp_path)
    manager, check, ids, revisions = prepared(project)
    with pytest.raises(ComparisonError) as stale:
        create_comparison(project, manager, check, ids, {**revisions, 'run-a': revisions['run-a'] + 1})
    assert stale.value.status == 409
    with pytest.raises(ComparisonError) as missing:
        create_comparison(project, manager, check, ['run-a', 'not-known'], {'run-a': 1, 'not-known': 1})
    assert missing.value.status == 404
    with pytest.raises(ComparisonError) as traversal:
        create_comparison(project, manager, check, ['run-a', '../run-b'], {'run-a': 1, '../run-b': 1})
    assert traversal.value.status == 400
    path = first / 'events.jsonl'
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps({'index': 4, 'kind': 'metric', 'payload': {'step': 40, 'loss': 0.1}}) + '\n')
    with pytest.raises(ComparisonError) as changed:
        create_comparison(project, manager, check, ids, revisions)
    assert changed.value.status == 409
    (first / 'run.json').write_text('{broken', encoding='utf-8')
    with pytest.raises(ComparisonError) as corrupt:
        prepare_evidence(project, manager, check, 'run-a')
    assert corrupt.value.status == 422


def test_symlinked_evidence_and_corrupt_cache_are_refused(tmp_path: Path) -> None:
    project, first, _ = fixture_runs(tmp_path)
    manager, check, ids, revisions = prepared(project)
    cache = first / '.metrics-lineage' / 'index.sqlite3'
    cache.write_bytes(b'not sqlite')
    with pytest.raises(ComparisonError):
        create_comparison(project, manager, check, ids, revisions)
    source = first / 'events.jsonl'
    outside = tmp_path / 'outside.jsonl'
    outside.write_text('private', encoding='utf-8')
    source.unlink()
    try:
        source.symlink_to(outside)
    except OSError:
        pytest.skip('Symlinks are unavailable')
    with pytest.raises(ComparisonError) as unsafe:
        prepare_evidence(project, manager, check, 'run-a')
    assert unsafe.value.status == 403 and outside.read_text(encoding='utf-8') == 'private'


def test_bounded_revision_pagination_is_explicit(tmp_path: Path) -> None:
    project, first, _ = fixture_runs(tmp_path)
    events = [{'index': index, 'kind': 'metric', 'payload': {'step': index, 'metrics': {'loss': 1.0}}}
              for index in range(2001)]
    (first / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    manager, check, ids, revisions = prepared(project)
    report = create_comparison(project, manager, check, ids, revisions)['report']
    page = report['runs'][0]['pagination']['metrics']
    assert page['returned'] == 2000 and page['total'] == 2001 and page['next_cursor'] == 2000
    assert page['truncated'] and page['revision'] == revisions['run-a']
    row = next(row for row in report['metrics']['rows'] if row['metric'] == 'loss' and row['step'] == 20)
    assert row['runs']['run-a']['state'] == 'recorded'


def test_comparison_backend_does_not_import_torch_or_jobs(tmp_path: Path) -> None:
    project, _, _ = fixture_runs(tmp_path)
    code = '''
import builtins, sys
from pathlib import Path
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'accelerate'} or name.startswith('arrietty.training.runtime'):
        raise AssertionError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from arrietty.training.run_store import RunStore
from arrietty.training.run_comparison import prepare_evidence, create_comparison
root = Path(sys.argv[1])
class Manager:
    def __init__(self): self.store = RunStore(root)
    def get_run(self, run_id): return self.store.get(run_id)
manager = Manager()
def checked(raw):
    result = Path(str(raw)).resolve()
    result.relative_to(root.resolve())
    return result
ids = ['run-a', 'run-b']
revisions = {item: prepare_evidence(root, manager, checked, item)['revision'] for item in ids}
assert create_comparison(root, manager, checked, ids, revisions)['report']['metrics']['rows']
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    subprocess.run([sys.executable, '-c', code, str(project)], env=env, check=True, capture_output=True, text=True)
