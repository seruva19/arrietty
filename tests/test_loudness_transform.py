from __future__ import annotations

import builtins
import csv
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf

from arrietty.artifact_contracts import AudioRef, DatasetRef
from arrietty.config import ConfigError, RunConfig
from arrietty.data.operation_executor import DatasetOperationPlan, execute_dataset_operation_plan
from arrietty.data.pipeline import materialize_dataset_pipeline

RATE = 8000


def _config(tmp_path: Path, source: Path, steps: list[dict]) -> RunConfig:
    return RunConfig.from_dict({
        'project_name': 'loudness-test', 'output_dir': str(tmp_path / 'output'),
        'dataset': {'manifest_csv': str(source), 'preprocess_steps': steps},
        'trainer': {'backend': 'diffrhythm2', 'checkpoints_dir': str(tmp_path / 'checkpoints'),
                    'vendor_repo': str(tmp_path / 'vendor'), 'model_variant': 'diffrhythm2'},
        'diffrhythm2': {'allow_experimental_logmel_targets': True},
    })


def _step(**params: object) -> dict:
    return {'type': 'loudness_transform', 'params': params}


def _tone(seconds: float = 2, amplitude: float = 0.04) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float64) / RATE
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _wav(path: Path, signal: np.ndarray) -> None:
    sf.write(str(path), signal, RATE, subtype='FLOAT')


def _manifest(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ['id', 'audio_path', 'caption'])
        writer.writeheader()
        writer.writerows(rows)


def _rows(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def _detail(report: dict, index: int = 0) -> dict:
    summary = report['loudness_transforms'][index]
    path = Path(summary['report_path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == summary['report_sha256']
    return json.loads(path.read_text(encoding='utf-8'))


def _codes(item: dict) -> set[str]:
    return {issue['code'] for issue in item['diagnostics']}


def _lufs(signal: np.ndarray) -> float:
    return float(pyln.Meter(RATE).integrated_loudness(signal))


def test_real_mono_and_stereo_roundtrip_measurement_and_provenance(tmp_path: Path) -> None:
    mono = _tone()
    stereo = np.column_stack((_tone(amplitude=0.03), _tone(amplitude=0.012)))
    _wav(tmp_path / 'mono.wav', mono)
    _wav(tmp_path / 'stereo.wav', stereo)
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'mono', 'audio_path': 'mono.wav', 'caption': 'mono'},
                       {'id': 'stereo', 'audio_path': 'stereo.wav', 'caption': 'stereo'}])
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (source, tmp_path / 'mono.wav', tmp_path / 'stereo.wav')}
    events: list[dict] = []
    config = _config(tmp_path, source, [_step(target_lufs=-18, peak_limit_dbfs=-1, max_gain_db=24)])
    report = materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    detail = _detail(report)
    final = _rows(Path(report['output_manifest']))
    assert events == report['operation_progress']
    assert len(final) == len(detail['rows']) == 2
    assert DatasetRef.from_dict(report['materialized_manifest_ref']).validate().status == 'valid'
    assert detail['input']['operation_id'] == report['operation_lineage']['operations'][0]['operation_id']
    for row, item, name in zip(final, detail['rows'], ('mono.wav', 'stereo.wav')):
        original_signal, original_rate = sf.read(str(tmp_path / name), dtype='float64', always_2d=True)
        output_path = Path(row['audio_path'])
        output_signal, output_rate = sf.read(str(output_path), dtype='float64', always_2d=True)
        assert output_path != tmp_path / name and output_path.is_file()
        assert output_rate == original_rate == RATE and output_signal.shape == original_signal.shape
        assert sf.info(str(output_path)).subtype == 'FLOAT'
        np.testing.assert_allclose(output_signal, original_signal * (10 ** (item['gain_db'] / 20)), rtol=2e-6, atol=1e-7)
        assert item['before']['integrated_lufs'] == pytest.approx(_lufs(original_signal), abs=1e-7)
        assert item['after']['integrated_lufs'] == pytest.approx(_lufs(output_signal), abs=1e-7)
        assert _lufs(output_signal) == pytest.approx(-18, abs=0.1)
        assert np.max(np.abs(output_signal)) <= 10 ** (-1 / 20)
        assert item['target_status'] == 'achieved'
        assert AudioRef.from_dict(item['input_audio_ref']).validate().status == 'valid'
        output_ref = AudioRef.from_dict(item['output_audio_ref'])
        assert output_ref.validate().status == 'valid' and output_ref.path == str(output_path)
        assert output_ref.provenance.transform == 'loudness_transform'
        assert item['source_sha256'] == original[tmp_path / name]
        assert item['output_sha256'] == hashlib.sha256(output_path.read_bytes()).hexdigest()
    stereo_output, _ = sf.read(final[1]['audio_path'], dtype='float64', always_2d=True)
    np.testing.assert_allclose(stereo_output[:, 1], stereo_output[:, 0] * 0.4, atol=1e-7)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def test_peak_ceiling_and_gain_ceiling_report_unachieved_targets(tmp_path: Path) -> None:
    _wav(tmp_path / 'overload.wav', _tone(amplitude=2))
    _wav(tmp_path / 'quiet.wav', _tone(amplitude=0.005))
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'overload.wav', 'caption': 'x'}])
    report = materialize_dataset_pipeline(
        _config(tmp_path, source, [_step(target_lufs=-6, peak_limit_dbfs=-12)]), tmp_path / 'peak-run')
    item = _detail(report)['rows'][0]
    output, _ = sf.read(item['output_audio_ref']['path'], dtype='float64', always_2d=True)
    assert item['before']['sample_peak_linear'] > 1
    assert np.max(np.abs(output)) <= 10 ** (-12 / 20)
    assert item['after']['integrated_lufs'] == pytest.approx(_lufs(output), abs=1e-7)
    assert item['target_status'] == 'unachieved'
    assert {'input_overload', 'sample_peak_limited', 'target_unachieved'} <= _codes(item)
    assert item['gain_db'] <= item['sample_peak_gain_ceiling_db'] + 1e-6

    _manifest(source, [{'id': 'q', 'audio_path': 'quiet.wav', 'caption': 'q'}])
    limited = materialize_dataset_pipeline(
        _config(tmp_path, source, [_step(target_lufs=-12, max_gain_db=2)]), tmp_path / 'gain-run')
    item = _detail(limited)['rows'][0]
    output, _ = sf.read(item['output_audio_ref']['path'], dtype='float64', always_2d=True)
    assert item['gain_db'] <= 2 and item['target_status'] == 'unachieved'
    assert {'gain_ceiling_limited', 'target_unachieved'} <= _codes(item)
    assert item['after']['integrated_lufs'] == pytest.approx(_lufs(output), abs=1e-7)


def test_silence_short_and_gated_audio_have_no_invented_lufs(tmp_path: Path) -> None:
    _wav(tmp_path / 'silence.wav', np.zeros(2 * RATE, dtype=np.float32))
    _wav(tmp_path / 'short.wav', _tone(seconds=0.2, amplitude=2))
    _wav(tmp_path / 'gated.wav', _tone(amplitude=1e-8))
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': name, 'audio_path': name + '.wav', 'caption': name}
                       for name in ('silence', 'short', 'gated')])
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_step()]), tmp_path / 'run')
    silence, short, gated = _detail(report)['rows']
    for item in (silence, short, gated):
        assert item['before']['integrated_lufs'] is None
        assert item['after']['integrated_lufs'] is None
        assert item['target_status'] == 'unmeasurable'
        output, rate = sf.read(item['output_audio_ref']['path'], dtype='float64', always_2d=True)
        assert rate == RATE and np.isfinite(output).all()
        assert np.max(np.abs(output)) <= 10 ** (-1 / 20)
    assert 'silence' in _codes(silence) and silence['gain_db'] == 0
    assert {'too_short', 'input_overload', 'sample_peak_reduced_without_loudness'} <= _codes(short)
    assert 'loudness_unavailable' in _codes(gated) and gated['gain_db'] == 0


@pytest.mark.parametrize('params', [
    {'target_lufs': float('nan')}, {'target_lufs': '-16'}, {'target_lufs': -61},
    {'peak_limit_dbfs': 1}, {'max_gain_db': -1}, {'max_gain_db': True},
    {'max_rows': 0}, {'max_samples_per_row': 40000001}, {'unknown': 1},
])
def test_bad_parameters_fail_before_io_or_events(tmp_path: Path, params: dict) -> None:
    source = tmp_path / 'missing.csv'
    config = _config(tmp_path, source, [_step(**params)])
    events: list[dict] = []
    with pytest.raises(ConfigError):
        materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    assert not events and not (tmp_path / 'run').exists()
    assert config.dataset.manifest_csv == source


def test_nonfinite_unsupported_channels_and_bounds_are_explicit(tmp_path: Path) -> None:
    signal = _tone()
    signal[20] = np.nan
    signal[30] = np.inf
    _wav(tmp_path / 'bad.wav', signal)
    _wav(tmp_path / 'three.wav', np.column_stack((_tone(), _tone(), _tone())))
    source = tmp_path / 'source.csv'
    for name, message in [('bad.wav', 'non_finite_samples'), ('three.wav', 'unsupported_channels')]:
        _manifest(source, [{'id': name, 'audio_path': name, 'caption': ''}])
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        config = _config(tmp_path, source, [_step()])
        run = tmp_path / (name + '-run')
        with pytest.raises(ConfigError, match=message):
            materialize_dataset_pipeline(config, run)
        assert config.dataset.manifest_csv == source
        assert not list(run.glob('dataset.materialized*.csv'))
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    _wav(tmp_path / 'good.wav', _tone())
    _manifest(source, [{'id': 'x', 'audio_path': 'good.wav', 'caption': '', 'start_sec': '0', 'end_sec': '1'}],
              ['id', 'audio_path', 'caption', 'start_sec', 'end_sec'])
    with pytest.raises(ConfigError, match='bounded_rows_unsupported'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step()]), tmp_path / 'bounds-run')
    assert not (tmp_path / 'bounds-run').exists()


@pytest.mark.parametrize('params, code', [
    ({'max_audio_seconds': 1}, 'duration_limit'),
    ({'max_file_bytes': 44}, 'file_limit'),
    ({'max_total_file_bytes': 44}, 'total_file_limit'),
    ({'max_samples_per_row': 100}, 'sample_limit'),
    ({'max_total_decode_samples': 100}, 'decode_limit'),
])
def test_audio_resource_preflight_rejects_without_truncation(tmp_path: Path, params: dict, code: str) -> None:
    _wav(tmp_path / 'audio.wav', _tone())
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': ''}])
    with pytest.raises(ConfigError, match=code):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step(**params)]), tmp_path / 'run')
    assert not (tmp_path / 'run').exists()


def test_repeated_runs_and_cancellation_preserve_prior_results(tmp_path: Path) -> None:
    _wav(tmp_path / 'audio.wav', _tone())
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': 'x'}])
    source_digest = hashlib.sha256((tmp_path / 'audio.wav').read_bytes()).hexdigest()
    run = tmp_path / 'run'
    first = materialize_dataset_pipeline(_config(tmp_path, source, [_step()]), run)
    item = _detail(first)['rows'][0]
    paths = [Path(first['output_manifest']), Path(first['report_path']),
             Path(first['loudness_transforms'][0]['report_path']), Path(item['output_audio_ref']['path'])]
    saved = {path: path.read_bytes() for path in paths}
    second = materialize_dataset_pipeline(_config(tmp_path, source, [_step()]), run)
    assert Path(second['output_manifest']) != paths[0]
    assert _detail(second)['rows'][0]['output_audio_ref']['path'] != item['output_audio_ref']['path']
    assert all(path.read_bytes() == data for path, data in saved.items())

    completed_path: list[Path] = []
    def cancel_completion(event: dict) -> None:
        if event['event'] == 'plan_completed':
            completed_path.append(Path(event['output_manifest']))
            assert completed_path[-1].is_file()
            raise RuntimeError('cancelled')
    cancelled = _config(tmp_path, source, [_step()])
    with pytest.raises(RuntimeError, match='cancelled'):
        materialize_dataset_pipeline(cancelled, run, progress_callback=cancel_completion)
    assert completed_path and not completed_path[0].exists()
    assert cancelled.dataset.manifest_csv == source
    assert all(path.read_bytes() == data for path, data in saved.items())

    def cancel_row(event: dict) -> None:
        if event['event'] == 'audio_row_completed':
            raise RuntimeError('row cancelled')
    before = set(run.glob('dataset.materialized*.csv'))
    with pytest.raises(RuntimeError, match='row cancelled'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step()]), run, progress_callback=cancel_row)
    assert set(run.glob('dataset.materialized*.csv')) == before
    assert hashlib.sha256((tmp_path / 'audio.wav').read_bytes()).hexdigest() == source_digest


def test_partial_manifest_write_is_not_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.data import pipeline

    _wav(tmp_path / 'audio.wav', _tone())
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': ''}])
    def fail(handle: object, rows: list, *, fieldnames: list | None = None) -> None:
        handle.write('audio_path\n')
        raise OSError('simulated partial write')
    monkeypatch.setattr(pipeline, '_write_manifest_to_handle', fail)
    config = _config(tmp_path, source, [_step()])
    with pytest.raises(OSError, match='partial write'):
        materialize_dataset_pipeline(config, tmp_path / 'run')
    assert config.dataset.manifest_csv == source
    assert not list((tmp_path / 'run').glob('dataset.materialized*.csv'))
    assert not list((tmp_path / 'run').glob('.dataset-pending-*.tmp'))


def test_typed_plan_schema_and_real_validator_after_transform(tmp_path: Path) -> None:
    _wav(tmp_path / 'audio.wav', _tone())
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': 'music'}])
    plan = DatasetOperationPlan.from_legacy([
        _step(target_lufs=-18),
        {'type': 'dataset_validator', 'params': {'target_backend': 'diffrhythm2', 'check_files': True, 'fail_on_error': False}},
    ])
    wire = plan.to_dict()
    assert wire['operations'][0]['effect'] == 'audio_transform'
    assert DatasetOperationPlan.from_dict(wire).to_dict() == wire
    invalid = plan.to_dict()
    invalid['operations'][0]['version'] = 2
    with pytest.raises(ConfigError, match='Unsupported version'):
        DatasetOperationPlan.from_dict(invalid)
    config = _config(tmp_path, source, plan.as_preprocess_steps())
    report = materialize_dataset_pipeline(config, tmp_path / 'run')
    assert 'compatible' in report['validations'][0]
    validation_input = report['validation_inputs'][0]
    assert validation_input['current_rows_snapshot'] is True
    checked = _rows(Path(validation_input['manifest']))
    final = _rows(Path(report['output_manifest']))
    assert checked[0]['audio_path'] == final[0]['audio_path']
    assert Path(checked[0]['audio_path']).is_file()
    assert json.loads(Path(validation_input['report']).read_text(encoding='utf-8'))['compatible'] == report['validations'][0]['compatible']


def test_two_loudness_operations_execute_in_order(tmp_path: Path) -> None:
    _wav(tmp_path / 'audio.wav', _tone())
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': ''}])
    report = materialize_dataset_pipeline(
        _config(tmp_path, source, [_step(target_lufs=-22), _step(target_lufs=-18)]), tmp_path / 'run')
    first, second = _detail(report, 0)['rows'][0], _detail(report, 1)['rows'][0]
    assert second['input_audio_ref']['path'] == first['output_audio_ref']['path']
    assert second['output_audio_ref']['path'] != first['output_audio_ref']['path']
    output, _ = sf.read(second['output_audio_ref']['path'], dtype='float64', always_2d=True)
    assert _lufs(output) == pytest.approx(-18, abs=0.1)
    assert [item['execution_mode'] for item in report['operation_lineage']['operations']] == ['audio_transform', 'audio_transform']


def test_real_resample_loudness_trim_order_when_torchaudio_is_available(tmp_path: Path) -> None:
    try:
        importlib.import_module('torch')
        importlib.import_module('torchaudio')
    except (ImportError, OSError) as exc:
        pytest.skip(f'existing torch/torchaudio runtime unavailable: {exc}')
    _wav(tmp_path / 'audio.wav', _tone())
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': ''}])
    steps = [
        {'type': 'audio_resample', 'params': {'sample_rate': RATE, 'channels': 'stereo'}},
        _step(target_lufs=-18),
        {'type': 'silence_trim', 'params': {'threshold_db': -80, 'padding_ms': 0}},
    ]
    report = materialize_dataset_pipeline(_config(tmp_path, source, steps), tmp_path / 'run')
    assert [item['execution_mode'] for item in report['operation_lineage']['operations']] == [
        'fused_audio_group', 'audio_transform', 'fused_audio_group']
    measured = _detail(report)['rows'][0]
    intermediate, rate = sf.read(measured['output_audio_ref']['path'], dtype='float64', always_2d=True)
    assert rate == RATE and intermediate.shape[1] == 2
    assert _lufs(intermediate) == pytest.approx(-18, abs=0.1)
    final, rate = sf.read(_rows(Path(report['output_manifest']))[0]['audio_path'], dtype='float64', always_2d=True)
    assert rate == RATE and final.shape[1] == 2 and len(final) > 0


def test_planning_rows_cannot_feed_loudness(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': ''}])
    plan = DatasetOperationPlan.from_legacy([
        {'type': 'batch_segment_planner', 'params': {'window_sec': 3, 'hop_sec': 3, 'min_region_sec': 3, 'output_mode': 'planning_rows'}},
        _step(),
    ])
    with pytest.raises(ConfigError, match='Audio transforms do not honor planned region bounds'):
        execute_dataset_operation_plan(_config(tmp_path, source, []), tmp_path / 'run', plan, planning_only=True)
    assert not (tmp_path / 'run').exists()


def test_dependencies_are_lazy_and_missing_pyloudnorm_is_actionable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': ''}])
    real_import = builtins.__import__
    def blocked(name: str, *args: object, **kwargs: object) -> object:
        if name == 'pyloudnorm':
            raise ModuleNotFoundError('missing pyloudnorm', name='pyloudnorm')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', blocked)
    plan = DatasetOperationPlan.from_legacy([_step()])
    with pytest.raises(ConfigError, match='pyloudnorm'):
        execute_dataset_operation_plan(_config(tmp_path, source, []), tmp_path / 'run', plan)
    assert not (tmp_path / 'run').exists()


def test_visible_current_node_compiles_and_executes_real_audio(project_root: Path, tmp_path: Path) -> None:
    from arrietty.graph_catalog_data import data_node_definitions
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_shared import GRAPH_VERSION, ROLE_DATASET_RECIPE_TRANSFORM
    from arrietty.graph_templates import _template_graph

    _wav(tmp_path / 'audio.wav', _tone())
    source = tmp_path / 'source.csv'
    _manifest(source, [{'id': 'x', 'audio_path': 'audio.wav', 'caption': 'music'}])
    definition = data_node_definitions({'dataset_manifest': ''})['loudness_transform']
    assert GRAPH_VERSION == 8 and definition['role'] == ROLE_DATASET_RECIPE_TRANSFORM
    assert not definition.get('ui_hidden', False)
    assert {'target_lufs', 'peak_limit_dbfs', 'max_gain_db'} <= {field['key'] for field in definition['fields']}
    graph = _template_graph(project_root, 'diffrhythm2')
    next(node for node in graph['nodes'] if node['id'] == 'dataset-source')['params']['manifest_csv'] = str(source)
    next(node for node in graph['nodes'] if node['id'] == 'dataset-validator')['params']['fail_on_error'] = False
    nodes = {node['id']: node for node in graph['nodes']}
    edge = next(item for item in graph['edges'] if nodes[item['target']]['type'] == 'clip_window'
                and item['target_port'] == 'dataset_recipe')
    graph['edges'].remove(edge)
    graph['nodes'].append({'id': 'n05', 'type': 'loudness_transform', 'position': {'x': 0, 'y': 0},
                           'params': {'target_lufs': -18, 'peak_limit_dbfs': -1}})
    graph['edges'].extend([
        {'source': edge['source'], 'source_port': edge['source_port'], 'target': 'n05', 'target_port': 'dataset_recipe'},
        {'source': 'n05', 'source_port': 'dataset_recipe', 'target': edge['target'], 'target_port': edge['target_port']},
    ])
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert any(step['type'] == 'loudness_transform' for step in compiled.config.dataset.preprocess_steps)
    report = materialize_dataset_pipeline(compiled.config, tmp_path / 'run')
    item = _detail(report)['rows'][0]
    output, rate = sf.read(_rows(Path(report['output_manifest']))[0]['audio_path'], dtype='float64', always_2d=True)
    assert rate == RATE and _lufs(output) == pytest.approx(-18, abs=0.1)
    assert item['after']['integrated_lufs'] == pytest.approx(_lufs(output), abs=1e-7)
