from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from arrietty.artifact_contracts import DatasetRef
from arrietty.config import ConfigError, RunConfig
from arrietty.data.dataset_validation import validate_canonical_dataset
from arrietty.data.operation_executor import DatasetOperationPlan, plan_from_preprocess_steps
from arrietty.data.pipeline import materialize_dataset_pipeline


def _config(tmp_path: Path, manifest: Path, steps: list[dict]) -> RunConfig:
    return RunConfig.from_dict({
        'project_name': 'operation-test',
        'output_dir': str(tmp_path / 'output'),
        'dataset': {'manifest_csv': str(manifest), 'preprocess_steps': steps},
        'trainer': {
            'backend': 'diffrhythm2',
            'checkpoints_dir': str(tmp_path / 'checkpoints'),
            'vendor_repo': str(tmp_path / 'vendor'),
            'model_variant': 'diffrhythm2',
        },
        'diffrhythm2': {'allow_experimental_logmel_targets': True},
    })


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def test_typed_and_legacy_plan_roundtrip_execute_reproducibly(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    source.write_text(
        'id,audio_path,caption,split\nkeep,ambient_keep.wav,,train\ndrop,drum_drop.wav,,train\n',
        encoding='utf-8',
    )
    original = source.read_bytes()
    legacy = [
        {'type': 'dataset_filter', 'params': {'include_pattern': '*ambient*', 'min_examples': 1}, 'label': 'Keep ambient'},
        {'type': 'captioner', 'params': {'provider': 'filename', 'prompt_preset': 'demo'}},
    ]
    plan = DatasetOperationPlan.from_legacy(legacy)
    assert plan.to_legacy_steps() == legacy
    assert DatasetOperationPlan.from_dict(plan.to_dict()).to_dict() == plan.to_dict()
    assert plan_from_preprocess_steps(plan.as_preprocess_steps()).to_legacy_steps() == legacy
    assert plan.to_dict()['topology'] == 'LINEAR'
    assert all(item['input_contract']['version'] == 1 for item in plan.to_dict()['operations'])
    assert all(item['output_contract']['kind'] == 'dataset_manifest' for item in plan.to_dict()['operations'])

    first_config = _config(tmp_path, source, plan.as_preprocess_steps())
    second_config = _config(tmp_path, source, plan.as_preprocess_steps())
    events: list[dict] = []
    first = materialize_dataset_pipeline(first_config, tmp_path / 'run-a', progress_callback=events.append)
    second = materialize_dataset_pipeline(second_config, tmp_path / 'run-b')

    assert first['steps'] == legacy
    assert first['operation_plan'] == second['operation_plan'] == plan.to_dict()
    assert first['execution_order'] == [item['operation_id'] for item in plan.to_dict()['operations']]
    assert first['operation_lineage']['output_lineage_id'] == second['operation_lineage']['output_lineage_id']
    assert first['operation_lineage']['operations'] == second['operation_lineage']['operations']
    assert _rows(first_config.dataset.manifest_csv) == _rows(second_config.dataset.manifest_csv)
    row = _rows(first_config.dataset.manifest_csv)[0]
    assert row['id'] == 'keep' and row['caption'] == 'demo, ambient keep'
    assert Path(row['audio_path']) == (tmp_path / 'ambient_keep.wav').resolve()
    assert first['filter_previews'][0]['step'] == 1
    assert first['filter_previews'][0]['removed_examples'] == 1
    assert events == first['operation_progress']
    completed = [event for event in events if event['event'] == 'operation_completed']
    assert [event['completed_operations'] for event in completed] == [1, 2]
    assert [(event['input_examples'], event['output_examples']) for event in completed] == [(2, 1), (1, 1)]
    assert events[0]['event'] == 'plan_started' and events[-1]['event'] == 'plan_completed'
    ref = DatasetRef.from_dict(first['materialized_manifest_ref'])
    assert ref.validate().status == 'valid'
    assert ref.digest == hashlib.sha256(first_config.dataset.manifest_csv.read_bytes()).hexdigest()
    assert ref.provenance.extra['digest_scope'].startswith('Manifest CSV bytes only')
    assert first['input_manifest_ref']['digest'] == hashlib.sha256(original).hexdigest()
    assert json.loads(Path(first['report_path']).read_text(encoding='utf-8')) == first
    assert source.read_bytes() == original


def test_validator_after_filter_and_captioner_reads_current_rows(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    source.write_text(
        'id,audio_path,caption,duration_sec,split\nkeep,keep.wav,,4,train\ndrop,drop.wav,,42,train\n',
        encoding='utf-8',
    )
    (tmp_path / 'keep.wav').write_bytes(b'keep audio')
    (tmp_path / 'drop.wav').write_bytes(b'drop audio')
    original = source.read_bytes()
    assert not validate_canonical_dataset(source, target_backend='musicgen')['compatible']
    steps = [
        {'type': 'dataset_filter', 'params': {'match_column': 'id', 'match_mode': 'exact', 'include_pattern': 'keep'}},
        {'type': 'captioner', 'params': {'provider': 'filename'}},
        {'type': 'dataset_validator', 'params': {
            'target_backend': 'musicgen', 'check_files': True, 'fail_on_error': False, 'validation_only': True,
        }},
    ]
    config = _config(tmp_path, source, steps)
    report = materialize_dataset_pipeline(config, tmp_path / 'run')
    validation = report['validations'][0]
    musicgen = next(item for item in validation['backends'] if item['backend'] == 'musicgen')
    assert musicgen['compatible']
    assert report['validation_only'] is True
    validation_input = report['validation_inputs'][0]
    assert validation_input['current_rows_snapshot'] is True
    snapshot_rows = _rows(Path(validation_input['manifest']))
    assert len(snapshot_rows) == 1 and snapshot_rows[0]['caption'] == 'keep'
    assert Path(snapshot_rows[0]['audio_path']) == (tmp_path / 'keep.wav').resolve()
    assert source.read_bytes() == original
    assert (tmp_path / 'keep.wav').read_bytes() == b'keep audio'
    assert config.dataset.manifest_csv == Path(report['output_manifest'])


def test_audio_groups_follow_declared_order_and_keep_sources_and_inactive_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.data import pipeline

    run_dir = tmp_path / 'run'
    audio_root = run_dir / 'preprocessed_audio'
    audio_root.mkdir(parents=True)
    first_source = tmp_path / 'input.wav'
    first_source.write_bytes(b'first source')
    second_source = audio_root / '000000-input.wav'
    second_source.write_bytes(b'second source and existing evidence')
    source = tmp_path / 'source.csv'
    source.write_text(
        'id,audio_path,caption\nkeep,input.wav,\ndrop,run/preprocessed_audio/000000-input.wav,\n',
        encoding='utf-8',
    )
    calls: list[tuple[Path, Path, list[str]]] = []

    def process(audio_source: Path, destination: Path, steps: list[dict]) -> float:
        kinds = [step['type'] for step in steps]
        calls.append((audio_source, destination, kinds))
        destination.write_bytes(audio_source.read_bytes() + b'|' + '+'.join(kinds).encode('utf-8'))
        return 2.0

    monkeypatch.setattr(pipeline, '_process_audio', process)
    steps = [
        {'type': 'audio_resample', 'params': {'sample_rate': 44100, 'channels': 'mono'}},
        {'type': 'silence_trim', 'params': {}},
        {'type': 'dataset_filter', 'params': {'match_column': 'id', 'match_mode': 'exact', 'include_pattern': 'keep'}},
        {'type': 'captioner', 'params': {'provider': 'filename'}},
        {'type': 'audio_resample', 'params': {'sample_rate': 22050, 'channels': 'mono'}},
        {'type': 'preprocess_materialize', 'params': {'manifest_name': 'prepared.csv', 'audio_subdir': 'preprocessed_audio'}},
    ]
    config = _config(tmp_path, source, steps)
    events: list[dict] = []
    report = materialize_dataset_pipeline(config, run_dir, progress_callback=events.append)
    assert [item[2] for item in calls] == [
        ['audio_resample', 'silence_trim'], ['audio_resample', 'silence_trim'], ['audio_resample'],
    ]
    assert calls[0][1] != second_source
    assert calls[2][0] == calls[0][1].resolve()
    assert first_source.read_bytes() == b'first source'
    assert second_source.read_bytes() == b'second source and existing evidence'
    assert calls[1][1].is_file()
    assert calls[1][1].read_bytes().startswith(b'second source and existing evidence')
    row = _rows(config.dataset.manifest_csv)[0]
    assert row['caption'] == re.sub(r'[_-]+', ' ', calls[0][1].stem).strip()
    assert Path(row['audio_path']) == calls[2][1].resolve()
    assert report['audio_outputs_written'] == 3
    assert report['audio_materialized'] == 1
    assert report['audio_lineage'][2]['original_source'] == str(first_source.resolve())
    assert [event['completed_rows'] for event in events if event['event'] == 'audio_row_completed'] == [1, 2, 1]
    assert [entry['type'] for entry in report['operation_lineage']['operations']] == [step['type'] for step in steps]
    assert config.dataset.manifest_csv.name == 'prepared.csv'


def test_yue2_cached_feature_guard_checks_rows_at_audio_position(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.data import pipeline

    source = tmp_path / 'source.csv'
    config = _config(tmp_path, source, [{'type': 'audio_resample', 'params': {}}])
    config.trainer.backend = 'yue2'
    feature_column = str(getattr(config.yue2, 'semantic_tokens_column', 'semantic_tokens_path'))
    source.write_text(f'id,audio_path,{feature_column}\ncached,clip.wav,features.bin\n', encoding='utf-8')
    (tmp_path / 'clip.wav').write_bytes(b'original')
    calls: list[Path] = []

    def process(audio_source: Path, destination: Path, steps: list[dict]) -> float:
        calls.append(destination)
        destination.write_bytes(audio_source.read_bytes())
        return 1.0

    monkeypatch.setattr(pipeline, '_process_audio', process)
    with pytest.raises(ConfigError, match='cached semantic tokens or latents'):
        materialize_dataset_pipeline(config, tmp_path / 'run')
    assert not calls and not (tmp_path / 'run').exists()
    assert (tmp_path / 'clip.wav').read_bytes() == b'original'


@pytest.mark.parametrize('payload, message', [
    ({'schema_version': 2, 'topology': 'LINEAR', 'operations': []}, 'schema_version'),
    ({'schema_version': 1, 'topology': 'DAG', 'operations': [], 'edges': []}, 'LINEAR'),
    ({'schema_version': 1, 'topology': 'LINEAR', 'operations': [], 'edges': []}, 'without edges'),
    ({'schema_version': 1, 'topology': 'LINEAR', 'operations': [{'type': 'unknown', 'version': 1, 'params': {}}]}, 'Unsupported dataset operation'),
    ({'schema_version': 1, 'topology': 'LINEAR', 'operations': [{'type': 'captioner', 'version': 2, 'params': {}}]}, 'Unsupported version'),
    ({'schema_version': 1, 'topology': 'LINEAR', 'operations': [{'type': 'captioner', 'version': 1, 'params': {}, 'depends_on': ['other']}]}, 'cannot declare ports or dependencies'),
])
def test_invalid_plan_rejected_before_side_effects(tmp_path: Path, payload: dict, message: str) -> None:
    source = tmp_path / 'source.csv'
    source.write_text('id,audio_path\nkeep,clip.wav\n', encoding='utf-8')
    original = source.read_bytes()
    evidence = tmp_path / 'evidence.txt'
    evidence.write_bytes(b'keep evidence')
    config = _config(tmp_path, source, [{'type': 'dataset_operation_plan', 'params': payload}])
    events: list[dict] = []
    with pytest.raises(ConfigError, match=message):
        materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    assert not (tmp_path / 'run').exists()
    assert not events
    assert config.dataset.manifest_csv == source
    assert source.read_bytes() == original and evidence.read_bytes() == b'keep evidence'


def test_existing_manifest_and_report_are_not_overwritten(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    source.write_text('id,audio_path,caption\nkeep,clip.wav,old\n', encoding='utf-8')
    run = tmp_path / 'run'
    run.mkdir()
    old_manifest = run / 'dataset.materialized.csv'
    old_report = run / 'dataset.pipeline.json'
    old_manifest.write_bytes(b'old manifest evidence')
    old_report.write_bytes(b'old report evidence')
    config = _config(tmp_path, source, [{'type': 'captioner', 'params': {'provider': 'existing'}}])
    report = materialize_dataset_pipeline(config, run)
    assert old_manifest.read_bytes() == b'old manifest evidence'
    assert old_report.read_bytes() == b'old report evidence'
    assert Path(report['output_manifest']) != old_manifest
    assert Path(report['report_path']) != old_report


def _edge(source: str, source_port: str, target: str, target_port: str) -> dict[str, str]:
    return {'source': source, 'source_port': source_port, 'target': target, 'target_port': target_port}


def test_recipe_topology_uses_data_ports_and_explains_unsupported_shapes() -> None:
    from arrietty.graph_catalog_data import data_node_definitions
    from arrietty.graph_compile_trainers import _dataset_preprocess_steps

    definitions = data_node_definitions({'dataset_manifest': ''})
    definitions['review'] = {
        'title': 'Review', 'role': 'quality_observer',
        'inputs': [{'key': 'dataset_source', 'kind': 'dataset_source'}],
        'outputs': [{'key': 'signal', 'kind': 'quality_signal'}],
    }
    definitions['dataset_filter'] = {
        **definitions['dataset_filter'],
        'inputs': [*definitions['dataset_filter']['inputs'], {'key': 'signal', 'kind': 'quality_signal'}],
    }
    nodes = {
        'src': {'id': 'src', 'type': 'dataset_source', 'params': {}},
        'filter': {'id': 'filter', 'type': 'dataset_filter', 'params': {}},
        'policy': {'id': 'policy', 'type': 'caption_policy', 'params': {}},
        'resample': {'id': 'resample', 'type': 'audio_resample', 'params': {}},
        'clip': {'id': 'clip', 'type': 'clip_window', 'params': {}},
        'review': {'id': 'review', 'type': 'review', 'params': {}},
    }
    edges = [
        _edge('src', 'dataset_source', 'filter', 'dataset_source'),
        _edge('filter', 'dataset_source', 'policy', 'dataset_source'),
        _edge('policy', 'dataset_recipe', 'resample', 'dataset_recipe'),
        _edge('resample', 'dataset_recipe', 'clip', 'dataset_recipe'),
        _edge('src', 'dataset_source', 'review', 'dataset_source'),
        _edge('review', 'signal', 'filter', 'signal'),
    ]

    def extract(index: dict, connected: list[dict]) -> list[dict]:
        return _dataset_preprocess_steps(
            'clip', node_index=index, definitions=definitions, edges=connected, backend='diffrhythm2',
        )

    assert [step['type'] for step in extract(nodes, edges)] == ['dataset_filter', 'audio_resample']
    branch_nodes = {**nodes, 'side': {'id': 'side', 'type': 'captioner', 'params': {}}}
    with pytest.raises(ConfigError, match='Dataset recipe branch') as branch:
        extract(branch_nodes, edges + [_edge('src', 'dataset_source', 'side', 'dataset_source')])
    assert 'src:dataset_source' in str(branch.value) and 'side:dataset_source' in str(branch.value)

    merge_nodes = {**nodes, 'src2': {'id': 'src2', 'type': 'dataset_source', 'params': {}}}
    with pytest.raises(ConfigError, match='Dataset recipe merge') as merge:
        extract(merge_nodes, edges + [_edge('src2', 'dataset_source', 'filter', 'dataset_source')])
    assert 'filter:dataset_source' in str(merge.value) and 'src2:dataset_source' in str(merge.value)

    cycle_nodes = {**nodes, 'filter2': {'id': 'filter2', 'type': 'dataset_filter', 'params': {}}}
    cycle_edges = [edge for edge in edges if not (edge['source'] == 'src' and edge['target'] == 'filter')]
    cycle_edges.extend([
        _edge('filter', 'dataset_source', 'filter2', 'dataset_source'),
        _edge('filter2', 'dataset_source', 'filter', 'dataset_source'),
    ])
    with pytest.raises(ConfigError, match='Dataset recipe cycle') as cycle:
        extract(cycle_nodes, cycle_edges)
    assert 'filter:dataset_source' in str(cycle.value) and 'filter2:dataset_source' in str(cycle.value)


def test_compiler_rejects_dataset_branch_without_writes(project_root: Path, tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, 'diffrhythm2')
    graph['nodes'].append({'id': 'side-filter', 'type': 'dataset_filter', 'params': {}, 'position': {'x': 0, 'y': 0}})
    graph['edges'].append(_edge('dataset-source', 'dataset_source', 'side-filter', 'dataset_source'))
    evidence = tmp_path / 'evidence.txt'
    evidence.write_bytes(b'unchanged')
    with pytest.raises(ConfigError, match='Dataset recipe branch') as error:
        compile_graph_spec(graph, project_root=project_root)
    assert 'dataset-source:dataset_source' in str(error.value)
    assert 'side-filter:dataset_source' in str(error.value)
    assert evidence.read_bytes() == b'unchanged'
    assert not (tmp_path / 'run').exists()


def test_checkpoint_evaluator_binding_remains_input_bound_and_sorted() -> None:
    from arrietty.graph_compile_trainers import _checkpoint_evaluator_bindings
    from arrietty.graph_shared import ROLE_CHECKPOINT_COLLECTION, ROLE_OUTPUT_POLICY, ROLE_SAMPLE_PLAN

    definitions = {
        'output': {'title': 'Output', 'role': ROLE_OUTPUT_POLICY},
        'stack': {'title': 'Stack', 'role': ROLE_CHECKPOINT_COLLECTION},
        'plan': {'title': 'Plan', 'role': ROLE_SAMPLE_PLAN},
        'evaluation_matrix': {'title': 'Evaluator', 'role': 'evaluation'},
    }
    nodes = {
        node_id: {'id': node_id, 'type': node_type, 'params': {}}
        for node_id, node_type in [
            ('selected', 'output'), ('other-output', 'output'), ('stack', 'stack'), ('other-stack', 'stack'),
            ('plan-a', 'plan'), ('plan-b', 'plan'), ('eval-b', 'evaluation_matrix'),
            ('eval-a', 'evaluation_matrix'), ('eval-other', 'evaluation_matrix'), ('eval-incomplete', 'evaluation_matrix'),
        ]
    }
    edges = [
        _edge('selected', 'artifacts', 'stack', 'artifacts'),
        _edge('other-output', 'artifacts', 'other-stack', 'artifacts'),
        _edge('stack', 'checkpoints', 'eval-a', 'checkpoints'),
        _edge('plan-a', 'plan', 'eval-a', 'plan'),
        _edge('stack', 'checkpoints', 'eval-b', 'checkpoints'),
        _edge('plan-b', 'plan', 'eval-b', 'plan'),
        _edge('other-stack', 'checkpoints', 'eval-other', 'checkpoints'),
        _edge('plan-a', 'plan', 'eval-other', 'plan'),
        _edge('stack', 'checkpoints', 'eval-incomplete', 'checkpoints'),
    ]
    bindings = _checkpoint_evaluator_bindings(
        selected_output_node=nodes['selected'], node_index=nodes, definitions=definitions, edges=edges,
    )
    assert [(evaluator['id'], plan['id']) for evaluator, plan in bindings] == [
        ('eval-a', 'plan-a'), ('eval-b', 'plan-b'),
    ]
