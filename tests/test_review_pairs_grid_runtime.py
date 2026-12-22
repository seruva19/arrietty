"""Exercise saved-checkpoint review wiring only; no neural or weight attestation."""
from __future__ import annotations

import json
import random
import wave
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from arrietty.config import RunConfig
from arrietty.training import artifact_index, runtime_execute
from arrietty.training.checkpoint_evaluation import evaluate_saved_checkpoints
from arrietty.training.run_store import RunStore
from arrietty.training.runtime_state import ManagedRun, RunRecord


@pytest.fixture
def review_app_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import arrietty.api as api
    import arrietty.contracts as contracts

    web = tmp_path / 'web'
    web.mkdir()
    (web / 'index.html').write_text('<div id="root"></div>', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))
    monkeypatch.setattr(
        api,
        'get_trainer_manager',
        lambda root: SimpleNamespace(get_run=RunStore(root).get),
    )
    return lambda: api.create_app(tmp_path, trusted_test_client=True)


def _suite() -> dict:
    return {
        'version': 1,
        'suite_id': 'review-grid',
        'cases': [
            {'id': 'a', 'style_prompt': 'warm strings', 'seeds': [7, 8]},
            {'id': 'b', 'style_prompt': 'bright piano', 'seeds': [7, 8]},
        ],
    }


def _config(root: Path) -> RunConfig:
    manifest = root / 'training.csv'
    manifest.write_text(
        'audio_path,caption,lyrics' + chr(10) + 'source.wav,unused caption,unused lyrics' + chr(10),
        encoding='utf-8',
    )
    return RunConfig.from_dict(
        {
            'project_name': 'review-grid',
            'output_dir': str(root / 'output'),
            'run_mode': 'train',
            'dataset': {'manifest_csv': str(manifest), 'max_duration': 10},
            'trainer': {
                'backend': 'musicgen',
                'model_variant': 'musicgen-small',
                'checkpoints_dir': str(root / 'models'),
                'device': 'cpu',
                'asset_offline_mode': True,
                'sample_every_n_epochs': 1,
                'capture_system_stats': False,
            },
            'eval': {
                'adapter_path': None,
                'prompt_suite': _suite(),
                'prompt_suite_base_dir': str(root),
                'compare_base': False,
                'compare_base_once': True,
                'evaluate_saved_checkpoints': True,
                'seeds_per_prompt': 9,
                'output_policy': 'run_relative',
                'audio_output': 'inference',
            },
            'quality': {'audio_fail_run': False, 'adapter_fail_run': False},
        },
        base_dir=root,
    )


def _managed(config: RunConfig, run_id: str) -> ManagedRun:
    root = (config.output_dir / run_id).resolve()
    root.mkdir(parents=True)
    return ManagedRun(
        record=RunRecord(
            run_id=run_id,
            project_name=config.project_name,
            model_variant=config.trainer.model_variant,
            config_path=root / 'config.yaml',
            output_dir=root,
            sample_dir=root / 'samples',
            dataset_json=root / 'dataset.json',
            tensor_dir=root / 'tensors',
            workflow_name='Mix:rock',
            backend=config.trainer.backend,
            run_mode=config.run_mode,
            status='running',
        ),
        capture_system_stats=False,
    )


def _wav(path: Path, marker: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(bytes((marker & 255, 0)) * 64)


def _synthetic_scalar(seen: list[dict]):
    def render(managed, config, *, run_dir=None):
        import torch

        assert str(config.trainer.device).lower() == 'cpu'
        assert run_dir is not None
        adapter_path = config.eval.adapter_path
        assert adapter_path is not None
        call_number = len(seen) + 1
        seen.append(
            {
                'prompt_id': config.eval.prompt_id,
                'seed': config.eval.seed,
                'style_prompt': config.eval.style_prompt,
                'checkpoint_path': Path(adapter_path).resolve(),
                'run_dir': Path(run_dir).resolve(),
                'rng': (
                    random.random(),
                    float(np.random.random()),
                    float(torch.rand(1, device='cpu').item()),
                ),
            }
        )
        _wav(config.eval.audio_output / 'nested' / 'vendor-owned-name.wav', call_number)
        _wav(Path(run_dir) / 'intermediate.wav', 128 + call_number)

    return render


def _numpy_equal(left, right) -> bool:
    return left[0] == right[0] and np.array_equal(left[1], right[1]) and left[2:] == right[2:]


def _evaluation(item: dict) -> dict:
    artifact_ref = item.get('artifact_ref')
    assert isinstance(artifact_ref, dict)
    evaluation = artifact_ref.get('evaluation')
    assert isinstance(evaluation, dict)
    return evaluation


def _sample_ref(item: dict, run_id: str) -> dict[str, str]:
    return {'run_id': run_id, 'artifact_id': item['artifact_id']}


def test_saved_checkpoint_grid_artifacts_resolve_as_real_paired_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    review_app_factory,
) -> None:
    """Run the real E17/journal/index/API path with only scalar audio made synthetic."""
    torch = pytest.importorskip('torch')
    if torch.cuda.is_initialized():
        pytest.skip('CPU integration test requires an uninitialized CUDA runtime')

    config = _config(tmp_path)
    managed = _managed(config, 'paired-grid')
    checkpoints = []
    for parent, step in (('left', 10), ('right', 20)):
        checkpoint = managed.record.output_dir / 'checkpoints' / parent / f'step-{step:06d}'
        checkpoint.mkdir(parents=True)
        (checkpoint / 'adapter_config.json').write_text('{"peft_type":"LORA"}', encoding='utf-8')
        (checkpoint / 'adapter_model.bin').write_bytes(b'fixture bytes; no model is loaded')
        checkpoints.append(checkpoint.resolve())

    config_before = deepcopy(config.to_dict())
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    seen: list[dict] = []
    # Keep runtime_execute._execute_generate and the E17 grid route real.
    monkeypatch.setattr(runtime_execute, '_execute_single_generate_impl', _synthetic_scalar(seen))

    assert evaluate_saved_checkpoints(managed, config, runtime_execute._execute_generate)
    expected_axes = {('a', 7), ('a', 8), ('b', 7), ('b', 8)}
    assert len(seen) == 8
    assert Counter((item['prompt_id'], item['seed']) for item in seen) == Counter(
        {axis: 2 for axis in expected_axes}
    )
    assert Counter(item['checkpoint_path'] for item in seen) == Counter({path: 4 for path in checkpoints})
    assert len({item['run_dir'] for item in seen}) == 8
    assert all(item['style_prompt'] in {'warm strings', 'bright piano'} for item in seen)
    assert config.to_dict() == config_before
    assert random.getstate() == python_before
    assert _numpy_equal(np.random.get_state(), numpy_before)
    assert torch.equal(torch.get_rng_state(), torch_before)
    assert not torch.cuda.is_initialized()

    output_root = managed.record.output_dir.resolve()
    journal_path = output_root / 'eval.outputs.json'
    assert journal_path.is_file()
    journal = json.loads(journal_path.read_text(encoding='utf-8'))
    assert journal['kind'] == 'standalone_evaluation_outputs'
    assert journal['version'] == 1
    assert len(journal['attempts']) == 8
    assert len(journal['outputs']) == 8
    assert journal['grid_executions']
    assert all(row['status'] == 'generated' for row in journal['attempts'])
    assert all(row['status'] == 'generated' for row in journal['outputs'])

    # Build the index from the real run directory; do not synthesize index or grid lineage.
    index = artifact_index.write_artifact_index(output_root)
    samples = [item for item in index['artifacts'] if item.get('kind') == 'sample']
    assert len(samples) == 8
    assert all(item['name'] == 'vendor-owned-name.wav' for item in samples)
    journal_by_id = {row['artifact_id']: row for row in journal['outputs']}
    assert len(journal_by_id) == len(journal['outputs'])
    assert {item['artifact_id'] for item in samples} == set(journal_by_id)

    groups: dict[tuple[str, int], list[dict]] = {}
    by_axes_checkpoint: dict[tuple[str, int, str], dict] = {}
    checkpoint_set = set(checkpoints)
    for item in samples:
        evaluation = _evaluation(item)
        journal_row = journal_by_id[item['artifact_id']]
        grid = journal_row['lineage']['grid']
        assert journal_row['relative_path'] == item['relative_path']
        assert evaluation['status'] == 'generated'
        assert evaluation['variant'] == 'adapter'
        assert type(evaluation['seed']) is int
        assert evaluation['prompt_id'] == grid['prompt_id']
        assert evaluation['seed'] == grid['seed']
        assert evaluation['checkpoint_identity'] == grid['checkpoint_identity']
        assert evaluation['checkpoint_path'] == grid['checkpoint_path']
        assert Path(evaluation['checkpoint_path']).resolve() in checkpoint_set
        key = (evaluation['prompt_id'], evaluation['seed'])
        groups.setdefault(key, []).append(item)
        identity_key = (*key, evaluation['checkpoint_identity'])
        assert identity_key not in by_axes_checkpoint
        by_axes_checkpoint[identity_key] = item

    assert set(groups) == expected_axes
    assert all(len(items) == 2 for items in groups.values())
    assert all(
        len({_evaluation(item)['checkpoint_identity'] for item in items}) == 2
        for items in groups.values()
    )

    # These references are actual indexed adapter outputs with a common prompt and seed,
    # but distinct checkpoint identities.
    pair_items = sorted(
        groups[('a', 7)],
        key=lambda item: _evaluation(item)['checkpoint_identity'],
    )
    pair_grids = [journal_by_id[item['artifact_id']]['lineage']['grid'] for item in pair_items]
    assert pair_grids[0]['checkpoint_identity'] != pair_grids[1]['checkpoint_identity']
    assert pair_grids[0]['prompt_id'] == pair_grids[1]['prompt_id'] == 'a'
    assert pair_grids[0]['seed'] == pair_grids[1]['seed'] == 7
    assert isinstance(pair_grids[0].get('prompt_revision'), str) and pair_grids[0]['prompt_revision']
    assert pair_grids[0]['prompt_revision'] == pair_grids[1]['prompt_revision']
    pair_refs = [_sample_ref(item, managed.record.run_id) for item in pair_items]

    first_identity = pair_grids[0]['checkpoint_identity']
    wrong_prompt_ref = _sample_ref(by_axes_checkpoint[('b', 7, first_identity)], managed.record.run_id)
    wrong_seed_ref = _sample_ref(by_axes_checkpoint[('a', 8, first_identity)], managed.record.run_id)

    run_state = managed.record.to_dict()
    run_state.update(
        {
            'workflow_name': 'Mix:rock',
            'status': 'completed',
            'stage': 'completed',
            'started_at': '2026-01-01T00:00:00Z',
        }
    )
    RunStore(tmp_path).upsert(run_state)

    chosen_ref: dict[str, str]
    chosen_label: str
    assignment_id: str
    decision_data: dict
    with TestClient(review_app_factory(), base_url='http://127.0.0.1') as client:
        wrong_prompt = client.post('/api/reviews/paired', json={'candidates': [pair_refs[0], wrong_prompt_ref]})
        assert wrong_prompt.status_code == 400, wrong_prompt.text
        wrong_seed = client.post('/api/reviews/paired', json={'candidates': [pair_refs[0], wrong_seed_ref]})
        assert wrong_seed.status_code == 400, wrong_seed.text

        created = client.post('/api/reviews/paired', json={'candidates': pair_refs})
        assert created.status_code == 200, created.text
        assignment = created.json()
        assignment_id = assignment['assignment_id']
        assert assignment['mode'] == 'paired'
        common_axes = assignment['common_axes']
        assert common_axes['prompt_id'] == 'a'
        assert common_axes['seed'] == '7'
        assert common_axes['prompt_revision'] == pair_grids[0]['prompt_revision']
        assert common_axes['suite_revision'] == pair_grids[0]['suite_revision']

        blob_to_ref = {}
        for item, ref in zip(pair_items, pair_refs):
            sample_path = output_root / item['relative_path']
            assert sample_path.is_file()
            blob = sample_path.read_bytes()
            assert blob not in blob_to_ref
            blob_to_ref[blob] = ref
        label_to_ref = {}
        for label_item in assignment['labels']:
            media = client.get(label_item['content_url'])
            assert media.status_code == 200
            assert media.content in blob_to_ref
            label_to_ref[label_item['label']] = blob_to_ref[media.content]
        chosen_ref = pair_refs[0]
        chosen_label = next(label for label, ref in label_to_ref.items() if ref == chosen_ref)

        decided = client.post(
            f'/api/reviews/blind/{assignment_id}/decision',
            json={'label': chosen_label, 'expected_version': assignment['version']},
        )
        assert decided.status_code == 200, decided.text
        decision_data = decided.json()
        blind_record = decision_data['decision_record']
        assert blind_record['visibility'] == 'blind'
        assert blind_record['candidates'] is None
        assert blind_record['chosen_ref'] is None
        assert blind_record['chosen_checkpoint'] is None

    # A fresh app/client must restore the indexed run and review history from disk.
    with TestClient(review_app_factory(), base_url='http://127.0.0.1') as fresh:
        latest_response = fresh.post('/api/reviews/paired/latest', json={'workflow': 'Mix:rock'})
        assert latest_response.status_code == 200, latest_response.text
        latest = latest_response.json()
        assert latest['latest_assignment']['assignment_id'] == assignment_id
        assert latest['latest_decision']['decision_id'] == decision_data['decision_record']['decision_id']
        assert latest['latest_decision']['visibility'] == 'blind'
        assert latest['latest_decision']['common_axes']['seed'] == '7'

        revealed_response = fresh.post(
            f'/api/reviews/blind/{assignment_id}/reveal',
            json={'expected_version': decision_data['version']},
        )
        assert revealed_response.status_code == 200, revealed_response.text
        revealed = revealed_response.json()['decision_record']
        assert revealed['visibility'] == 'revealed'
        assert revealed['chosen_ref'] == chosen_ref

        chosen_output = journal_by_id[chosen_ref['artifact_id']]
        chosen_lineage = chosen_output['lineage']
        chosen_grid = chosen_lineage['grid']
        matching_attempts = [row for row in journal['attempts'] if row['index'] == chosen_lineage['index']]
        assert len(matching_attempts) == 1
        chosen_attempt = matching_attempts[0]
        assert chosen_output['status'] == chosen_attempt['status'] == 'generated'
        assert chosen_attempt['grid'] == chosen_grid
        assert chosen_attempt['outputs'].count(chosen_ref['artifact_id']) == 1

        expected_checkpoint = {
            'kind': 'adapter',
            'identity': chosen_grid['checkpoint_identity'],
            'path': chosen_grid['checkpoint_path'],
            'step': str(chosen_grid['checkpoint_step']) if chosen_grid['checkpoint_step'] is not None else None,
            'label': chosen_grid['checkpoint_label'],
        }
        assert revealed['chosen_checkpoint'] == expected_checkpoint
        assert revealed['common_axes']['prompt_id'] == chosen_grid['prompt_id']
        assert revealed['common_axes']['seed'] == str(chosen_grid['seed']) == '7'
        assert revealed['common_axes']['prompt_revision'] == chosen_grid['prompt_revision']
        assert revealed['scope']['checkpoint_attestation'] == 'not_performed'
        assert revealed['scope']['source_provenance'] == 'unknown'
        assert revealed['scope']['model_provenance'] == 'unknown'

        latest_after_reveal = fresh.post('/api/reviews/paired/latest', json={'workflow': 'Mix:rock'})
        assert latest_after_reveal.status_code == 200
        latest_record = latest_after_reveal.json()
        assert latest_record['latest_assignment']['revealed'] is True
        assert latest_record['latest_decision']['visibility'] == 'revealed'
        assert latest_record['latest_decision']['chosen_checkpoint'] == expected_checkpoint
