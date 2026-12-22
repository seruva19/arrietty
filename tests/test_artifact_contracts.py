from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.artifact_contracts import (
    AdapterRef,
    AudioRef,
    ContractError,
    DatasetRef,
    EvalRef,
    FeatureRef,
    Provenance,
    RunRef,
    UnsupportedContractVersion,
    check_compatibility,
    eval_config_from_ref,
    eval_ref_from_config,
    parse_reference,
    validate_reference,
)
from arrietty.config import RunConfig
from arrietty.config_eval import EvalConfig
from arrietty.data.pipeline import materialize_dataset_pipeline
from arrietty.training.artifact_index import artifact_path, build_artifact_index, load_artifact_index
from arrietty.training.run_store import RunStore
from arrietty.training.runtime_state import ManagedRun, RunRecord


def _feature(**changes) -> FeatureRef:
    return replace(
        FeatureRef(
            path='/features/item.bin', feature_space='codec.tokens', sample_rate_hz=48000,
            token_rate_hz=50.0, shape=(100, 512), dtype='float32', normalization='unit',
            provenance=Provenance(
                source='dataset-1', transform='encode-v1', model='codec', model_revision='model-r1',
                encoder='encoder', encoder_revision='encoder-r1',
            ),
        ),
        **changes,
    )


@pytest.mark.parametrize(
    'ref',
    [
        DatasetRef(path='/manifest.csv', manifest_format='csv', digest='a' * 64, digest_algorithm='sha256', digest_verified=True),
        AudioRef(path='/sample.wav', sample_rate_hz=48000, channels=2),
        _feature(),
        AdapterRef(
            path='/adapter', adapter_format='peft', adapter_type='LORA', rank=8,
            target_modules=('q_proj',), provenance=Provenance(model='base', model_revision='r1'),
        ),
        RunRef(path='/run', run_id='run-1', project_name='demo'),
        EvalRef(eval_id='eval-1', provenance=Provenance(model='base', model_revision='r1')),
    ],
)
def test_six_reference_kinds_roundtrip_and_compare(ref) -> None:
    parsed = parse_reference(ref.to_json())
    assert type(parsed) is type(ref)
    assert parsed.to_dict() == ref.to_dict()
    assert type(ref).from_dict(ref.to_dict()).to_dict() == ref.to_dict()
    assert parsed.validate().status == 'valid'
    assert check_compatibility(ref, parsed).status == 'compatible'


def test_legacy_migration_preserves_aliases_provenance_and_unknown_fields() -> None:
    old_run = {
        'run_id': 'legacy-run', 'output_dir': '/runs/legacy', 'model_variant': 'base',
        'project_name': 'demo', 'status': 'completed', 'custom': {'nested': [1, 2]},
    }
    run = RunRef.from_dict(old_run)
    encoded = run.to_dict()
    assert run.path == old_run['output_dir']
    assert run.provenance.model == 'base'
    assert encoded['output_dir'] == old_run['output_dir']
    assert encoded['status'] == 'completed'
    assert encoded['custom'] == old_run['custom']
    assert encoded['version'] == 1

    old_report = {
        'input_manifest': '/source.csv', 'output_manifest': '/prepared.csv',
        'output_examples': 3, 'steps': [{'type': 'captioner', 'params': {'provider': 'filename'}}],
        'filter_previews': [{'custom': True}],
    }
    dataset = DatasetRef.from_dict(old_report)
    assert dataset.path == '/prepared.csv'
    assert dataset.example_count == 3
    assert dataset.provenance.source == '/source.csv'
    assert dataset.provenance.transform == 'dataset_pipeline'
    assert dataset.provenance.extra['steps'] == old_report['steps']
    assert dataset.to_dict()['filter_previews'] == old_report['filter_previews']
    assert dataset.validate().status == 'unknown'

    old_feature = {
        'feature_path': '/features', 'space': 'codec.tokens', 'sample_rate': 48000,
        'token_rate': 50.0, 'shape': [100, 512], 'dtype': 'float32', 'normalization': 'unit',
        'provenance': {
            'model': 'codec', 'model_revision': 'm1', 'transform': 'encode',
            'encoder': 'enc', 'encoder_revision': 'e1', 'producer_note': {'opaque': True},
        },
        'extra': {'legacy_payload': True},
    }
    feature = FeatureRef.from_dict(old_feature)
    assert feature.feature_space == 'codec.tokens'
    assert feature.sample_rate_hz == 48000 and feature.token_rate_hz == 50.0
    assert feature.provenance.extra['producer_note'] == {'opaque': True}
    assert feature.to_dict()['space'] == 'codec.tokens'
    assert feature.to_dict()['extra'] == {'legacy_payload': True}
    assert FeatureRef.from_json(feature.to_json()).to_dict() == feature.to_dict()


@pytest.mark.parametrize('kind', ['dataset', 'audio', 'feature', 'adapter', 'run', 'eval'])
def test_future_contract_versions_are_rejected(kind: str) -> None:
    future = {'kind': kind, 'version': 2, 'unknown_future_field': True}
    with pytest.raises(UnsupportedContractVersion):
        parse_reference(future)
    assert validate_reference(future).status == 'invalid'


def test_missing_identity_is_unknown_and_never_a_compatibility_pass() -> None:
    missing = _feature(feature_space=None, provenance=replace(_feature().provenance, encoder_revision=None))
    assert missing.validate().status == 'unknown'
    report = check_compatibility(missing, missing)
    assert report.status == 'unknown'
    assert not report and not report.compatible
    assert RunRef(path='/run').validate().status == 'unknown'
    assert EvalRef(provenance=Provenance(model='base', model_revision='r1')).validate().status == 'unknown'
    dataset = DatasetRef(path='/manifest.csv', artifact_id='path-selection-id', manifest_format='csv', digest_verified=False)
    assert dataset.digest is None
    assert dataset.validate().status == 'unknown'
    assert not check_compatibility(dataset, dataset)


@pytest.mark.parametrize(
    'payload',
    [
        {'kind': 'audio', 'version': 1, 'path': '/audio.wav', 'sample_rate_hz': '48000', 'channels': 2},
        {'kind': 'feature', 'version': 1, 'path': '/features', 'shape': [512, -1]},
        {'kind': 'dataset', 'version': 1, 'path': '/m.csv', 'manifest_format': 'csv', 'digest': 'bad', 'digest_algorithm': 'sha256', 'digest_verified': True},
        {'kind': 'run', 'version': 1, 'path': '/run', 'run_id': 123},
        {'kind': 'eval', 'version': 1, 'eval_id': 'e', 'reference_audio': 7},
        {'kind': 'adapter', 'version': 1, 'path': '/adapter', 'rank': True},
    ],
)
def test_malformed_fields_are_invalid(payload: dict) -> None:
    assert validate_reference(payload).status == 'invalid'
    assert not validate_reference(payload)


def test_feature_semantics_not_just_dimensions_determine_compatibility() -> None:
    base = _feature()
    variants = [
        _feature(feature_space='different.tokens'),
        _feature(sample_rate_hz=44100),
        _feature(token_rate_hz=25.0),
        _feature(shape=(100, 256)),
        _feature(dtype='float16'),
        _feature(normalization='none'),
        _feature(provenance=replace(base.provenance, encoder_revision='encoder-r2')),
        _feature(provenance=replace(base.provenance, transform='other-transform')),
    ]
    assert variants[0].shape == base.shape
    for variant in variants:
        report = base.compatible_with(variant)
        assert report.status == 'incompatible'
        assert not report
    incomplete_other_space = replace(variants[0], provenance=replace(variants[0].provenance, encoder_revision=None))
    assert base.compatible_with(incomplete_other_space).status == 'incompatible'


def test_actual_eval_config_converts_to_and_from_typed_references(tmp_path: Path) -> None:
    config = EvalConfig.from_dict(
        {
            'adapter_path': 'adapter', 'ar_adapter_path': 'ar', 'nar_adapter_path': 'nar',
            'checkpoint_step': 7, 'prompt_id': 'prompt', 'lyrics': 'words', 'style_prompt': 'ambient',
            'reference_audio': 'reference.wav', 'duration_seconds': 12.5, 'seed': 3, 'steps': 9,
            'cfg_strength': 1.5, 'candidate_count': 2, 'compare_base': True,
            'evaluate_saved_checkpoints': True, 'compare_base_once': False, 'seeds_per_prompt': 2,
            'audio_output': 'output.wav',
        },
        base_dir=tmp_path,
    )
    ref = eval_ref_from_config(config, eval_id='eval-1', model='base', model_revision='r1')
    assert isinstance(ref.adapter, AdapterRef)
    assert isinstance(ref.ar_adapter, AdapterRef)
    assert isinstance(ref.nar_adapter, AdapterRef)
    assert isinstance(ref.reference_audio, AudioRef)
    assert isinstance(ref.audio_output, AudioRef)
    assert EvalRef.from_json(ref.to_json()).to_eval_config() == config
    assert ref.compatible_with(ref).status == 'unknown'

    legacy = asdict(config)
    legacy.pop('output_policy')
    for name in ('adapter_path', 'ar_adapter_path', 'nar_adapter_path', 'reference_audio', 'audio_output'):
        if legacy[name] is not None:
            legacy[name] = str(legacy[name])
    legacy['custom_eval_option'] = {'retained': True}
    migrated = EvalRef.from_dict(legacy)
    assert migrated.to_eval_config() == config
    encoded = migrated.to_dict()
    assert encoded['custom_eval_option'] == {'retained': True}
    assert encoded['adapter_path'] == str(config.adapter_path)
    assert 'output_policy' not in encoded
    assert '_output_bound' not in encoded
    assert '_requested_audio_output' not in encoded
    assert migrated.validate().status == 'unknown'


def test_old_eval_reference_wire_shape_and_legacy_destination(tmp_path: Path) -> None:
    destination = (tmp_path / 'external' / 'selected.wav').resolve()
    assert destination.is_absolute()
    provenance = {
        'source': None, 'transform': None, 'model': 'base', 'model_revision': 'r1',
        'encoder': None, 'encoder_revision': None,
    }
    child_provenance = {**provenance, 'model': None, 'model_revision': None}
    old = {
        'legacy_extension': {'retained': True},
        'kind': 'eval', 'version': 1,
        'path': None, 'artifact_id': None, 'provenance': provenance,
        'eval_id': 'eval-1', 'run_id': 'run-1',
        'adapter': None, 'ar_adapter': None, 'nar_adapter': None,
        'checkpoint_step': None, 'prompt_id': '', 'lyrics': '', 'style_prompt': '',
        'reference_audio': None, 'duration_seconds': 30.0,
        'seed': 0, 'steps': 16, 'cfg_strength': 2.0, 'candidate_count': 1,
        'compare_base': False, 'evaluate_saved_checkpoints': False, 'compare_base_once': True,
        'seeds_per_prompt': 1,
        'audio_output': {
            'child_extension': 'retained',
            'kind': 'audio', 'version': 1, 'path': str(destination), 'artifact_id': None,
            'provenance': child_provenance, 'sample_rate_hz': 48000, 'channels': 2,
        },
    }
    raw = json.dumps(old, allow_nan=False)
    ref = EvalRef.from_dict(old)
    assert ref.output_policy == 'legacy_explicit'
    assert ref.validate().status == 'valid'
    assert ref.to_dict() == old
    assert ref.to_json() == raw
    parsed = EvalRef.from_json(raw)
    assert parsed.to_json() == raw
    assert parsed.extra == {'legacy_extension': {'retained': True}}
    assert isinstance(parsed.audio_output, AudioRef)
    assert parsed.audio_output.extra == {'child_extension': 'retained'}

    config = eval_config_from_ref(parsed)
    assert config.output_policy == 'legacy_explicit'
    assert config.audio_output == destination
    assert config._output_bound is False
    assert config._requested_audio_output is None
    recreated = eval_ref_from_config(config, eval_id='eval-1', model='base', model_revision='r1')
    assert recreated.output_policy == 'legacy_explicit'
    assert 'output_policy' not in recreated.to_dict()
    replayed = eval_config_from_ref(EvalRef.from_json(recreated.to_json()))
    assert replayed.output_policy == 'legacy_explicit'
    assert replayed.audio_output == destination

    explicit = {**old, 'output_policy': 'legacy_explicit'}
    assert EvalRef.from_dict(explicit).to_dict() == explicit
    assert EvalRef.from_json(json.dumps(explicit)).to_dict() == explicit
    future = {**explicit, 'version': 2}
    with pytest.raises(UnsupportedContractVersion):
        EvalRef.from_json(json.dumps(future))
    assert validate_reference(future).status == 'invalid'


def test_run_relative_eval_reference_serializes_and_converts(tmp_path: Path) -> None:
    config = EvalConfig.from_dict(
        {'output_policy': 'run_relative', 'audio_output': 'takes/generated.wav', 'prompt_id': 'prompt', 'seed': 9},
        base_dir=tmp_path,
    )
    assert config.audio_output == Path('takes/generated.wav')
    ref = eval_ref_from_config(config, eval_id='eval-1', model='base', model_revision='r1')
    assert ref.output_policy == 'run_relative'
    assert isinstance(ref.audio_output, AudioRef)
    assert ref.audio_output.path == 'takes/generated.wav'
    assert ref.validate().status == 'unknown'
    encoded = ref.to_dict()
    assert encoded['version'] == 1
    assert encoded['output_policy'] == 'run_relative'
    assert encoded['audio_output']['path'] == 'takes/generated.wav'
    assert '_output_bound' not in encoded
    assert '_requested_audio_output' not in encoded
    serialized = ref.to_json()
    assert json.loads(serialized) == encoded
    for parsed in (ref, EvalRef.from_dict(encoded), EvalRef.from_json(serialized)):
        assert parsed.to_dict() == encoded
        for restored in (eval_config_from_ref(parsed), parsed.to_eval_config()):
            assert restored == config
            assert restored.output_policy == 'run_relative'
            assert restored.audio_output == Path('takes/generated.wav')
            assert restored._output_bound is False
            assert restored._requested_audio_output is None

    complete = replace(ref, audio_output=replace(ref.audio_output, sample_rate_hz=48000, channels=2))
    assert complete.validate().status == 'valid'
    assert complete.compatible_with(EvalRef.from_json(complete.to_json())).status == 'compatible'
    explicit = replace(complete, output_policy='legacy_explicit')
    assert explicit.validate().status == 'valid'
    difference = complete.compatible_with(explicit)
    assert difference.status == 'incompatible'
    assert difference.issues == ('output_policy differs',)
    defaulted = replace(complete, audio_output=None)
    assert defaulted.validate().status == 'valid'
    assert eval_config_from_ref(defaulted).audio_output is None


@pytest.mark.parametrize('policy', [None, '', 'unknown', 'RUN_RELATIVE', 0, True, [], {'policy': 'run_relative'}])
def test_eval_reference_rejects_malformed_or_unknown_output_policy(policy) -> None:
    ref = EvalRef(
        eval_id='eval-1', provenance=Provenance(model='base', model_revision='r1'),
        output_policy=policy, audio_output=AudioRef(path='takes/out.wav', sample_rate_hz=48000, channels=2),
    )
    for candidate in (ref, ref.to_dict(), ref.to_json()):
        report = validate_reference(candidate)
        assert report.status == 'invalid'
        assert any('output_policy' in issue for issue in report.issues)
    with pytest.raises(ContractError, match='output_policy'):
        eval_config_from_ref(ref)


@pytest.mark.parametrize(
    'bad',
    [
        '../escape.wav',
        'nested/../../escape.wav',
        '/tmp/absolute.wav',
        'C:/absolute.wav',
        'C:relative.wav',
        r'C:\outside\out.wav',
        r'\\server\share\out.wav',
        r'nested\out.wav',
        '~/out.wav',
        'nested/' + chr(0) + '.wav',
    ],
)
def test_run_relative_eval_reference_rejects_nonportable_paths(bad: str) -> None:
    ref = EvalRef(
        eval_id='eval-1', provenance=Provenance(model='base', model_revision='r1'),
        output_policy='run_relative', audio_output=AudioRef(path=bad, sample_rate_hz=48000, channels=2),
    )
    report = ref.validate()
    assert report.status == 'invalid'
    assert any('audio_output' in issue for issue in report.issues)
    assert EvalRef.from_json(ref.to_json()).validate().status == 'invalid'
    with pytest.raises(ContractError, match='audio_output'):
        eval_config_from_ref(ref)


@pytest.mark.parametrize('missing', [None, '', '   ', 7])
def test_configured_relative_audio_reference_requires_a_path(missing) -> None:
    ref = EvalRef(
        eval_id='eval-1', provenance=Provenance(model='base', model_revision='r1'),
        output_policy='run_relative', audio_output=AudioRef(path=missing, sample_rate_hz=48000, channels=2),
    )
    assert ref.validate().status != 'valid'
    with pytest.raises(ContractError):
        eval_config_from_ref(ref)


def test_private_runtime_fields_are_not_reference_metadata(tmp_path: Path) -> None:
    destination = (tmp_path / 'external.wav').resolve()
    payload = {
        'kind': 'eval', 'version': 1, 'eval_id': 'eval-1',
        'provenance': {'model': 'base', 'model_revision': 'r1'},
        'output_policy': 'run_relative',
        'audio_output': {
            'kind': 'audio', 'version': 1, 'path': str(destination), 'sample_rate_hz': 48000, 'channels': 2,
        },
        '_output_bound': True, '_requested_audio_output': 'safe.wav',
        '_vendor_extension': {'keep': True},
    }
    ref = EvalRef.from_dict(payload)
    assert isinstance(ref.audio_output, AudioRef)
    assert ref.audio_output.path == str(destination)
    assert ref.extra == {'_vendor_extension': {'keep': True}}
    assert ref.validate().status == 'invalid'
    with pytest.raises(ContractError, match='audio_output'):
        eval_config_from_ref(ref)
    encoded = ref.to_dict()
    assert encoded['_vendor_extension'] == {'keep': True}
    assert '_output_bound' not in encoded
    assert '_requested_audio_output' not in encoded

    manual = EvalRef(extra={
        '_output_bound': True, '_requested_audio_output': Path('private.wav'),
        '_vendor_extension': {'keep': True},
    })
    assert manual.to_dict()['_vendor_extension'] == {'keep': True}
    assert '_output_bound' not in manual.to_json()
    assert '_requested_audio_output' not in manual.to_json()
    assert 'private.wav' not in manual.to_json()


@pytest.mark.parametrize('requested', [None, Path('chosen.wav')])
def test_actual_standalone_binding_roundtrips_original_request(tmp_path: Path, requested: Path | None) -> None:
    from arrietty.training.eval_outputs import prepare_standalone_outputs

    root = (tmp_path / 'workflow' / 'run-1').resolve()
    samples = root / 'samples'
    samples.mkdir(parents=True)
    config = SimpleNamespace(
        output_dir=root.parent,
        trainer=SimpleNamespace(backend='musicgen', model_variant='base'),
        eval=EvalConfig(output_policy='run_relative', audio_output=requested, seed=17),
    )
    managed = ManagedRun(record=RunRecord(
        run_id='run-1', project_name='demo', model_variant='base', config_path=root / 'config.yaml',
        output_dir=root, sample_dir=samples, dataset_json=root / 'dataset.json', tensor_dir=root / 'tensors',
        backend='musicgen', run_mode='generate', status='running',
    ))
    identity = {'eval_id': 'eval-1', 'model': 'base', 'model_revision': 'r1'}
    before = eval_ref_from_config(config.eval, **identity).to_dict()
    journal = prepare_standalone_outputs(managed, config)
    relative = requested if requested is not None else Path('inference')
    destination = samples / relative
    assert config.eval._output_bound is True
    assert config.eval._requested_audio_output == requested
    assert config.eval.audio_output == destination
    assert config.eval.audio_output.is_absolute()
    assert journal.payload['requested_output'] == str(relative)
    assert journal.payload['resolved_output'] == str(destination)

    ref = eval_ref_from_config(config.eval, **identity)
    assert ref.output_policy == 'run_relative'
    assert ref.to_dict() == before
    if requested is None:
        assert ref.audio_output is None
    else:
        assert isinstance(ref.audio_output, AudioRef)
        assert ref.audio_output.path == requested.as_posix()
        assert ref.audio_output.path != str(destination)
    serialized = ref.to_json()
    assert '_output_bound' not in serialized
    assert '_requested_audio_output' not in serialized
    parsed = EvalRef.from_json(serialized)
    assert parsed.to_dict() == before
    for restored in (eval_config_from_ref(parsed), parsed.to_eval_config()):
        assert restored.output_policy == 'run_relative'
        assert restored.audio_output == requested
        assert restored.audio_output != destination
        assert restored._output_bound is False
        assert restored._requested_audio_output is None


def test_run_record_and_store_migrate_without_losing_legacy_fields(tmp_path: Path) -> None:
    run_dir = tmp_path / 'output' / 'active'
    run_dir.mkdir(parents=True)
    record = RunRecord(
        run_id='run-1', project_name='demo', model_variant='base', config_path=tmp_path / 'config.yaml',
        output_dir=run_dir, sample_dir=run_dir / 'samples', dataset_json=tmp_path / 'dataset.json',
        tensor_dir=tmp_path / 'tensors', backend='backend', status='running', stage='running',
    )
    serialized = record.to_dict()
    assert isinstance(record.run_ref, RunRef)
    assert RunRef.from_dict(serialized['run_ref']).run_id == serialized['run_id'] == 'run-1'
    legacy = {key: value for key, value in serialized.items() if key != 'run_ref'}
    legacy['custom'] = {'preserved': True}
    registry = tmp_path / 'output' / 'run-registry.json'
    registry.write_text(json.dumps({'version': 1, 'runs': [legacy]}), encoding='utf-8')
    (run_dir / 'run.json').write_text(json.dumps(legacy), encoding='utf-8')

    store = RunStore(tmp_path)
    loaded = store.get('run-1')
    assert loaded is not None
    assert loaded['status'] == loaded['stage'] == 'interrupted'
    assert loaded['custom'] == legacy['custom']
    assert loaded['output_dir'] == legacy['output_dir']
    assert RunRef.from_dict(loaded['run_ref']).path == str(run_dir)
    store.upsert(loaded)
    assert store.list()[0]['run_id'] == 'run-1'
    assert RunStore(tmp_path).get('run-1')['custom'] == legacy['custom']

    old_ref = {'kind': 'run', 'version': 0, 'run_id': 'run-1', 'output_dir': str(run_dir), 'opaque': [1, 2]}
    store.upsert({**loaded, 'run_ref': old_ref})
    migrated = store.get('run-1')['run_ref']
    assert migrated['version'] == 1 and migrated['opaque'] == [1, 2]
    assert migrated['output_dir'] == str(run_dir)
    future = {'kind': 'run', 'version': 2, 'run_id': 'future', 'opaque': True}
    store.upsert({'run_id': 'future', 'output_dir': str(run_dir), 'run_ref': future})
    assert store.get('future')['run_ref'] == future
    assert validate_reference(future).status == 'invalid'


def test_pipeline_report_contains_prepared_manifest_reference(tmp_path: Path) -> None:
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('id,audio_path,caption,split\nkeep,ambient_keep.wav,,train\ndrop,drum_drop.wav,,train\n', encoding='utf-8')
    config = RunConfig.from_dict(
        {
            'project_name': 'pipeline-test', 'output_dir': str(tmp_path / 'output'),
            'dataset': {
                'manifest_csv': str(manifest),
                'preprocess_steps': [
                    {'type': 'dataset_filter', 'params': {'include_pattern': '*ambient*', 'min_examples': 1}},
                    {'type': 'captioner', 'params': {'provider': 'filename', 'target_column': 'caption'}},
                ],
            },
            'trainer': {
                'backend': 'diffrhythm2', 'checkpoints_dir': str(tmp_path / 'checkpoints'),
                'vendor_repo': str(tmp_path / 'vendor'), 'model_variant': 'diffrhythm2',
            },
            'diffrhythm2': {'allow_experimental_logmel_targets': True},
        }
    )
    run_dir = tmp_path / 'run'
    report = materialize_dataset_pipeline(config, run_dir)
    prepared = DatasetRef.from_dict(report['prepared_manifest_ref'])
    assert report['output_examples'] == 1
    assert prepared.path == report['output_manifest'] == str(config.dataset.manifest_csv)
    assert prepared.example_count == 1 and prepared.manifest_format == 'csv'
    assert prepared.provenance.source == str(manifest)
    assert prepared.provenance.transform == 'dataset_pipeline'
    assert prepared.provenance.extra['steps'] == config.dataset.preprocess_steps
    assert prepared.digest is None and prepared.digest_algorithm is None and prepared.digest_verified is False
    assert prepared.validate().status == 'unknown'
    assert json.loads((run_dir / 'dataset.pipeline.json').read_text(encoding='utf-8')) == report


def test_artifact_index_adds_only_confined_relevant_references_and_migrates_cache(tmp_path: Path) -> None:
    run_dir = tmp_path / 'run'
    samples = run_dir / 'samples'
    samples.mkdir(parents=True)
    audio = samples / 'epoch-003.wav'
    audio.write_bytes(b'RIFFdemo')
    (samples / 'epoch-003.mid').write_bytes(b'MThd')
    (run_dir / 'run.json').write_text('{}', encoding='utf-8')
    (run_dir / 'final_model.safetensors').write_bytes(b'full weights')
    adapter = run_dir / 'real_adapter'
    adapter.mkdir()
    (adapter / 'adapter_config.json').write_text('{"peft_type": "LORA"}', encoding='utf-8')
    (adapter / 'adapter_model.safetensors').write_bytes(b'weights')
    unverified = run_dir / 'unverified_adapter'
    unverified.mkdir()
    (unverified / 'adapter_config.json').write_text('{}', encoding='utf-8')
    (unverified / 'adapter_model.safetensors').write_bytes(b'weights')
    outside = tmp_path / 'outside.wav'
    outside.write_bytes(b'outside')
    escape = samples / 'escape.wav'
    try:
        escape.symlink_to(outside)
    except OSError:
        pass

    index = build_artifact_index(run_dir)
    assert index['version'] == 4
    items = {item['name']: item for item in index['artifacts']}
    sample = items[audio.name]
    expected_id = hashlib.sha1(sample['relative_path'].encode('utf-8')).hexdigest()[:16]
    assert sample['artifact_id'] == expected_id
    audio_ref = AudioRef.from_dict(sample['artifact_ref'])
    assert audio_ref.path == str(audio) and audio_ref.artifact_id == expected_id
    assert audio_ref.validate().status == 'unknown'
    assert 'digest' not in sample['artifact_ref']
    adapter_ref = AdapterRef.from_dict(items['real_adapter']['artifact_ref'])
    assert adapter_ref.path == str(adapter) and adapter_ref.adapter_format == 'peft'
    assert adapter_ref.validate().status == 'unknown'
    assert items['epoch-003.mid']['artifact_ref']['kind'] == 'midi'
    assert items['epoch-003.mid']['artifact_ref']['path'] == str(samples / 'epoch-003.mid')
    for name in ('run.json', 'final_model.safetensors', 'unverified_adapter'):
        assert 'artifact_ref' not in items[name]
    if escape.is_symlink():
        assert 'artifact_ref' not in items[escape.name]

    legacy = copy.deepcopy(index)
    legacy['legacy_header'] = {'keep': True}
    for item in legacy['artifacts']:
        item.pop('artifact_ref', None)
        item['legacy_note'] = item['name']
    cached_sample = next(item for item in legacy['artifacts'] if item['name'] == audio.name)
    cached_sample['artifact_ref'] = {'path': str(audio), 'sample_rate': 48000, 'opaque': {'keep': True}}
    cache = run_dir / 'artifacts.json'
    raw = json.dumps(legacy, indent=2)
    cache.write_text(raw, encoding='utf-8')
    migrated = load_artifact_index(run_dir)
    assert cache.read_text(encoding='utf-8') == raw
    assert [item['artifact_id'] for item in migrated['artifacts']] == [item['artifact_id'] for item in index['artifacts']]
    migrated_sample = next(item for item in migrated['artifacts'] if item['name'] == audio.name)
    assert migrated_sample['legacy_note'] == audio.name
    assert migrated_sample['artifact_ref']['opaque'] == {'keep': True}
    assert migrated_sample['artifact_ref']['sample_rate'] == 48000
    assert AudioRef.from_dict(migrated_sample['artifact_ref']).sample_rate_hz == 48000
    assert artifact_path(run_dir, expected_id) == audio.resolve()
    if escape.is_symlink():
        assert artifact_path(run_dir, items[escape.name]['artifact_id']) is None

    legacy['version'] = 1
    old_raw = json.dumps(legacy, indent=2)
    cache.write_text(old_raw, encoding='utf-8')
    rebuilt = load_artifact_index(run_dir)
    assert cache.read_text(encoding='utf-8') == old_raw
    assert rebuilt['version'] == 4 and rebuilt['legacy_header'] == {'keep': True}
    assert [item['artifact_id'] for item in rebuilt['artifacts']] == [item['artifact_id'] for item in index['artifacts']]
    assert next(item for item in rebuilt['artifacts'] if item['name'] == audio.name)['legacy_note'] == audio.name


def test_lada_band_token_mode_records_npy_output(tmp_path: Path) -> None:
    import numpy as np
    from arrietty.training.eval_outputs import prepare_standalone_outputs

    root = (tmp_path / 'workflow' / 'run-lada').resolve()
    samples = root / 'samples'
    samples.mkdir(parents=True)
    config = SimpleNamespace(
        output_dir=root.parent,
        trainer=SimpleNamespace(backend='lada_band', model_variant='lada-band-1b'),
        lada_band=SimpleNamespace(output_mode='tokens'),
        eval=EvalConfig(output_policy='run_relative', audio_output=Path('lada_tokens.npy'), seed=42),
    )
    managed = ManagedRun(record=RunRecord(
        run_id='run-lada', project_name='demo', model_variant='lada-band-1b', config_path=root / 'config.yaml',
        output_dir=root, sample_dir=samples, dataset_json=root / 'dataset.json', tensor_dir=root / 'tensors',
        backend='lada_band', run_mode='generate', status='running',
    ))
    journal = prepare_standalone_outputs(managed, config)
    with journal.attempt(config, variant='lada-band-1b', candidate=1, require_sample=True):
        np.save(config.eval.audio_output, np.arange(8, dtype=np.int64), allow_pickle=False)
    assert journal.payload['attempts'][0]['status'] == 'generated'
    assert len(journal.payload['outputs']) == 1
    out_entry = journal.payload['outputs'][0]
    assert out_entry['artifact_ref']['kind'] == 'tokens'
    assert out_entry['artifact_ref']['format'] == 'npy'

