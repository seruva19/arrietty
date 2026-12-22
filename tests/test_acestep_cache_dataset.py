import csv
import hashlib
import importlib.util
import json
import os
import struct
import types
import wave
from pathlib import Path

import pytest
import torch
import torchaudio  # noqa: F401 -- required for these CPU tests; do not skip them

from arrietty.config import ConfigError, RunConfig
from arrietty.data import acestep_dataset as dataset_module
from arrietty.training import runtime_prepare
from arrietty.training.acestep_cache import acestep_cache_requested

try:
    from test_acestep_cache_session import scenario
except ModuleNotFoundError as exc:
    if exc.name != 'test_acestep_cache_session':
        raise
    spec = importlib.util.spec_from_file_location(
        '_cache_dataset_session_fixture',
        Path(__file__).with_name('test_acestep_cache_session.py'),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load the Session test fixture')
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    scenario = fixture_module.scenario


def _protocol_helpers():
    try:
        from test_acestep_cache_protocol import _bridge, _configured
        return _bridge, _configured
    except ModuleNotFoundError as exc:
        if exc.name != 'test_acestep_cache_protocol':
            raise
    spec = importlib.util.spec_from_file_location(
        '_cache_dataset_protocol_helpers',
        Path(__file__).with_name('test_acestep_cache_protocol.py'),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load the protocol test helpers')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._bridge, module._configured


def _write_wav(path, offset):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(struct.pack('<160h', *(offset + i for i in range(160))))


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _expected_id(row, source, index):
    pairs = sorted(row.items(), key=lambda item: (item[0] is None, item[0] or ''))
    material = json.dumps(
        {'row': pairs, 'source_path': str(source.resolve()), 'row_index': index},
        sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False,
    ).encode('utf-8')
    return 'row-' + hashlib.sha256(material).hexdigest()


def _expected_seed(source, index):
    material = chr(0).join(('77', str(index), str(source.resolve()))).encode('utf-8')
    return int.from_bytes(hashlib.sha256(material).digest()[:8], 'big')


@pytest.fixture
def corpus(tmp_path):
    wavs = {}
    for index, name in enumerate(('a', 'b', 'c', 'd')):
        path = tmp_path / 'source' / name / 'beat_take-x.wav'
        _write_wav(path, index * 300)
        wavs[name] = path
    lyric_dir = tmp_path / 'source' / 'lyrics'
    lyric_dir.mkdir(parents=True)
    lyrics = {}
    for name, text in (('alpha', 'alpha lyric'), ('beta', 'beta lyric'),
                       ('alternate', 'second alpha lyric')):
        path = lyric_dir / (name + '.txt')
        path.write_text(text, encoding='utf-8')
        lyrics[name] = path

    def rel(path):
        return path.relative_to(tmp_path).as_posix()

    fields = [
        'id', 'audio_path', 'caption', 'description', 'title', 'artist', 'tags',
        'lyrics_path', 'task', 'genre', 'bpm', 'key', 'time_signature',
        'duration_sec', 'language', 'custom_tag', 'prompt_override',
    ]
    rows = [
        {'id': '', 'audio_path': rel(wavs['b']), 'caption': 'Beta caption',
         'lyrics_path': rel(lyrics['beta']), 'tags': 'synth|electronic',
         'genre': 'electronic', 'bpm': '110', 'duration_sec': '0.003', 'language': 'en'},
        {'id': 'repeat', 'audio_path': rel(wavs['a']), 'caption': 'Alpha first',
         'lyrics_path': rel(lyrics['alpha']), 'bpm': '123.0', 'key': 'C major',
         'time_signature': '3/4', 'duration_sec': '0.003', 'language': 'en',
         'custom_tag': 'row-tag', 'prompt_override': 'alpha prompt'},
        {'id': '  ', 'audio_path': rel(wavs['c'])},
        {'id': 'repeat', 'audio_path': rel(wavs['a']), 'caption': 'Alpha second',
         'lyrics_path': rel(lyrics['alternate']), 'prompt_override': 'second prompt'},
        {'id': 'repeat', 'audio_path': rel(wavs['d']), 'caption': 'Delta instrumental',
         'lyrics_path': rel(lyrics['beta']), 'task': 'instrumental'},
    ]
    manifest = tmp_path / 'corpus.csv'
    _write_csv(manifest, fields, rows)
    return types.SimpleNamespace(
        manifest=manifest, wavs=wavs, lyrics=tuple(lyrics.values()),
        sequence=[wavs['b'], wavs['a'], wavs['c'], wavs['a'], wavs['d']],
    )


def _corpus_snapshot(corpus):
    paths = [corpus.manifest, *corpus.wavs.values(), *corpus.lyrics]
    return {str(path): _sha(path) for path in paths}


def test_session_builder_and_actual_cpu_production_are_stable(corpus, scenario, tmp_path):
    before = _corpus_snapshot(corpus)
    outputs = [tmp_path / 'runs' / name / 'dataset.json' for name in ('one', 'two')]
    options = dict(dataset_name='corpus', custom_tag='global-tag', tag_position='append',
                   genre_ratio=0, all_instrumental=False, for_cache_session=True)
    payloads = [dataset_module.build_acestep_dataset_json(corpus.manifest, path, **options)
                for path in outputs]
    assert payloads[0] == payloads[1]
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    payload = payloads[0]
    samples = payload['samples']
    assert payload['metadata'] == {
        'name': 'corpus', 'custom_tag': 'global-tag', 'tag_position': 'append',
        'num_samples': 5, 'all_instrumental': False, 'genre_ratio': 0,
    }
    assert [sample['audio_path'] for sample in samples] == [str(p.resolve()) for p in corpus.sequence]
    assert [sample['filename'] for sample in samples] == ['beat_take-x.wav'] * 5
    assert [sample['caption'] for sample in samples] == [
        'Beta caption', 'Alpha first', 'beat take x', 'Alpha second', 'Delta instrumental',
    ]
    with corpus.manifest.open('r', encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert samples[0]['id'] == _expected_id(rows[0], corpus.sequence[0], 0)
    assert samples[2]['id'] == _expected_id(rows[2], corpus.sequence[2], 2)
    assert samples[0]['id'] != samples[2]['id']
    assert [samples[i]['id'] for i in (1, 3, 4)] == ['repeat'] * 3
    assert samples[1]['lyrics'] == samples[1]['raw_lyrics'] == samples[1]['formatted_lyrics'] == 'alpha lyric'
    assert samples[1]['prompt_override'] == 'alpha prompt'
    assert samples[1]['custom_tag'] == 'row-tag'
    assert (samples[1]['bpm'], samples[1]['keyscale'], samples[1]['timesignature']) == (123, 'C major', '3/4')
    assert samples[1]['duration'] == 0.003 and samples[1]['language'] == 'en'
    assert samples[0]['custom_tag'] == 'global-tag'
    assert samples[4]['lyrics'] == '[Instrumental]' and samples[4]['raw_lyrics'] == ''
    assert all(not (path.parent / '.acestep-audio').exists() for path in outputs)

    discovered = [scenario.producer._discover_audio_files(None, str(path)) for path in outputs]
    assert discovered[0] == discovered[1] == sorted(corpus.sequence)
    ordered = sorted(samples, key=lambda sample: Path(sample['audio_path']))
    assert [sample['caption'] for sample in ordered] == [
        'Alpha first', 'Alpha second', 'Beta caption', 'beat take x', 'Delta instrumental',
    ]
    results, produced = [], []
    for path in outputs:
        result = scenario.run(scenario.session(), dataset_json=str(path))
        assert result.producer_result['processed'] == result.producer_result['total'] == 5
        assert result.producer_result['failed'] == 0
        assert len(set(result.sample_paths)) == len({p.name for p in result.sample_paths}) == 5
        assert all(p.is_file() for p in result.sample_paths)
        assert result.evidence.dataset_header == {'metadata': payload['metadata']}
        results.append(result)
        produced.append([result.read_sample(i) for i in range(5)])
    assert set(results[0].sample_paths).isdisjoint(results[1].sample_paths)
    first_receipts, second_receipts = (result.evidence.samples for result in results)
    assert [s.identity for s in first_receipts] == [s.identity for s in second_receipts]
    assert len({s.identity.sample_id for s in first_receipts}) == 5
    metadata_keys = (
        'audio_path', 'filename', 'caption', 'lyrics', 'duration', 'bpm', 'keyscale',
        'timesignature', 'genre', 'is_instrumental', 'custom_tag', 'prompt_override',
    )
    for index, expected in enumerate(ordered):
        first, second = first_receipts[index], second_receipts[index]
        source = Path(expected['audio_path'])
        source_key = hashlib.sha256(os.fsencode(str(source.resolve()))).hexdigest()
        assert first.identity.sample_id == f'discovery-{index:012d}-{source_key}'
        assert first.identity.sample_fields == expected
        assert first.identity.source is not None and first.identity.source.sha256 == _sha(source)
        assert first.sampling == second.sampling
        assert first.sampling.seed == _expected_seed(source, index)
        assert first.sampling.rng_state_sha256 is not None
        assert first.prompt == second.prompt
        left, right = produced[0][index], produced[1][index]
        assert {key: left['metadata'][key] for key in metadata_keys} == {
            key: expected[key] for key in metadata_keys
        }
        assert left.keys() == right.keys()
        for key in left:
            if isinstance(left[key], torch.Tensor):
                assert torch.equal(left[key], right[key])
            else:
                assert left[key] == right[key]
    # These entries have the same path and supplied ID, but distinct metadata,
    # discovery identities, seeds, and final files.
    assert ordered[0]['audio_path'] == ordered[1]['audio_path']
    assert ordered[0]['id'] == ordered[1]['id'] == 'repeat'
    assert first_receipts[0].identity.sample_id != first_receipts[1].identity.sample_id
    assert first_receipts[0].sampling.seed != first_receipts[1].sampling.seed
    assert first_receipts[0].prompt.text_tokens_sha256 != first_receipts[1].prompt.text_tokens_sha256
    assert not torch.equal(produced[0][0]['target_latents'], produced[0][1]['target_latents'])
    assert all(not (path.parent / '.acestep-audio').exists() for path in outputs)
    assert _corpus_snapshot(corpus) == before


def test_default_and_explicit_false_keep_legacy_aliases_and_uuid(corpus, tmp_path, monkeypatch):
    before = _corpus_snapshot(corpus)
    calls = []

    def uuid_stub():
        calls.append(1)
        return types.SimpleNamespace(hex='0123456789abcdef0123456789abcdef')

    monkeypatch.setattr(dataset_module, 'uuid4', uuid_stub)
    outputs = [tmp_path / 'legacy' / name / 'dataset.json' for name in ('default', 'false')]
    default = dataset_module.build_acestep_dataset_json(corpus.manifest, outputs[0], dataset_name='legacy')
    explicit = dataset_module.build_acestep_dataset_json(
        corpus.manifest, outputs[1], dataset_name='legacy', for_cache_session=False,
    )
    assert default == explicit and outputs[0].read_bytes() == outputs[1].read_bytes()
    assert calls == [1, 1]
    assert default['samples'][0]['id'] == '01234567'
    assert default['samples'][2]['id'] == ''  # Existing whitespace-only behavior remains unchanged.
    for output, payload in zip(outputs, (default, explicit)):
        aliases = [output.parent / sample['audio_path'] for sample in payload['samples']]
        assert len({path.name for path in aliases}) == 5
        for index, alias in enumerate(aliases):
            assert alias.parent == output.parent / '.acestep-audio'
            assert alias.is_file() and alias.read_bytes() == corpus.sequence[index].read_bytes()
            assert payload['samples'][index]['filename'] == alias.name
        fallback = payload['samples'][2]
        assert fallback['caption'] == Path(fallback['filename']).stem.replace('_', ' ').replace('-', ' ')
        assert fallback['caption'] != 'beat take x'
    assert _corpus_snapshot(corpus) == before


@pytest.mark.parametrize('bad', [None, 0, 1, 0.0, 'false', [], {}])
def test_session_mode_requires_an_actual_boolean_before_io(tmp_path, bad):
    output = tmp_path / 'uncreated' / 'dataset.json'
    with pytest.raises(TypeError, match='for_cache_session must be a bool'):
        dataset_module.build_acestep_dataset_json(
            tmp_path / 'missing.csv', output, dataset_name='invalid', for_cache_session=bad,
        )
    assert not output.parent.exists()


def test_missing_ids_depend_on_canonical_row_real_path_and_original_index(tmp_path):
    left = tmp_path / 'left'
    right = tmp_path / 'right'
    audio = left / 'tone.wav'
    _write_wav(audio, 40)
    right.mkdir()
    (right / 'tone.wav').write_bytes(audio.read_bytes())
    fields = ['id', 'audio_path', 'caption', 'prompt_override']
    rows = [
        {'id': '', 'audio_path': 'tone.wav', 'caption': 'first', 'prompt_override': ''},
        {'id': '', 'audio_path': 'tone.wav', 'caption': 'second', 'prompt_override': ''},
    ]
    _write_csv(left / 'base.csv', fields, rows)
    _write_csv(left / 'headers.csv', list(reversed(fields)), rows)
    _write_csv(left / 'reverse.csv', fields, list(reversed(rows)))
    _write_csv(left / 'shift.csv', fields, [{'id': '', 'audio_path': '', 'caption': 'skip'}, *rows])
    changed = [dict(rows[0], prompt_override='different prompt'), rows[1]]
    _write_csv(left / 'metadata.csv', fields, changed)
    _write_csv(right / 'base.csv', fields, rows)

    def build(manifest, name):
        output = tmp_path / 'id-runs' / name / 'dataset.json'
        result = dataset_module.build_acestep_dataset_json(
            manifest, output, dataset_name='identity', for_cache_session=True,
        )
        assert not (output.parent / '.acestep-audio').exists()
        return result

    base = build(left / 'base.csv', 'base')
    assert base == build(left / 'headers.csv', 'headers')
    reverse = build(left / 'reverse.csv', 'reverse')
    shifted = build(left / 'shift.csv', 'shift')
    metadata = build(left / 'metadata.csv', 'metadata')
    moved = build(right / 'base.csv', 'moved')
    by_caption = lambda payload: {s['caption']: s['id'] for s in payload['samples']}
    assert all(by_caption(base)[name] != by_caption(reverse)[name] for name in ('first', 'second'))
    assert len(shifted['samples']) == 2
    assert all(by_caption(base)[name] != by_caption(shifted)[name] for name in ('first', 'second'))
    assert metadata['samples'][0]['id'] != base['samples'][0]['id']
    assert metadata['samples'][1]['id'] == base['samples'][1]['id']
    assert _sha(audio) == _sha(right / 'tone.wav')
    assert moved['samples'][0]['id'] != base['samples'][0]['id']
    assert moved['samples'][0]['audio_path'] != base['samples'][0]['audio_path']


def test_real_session_distinguishes_source_metadata_and_real_path_changes(scenario, tmp_path):
    directory = tmp_path / 'mutable-source'
    audio = directory / 'tone.wav'
    _write_wav(audio, 10)
    fields = ['id', 'audio_path', 'caption']
    row = {'id': '', 'audio_path': 'tone.wav', 'caption': 'original caption'}
    manifest = directory / 'manifest.csv'
    _write_csv(manifest, fields, [row])

    def run(current_manifest, name):
        output = tmp_path / 'mutation-runs' / name / 'dataset.json'
        payload = dataset_module.build_acestep_dataset_json(
            current_manifest, output, dataset_name='mutations', for_cache_session=True,
        )
        assert not (output.parent / '.acestep-audio').exists()
        result = scenario.run(scenario.session(), dataset_json=str(output))
        assert result.producer_result['processed'] == result.producer_result['total'] == 1
        assert result.producer_result['failed'] == 0
        return payload, result.evidence.samples[0], result.read_sample(0)

    first_payload, first, first_data = run(manifest, 'first')
    # This intentional input edit occurs between completed Sessions, not during one.
    _write_wav(audio, 1000)
    second_payload, second, second_data = run(manifest, 'changed-audio')
    assert first_payload == second_payload
    assert first.identity.sample_id == second.identity.sample_id
    assert first.identity.source is not None and second.identity.source is not None
    assert first.identity.source.sha256 != second.identity.source.sha256
    assert first.sampling.seed == second.sampling.seed == _expected_seed(audio, 0)
    assert not torch.equal(first_data['target_latents'], second_data['target_latents'])

    changed_row = dict(row, caption='changed caption')
    _write_csv(manifest, fields, [changed_row])
    third_payload, third, third_data = run(manifest, 'changed-metadata')
    assert second_payload['samples'][0]['id'] != third_payload['samples'][0]['id']
    assert second.identity.sample_id == third.identity.sample_id
    assert second.identity.source.sha256 == third.identity.source.sha256
    assert second.identity.sample_fields != third.identity.sample_fields
    assert second.prompt.text_tokens_sha256 != third.prompt.text_tokens_sha256
    assert second.sampling.seed == third.sampling.seed
    assert torch.equal(second_data['target_latents'], third_data['target_latents'])

    moved_dir = tmp_path / 'moved-source'
    moved_dir.mkdir()
    moved_audio = moved_dir / 'tone.wav'
    moved_audio.write_bytes(audio.read_bytes())
    moved_manifest = moved_dir / 'manifest.csv'
    _write_csv(moved_manifest, fields, [changed_row])
    fourth_payload, fourth, _ = run(moved_manifest, 'changed-path')
    assert third_payload['samples'][0]['id'] != fourth_payload['samples'][0]['id']
    assert third.identity.source.sha256 == fourth.identity.source.sha256
    assert third.identity.sample_id != fourth.identity.sample_id
    assert fourth.sampling.seed == _expected_seed(moved_audio, 0)
    assert third.sampling.seed != fourth.sampling.seed


def _runtime_config(tmp_path, vae, conditioning, reuse=True, rebuild=False):
    paths = []
    for name in ('left', 'right'):
        path = tmp_path / 'runtime-audio' / name / 'clip.wav'
        path.parent.mkdir(parents=True)
        path.write_bytes(name.encode('utf-8'))
        paths.append(path)
    manifest = tmp_path / 'runtime.csv'
    _write_csv(manifest, ['id', 'audio_path', 'caption'], [
        {'id': 'one', 'audio_path': str(paths[0]), 'caption': 'first'},
        {'id': 'two', 'audio_path': str(paths[1]), 'caption': 'second'},
    ])
    config = RunConfig.from_dict({
        'project_name': 'forwarding', 'output_dir': str(tmp_path / 'owned-runs'),
        'dataset': {'manifest_csv': str(manifest)},
        'trainer': {
            'checkpoints_dir': str(tmp_path / 'checkpoints'),
            'vendor_repo': str(tmp_path / 'ACE-Step-1.5'),
            'backend': 'acestep', 'precompute_vae_latents': vae,
            'precompute_conditioning_embeddings': conditioning,
            'precompute_reuse': reuse, 'precompute_rebuild': rebuild,
            'precompute_cache_dir': str(tmp_path / 'cache'),
        },
    })
    return config, paths


@pytest.mark.parametrize(('vae', 'conditioning', 'reuse', 'rebuild', 'expected'), [
    (False, False, True, False, False),
    (True, False, True, False, True),
    (False, True, True, False, True),
    (True, True, False, True, True),
])
def test_runtime_forwards_only_actual_ace_precompute_requests(
    tmp_path, monkeypatch, vae, conditioning, reuse, rebuild, expected,
):
    config, sources = _runtime_config(tmp_path, vae, conditioning, reuse, rebuild)
    assert bool(acestep_cache_requested(config)) is expected
    calls = []
    actual = runtime_prepare.build_acestep_dataset_json

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        return actual(*args, **kwargs)

    monkeypatch.setattr(runtime_prepare, 'build_acestep_dataset_json', spy)
    output = tmp_path / 'run' / 'dataset.json'
    payload = runtime_prepare.build_dataset_json(config, output)
    assert len(calls) == 1
    if expected:
        assert calls[0]['for_cache_session'] is True
        assert [s['audio_path'] for s in payload['samples']] == [str(p.resolve()) for p in sources]
        assert not (output.parent / '.acestep-audio').exists()
    else:
        assert 'for_cache_session' not in calls[0]
        assert (output.parent / '.acestep-audio').is_dir()
        assert all(Path(s['audio_path']).parts[0] == '.acestep-audio' for s in payload['samples'])


def test_runtime_does_not_opt_other_backends_into_session_mode(tmp_path, monkeypatch):
    config, _ = _runtime_config(tmp_path, True, True)
    config.trainer.backend = 'yue'
    calls = []
    actual = runtime_prepare.build_acestep_dataset_json

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        return actual(*args, **kwargs)

    monkeypatch.setattr(runtime_prepare, 'build_acestep_dataset_json', spy)
    output = tmp_path / 'other-backend' / 'dataset.json'
    runtime_prepare.build_dataset_json(config, output)
    assert len(calls) == 1 and 'for_cache_session' not in calls[0]
    assert (output.parent / '.acestep-audio').is_dir()


def _existing_json_config(tmp_path, source, *, cached):
    return RunConfig.from_dict({
        'project_name': 'external-json',
        'output_dir': str(tmp_path / 'owned-runs'),
        'dataset': {'dataset_json': str(source)},
        'trainer': {
            'checkpoints_dir': str(tmp_path / 'checkpoints'),
            'vendor_repo': str(tmp_path / 'ACE-Step-1.5'),
            'backend': 'acestep',
            'precompute_vae_latents': cached,
            'precompute_conditioning_embeddings': False,
        },
    })


@pytest.mark.parametrize('container', ('dict', 'list'))
@pytest.mark.parametrize('cached', (False, True))
def test_existing_dataset_json_rebases_only_consumed_references(
    tmp_path, monkeypatch, container, cached,
):
    from arrietty.training import acestep_cache_session as session_module

    base = tmp_path / 'external' / 'dataset'
    audio = {}
    for index, name in enumerate(('path', 'fallback', 'blank', 'absolute', 'absolute-fallback', 'decoy')):
        audio[name] = base / 'audio' / (name + '.wav')
        _write_wav(audio[name], 10 + index * 300)
    absolute_audio = str(base / 'audio' / '..' / 'audio' / 'absolute.wav')
    absolute_filename = str(base / 'audio' / '..' / 'audio' / 'absolute-fallback.wav')
    samples = [
        {'id': 'same', 'audio_path': 'audio/../audio/path.wav', 'filename': 'audio/decoy.wav',
         'caption': 'from path', 'opaque': {'nested': [1, 'unchanged']}},
        {'id': 'same', 'filename': 'audio/fallback.wav', 'caption': 'from filename'},
        {'id': '', 'audio_path': '', 'filename': 'audio/blank.wav', 'extra': True},
        {'id': 'absolute', 'audio_path': absolute_audio, 'filename': {'metadata': 'untouched'}},
        {'id': 'absolute-fallback', 'filename': absolute_filename, 'extra': None},
    ]
    original = (
        {'metadata': {'name': 'original', 'nested': {'keep': True}},
         'samples': samples, 'extra': {'header': ['unchanged']}}
        if container == 'dict' else samples
    )
    source = base / 'dataset.json'
    source.write_text(json.dumps(original, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    inputs = (source, *audio.values())
    before = {path: _sha(path) for path in inputs}
    config = _existing_json_config(tmp_path, source, cached=cached)
    assert bool(acestep_cache_requested(config)) is cached

    def forbidden(*args, **kwargs):
        pytest.fail('JSON copying invoked CSV projection, a Session, or its math policy')

    monkeypatch.setattr(runtime_prepare, 'build_acestep_dataset_json', forbidden)
    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', forbidden)
    monkeypatch.setattr(session_module, 'deterministic_math_policy', forbidden)
    cuda_before = torch.cuda.is_initialized()
    outputs = [tmp_path / 'owned-runs' / name / 'dataset.json' for name in ('one', 'two')]
    payloads = [runtime_prepare.build_dataset_json(config, output) for output in outputs]
    expected = json.loads(json.dumps(original))
    expected_samples = expected['samples'] if container == 'dict' else expected
    expected_samples[0]['audio_path'] = str(audio['path'].resolve())
    expected_samples[1]['audio_path'] = str(audio['fallback'].resolve())
    expected_samples[2]['audio_path'] = str(audio['blank'].resolve())
    expected_samples[4]['audio_path'] = absolute_filename
    assert payloads == [expected, expected]
    for output in outputs:
        assert json.loads(output.read_text(encoding='utf-8')) == expected
        assert not (output.parent / '.acestep-audio').exists()
    assert torch.cuda.is_initialized() == cuda_before
    assert {path: _sha(path) for path in inputs} == before


def test_configured_relative_json_uses_actual_sources_in_cpu_sessions(scenario, tmp_path):
    base = tmp_path / 'external-session'
    a, b, decoy = (base / 'audio' / name for name in ('a.wav', 'b.wav', 'decoy.wav'))
    for path, offset in ((a, 30), (b, 600), (decoy, 1500)):
        _write_wav(path, offset)
    original = {
        'metadata': {'name': 'relative JSON', 'tag_position': 'append', 'genre_ratio': 0, 'custom_tag': 'tag'},
        'extra': {'preserved': ['header']},
        'samples': [
            {'id': 'a', 'audio_path': 'audio/a.wav', 'filename': 'audio/decoy.wav',
             'caption': 'first', 'lyrics': '[Instrumental]', 'extra': {'keep': True}},
            {'id': 'b', 'filename': 'audio/b.wav', 'caption': 'second', 'lyrics': '[Instrumental]'},
        ],
    }
    source = base / 'dataset.json'
    source.write_text(json.dumps(original, indent=2) + '\n', encoding='utf-8')
    inputs = (source, a, b, decoy)
    before = {path: _sha(path) for path in inputs}
    config = _existing_json_config(tmp_path, source, cached=True)
    assert bool(acestep_cache_requested(config)) is True
    expected = json.loads(json.dumps(original))
    expected['samples'][0]['audio_path'] = str(a.resolve())
    expected['samples'][1]['audio_path'] = str(b.resolve())
    outputs = [tmp_path / 'owned-runs' / name / 'dataset.json' for name in ('one', 'two')]
    results, produced = [], []
    cuda_before = torch.cuda.is_initialized()
    for output in outputs:
        assert runtime_prepare.build_dataset_json(config, output) == expected
        assert json.loads(output.read_text(encoding='utf-8')) == expected
        assert scenario.producer._discover_audio_files(None, str(output)) == [a.resolve(), b.resolve()]
        result = scenario.run(scenario.session(), dataset_json=str(output))
        assert result.producer_result['processed'] == result.producer_result['total'] == 2
        assert result.producer_result['failed'] == 0
        assert len(result.sample_paths) == 2 and all(path.is_file() for path in result.sample_paths)
        assert result.evidence.dataset_header == {
            'metadata': original['metadata'], 'extra': original['extra'],
        }
        results.append(result)
        produced.append([result.read_sample(index) for index in range(2)])
        assert not (output.parent / '.acestep-audio').exists()
    assert set(results[0].sample_paths).isdisjoint(results[1].sample_paths)
    first_receipts, second_receipts = (result.evidence.samples for result in results)
    for index, (path, caption) in enumerate(((a, 'first'), (b, 'second'))):
        first, second = first_receipts[index], second_receipts[index]
        assert first.identity == second.identity
        assert first.identity.sample_fields['id'] == ('a', 'b')[index]
        assert first.identity.sample_fields['caption'] == caption
        assert first.identity.source is not None and first.identity.source.sha256 == _sha(path)
        source_key = hashlib.sha256(os.fsencode(str(path.resolve()))).hexdigest()
        assert first.identity.sample_id == f'discovery-{index:012d}-{source_key}'
        assert first.sampling == second.sampling
        assert first.sampling.seed == _expected_seed(path, index)
        assert first.sampling.rng_state_sha256 is not None
        assert first.prompt == second.prompt and first.transform == second.transform
        left, right = produced[0][index], produced[1][index]
        assert left['metadata']['caption'] == caption
        assert left.keys() == right.keys()
        for key in left:
            if isinstance(left[key], torch.Tensor):
                assert torch.equal(left[key], right[key])
            else:
                assert left[key] == right[key]
    assert _sha(a) != _sha(decoy)
    assert not torch.equal(produced[0][0]['target_latents'], produced[0][1]['target_latents'])
    assert torch.cuda.is_initialized() == cuda_before
    assert {path: _sha(path) for path in inputs} == before


@pytest.mark.parametrize('invalid', (
    None, 1, 'not a list', {}, {'samples': None}, {'samples': {}}, {'samples': 'not a list'},
    [None], ['not an object'],
    [{'audio_path': True, 'filename': 'valid.wav'}], [{'audio_path': 4}],
    [{'audio_path': 0}], [{'filename': False}], [{'audio_path': []}], [{'filename': {}}],
    [{'audio_path': ['valid.wav']}], [{'audio_path': {'path': 'valid.wav'}}],
    [{'filename': 4}], [{'audio_path': '', 'filename': ['valid.wav']}],
    [{'audio_path': 'bad' + chr(0) + '.wav'}], [{'filename': '/bad' + chr(0) + '.wav'}],
    [{'audio_path': 'valid.wav'}, {'filename': 4}],
))
def test_existing_json_rejects_malformed_rows_and_references(tmp_path, invalid):
    base = tmp_path / 'external-invalid'
    audio = base / 'valid.wav'
    _write_wav(audio, 12)
    source = base / 'dataset.json'
    source.write_text(json.dumps(invalid), encoding='utf-8')
    before = (_sha(source), _sha(audio))
    config = _existing_json_config(tmp_path, source, cached=True)
    output = tmp_path / 'owned-runs' / 'invalid' / 'dataset.json'
    with pytest.raises(ConfigError):
        runtime_prepare.build_dataset_json(config, output)
    assert (_sha(source), _sha(audio)) == before
    assert not output.parent.exists()


@pytest.mark.parametrize('samples', (
    [], [{}], [{'audio_path': ''}], [{'audio_path': '', 'filename': ''}],
    [{'audio_path': None, 'filename': None}],
))
def test_empty_json_does_not_become_audio_and_session_rejects_it(scenario, tmp_path, samples):
    from arrietty.training.acestep_cache_pipeline import CacheValidationError

    base = tmp_path / 'external-empty'
    base.mkdir()
    source = base / 'dataset.json'
    original = {
        'metadata': {'tag_position': 'append', 'genre_ratio': 0, 'custom_tag': 'tag'},
        'samples': samples,
    }
    source.write_text(json.dumps(original), encoding='utf-8')
    before = _sha(source)
    config = _existing_json_config(tmp_path, source, cached=True)
    output = tmp_path / 'owned-runs' / 'empty' / 'dataset.json'
    assert runtime_prepare.build_dataset_json(config, output) == original
    assert json.loads(output.read_text(encoding='utf-8')) == original
    with pytest.raises((CacheValidationError, ConfigError, RuntimeError, ValueError, FileNotFoundError)):
        scenario.run(scenario.session(), dataset_json=str(output))
    assert not list(scenario.root.glob('gen-*/manifest.json'))
    assert _sha(source) == before
    assert not (output.parent / '.acestep-audio').exists()


def test_missing_intermediate_component_does_not_invent_audio(tmp_path):
    base = tmp_path / 'external-missing'
    present = base / 'present.wav'
    _write_wav(present, 20)
    source = base / 'dataset.json'
    original = {'samples': [{'id': 'missing', 'audio_path': 'absent/../present.wav'}]}
    source.write_text(json.dumps(original), encoding='utf-8')
    before = (_sha(source), _sha(present))
    config = _existing_json_config(tmp_path, source, cached=True)
    output = tmp_path / 'owned-runs' / 'missing' / 'dataset.json'
    payload = runtime_prepare.build_dataset_json(config, output)
    reference = Path(payload['samples'][0]['audio_path'])
    assert reference.is_absolute() and reference.parts[-3:] == ('absent', '..', 'present.wav')
    assert not reference.exists() and not (base / 'absent').exists()
    assert json.loads(output.read_text(encoding='utf-8')) == payload
    assert (_sha(source), _sha(present)) == before
    assert not (output.parent / '.acestep-audio').exists()


@pytest.mark.parametrize('target', ('source', 'audio'))
def test_existing_json_output_cannot_overwrite_inputs(tmp_path, target):
    base = tmp_path / 'external-collision'
    audio = base / 'tone.wav'
    _write_wav(audio, 50)
    source = base / 'dataset.json'
    source.write_text(json.dumps({'samples': [{'id': 'one', 'filename': 'tone.wav'}]}), encoding='utf-8')
    before = (_sha(source), _sha(audio))
    config = _existing_json_config(tmp_path, source, cached=True)
    output = source if target == 'source' else audio
    with pytest.raises(ConfigError, match='overwrite'):
        runtime_prepare.build_dataset_json(config, output)
    assert (_sha(source), _sha(audio)) == before
    assert not (base / '.acestep-audio').exists()


def test_non_ace_existing_json_keeps_copy_behavior(tmp_path):
    base = tmp_path / 'external-other'
    audio = base / 'tone.wav'
    _write_wav(audio, 70)
    source = base / 'dataset.json'
    original = {'samples': [{'id': 'one', 'audio_path': 'tone.wav'}], 'extra': {'keep': True}}
    source.write_text(json.dumps(original), encoding='utf-8')
    before = (_sha(source), _sha(audio))
    config = _existing_json_config(tmp_path, source, cached=True)
    config.trainer.backend = 'yue'
    output = tmp_path / 'owned-runs' / 'other' / 'dataset.json'
    assert runtime_prepare.build_dataset_json(config, output) == original
    assert json.loads(output.read_text(encoding='utf-8')) == original
    assert (_sha(source), _sha(audio)) == before


def test_uncached_host_protocol_uses_legacy_aliases_without_session_or_math(
    corpus, scenario, tmp_path, monkeypatch,
):
    from arrietty.training import acestep as host
    from arrietty.training import acestep_cache_session as session_module

    bridge, configured = _protocol_helpers()
    config, managed = configured(tmp_path, scenario)
    config.dataset.manifest_csv = corpus.manifest
    config.trainer.precompute_vae_latents = False
    config.trainer.precompute_conditioning_embeddings = False
    before = _corpus_snapshot(corpus)

    def forbidden(*args, **kwargs):
        pytest.fail('uncached preprocessing used a cache Session or its math policy')

    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', forbidden)
    monkeypatch.setattr(session_module, 'deterministic_math_policy', forbidden)
    calls, observations = [], []
    bridge(monkeypatch, calls, observations)
    prior = torch.are_deterministic_algorithms_enabled()
    host.execute_acestep_training(managed, config)
    assert len(calls) == 2 and not observations
    assert not any(arg.startswith('--arrietty-') for command in calls for arg in command)
    assert torch.are_deterministic_algorithms_enabled() == prior
    payload = json.loads(managed.record.dataset_json.read_text(encoding='utf-8'))
    samples = payload['samples']
    assert len(samples) == 5 and len({s['filename'] for s in samples}) == 5
    assert (managed.record.output_dir / '.acestep-audio').is_dir()
    for sample in samples:
        alias = managed.record.output_dir / sample['audio_path']
        assert alias.parent == managed.record.output_dir / '.acestep-audio' and alias.is_file()
    outputs = list(managed.record.tensor_dir.glob('*.pt'))
    assert len(outputs) == 5 and not list(managed.record.tensor_dir.glob('*.tmp.pt'))
    observed = {}
    for path in outputs:
        metadata = torch.load(path, map_location='cpu', weights_only=True)['metadata']
        observed[metadata['filename']] = metadata['caption']
    assert observed == {sample['filename']: sample['caption'] for sample in samples}
    assert {'Alpha first', 'Alpha second', 'Beta caption'} <= set(observed.values())
    assert not list(managed.record.output_dir.glob('.acestep-handoff-*'))
    assert _corpus_snapshot(corpus) == before
