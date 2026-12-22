from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import types

import pytest

from arrietty.training import muse_token_cache as cache_module
from arrietty.training.muse_train import MessagesDataset, main


_VOCAB = {char: index + 1 for index, char in enumerate('abcdefghijklmnopqrstuvwxyz0123456789 :|')}
_VOCAB.update({'[UNK]': 0, 'ab': 100, 'bc': 101})


class _Backend:
    def __init__(self, merges=('a b',), dropout=None):
        self.graph = {
            'version': '1.0', 'truncation': None, 'padding': None,
            'added_tokens': [{'id': 0, 'content': '[UNK]', 'single_word': False, 'lstrip': False,
                              'rstrip': False, 'normalized': False, 'special': True}],
            'normalizer': {'type': 'Lowercase'}, 'pre_tokenizer': None,
            'post_processor': None, 'decoder': None,
            'model': {
                'type': 'BPE', 'dropout': dropout, 'unk_token': '[UNK]',
                'continuing_subword_prefix': None, 'end_of_word_suffix': None,
                'fuse_unk': False, 'byte_fallback': False, 'ignore_merges': False,
                'vocab': dict(_VOCAB), 'merges': list(merges),
            },
        }

    def to_str(self):
        return json.dumps(self.graph, sort_keys=True, separators=(',', ':'))


class _Tokenizer:
    is_fast = True
    muse_token_cache_contract = cache_module.COMPATIBLE_FAST_CONTRACT
    muse_token_cache_adapter_revision = 'fixture-fast-v1'
    padding_side = 'right'
    truncation_side = 'right'
    model_max_length = 1024
    model_input_names = ['input_ids', 'attention_mask']
    special_tokens_map_extended = {'unk_token': '[UNK]'}
    all_special_ids = [0]
    all_special_tokens = ['[UNK]']
    pad_token_id = 0
    eos_token = '[UNK]'

    def __init__(self, *, merges=('a b',), template='template-v1', prefix='chat', reject=False, dropout=None):
        self.backend_tokenizer = _Backend(merges, dropout)
        self.chat_template = template
        self.prefix = prefix
        self.reject = reject
        self.init_kwargs = {'model_max_length': 1024, 'revision': 'fixture-tokenizer-r1'}
        self.formatted = []
        self.encode_calls = 0

    def get_vocab(self):
        return dict(self.backend_tokenizer.graph['model']['vocab'])

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {'tokenize': False, 'add_generation_prompt': False}
        text = self.prefix + '|' + '|'.join(message['content'] for message in messages)
        self.formatted.append(text)
        return text

    def __call__(self, text, **kwargs):
        self.encode_calls += 1
        if self.reject:
            raise AssertionError('a cache hit must not tokenize')
        assert kwargs['truncation'] is True
        assert kwargs['add_special_tokens'] is False
        symbols = list(text.lower())
        for merge in self.backend_tokenizer.graph['model']['merges']:
            left, right = merge.split(' ', 1)
            merged = []
            index = 0
            while index < len(symbols):
                if index + 1 < len(symbols) and symbols[index] == left and symbols[index + 1] == right:
                    merged.append(left + right)
                    index += 2
                else:
                    merged.append(symbols[index])
                    index += 1
            symbols = merged
        vocab = self.backend_tokenizer.graph['model']['vocab']
        return {'input_ids': [vocab.get(symbol, 0) for symbol in symbols][:kwargs['max_length']]}

    def save_pretrained(self, *_args, **_kwargs):
        pass


def _source(path):
    rows = [
        {'messages': [{'role': 'user', 'content': 'ab cab'}]},
        {'messages': [{'role': 'user', 'content': 'bc abc'}]},
    ]
    path.write_text(''.join(json.dumps(row) + chr(10) for row in rows), encoding='utf-8')
    return path


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _directory_bytes(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}


def test_cross_instance_hit_formats_once_and_returns_long_tensors(tmp_path, monkeypatch):
    import torch

    source = _source(tmp_path / 'train.jsonl')
    original = source.read_bytes()
    opened = []
    original_open = Path.open

    def counting_open(path, *args, **kwargs):
        if path == source:
            opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', counting_open)
    first_tokenizer = _Tokenizer()
    first = MessagesDataset(source, first_tokenizer, 32, cache_dir=tmp_path / 'cache')
    assert len(opened) == 1
    assert len(first_tokenizer.formatted) == 2
    assert first_tokenizer.encode_calls == 2
    second_tokenizer = _Tokenizer(reject=True)
    second = MessagesDataset(source, second_tokenizer, 32, cache_dir=tmp_path / 'cache')
    assert len(opened) == 2
    assert len(second_tokenizer.formatted) == 2
    assert second_tokenizer.encode_calls == 0
    assert first.examples == second.examples
    assert first.cache_report['decision'] == 'built'
    assert second.cache_report['decision'] == 'reused'
    assert second.cache_report['candidate'] == first.cache_report['published']
    assert second.cache_report['published'] is None
    assert second.cache_report['payload_integrity']['status'] == 'valid'
    assert second.cache_report['expected_schema']['status'] == 'valid'
    assert second.cache_report['input_binding']['source_sha256'] == _digest(original)
    assert second.cache_report['input_binding']['normalized_tokens_sha256']
    assert second.cache_report['tokenizer_revision']['resolved'] == 'fixture-tokenizer-r1'
    assert second.cache_report['loaded_object_provenance']['status'] == 'unknown'
    assert second.cache_report['status'] == 'unknown' and not second.cache_report['verified']
    assert second.cache_report['payload_verified']
    item = second[0]
    assert set(item) == {'input_ids', 'attention_mask', 'labels'}
    assert all(value.dtype == torch.long for value in item.values())
    assert item['input_ids'].tolist() == second.examples[0]['input_ids']
    assert item['labels'].tolist() == item['input_ids'].tolist()
    assert item['attention_mask'].tolist() == [1] * len(item['input_ids'])
    with original_open(source, 'rb') as handle:
        assert handle.read() == original


@pytest.mark.parametrize('change', [
    'source', 'max_length', 'tokenizer_revision', 'transform_revision', 'merges',
    'chat_template', 'formatted_text', 'truncation_side', 'special_tokens', 'adapter_revision',
])
def test_independent_identity_dimensions_invalidate(tmp_path, change):
    source = _source(tmp_path / 'train.jsonl')
    original = source.read_bytes()
    cache = tmp_path / 'cache'
    first_tokenizer = _Tokenizer()
    first = MessagesDataset(source, first_tokenizer, 8, cache_dir=cache,
                            tokenizer_revision='r1', transform_revision='t1')
    second_tokenizer = _Tokenizer(
        merges=('b c',) if change == 'merges' else ('a b',),
        template='template-v2' if change == 'chat_template' else 'template-v1',
        prefix='different' if change == 'formatted_text' else 'chat',
    )
    if change == 'source':
        source.write_bytes(original + bytes([10]))
    if change == 'truncation_side':
        second_tokenizer.truncation_side = 'left'
    if change == 'special_tokens':
        second_tokenizer.special_tokens_map_extended = {'unk_token': '[UNK]', 'pad_token': '[UNK]'}
    if change == 'adapter_revision':
        second_tokenizer.muse_token_cache_adapter_revision = 'fixture-fast-v2'
    before_second = source.read_bytes()
    second = MessagesDataset(
        source, second_tokenizer, 9 if change == 'max_length' else 8, cache_dir=cache,
        tokenizer_revision='r2' if change == 'tokenizer_revision' else 'r1',
        transform_revision='t2' if change == 'transform_revision' else 't1',
    )
    assert first_tokenizer.get_vocab() == second_tokenizer.get_vocab()
    assert second_tokenizer.encode_calls == 2
    assert second.cache_report['decision'] == 'built'
    assert second.cache_report['identity_sha256'] != first.cache_report['identity_sha256']
    assert second.cache_report['published'] != first.cache_report['published']
    if change == 'formatted_text':
        assert second.cache_report['input_binding']['formatted_sha256'] != first.cache_report['input_binding']['formatted_sha256']
    else:
        assert second.cache_report['input_binding']['formatted_sha256'] == first.cache_report['input_binding']['formatted_sha256']
    assert source.read_bytes() == before_second


def test_weight_only_change_does_not_bind_model_files(tmp_path):
    source = _source(tmp_path / 'train.jsonl')
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    weights = model_dir / 'model.safetensors'
    weights.write_bytes(b'first fake weights')
    first_tokenizer = _Tokenizer()
    first_tokenizer.init_kwargs['name_or_path'] = str(model_dir)
    first = MessagesDataset(source, first_tokenizer, 32, cache_dir=tmp_path / 'cache')
    weights.write_bytes(b'different fake weights')
    second_tokenizer = _Tokenizer(reject=True)
    second_tokenizer.init_kwargs['name_or_path'] = str(tmp_path / 'another-model-location')
    second = MessagesDataset(source, second_tokenizer, 32, cache_dir=tmp_path / 'cache')
    assert second.cache_report['decision'] == 'reused'
    assert second.cache_report['candidate'] == first.cache_report['published']
    assert second_tokenizer.encode_calls == 0


def test_source_snapshot_drives_both_identity_and_build(tmp_path):
    source = _source(tmp_path / 'train.jsonl')
    original = source.read_bytes()
    replacement = (json.dumps({'messages': [{'role': 'user', 'content': 'replacement'}]}) + chr(10)).encode()

    class _ChangingSource(_Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            if not self.formatted:
                source.write_bytes(replacement)
            return super().apply_chat_template(messages, **kwargs)

    tokenizer = _ChangingSource()
    first = MessagesDataset(source, tokenizer, 32, cache_dir=tmp_path / 'cache')
    assert first.cache_report['input_binding']['source_sha256'] == _digest(original)
    assert len(tokenizer.formatted) == 2 and 'bc abc' in tokenizer.formatted[1]
    assert len(first) == 2
    second = MessagesDataset(source, _ChangingSource(), 32, cache_dir=tmp_path / 'cache')
    assert second.cache_report['input_binding']['source_sha256'] == _digest(replacement)
    assert second.cache_report['identity_sha256'] != first.cache_report['identity_sha256']
    assert len(second) == 1


def test_transient_backend_padding_and_truncation_do_not_destroy_hits(tmp_path):
    source = _source(tmp_path / 'train.jsonl')

    class _MutatingBackend(_Tokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            self.backend_tokenizer.graph['truncation'] = {'max_length': kwargs['max_length'], 'direction': 'Right'}
            self.backend_tokenizer.graph['padding'] = None
            return result

    tokenizer = _MutatingBackend()
    first = MessagesDataset(source, tokenizer, 16, cache_dir=tmp_path / 'cache')
    assert first.cache_report['decision'] == 'built'
    tokenizer.reject = True
    second = MessagesDataset(source, tokenizer, 16, cache_dir=tmp_path / 'cache')
    assert second.cache_report['decision'] == 'reused'
    assert tokenizer.encode_calls == 2
    assert first.cache_report['tokenizer_behavior']['serialized_graph_sha256'] != second.cache_report['tokenizer_behavior']['serialized_graph_sha256']
    assert first.cache_report['tokenizer_behavior']['effective_graph_sha256'] == second.cache_report['tokenizer_behavior']['effective_graph_sha256']


def test_behavior_drift_during_build_is_not_published(tmp_path):
    source = _source(tmp_path / 'train.jsonl')

    class _Drifting(_Tokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            self.backend_tokenizer.graph['model']['merges'] = ['b c']
            return result

    data = MessagesDataset(source, _Drifting(), 16, cache_dir=tmp_path / 'cache')
    assert data.cache_report['decision'] == 'bypassed'
    assert 'changed while tokenizing' in data.cache_report['bypass_reason']
    assert data.cache_report['published'] is None
    assert not (tmp_path / 'cache').exists()


def test_builtin_fast_shape_is_supported_without_model_imports(tmp_path, monkeypatch):
    source = _source(tmp_path / 'train.jsonl')
    original_version = cache_module.metadata.version

    def version(name):
        if name in ('transformers', 'tokenizers'):
            return 'fixture-version'
        return original_version(name)

    monkeypatch.setattr(cache_module.metadata, 'version', version)

    class _FastBase:
        pass

    _FastBase.__name__ = 'PreTrainedTokenizerFast'
    _FastBase.__module__ = 'transformers.tokenization_utils_fast'

    class _BuiltinFast(_Tokenizer, _FastBase):
        __module__ = 'transformers.models.fixture.tokenization_fixture_fast'
        muse_token_cache_contract = None

    first = MessagesDataset(source, _BuiltinFast(), 16, cache_dir=tmp_path / 'cache')
    second = MessagesDataset(source, _BuiltinFast(reject=True), 16, cache_dir=tmp_path / 'cache')
    assert first.cache_report['tokenizer_behavior']['kind'] == 'huggingface-fast'
    assert first.cache_report['decision'] == 'built'
    assert second.cache_report['decision'] == 'reused'


def test_opaque_vocab_only_tokenizer_bypasses_and_retokenizes(tmp_path):
    source = _source(tmp_path / 'train.jsonl')

    class _Opaque:
        def __init__(self):
            self.calls = 0

        def get_vocab(self):
            return {'ab': 1}

        def apply_chat_template(self, messages, **_kwargs):
            return messages[0]['content']

        def __call__(self, _text, **_kwargs):
            self.calls += 1
            return {'input_ids': [1]}

    first_tokenizer, second_tokenizer = _Opaque(), _Opaque()
    first = MessagesDataset(source, first_tokenizer, 8, cache_dir=tmp_path / 'cache')
    second = MessagesDataset(source, second_tokenizer, 8, cache_dir=tmp_path / 'cache')
    assert first_tokenizer.calls == second_tokenizer.calls == 2
    for dataset in (first, second):
        assert dataset.cache_report['decision'] == 'bypassed'
        assert dataset.cache_report['tokenizer_behavior']['status'] == 'unknown'
        assert dataset.cache_report['payload_integrity']['status'] == 'unknown'
        assert dataset.cache_report['expected_schema']['status'] == 'valid'
        assert not dataset.cache_report['verified']
        assert 'vocabulary alone' in dataset.cache_report['bypass_reason']
    assert not (tmp_path / 'cache').exists()


@pytest.mark.parametrize('kind', ['dropout', 'unknown_component', 'sampling', 'incomplete_graph'])
def test_stochastic_or_unknown_preprocessing_bypasses(tmp_path, kind):
    source = _source(tmp_path / 'train.jsonl')
    tokenizer = _Tokenizer(dropout=0.2 if kind == 'dropout' else None)
    if kind == 'unknown_component':
        tokenizer.backend_tokenizer.graph['pre_tokenizer'] = {'type': 'RandomAugmentation'}
    elif kind == 'sampling':
        tokenizer.init_kwargs['sp_model_kwargs'] = {'enable_sampling': True, 'nbest_size': -1}
    elif kind == 'incomplete_graph':
        backend = tokenizer.backend_tokenizer
        original_to_str = backend.to_str

        def incomplete_to_str():
            snapshot = json.loads(original_to_str())
            del snapshot['model']['merges']
            return json.dumps(snapshot, sort_keys=True, separators=(',', ':'))

        backend.to_str = incomplete_to_str
        assert backend.graph['model']['merges'] == ['a b']
        exposed = json.loads(backend.to_str())
        assert 'merges' not in exposed['model']
        exposed['model']['merges'] = list(backend.graph['model']['merges'])
        assert exposed == backend.graph
    outputs = []
    for expected_calls in (2, 4):
        data = MessagesDataset(source, tokenizer, 8, cache_dir=tmp_path / 'cache')
        assert tokenizer.encode_calls == expected_calls
        assert data.cache_report['decision'] == 'bypassed'
        assert data.cache_report['status'] == 'unknown'
        assert data.cache_report['tokenizer_behavior']['status'] == 'unknown'
        assert data.cache_report['payload_integrity']['status'] == 'unknown'
        assert data.cache_report['expected_schema']['status'] == 'valid'
        assert data.cache_report['candidate'] is None
        assert data.cache_report['published'] is None
        assert not data.cache_report['verified']
        assert not data.cache_report['payload_verified']
        if kind == 'incomplete_graph':
            assert 'incomplete BPE merges or dropout state' in data.cache_report['bypass_reason']
        assert not (tmp_path / 'cache').exists()
        outputs.append(data.examples)
    if kind == 'incomplete_graph':
        assert backend.graph['model']['merges'] == ['a b']
        assert outputs[0] == outputs[1]
        assert outputs[0][0]['input_ids'] == [
            _VOCAB[symbol] for symbol in ('c', 'h', 'a', 't', '|', 'ab', ' ', 'c')
        ]


def _rewrite_generation(directory, case):
    manifest_path = directory / 'manifest.json'
    payload_path = directory / 'tokens.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    records = json.loads(payload_path.read_text(encoding='utf-8'))
    record = records[0]
    if case == 'missing_key':
        del record['labels']
    elif case == 'extra_key':
        record['extra'] = []
    elif case == 'negative':
        record['input_ids'][0] = record['labels'][0] = -1
    elif case == 'bool':
        record['input_ids'][0] = record['labels'][0] = True
    elif case == 'float':
        record['input_ids'][0] = record['labels'][0] = 1.0
    elif case == 'mask':
        record['attention_mask'][0] = 0
    elif case == 'labels':
        record['labels'][0] += 1
    elif case == 'unequal_lengths':
        record['attention_mask'].pop()
    elif case == 'overlong':
        record['input_ids'] = [1] * 9
        record['attention_mask'] = [1] * 9
        record['labels'] = [1] * 9
    elif case == 'count':
        records.pop()
    elif case == 'schema':
        manifest['schema']['name'] = 'wrong-schema'
    elif case == 'product':
        manifest['product'] = 'embeddings'
    payload = json.dumps(records, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')
    manifest['payload']['bytes'] = len(payload)
    manifest['payload']['sha256'] = _digest(payload)
    manifest['normalized_tokens_sha256'] = '0' * 64 if case == 'normalized_digest' else _digest(payload)
    payload_path.write_bytes(payload)
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode('ascii'))


@pytest.mark.parametrize('case', [
    'missing_key', 'extra_key', 'negative', 'bool', 'float', 'mask', 'labels',
    'unequal_lengths', 'overlong', 'count', 'schema', 'product', 'normalized_digest',
])
def test_wrong_schema_or_product_rebuilds_without_overwriting(tmp_path, case):
    source = _source(tmp_path / 'train.jsonl')
    original_source = source.read_bytes()
    cache = tmp_path / 'cache'
    first = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache)
    bad = Path(first.cache_report['published'])
    _rewrite_generation(bad, case)
    preserved = _directory_bytes(bad)
    tokenizer = _Tokenizer()
    rebuilt = MessagesDataset(source, tokenizer, 8, cache_dir=cache)
    assert tokenizer.encode_calls == 2
    assert rebuilt.cache_report['decision'] == 'built'
    assert rebuilt.cache_report['candidate'] == str(bad)
    assert rebuilt.cache_report['rejection_reason']
    assert rebuilt.cache_report['published'] != str(bad)
    assert _directory_bytes(bad) == preserved
    assert rebuilt.examples == first.examples
    assert source.read_bytes() == original_source
    hit = MessagesDataset(source, _Tokenizer(reject=True), 8, cache_dir=cache)
    assert hit.cache_report['decision'] == 'reused'
    assert hit.cache_report['candidate'] == rebuilt.cache_report['published']
    assert _directory_bytes(bad) == preserved


@pytest.mark.parametrize('damage', ['truncated', 'missing_manifest', 'missing_payload'])
def test_corrupt_or_incomplete_generation_is_preserved(tmp_path, damage):
    source = _source(tmp_path / 'train.jsonl')
    cache = tmp_path / 'cache'
    first = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache)
    bad = Path(first.cache_report['published'])
    if damage == 'truncated':
        payload = bad / 'tokens.json'
        payload.write_bytes(payload.read_bytes()[:3])
    elif damage == 'missing_manifest':
        (bad / 'manifest.json').unlink()
    else:
        (bad / 'tokens.json').unlink()
    (bad / 'unknown.payload').write_bytes(b'unknown bytes')
    preserved = _directory_bytes(bad)
    rebuilt = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache)
    assert rebuilt.cache_report['decision'] == 'built'
    assert rebuilt.cache_report['candidate'] == str(bad)
    assert rebuilt.cache_report['rejection_reason']
    assert rebuilt.cache_report['published'] != str(bad)
    assert _directory_bytes(bad) == preserved
    hit = MessagesDataset(source, _Tokenizer(reject=True), 8, cache_dir=cache)
    assert hit.cache_report['decision'] == 'reused'


def test_future_and_legacy_payloads_are_never_loaded_or_overwritten(tmp_path, monkeypatch):
    import torch

    source = _source(tmp_path / 'train.jsonl')
    cache = tmp_path / 'cache'
    cache.mkdir()
    legacy = cache / 'legacy.pt'
    legacy.write_bytes(b'not a pickle and never load this')

    def forbidden(*_args, **_kwargs):
        raise AssertionError('Muse token cache must not use torch serialization')

    monkeypatch.setattr(torch, 'load', forbidden)
    monkeypatch.setattr(torch, 'save', forbidden)
    first = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache)
    assert 'legacy .pt' in first.cache_report['rejection_reason']
    future = Path(first.cache_report['published'])
    manifest_path = future / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['version'] = 999
    manifest['future_extension'] = {'unknown': True}
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    preserved = _directory_bytes(future)
    tokenizer = _Tokenizer()
    rebuilt = MessagesDataset(source, tokenizer, 8, cache_dir=cache)
    assert tokenizer.encode_calls == 2
    assert rebuilt.cache_report['decision'] == 'built'
    assert 'future' in rebuilt.cache_report['rejection_reason']
    assert rebuilt.cache_report['candidate'] == str(future)
    assert rebuilt.cache_report['published'] != str(future)
    assert _directory_bytes(future) == preserved
    assert legacy.read_bytes() == b'not a pickle and never load this'


def test_readonly_publication_is_visible_and_never_a_false_hit(tmp_path, monkeypatch):
    source = _source(tmp_path / 'train.jsonl')
    good_cache = tmp_path / 'good'
    first = MessagesDataset(source, _Tokenizer(), 8, cache_dir=good_cache)

    def deny_link(*_args, **_kwargs):
        raise PermissionError('read-only cache test')

    monkeypatch.setattr(cache_module.os, 'link', deny_link)
    hit = MessagesDataset(source, _Tokenizer(reject=True), 8, cache_dir=good_cache)
    assert hit.cache_report['decision'] == 'reused'
    assert hit.cache_report['candidate'] == first.cache_report['published']
    readonly = tmp_path / 'readonly'
    first_tokenizer = _Tokenizer()
    unsaved = MessagesDataset(source, first_tokenizer, 8, cache_dir=readonly)
    assert unsaved.cache_report['decision'] == 'bypassed'
    assert unsaved.cache_report['published'] is None
    assert 'read-only' in unsaved.cache_report['bypass_reason']
    assert unsaved.cache_report['payload_integrity']['status'] == 'unknown'
    attempted = Path(unsaved.cache_report['attempted_generation'])
    preserved = _directory_bytes(attempted)
    assert 'manifest.json' not in preserved
    second_tokenizer = _Tokenizer()
    second = MessagesDataset(source, second_tokenizer, 8, cache_dir=readonly)
    assert second_tokenizer.encode_calls == 2
    assert second.cache_report['decision'] == 'bypassed'
    assert second.cache_report['candidate'] == str(attempted)
    assert _directory_bytes(attempted) == preserved


def test_forced_rebuild_and_train_validation_isolation(tmp_path):
    source = _source(tmp_path / 'train.jsonl')
    cache = tmp_path / 'cache'
    train = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache)
    validation = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache / 'validation')
    assert train.cache_report['decision'] == validation.cache_report['decision'] == 'built'
    assert train.cache_report['published'] != validation.cache_report['published']
    old_train = Path(train.cache_report['published'])
    preserved = _directory_bytes(old_train)
    rebuilt = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache, rebuild=True)
    assert rebuilt.cache_report['decision'] == 'built'
    assert rebuilt.cache_report['rejection_reason'] == 'rebuild requested'
    assert rebuilt.cache_report['published'] != str(old_train)
    assert _directory_bytes(old_train) == preserved
    no_reuse = MessagesDataset(source, _Tokenizer(), 8, cache_dir=cache, reuse=False)
    assert no_reuse.cache_report['decision'] == 'built'
    assert no_reuse.cache_report['rejection_reason'] == 'reuse disabled'
    assert no_reuse.cache_report['published'] != rebuilt.cache_report['published']
    assert MessagesDataset(source, _Tokenizer(reject=True), 8, cache_dir=cache).cache_report['candidate'] == no_reuse.cache_report['published']
    assert MessagesDataset(source, _Tokenizer(reject=True), 8, cache_dir=cache / 'validation').cache_report['candidate'] == validation.cache_report['published']


def test_invalid_producer_tokens_are_not_published(tmp_path):
    source = _source(tmp_path / 'train.jsonl')

    class _BadTokenizer(_Tokenizer):
        def __call__(self, _text, **_kwargs):
            return {'input_ids': [True]}

    with pytest.raises(ValueError, match='invalid token ID'):
        MessagesDataset(source, _BadTokenizer(), 8, cache_dir=tmp_path / 'cache')
    assert not (tmp_path / 'cache').exists()


def test_main_logs_actual_train_and_validation_cache_decisions(tmp_path, monkeypatch, capsys):
    import torch

    train = _source(tmp_path / 'train.jsonl')
    validation = _source(tmp_path / 'validation.jsonl')
    cache = tmp_path / 'cache'
    tokenizer = _Tokenizer()
    captures = []
    lifecycle = []
    failure = {'enabled': False}

    class _Model:
        def parameters(self):
            return iter([torch.nn.Parameter(torch.tensor(1.0))])

        def save_pretrained(self, *_args, **_kwargs):
            lifecycle.append('save')

    class _AutoTokenizer:
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return tokenizer

    class _AutoModel:
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return _Model()

    class _Trainer:
        def __init__(self, **kwargs):
            captures.append(kwargs)

        def train(self, **_kwargs):
            for callback in captures[-1]['callbacks']:
                if hasattr(callback, 'on_train_begin'):
                    callback.on_train_begin(None, None, None)
            if failure['enabled']:
                raise RuntimeError('training failed')

    transformers = types.ModuleType('transformers')
    transformers.AutoTokenizer = _AutoTokenizer
    transformers.AutoModelForCausalLM = _AutoModel
    transformers.DataCollatorForSeq2Seq = lambda *_args, **_kwargs: object()
    transformers.TrainingArguments = lambda **_kwargs: object()
    transformers.TrainerCallback = type('TrainerCallback', (), {})
    transformers.Trainer = _Trainer
    peft = types.ModuleType('peft')
    peft.LoraConfig = lambda **_kwargs: object()
    peft.get_peft_model = lambda model, _config: model
    quantization = types.ModuleType('arrietty.training.frozen_quantization')
    quantization.quantize_frozen_linears_with_policy = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setitem(sys.modules, 'peft', peft)
    monkeypatch.setitem(sys.modules, 'arrietty.training.frozen_quantization', quantization)
    from arrietty.training import model_optimization
    def open_session(_model, config, **kwargs):
        assert kwargs['mode'] == 'train' and kwargs['device'].type == 'cpu'
        if config.trainer.quantization_mode == 'convrot8':
            assert config.trainer.quantize_frozen_only
            lifecycle.append('quant-open')
            return types.SimpleNamespace(close=lambda: lifecycle.append('quant-close'))
        lifecycle.append('open')
        return types.SimpleNamespace(close=lambda: lifecycle.append('close'))
    monkeypatch.setattr(model_optimization, 'optimize_loaded_model', open_session)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(sys, 'argv', [
        'muse-train', '--model', 'unused-local-model', '--train-jsonl', str(train),
        '--validation-jsonl', str(validation), '--output-dir', str(tmp_path / 'out'),
        '--target-modules', 'q_proj', '--rank', '4', '--alpha', '8', '--dropout', '0',
        '--epochs', '1', '--learning-rate', '0.001', '--weight-decay', '0',
        '--max-grad-norm', '1', '--batch-size', '1', '--gradient-accumulation', '1',
        '--warmup-steps', '0', '--scheduler-type', 'constant', '--logging-steps', '1',
        '--save-every', '0', '--workers', '0', '--max-length', '12', '--precision', 'fp32',
        '--precompute-inputs', '--precompute-cache-dir', str(cache), '--precompute-reuse',
    ])
    prefix = '[muse-token-cache] '

    def events():
        return [json.loads(line[len(prefix):]) for line in capsys.readouterr().out.splitlines() if line.startswith(prefix)]

    main()
    built = events()
    assert [event['dataset'] for event in built] == ['train', 'validation']
    assert all(event['product'] == 'tokenized_inputs' and event['decision'] == 'built' for event in built)
    assert all(event['loaded_object_provenance'] == 'unknown' for event in built)
    assert built[0]['published'] != built[1]['published']
    assert captures[-1]['train_dataset'].cache_report['published'] == built[0]['published']
    assert captures[-1]['eval_dataset'].cache_report['published'] == built[1]['published']
    tokenizer.reject = True
    main()
    reused = events()
    assert [event['decision'] for event in reused] == ['reused', 'reused']
    assert [event['candidate'] for event in reused] == [event['published'] for event in built]
    assert lifecycle == ['open', 'save', 'close', 'open', 'save', 'close']
    failure['enabled'] = True
    sys.argv.extend(['--quantization-mode', 'convrot8', '--quantize-frozen-only'])
    with pytest.raises(RuntimeError, match='training failed'):
        main()
    assert lifecycle[-4:] == ['quant-open', 'open', 'close', 'quant-close']
