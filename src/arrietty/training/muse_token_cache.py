'''Muse-owned cache for tokenized inputs, not language-model embeddings.

A compatible external fast-tokenizer adapter may declare the contract below.
It promises that its callable is deterministic and determined by its serialized
backend, captured wrapper settings, and adapter revision, with HuggingFace fast
call semantics. This declaration and a serialized graph are not independent
attestation of the loaded object. Unrecognized wrappers and stochastic or
unknown preprocessing bypass the cache.
'''
from __future__ import annotations

import hashlib
from importlib import metadata
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
import uuid


NAMESPACE = 'muse-tokenized-inputs-v1'
MANIFEST_FORMAT = 'arrietty.muse.tokenized-inputs'
MANIFEST_VERSION = 1
DEFAULT_TRANSFORM_REVISION = 'muse-messages-tokenized-inputs-v1'
COMPATIBLE_FAST_CONTRACT = 'muse-serialized-fast-v1'
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_INT64_MAX = (1 << 63) - 1
_GENERATION = re.compile(r'g-([0-9]{20})-([0-9a-f]{32})')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_KEYS = {'input_ids', 'attention_mask', 'labels'}
_SCHEMA = {
    'name': 'muse-tokenized-inputs', 'version': 1,
    'keys': ['attention_mask', 'input_ids', 'labels'],
    'token_type': 'nonnegative-int64', 'lengths': 'equal-and-at-most-max_length',
    'attention_mask': 'all-ones', 'labels': 'equal-input_ids',
}
_MISSING = object()


class _Unsupported(Exception):
    pass


class _Rejected(Exception):
    pass


class _PublicationFailure(Exception):
    def __init__(self, message, attempted):
        super().__init__(message)
        self.attempted = attempted


def _explain(exc):
    return (type(exc).__name__ + ': ' + str(exc))[:400]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON object key')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('invalid JSON constant: ' + value)


def _parse_json(raw):
    return json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def read_messages_snapshot(path: Path, tokenizer):
    '''Read the source once, then render every row once from those bytes.'''
    with path.open('rb') as handle:
        before = os.fstat(handle.fileno())
        raw = handle.read()
        after = os.fstat(handle.fileno())
    current = path.stat()

    def stamp(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    if stamp(before) != stamp(after) or stamp(after) != stamp(current) or len(raw) != before.st_size:
        raise OSError(f'Muse dataset changed while being read: {path}')
    formatted = []
    with io.StringIO(raw.decode('utf-8'), newline=None) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get('messages') if isinstance(row, dict) else None
            if not isinstance(messages, list) or not messages:
                raise ValueError(f'{path}:{line_number}: messages must be a non-empty list')
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            if type(text) is not str:
                raise ValueError(f'{path}:{line_number}: chat template must return a string')
            formatted.append(text)
    if not formatted:
        raise ValueError(f'Muse dataset is empty: {path}')
    return raw, formatted


def _state(value, depth=0):
    '''Encode relevant wrapper state without silently stringifying opaque objects.'''
    if depth > 80:
        raise _Unsupported('tokenizer configuration nesting is too deep')
    if type(value) in (type(None), bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise _Unsupported('non-finite tokenizer configuration')
        return value
    if isinstance(value, Path):
        return {'$path': str(value)}
    if isinstance(value, list):
        return [_state(item, depth + 1) for item in value]
    if isinstance(value, tuple):
        return {'$tuple': [_state(item, depth + 1) for item in value]}
    if isinstance(value, dict):
        if any(type(key) not in (str, int) for key in value):
            raise _Unsupported('unsupported tokenizer configuration key')
        pairs = [[_state(key, depth + 1), _state(item, depth + 1)] for key, item in value.items()]
        pairs.sort(key=lambda pair: _canonical(pair[0]))
        return {'$mapping': pairs}
    if type(value).__name__ == 'AddedToken':
        names = ('content', 'single_word', 'lstrip', 'rstrip', 'normalized', 'special')
        if any(not hasattr(value, name) for name in names):
            raise _Unsupported('incomplete AddedToken state')
        return {'$added_token': {name: _state(getattr(value, name), depth + 1) for name in names}}
    raise _Unsupported('opaque tokenizer configuration value: ' + type(value).__name__)


_RANDOM_SKIP = {
    'vocab', 'merges', 'added_tokens', 'added_tokens_decoder', 'additional_special_tokens',
    'special_tokens_map', 'special_tokens_map_extended', 'all_special_tokens', 'chat_template',
}


def _check_randomness(value, where, depth=0):
    if depth > 80:
        raise _Unsupported('tokenizer preprocessing nesting is too deep')
    if isinstance(value, dict):
        for name, child in value.items():
            if type(name) is not str:
                continue
            key = name.lower()
            if key in _RANDOM_SKIP:
                continue
            if key in {'dropout', 'bpe_dropout'} and child is not None:
                if type(child) not in (int, float) or not math.isfinite(child) or child != 0:
                    raise _Unsupported(f'{where}: nonzero or unknown {name}')
            if key in {'enable_sampling', 'sampling', 'sample', 'do_sample', 'use_sampling', 'stochastic', 'randomize'}:
                if child is not None and child is not False:
                    raise _Unsupported(f'{where}: stochastic or unknown {name}')
            if key in {'nbest_size', 'n_best_size'} and child is not None:
                if type(child) is not int or child not in (0, 1):
                    raise _Unsupported(f'{where}: stochastic or unknown {name}')
            if key in {'random', 'random_seed', 'random_state', 'random_sampling'} and child is not None:
                raise _Unsupported(f'{where}: unknown random preprocessing {name}')
            if isinstance(child, (dict, list, tuple)):
                _check_randomness(child, where + '.' + name, depth + 1)
    elif isinstance(value, (list, tuple)):
        for child in value:
            if isinstance(child, (dict, list, tuple)):
                _check_randomness(child, where, depth + 1)


_NORMALIZERS = {
    'Sequence', 'BertNormalizer', 'Strip', 'StripAccents', 'NFD', 'NFKD', 'NFC', 'NFKC',
    'Lowercase', 'Nmt', 'Replace', 'Prepend', 'Precompiled', 'ByteLevel',
}
_PRETOKENIZERS = {
    'Sequence', 'BertPreTokenizer', 'ByteLevel', 'CharDelimiterSplit', 'Digits', 'Metaspace',
    'Punctuation', 'Split', 'UnicodeScripts', 'Whitespace', 'WhitespaceSplit', 'FixedLength',
}
_PROCESSORS = {'Sequence', 'BertProcessing', 'RobertaProcessing', 'TemplateProcessing', 'ByteLevel'}
_DECODERS = {
    'Sequence', 'ByteLevel', 'WordPiece', 'Metaspace', 'CTC', 'BPE', 'BPEDecoder',
    'Replace', 'Strip', 'Fuse', 'ByteFallback',
}


def _component(value, allowed, sequence_key, role):
    if value is None:
        return
    if type(value) is not dict or value.get('type') not in allowed:
        raise _Unsupported('unknown or incomplete backend ' + role)
    if value['type'] == 'Sequence':
        children = value.get(sequence_key)
        if type(children) is not list:
            raise _Unsupported('incomplete backend ' + role + ' sequence')
        for child in children:
            _component(child, allowed, sequence_key, role)


def _validate_graph(graph):
    fields = {
        'version', 'truncation', 'padding', 'added_tokens', 'normalizer', 'pre_tokenizer',
        'post_processor', 'decoder', 'model',
    }
    if type(graph) is not dict or set(graph) != fields or graph.get('version') != '1.0':
        raise _Unsupported('unknown or incomplete serialized backend graph')
    if type(graph['added_tokens']) is not list or type(graph['model']) is not dict:
        raise _Unsupported('incomplete serialized backend model or added tokens')
    model = graph['model']
    kind = model.get('type')
    if kind not in {'BPE', 'WordPiece', 'WordLevel', 'Unigram'}:
        raise _Unsupported('unknown backend model or nondeterministic preprocessing')
    vocab = model.get('vocab')
    if kind == 'Unigram':
        if type(vocab) is not list or not vocab:
            raise _Unsupported('incomplete Unigram vocabulary')
    elif type(vocab) is not dict or not vocab:
        raise _Unsupported('incomplete backend vocabulary')
    if kind == 'BPE' and (type(model.get('merges')) is not list or 'dropout' not in model):
        raise _Unsupported('incomplete BPE merges or dropout state')
    _component(graph['normalizer'], _NORMALIZERS, 'normalizers', 'normalizer')
    _component(graph['pre_tokenizer'], _PRETOKENIZERS, 'pretokenizers', 'pre-tokenizer')
    _component(graph['post_processor'], _PROCESSORS, 'processors', 'post-processor')
    _component(graph['decoder'], _DECODERS, 'decoders', 'decoder')
    _check_randomness(graph, 'backend')


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


_ASSET_PATH_KEYS = {
    'name_or_path', '_name_or_path', 'pretrained_model_name_or_path', 'tokenizer_file',
    'vocab_file', 'merges_file', 'sp_model_file', 'model_file', 'special_tokens_map_file',
    'added_tokens_file',
}
_RUNTIME_NAMES = (
    'padding_side', 'truncation_side', 'model_max_length', 'model_input_names',
    'special_tokens_map_extended', 'all_special_ids', 'all_special_tokens', 'chat_template',
    'add_bos_token', 'add_eos_token', 'add_prefix_space', 'do_lower_case', 'legacy',
    'split_special_tokens', 'clean_up_tokenization_spaces',
)
_REQUIRED_RUNTIME = set(_RUNTIME_NAMES[:8])


def _capture_tokenizer_impl(tokenizer, declared_revision):
    cls = type(tokenizer)
    hf_fast = cls.__module__.startswith('transformers.') and any(
        base.__module__ == 'transformers.tokenization_utils_fast' and base.__name__ == 'PreTrainedTokenizerFast'
        for base in cls.__mro__
    )
    adapter = getattr(tokenizer, 'muse_token_cache_contract', None) == COMPATIBLE_FAST_CONTRACT
    if getattr(tokenizer, 'is_fast', False) is not True or not (hf_fast or adapter):
        raise _Unsupported('opaque or unsupported tokenizer wrapper; vocabulary alone is insufficient')
    adapter_revision = None
    if not hf_fast:
        adapter_revision = getattr(tokenizer, 'muse_token_cache_adapter_revision', None)
        if type(adapter_revision) is not str or not adapter_revision.strip():
            raise _Unsupported('compatible fast adapter requires an explicit implementation revision')
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    serialized = backend.to_str() if backend is not None else None
    if type(serialized) is not str:
        raise _Unsupported('fast tokenizer backend serialization is unavailable')
    raw_graph = serialized.encode('utf-8')
    graph = _parse_json(raw_graph)
    _validate_graph(graph)
    init = getattr(tokenizer, 'init_kwargs', None)
    if type(init) is not dict or any(type(key) is not str for key in init):
        raise _Unsupported('complete tokenizer init configuration is unavailable')
    filtered_init = {key: value for key, value in init.items() if key not in _ASSET_PATH_KEYS}
    runtime = {}
    for name in _RUNTIME_NAMES:
        value = getattr(tokenizer, name, _MISSING)
        if value is not _MISSING:
            runtime[name] = value
    missing = _REQUIRED_RUNTIME - set(runtime)
    if missing:
        raise _Unsupported('missing tokenizer runtime settings: ' + ', '.join(sorted(missing)))
    if runtime['padding_side'] not in ('left', 'right') or runtime['truncation_side'] not in ('left', 'right'):
        raise _Unsupported('unknown tokenizer padding or truncation side')
    if type(runtime['model_max_length']) is not int or runtime['model_max_length'] < 0:
        raise _Unsupported('unknown tokenizer model_max_length')
    if not isinstance(runtime['model_input_names'], (list, tuple)):
        raise _Unsupported('unknown tokenizer model input names')
    if type(runtime['special_tokens_map_extended']) is not dict:
        raise _Unsupported('unknown special token configuration')
    if not isinstance(runtime['all_special_ids'], (list, tuple)) or not isinstance(runtime['all_special_tokens'], (list, tuple)):
        raise _Unsupported('unknown special token IDs or strings')
    _check_randomness(filtered_init, 'init')
    _check_randomness(runtime, 'runtime')
    versions = {
        'transformers': _version('transformers'), 'tokenizers': _version('tokenizers'),
        'jinja2': _version('jinja2'),
        'python': sys.implementation.name + '-' + '.'.join(str(part) for part in sys.version_info[:3]),
    }
    if hf_fast and (versions['transformers'] is None or versions['tokenizers'] is None):
        raise _Unsupported('HuggingFace fast tokenizer implementation versions are unavailable')
    resolved = None
    for candidate in (getattr(tokenizer, '_commit_hash', None), init.get('_commit_hash'), init.get('revision')):
        if candidate is not None:
            if type(candidate) is not str or not candidate.strip():
                raise _Unsupported('invalid resolved tokenizer revision')
            resolved = candidate
            break
    # HuggingFace fast calls explicitly set truncation and disable padding for this
    # producer. Those backend fields are transient mutations from previous calls.
    # Preserve the raw graph digest as evidence, and bind every other graph field
    # plus the explicit call policy and current padding/truncation sides.
    effective_graph = dict(graph)
    effective_graph['truncation'] = None
    effective_graph['padding'] = None
    graph_sha = _sha(_canonical(effective_graph))
    init_sha = _sha(_canonical(_state(filtered_init)))
    runtime_sha = _sha(_canonical(_state(runtime)))
    kind = 'huggingface-fast' if hf_fast else 'declared-compatible-fast-adapter'
    snapshot = {
        'kind': kind, 'class': cls.__module__ + '.' + cls.__qualname__,
        'adapter_revision': adapter_revision, 'effective_backend_sha256': graph_sha,
        'init_config_sha256': init_sha, 'runtime_settings_sha256': runtime_sha,
        'versions': versions, 'declared_revision': declared_revision, 'resolved_revision': resolved,
        'backend_override_policy': 'explicit-truncation-and-default-no-padding-v1',
    }
    evidence = {
        'status': 'valid', 'kind': kind, 'serialized_graph_sha256': _sha(raw_graph),
        'effective_graph_sha256': graph_sha, 'init_config_sha256': init_sha,
        'runtime_settings_sha256': runtime_sha, 'versions': versions,
        'reason': 'Graph and selected wrapper state captured; transient backend padding/truncation are overridden by the call. This is not independent attestation.',
    }
    return snapshot, evidence, resolved


def _capture_tokenizer(tokenizer, declared_revision):
    try:
        return _capture_tokenizer_impl(tokenizer, declared_revision)
    except _Unsupported:
        raise
    except Exception as exc:
        raise _Unsupported('could not capture complete tokenizer state: ' + _explain(exc)) from exc


def validate_examples(examples, expected_count, max_length):
    if type(examples) is not list or len(examples) != expected_count:
        raise ValueError('token payload example count differs from the formatted input')
    for index, record in enumerate(examples):
        if type(record) is not dict or set(record) != _KEYS:
            raise ValueError(f'token record {index} has missing or unexpected keys')
        ids, mask, labels = record['input_ids'], record['attention_mask'], record['labels']
        if type(ids) is not list or type(mask) is not list or type(labels) is not list:
            raise ValueError(f'token record {index} arrays must be lists')
        if len(ids) > max_length or len(mask) != len(ids) or len(labels) != len(ids):
            raise ValueError(f'token record {index} has invalid or overlong arrays')
        for token, label in zip(ids, labels):
            if type(token) is not int or token < 0 or token > _INT64_MAX:
                raise ValueError(f'token record {index} has an invalid token ID')
            if type(label) is not int or label != token:
                raise ValueError(f'token record {index} labels differ from input IDs')
        if any(type(item) is not int or item != 1 for item in mask):
            raise ValueError(f'token record {index} attention mask is not all integer ones')


def _read_file(path, limit, label):
    if path.is_symlink() or not path.is_file():
        raise _Rejected(label + ' is missing or is not a regular file')
    with path.open('rb') as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise _Rejected(label + ' exceeds its permitted size')
    return raw


def _read_generation_checked(directory, identity, max_length):
    if directory.is_symlink() or not directory.is_dir():
        raise _Rejected('generation is not a regular directory')
    raw_manifest = _read_file(directory / 'manifest.json', _MAX_MANIFEST_BYTES, 'manifest')
    manifest = _parse_json(raw_manifest)
    if type(manifest) is not dict:
        raise _Rejected('manifest is not an object')
    version = manifest.get('version')
    if type(version) is int and version > MANIFEST_VERSION:
        raise _Rejected(f'unsupported future token-cache manifest version {version}')
    if type(version) is not int or version != MANIFEST_VERSION:
        raise _Rejected('unsupported or invalid token-cache manifest version')
    names = {
        'format', 'version', 'product', 'generation', 'identity', 'identity_sha256',
        'example_count', 'schema', 'payload', 'normalized_tokens_sha256',
    }
    if set(manifest) != names or manifest['format'] != MANIFEST_FORMAT:
        raise _Rejected('manifest fields or format are unrecognized')
    if manifest['product'] != 'tokenized_inputs':
        raise _Rejected('manifest product is not tokenized_inputs')
    if manifest['generation'] != directory.name:
        raise _Rejected('manifest generation differs from its directory')
    stored_identity = _canonical(manifest['identity'])
    if manifest['identity_sha256'] != _sha(stored_identity) or stored_identity != _canonical(identity):
        raise _Rejected('manifest identity or identity digest differs from the request')
    count = identity['example_count']
    if type(manifest['example_count']) is not int or manifest['example_count'] != count:
        raise _Rejected('manifest example count differs from the request')
    if _canonical(manifest['schema']) != _canonical(_SCHEMA):
        raise _Rejected('manifest schema differs from the producer-owned schema')
    payload = manifest['payload']
    if type(payload) is not dict or set(payload) != {'file', 'sha256', 'bytes'} or payload['file'] != 'tokens.json':
        raise _Rejected('payload declaration is malformed')
    size = payload['bytes']
    digest = payload['sha256']
    if type(size) is not int or size < 0 or type(digest) is not str or _SHA256.fullmatch(digest) is None:
        raise _Rejected('payload size or SHA-256 is invalid')
    if size > 256 + count * (128 + 45 * max_length):
        raise _Rejected('payload exceeds the producer schema size bound')
    raw_payload = _read_file(directory / 'tokens.json', size, 'payload')
    if len(raw_payload) != size or _sha(raw_payload) != digest:
        raise _Rejected('payload size or SHA-256 mismatch')
    examples = _parse_json(raw_payload)
    try:
        validate_examples(examples, count, max_length)
    except ValueError as exc:
        raise _Rejected('expected token schema: ' + str(exc)) from exc
    normalized = _sha(_canonical(examples))
    if manifest['normalized_tokens_sha256'] != normalized:
        raise _Rejected('normalized token digest mismatch')
    return examples, {'sha256': digest, 'bytes': size, 'normalized_tokens_sha256': normalized}


def _read_generation(directory, identity, max_length):
    try:
        return _read_generation_checked(directory, identity, max_length)
    except _Rejected:
        raise
    except (OSError, ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise _Rejected('corrupt or unreadable generation: ' + _explain(exc)) from exc


def _find_candidate(directory):
    try:
        mode = directory.lstat().st_mode
    except FileNotFoundError:
        return None, 'no generation in the versioned namespace; legacy .pt files are not read'
    except OSError as exc:
        return None, 'cache lookup I/O: ' + _explain(exc)
    if not stat.S_ISDIR(mode):
        return None, 'identity path is not a regular directory; existing bytes are preserved'
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        return None, 'cache lookup I/O: ' + _explain(exc)
    candidates = [entry for entry in entries if _GENERATION.fullmatch(entry.name)]
    if not candidates:
        if entries:
            return None, 'no recognized generation; unknown entries and legacy .pt files are preserved'
        return None, 'no generation in the versioned namespace; legacy .pt files are not read'
    return max(candidates, key=lambda entry: entry.name), None


def _write_new(path, raw):
    with path.open('xb') as handle:
        if handle.write(raw) != len(raw):
            raise OSError('short cache write')
        handle.flush()
        os.fsync(handle.fileno())


def _publish(directory, identity, examples, max_length):
    attempted = None
    temporary = None
    temporary_owned = False
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise OSError('identity path is not a regular directory')
        timestamps = []
        for entry in directory.iterdir():
            match = _GENERATION.fullmatch(entry.name)
            if match:
                timestamps.append(int(match.group(1)))
        timestamp = max(time.time_ns(), max(timestamps, default=0) + 1)
        if timestamp >= 10 ** 20:
            raise OSError('generation timestamp range exhausted')
        for _ in range(8):
            name = f'g-{timestamp:020d}-{uuid.uuid4().hex}'
            candidate = directory / name
            try:
                candidate.mkdir()
            except FileExistsError:
                continue
            attempted = candidate
            break
        if attempted is None:
            raise OSError('could not reserve a fresh generation')
        payload_raw = _canonical(examples)
        payload_sha = _sha(payload_raw)
        _write_new(attempted / 'tokens.json', payload_raw)
        manifest = {
            'format': MANIFEST_FORMAT, 'version': MANIFEST_VERSION, 'product': 'tokenized_inputs',
            'generation': attempted.name, 'identity': identity, 'identity_sha256': _sha(_canonical(identity)),
            'example_count': identity['example_count'], 'schema': _SCHEMA,
            'payload': {'file': 'tokens.json', 'sha256': payload_sha, 'bytes': len(payload_raw)},
            'normalized_tokens_sha256': payload_sha,
        }
        manifest_raw = _canonical(manifest)
        if len(manifest_raw) > _MAX_MANIFEST_BYTES:
            raise OSError('manifest exceeds size limit')
        temporary = attempted / ('.manifest-' + uuid.uuid4().hex + '.tmp')
        with temporary.open('xb') as handle:
            temporary_owned = True
            if handle.write(manifest_raw) != len(manifest_raw):
                raise OSError('short manifest write')
            handle.flush()
            os.fsync(handle.fileno())
        # Linking publishes a complete manifest atomically without replacing any
        # pre-existing destination. Only our private temporary alias is removed.
        os.link(temporary, attempted / 'manifest.json')
        loaded, evidence = _read_generation(attempted, identity, max_length)
        if _canonical(loaded) != payload_raw:
            raise _Rejected('published payload readback differs from the producer output')
        return str(attempted), evidence
    except (OSError, ValueError, TypeError, RecursionError, OverflowError, _Rejected) as exc:
        raise _PublicationFailure(_explain(exc), str(attempted) if attempted else None) from exc
    finally:
        if temporary_owned:
            try:
                temporary.unlink()
            except OSError:
                pass


class TokenCache:
    def __init__(self, cache_dir, source, formatted, tokenizer, max_length, *, tokenizer_revision, transform_revision):
        if type(max_length) is not int or max_length < 0:
            raise ValueError('max_length must be a nonnegative integer')
        if tokenizer_revision is not None and (type(tokenizer_revision) is not str or not tokenizer_revision.strip()):
            raise ValueError('tokenizer_revision must be a nonempty string or None')
        if type(transform_revision) is not str or not transform_revision.strip():
            raise ValueError('transform_revision must be a nonempty string')
        self.max_length = max_length
        self.count = len(formatted)
        self.tokenizer_revision = tokenizer_revision
        self.identity = None
        self.tokenizer_snapshot = None
        self.directory = None
        source_sha = _sha(source)
        formatted_sha = _sha(_canonical(formatted))
        self.report = {
            'product': 'tokenized_inputs', 'decision': 'bypassed', 'status': 'unknown',
            'verified': False, 'payload_verified': False, 'identity_sha256': None,
            'input_binding': {
                'status': 'valid', 'source_sha256': source_sha, 'formatted_sha256': formatted_sha,
                'example_count': self.count, 'normalized_tokens_sha256': None,
                'reason': 'One source snapshot and its actual rendered strings are used for lookup and build.',
            },
            'payload_integrity': {'status': 'unknown', 'reason': 'no persisted payload verified'},
            'expected_schema': {'status': 'unknown', 'example_count': self.count, 'max_length': max_length},
            'tokenizer_behavior': {'status': 'unknown', 'reason': 'tokenizer state not captured'},
            'tokenizer_revision': {
                'status': 'valid' if tokenizer_revision else 'unknown', 'declared': tokenizer_revision,
                'resolved': None, 'reason': 'A captured declaration is not independent loaded-object attestation.',
            },
            'transform': {
                'status': 'valid', 'revision': transform_revision, 'max_length': max_length,
                'truncation': True, 'add_special_tokens': False, 'padding': 'fast-tokenizer default false',
            },
            'loaded_object_provenance': {
                'status': 'unknown',
                'reason': 'Serialization and revision declarations do not independently attest the loaded tokenizer. LM weights do not produce this payload.',
            },
            'candidate': None, 'published': None, 'attempted_generation': None,
            'rejection_reason': None, 'bypass_reason': None,
        }
        if cache_dir is None:
            self.report['bypass_reason'] = 'cache disabled: no cache directory'
            return
        try:
            snapshot, evidence, resolved = _capture_tokenizer(tokenizer, tokenizer_revision)
        except _Unsupported as exc:
            self.report['tokenizer_behavior']['reason'] = str(exc)
            self.report['bypass_reason'] = 'unsupported or stochastic tokenizer: ' + str(exc)
            return
        self.tokenizer_snapshot = snapshot
        self.report['tokenizer_behavior'] = evidence
        self.report['tokenizer_revision'].update({
            'status': 'valid' if tokenizer_revision or resolved else 'unknown', 'resolved': resolved,
        })
        self.identity = {
            'format': 'muse.tokenized-inputs.identity', 'version': 1, 'product': 'tokenized_inputs',
            'source_sha256': source_sha, 'formatted_sha256': formatted_sha, 'example_count': self.count,
            'tokenizer': snapshot,
            'transform': {
                'revision': transform_revision, 'max_length': max_length, 'truncation': True,
                'add_special_tokens': False, 'padding': 'fast-default-false',
                'attention_mask': 'ones', 'labels': 'copy-input-ids',
            },
        }
        identity_sha = _sha(_canonical(self.identity))
        self.report['identity_sha256'] = identity_sha
        self.directory = Path(cache_dir) / NAMESPACE / identity_sha

    def skip_lookup(self, reason):
        if self.identity is not None:
            self.report['rejection_reason'] = reason

    def _verified(self, decision, evidence, reason):
        self.report['decision'] = decision
        self.report['payload_verified'] = True
        self.report['payload_integrity'] = {
            'status': 'valid', 'sha256': evidence['sha256'], 'bytes': evidence['bytes'], 'reason': reason,
        }
        self.report['expected_schema'] = {
            'status': 'valid', 'contract': _SCHEMA['name'], 'example_count': self.count,
            'max_length': self.max_length, 'reason': 'Actual token records checked against the producer-owned schema.',
        }
        self.report['input_binding']['normalized_tokens_sha256'] = evidence['normalized_tokens_sha256']
        self.report['bypass_reason'] = None

    def lookup(self):
        if self.identity is None:
            return None
        candidate, reason = _find_candidate(self.directory)
        if candidate is None:
            self.report['rejection_reason'] = reason
            return None
        self.report['candidate'] = str(candidate)
        try:
            examples, evidence = _read_generation(candidate, self.identity, self.max_length)
        except _Rejected as exc:
            self.report['rejection_reason'] = str(exc)
            return None
        self._verified('reused', evidence, 'Manifest, payload size and SHA-256 verified on read.')
        return examples

    def store(self, examples, tokenizer):
        validate_examples(examples, self.count, self.max_length)
        normalized = _sha(_canonical(examples))
        self.report['input_binding']['normalized_tokens_sha256'] = normalized
        self.report['expected_schema'] = {
            'status': 'valid', 'contract': _SCHEMA['name'], 'example_count': self.count,
            'max_length': self.max_length, 'reason': 'In-memory producer output checked against the expected schema.',
        }
        if self.identity is None:
            return
        try:
            after, evidence, _ = _capture_tokenizer(tokenizer, self.tokenizer_revision)
        except _Unsupported as exc:
            self.report['tokenizer_behavior']['status'] = 'unknown'
            self.report['bypass_reason'] = 'tokenizer state unavailable after tokenization: ' + str(exc)
            return
        self.report['tokenizer_behavior']['post_build_serialized_graph_sha256'] = evidence['serialized_graph_sha256']
        if after != self.tokenizer_snapshot:
            self.report['tokenizer_behavior']['status'] = 'unknown'
            self.report['bypass_reason'] = 'tokenizer behavior changed while tokenizing; output was not published'
            return
        try:
            published, verified = _publish(self.directory, self.identity, examples, self.max_length)
        except _PublicationFailure as exc:
            self.report['attempted_generation'] = exc.attempted
            self.report['bypass_reason'] = 'cache publication or readback failed: ' + str(exc)
            return
        self.report['published'] = published
        self._verified('built', verified, 'Published manifest and payload were read back and verified.')
