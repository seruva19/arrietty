from __future__ import annotations

import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from arrietty.config import ConfigError
from arrietty.training.review_store import validate_ref


_COMPONENTS = {'code', 'weights', 'adapter', 'samples'}
_HTTP_REFERENCE = re.compile(r'https?://[^\s<>"`]+', re.IGNORECASE)
_BAD_URL_ESCAPE = re.compile(r'%(?![0-9A-Fa-f]{2})')
_URL_ASCII = frozenset(
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    "-._~:/?#[]@!$&'()*+,;=%"
)
_ABSOLUTE = re.compile(r'(^|[^A-Za-z0-9_.-])/(?=\S|$)')
_WINDOWS_DRIVE = re.compile(r'(?<![A-Za-z0-9_])[A-Za-z]:/')
_MISSING = object()
_INVALID = object()
_LORA_SCOPE_REASON = (
    'Rank, alpha, and target modules are recorded run configuration declarations, '
    'not attestations of the selected checkpoint or its individual paired heads; '
    'checkpoint tensors were not inspected for these values.'
)


def portable_text(value: object, name: str, *, limit: int = 512,
                  allow_empty: bool = False, multiline: bool = False) -> str:
    """Keep HTTP(S) references as text; parsing never fetches them."""
    if not isinstance(value, str):
        raise ConfigError(f'{name} must be text.')
    text = value.strip()
    if (not text and not allow_empty) or len(text) > limit:
        raise ConfigError(f'{name} is empty or too long.')
    error = f'{name} must not contain an absolute path or URL with userinfo, or an invalid or unsupported URL.'
    if chr(92) in text:
        raise ConfigError(error)
    for char in text:
        code = ord(char)
        if ((code < 32 and not (multiline and char in {chr(9), chr(10)}))
                or code == 127 or 0xD800 <= code <= 0xDFFF):
            raise ConfigError(f'{name} contains unsupported characters.')

    def mask_reference(match: re.Match[str]) -> str:
        token = match.group(0)
        if _BAD_URL_ESCAPE.search(token) or any(
                ord(char) < 128 and char not in _URL_ASCII for char in token):
            return token
        try:
            parts = urlsplit(token)
            host = parts.hostname
            _ = parts.port
        except ValueError:
            return token
        if '@' in parts.netloc:
            raise ConfigError(error)
        if parts.scheme not in {'http', 'https'} or not parts.netloc or not host:
            return token
        return ' ' * len(token)

    # Mask for the path check only; the original URL text is returned unchanged.
    masked = _HTTP_REFERENCE.sub(mask_reference, text)
    if _WINDOWS_DRIVE.search(masked) or _ABSOLUTE.search(masked):
        raise ConfigError(error)
    return text


def validate_sample_refs(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list) or len(value) > 256:
        raise ConfigError('sample_refs must be a list of at most 256 references.')
    refs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {'run_id', 'artifact_id'}:
            raise ConfigError('Each sample reference must contain only run_id and artifact_id.')
        try:
            run_id, artifact_id = validate_ref(item['run_id'], item['artifact_id'])
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        pair = (run_id, artifact_id)
        if pair in seen:
            raise ConfigError('Duplicate sample reference.')
        seen.add(pair)
        refs.append({'run_id': run_id, 'artifact_id': artifact_id})
    return refs


def validate_component_terms(value: object) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or any(key not in _COMPONENTS for key in value):
        raise ConfigError('component_terms has unsupported fields.')
    return {key: portable_text(item, f'{key} terms', limit=2048, multiline=True)
            for key, item in value.items()}


def _document(root: Path, name: str, parser: Any) -> dict[str, Any] | None:
    path = root / name
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    try:
        if path.is_symlink():
            return None
        with os.fdopen(os.open(path, flags), 'rb') as stream:
            opened, current = os.fstat(stream.fileno()), path.lstat()
            if (not stat.S_ISREG(opened.st_mode) or opened.st_size > 1024 * 1024
                    or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
                return None
            data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            return None
        result = parser(data)
        return result if isinstance(result, dict) else None
    except (OSError, ValueError, TypeError, UnicodeError, yaml.YAMLError, RecursionError):
        return None


def read_run_metadata(root: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    return (_document(root, 'config.resolved.yaml', yaml.safe_load),
            _document(root, 'provenance.json', json.loads))


def _at(document: dict[str, Any] | None, path: tuple[str, ...]) -> Any:
    current: Any = document
    for part in path:
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _unknown(reason: str) -> dict[str, Any]:
    return {'status': 'unknown', 'source': None, 'reason': reason}


def _text(value: object) -> Any:
    try:
        return portable_text(value, 'recorded value', limit=512)
    except ConfigError:
        return _INVALID


def _rank(value: object) -> Any:
    return value if type(value) is int and value > 0 else _INVALID


def _positive(value: object) -> Any:
    if type(value) not in (int, float):
        return _INVALID
    try:
        return value if math.isfinite(value) and value > 0 else _INVALID
    except OverflowError:
        return _INVALID


def _targets(value: object) -> Any:
    if not isinstance(value, list) or not value:
        return _INVALID
    result = [_text(item) for item in value]
    return _INVALID if any(item is _INVALID for item in result) else result


def _field(candidates: list[tuple[str, dict[str, Any] | None, tuple[str, ...]]], normalizer: Any) -> dict[str, Any]:
    found: list[tuple[Any, str]] = []
    for label, document, path in candidates:
        raw = _at(document, path)
        if raw is _MISSING:
            continue
        value = normalizer(raw)
        if value is _INVALID:
            return _unknown('A recorded value is malformed or not portable.')
        found.append((value, label + ':' + '.'.join(path)))
    if not found:
        return _unknown('No readable, well-formed value was recorded.')
    if any(value != found[0][0] for value, _ in found[1:]):
        return _unknown('Recorded values conflict.')
    return {'status': 'declared', 'value': found[0][0], 'source': found[0][1],
            'verification': 'not_performed'}


def model_projection(config: dict[str, Any] | None, provenance: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    def cfg(*paths: tuple[str, ...]) -> list[tuple[str, dict[str, Any] | None, tuple[str, ...]]]:
        return [('resolved_config', config, path) for path in paths]

    def prov(*paths: tuple[str, ...]) -> list[tuple[str, dict[str, Any] | None, tuple[str, ...]]]:
        return [('recorded_provenance', provenance, path) for path in paths]

    backend_raw = _at(config, ('trainer', 'backend'))
    backend = _text(backend_raw)
    extra_rank: list[tuple[str, ...]] = []
    extra_alpha: list[tuple[str, ...]] = []
    extra_targets: list[tuple[str, ...]] = []
    if isinstance(backend, str) and isinstance(config, dict) and backend in config:
        extra_rank = [(backend, 'lora', 'rank'), (backend, 'lora_rank')]
        extra_alpha = [(backend, 'lora', 'alpha'), (backend, 'lora_alpha')]
        extra_targets = [(backend, 'lora', 'target_modules'), (backend, 'lora_target_modules')]
    model = {
        'backend': _field(cfg(('trainer', 'backend')) + prov(('backend',)), _text),
        'variant': _field(cfg(('trainer', 'model_variant'), ('model', 'variant'))
                          + prov(('model_variant',), ('base_model', 'variant')), _text),
        'revision': _field(cfg(('trainer', 'model_revision'), ('model', 'revision'))
                           + prov(('model_revision',), ('base_model', 'revision')), _text),
        'code_revision': _field(prov(('code_revision',), ('code', 'revision')), _text),
    }
    base = _at(provenance, ('base_model',))
    if (isinstance(base, dict) and base.get('digest_verified') is True
            and isinstance(base.get('digest_algorithm'), str)
            and base['digest_algorithm'].lower() == 'sha256'
            and isinstance(base.get('sha256'), str)
            and re.fullmatch(r'[0-9a-fA-F]{64}', base['sha256'])):
        model['base_model_sha256'] = {
            'status': 'declared', 'value': base['sha256'].lower(), 'source': 'recorded_provenance:base_model',
            'verification': 'producer_reported_verified',
            'reason': 'The exporter did not independently hash or load the base model.',
        }
    else:
        model['base_model_sha256'] = _unknown('No producer-recorded verified SHA-256 evidence; base files were not hashed or loaded.')
    lora = {
        'scope': 'recorded_run_configuration',
        'reason': _LORA_SCOPE_REASON,
        'rank': _field(cfg(('lora', 'rank'), ('lora', 'r'), ('trainer', 'lora', 'rank'),
                           ('trainer', 'lora_rank'), ('trainer', 'lora_r'), *extra_rank), _rank),
        'alpha': _field(cfg(('lora', 'alpha'), ('lora', 'lora_alpha'), ('trainer', 'lora', 'alpha'),
                            ('trainer', 'lora_alpha'), *extra_alpha), _positive),
        'target_modules': _field(cfg(('lora', 'target_modules'), ('trainer', 'lora', 'target_modules'),
                                     ('trainer', 'lora_target_modules'), ('trainer', 'target_modules'),
                                     *extra_targets), _targets),
    }
    return model, lora


def terms_for(component: str, provenance: dict[str, Any] | None, user_terms: dict[str, str]) -> dict[str, Any]:
    declarations: list[dict[str, str]] = []
    malformed = False
    recorded = _at(provenance, ('component_terms', component))
    if recorded is not _MISSING:
        try:
            declarations.append({'value': portable_text(recorded, 'recorded terms', limit=2048, multiline=True),
                                 'source': 'recorded_provenance'})
        except ConfigError:
            malformed = True
    if component in user_terms:
        declarations.append({'value': user_terms[component], 'source': 'user_declaration'})
    if not declarations:
        return _unknown('Component terms were missing, malformed, or not portable.')
    result: dict[str, Any] = {'status': 'declared', 'declarations': declarations,
                              'verification': 'not_performed',
                              'reason': 'Declarations do not establish or grant permission.'}
    if malformed:
        result['warning'] = 'A recorded declaration was malformed or not portable.'
    return result


def aggregate_sample_terms(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return _unknown('No samples were selected.')
    first = samples[0]['terms']
    if first.get('status') == 'declared' and all(sample['terms'] == first for sample in samples[1:]):
        return first
    return _unknown('No single declaration covers all selected samples; inspect each sample.')


def sample_provenance(item: dict[str, Any]) -> dict[str, Any]:
    raw = item.get('evaluation')
    if not isinstance(raw, dict):
        return _unknown('No recorded evaluation lineage was available.')
    fields: dict[str, Any] = {}
    for key in ('prompt_id', 'suite_id', 'suite_revision', 'source_case_id', 'source_case_revision',
                'checkpoint_identity', 'variant', 'base_identity', 'status'):
        if key in raw:
            value = _text(raw[key])
            if value is not _INVALID:
                fields[key] = value
    for key in ('seed', 'checkpoint_step'):
        if type(raw.get(key)) is int:
            fields[key] = raw[key]
    if not fields:
        return _unknown('Recorded evaluation lineage was malformed or not portable.')
    return {'status': 'declared', 'source': 'evaluation_outputs_index', 'fields': fields,
            'verification': 'producer_declaration_only',
            'reason': 'The exporter did not attest which model generated this sample.'}


def review_metadata(store: Any, workflow: str, refs: list[dict[str, str]]) -> dict[str, Any]:
    scope = {'kind': 'project-local', 'workflow': workflow}
    paired = {'status': 'not_included', 'reason': 'Paired decisions and blind mappings are not exported.'}
    if store is None:
        return {'status': 'unknown', 'scope': scope, 'reason': 'No review store was supplied.',
                'ratings': [], 'best': {'status': 'unknown'}, 'paired_decisions': paired}
    result = store.query([(ref['run_id'], ref['artifact_id'], workflow) for ref in refs])
    rows = result.get('ratings') if isinstance(result, dict) else None
    bests = result.get('bests') if isinstance(result, dict) else None
    if not isinstance(rows, list) or len(rows) != len(refs) or not isinstance(bests, list):
        raise ConfigError('Review snapshot did not match the selection.')
    ratings = []
    for ref, row in zip(refs, rows):
        if (not isinstance(row, dict) or row.get('run_id') != ref['run_id']
                or row.get('artifact_id') != ref['artifact_id'] or row.get('workflow') != workflow
                or type(row.get('version')) is not int or row['version'] < 0
                or (row.get('value') is not None and (type(row['value']) is not int or not 1 <= row['value'] <= 5))
                or row.get('source') not in {None, 'user', 'legacy'}):
            raise ConfigError('Review snapshot was malformed.')
        ratings.append({'ref': ref, 'version': row['version'], 'value': row.get('value'), 'source': row.get('source')})
    best: dict[str, Any] = {'status': 'no_samples_selected' if not refs else 'not_in_selection'}
    if refs:
        if len(bests) != 1 or not isinstance(bests[0], dict) or bests[0].get('workflow') != workflow:
            raise ConfigError('Review best snapshot was malformed.')
        row = bests[0]
        chosen = (row.get('run_id'), row.get('artifact_id'))
        if chosen in {(ref['run_id'], ref['artifact_id']) for ref in refs}:
            if type(row.get('version')) is not int or row.get('source') not in {'user', 'legacy'}:
                raise ConfigError('Review best snapshot was malformed.')
            best = {'status': 'selected', 'ref': {'run_id': chosen[0], 'artifact_id': chosen[1]},
                    'version': row['version'], 'source': row['source']}
    return {'status': 'known', 'scope': scope, 'ratings': ratings, 'best': best, 'paired_decisions': paired}


def model_card(manifest: dict[str, Any]) -> bytes:
    summary = {key: manifest[key] for key in ('source', 'samples', 'model', 'lora', 'component_terms',
                                              'license_note', 'review')}
    text = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    text = text.replace(chr(96), chr(92) + 'u0060')
    nl = chr(10)
    fence = chr(96) * 3
    return (('# Adapter package' + nl + nl
             + 'Recorded metadata and user declarations are not permission grants or model attestations.' + nl
             + _LORA_SCOPE_REASON + nl
             + 'SHA-256 digests establish exported bytes, not model quality or provenance.' + nl + nl
             + fence + 'json' + nl + text + nl + fence + nl).encode('utf-8'))
