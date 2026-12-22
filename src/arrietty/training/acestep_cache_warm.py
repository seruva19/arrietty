'''Managed warm reuse under the same cooperative local trust as the cold route.

The companion is outside the immutable generation. Its checksum detects damage,
not hostile rewriting. The generation manifest holds the captured evidence;
the companion binds that manifest, the managed profile, the selected trees,
the actual input facets, and the explicit recipe. No neural model is loaded by
the warm route, and no claim of loaded-model attestation is made.
'''
from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import sys
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import torch

from arrietty.cache_integrity import canonical_bytes, identity_digest, is_sha256, validate_identity
from arrietty.training.acestep_cache_assets import (
    MathPolicyRestoreError, MathPolicyUnavailable, deterministic_math_policy,
)
from arrietty.training.acestep_cache_handoff import (
    _json, _read_bytes, create_lookup_handoff,
)
from arrietty.training.acestep_cache_inputs import _watch, current_input_probe
from arrietty.training.acestep_cache_pipeline import (
    AceStepCacheStore, AudioTransform, CacheValidationError, CropReceipt,
    ExecutionReceipt, FileSnapshot, ProducerEvidence, PromptReceipt, SampleIdentity,
    SampleReceipt, SamplingReceipt, TensorReceipt, TORCH_INSPECTOR, FORMAT as GENERATION_FORMAT,
    VERSION as GENERATION_VERSION, _assess, _directory, _finish_read, _read_manifest_snapshot,
    _stamp, bind_generation_reader,
)
from arrietty.training.acestep_cache_profile import (
    ManagedProducerProfile, ManagedProfileCancelled, ManagedProfileChanged,
)
from arrietty.training.acestep_cache_protocol import CacheRequest, load_host_request, open_current_handoff
from arrietty.training.acestep_cache_selected_assets import (
    SelectedAssets, SelectedAssetsObserver, _managed_profile_identity,
    _valid_loading_summary, select_assets,
)
from arrietty.training.acestep_cache_session import SessionResult, _device_fingerprint, _known
from arrietty.training.cache_evidence import PreparedEvidenceChanged, RevisionEvidence


FORMAT = 'arrietty.acestep.managed-warm'
VERSION = 1
MAX_COMPANION_BYTES = 128 * 1024
_MAX_CANDIDATES = 512
_MAX_PROFILE_FILES = 1_000_000
_GEN = re.compile(r'gen-[0-9a-f]{32}')
_COMPANION = re.compile(r'warm-gen-[0-9a-f]{32}[.]json')
_ROLES = ('condition_encoder', 'vae', 'text_encoder', 'tokenizer', 'silence_latent')
_DIR_ROLES = _ROLES[:-1]
_RECIPE_KEYS = frozenset({'audio_dir', 'checkpoint_dir', 'variant', 'device', 'precision',
                          'max_duration', 'seed', 'chunk', 'overlap'})
_FIELDS = frozenset({'format', 'version', 'generation', 'manifest_sha256', 'identity_sha256',
                     'profile_sha256', 'recipe', 'selection_sha256', 'facets_sha256',
                     'discovery_sha256', 'num_samples', 'loading_info', 'sha256'})


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: Any) -> bool:
    return type(value) is str and is_sha256(value)


class _Poll:
    # current_input_probe converts ordinary callback exceptions to an
    # uncacheable result. Retain and re-raise the original control signal.
    def __init__(self, callback: Callable[[], Any] | None) -> None:
        self.callback = callback
        self.error: BaseException | None = None

    def __call__(self) -> bool:
        if self.error is not None:
            raise self.error
        if self.callback is None:
            return False
        try:
            value = self.callback()
            if type(value) is not bool:
                raise TypeError('cancel_check must return a bool')
            if value:
                raise ManagedProfileCancelled('managed warm validation cancelled')
            return False
        except BaseException as exc:
            self.error = exc
            raise


def _recipe(values: dict[str, Any]) -> dict[str, Any] | None:
    try:
        audio, checkpoint, variant = values['audio_dir'], values['checkpoint_dir'], values['variant']
        device, precision = values['device'], values['precision']
        duration, seed, chunk, overlap = (values['max_duration'], values['seed'],
                                          values['chunk'], values['overlap'])
    except (KeyError, TypeError):
        return None
    if (audio is not None and (type(audio) is not str or not audio or chr(0) in audio)):
        return None
    if any(type(v) is not str or not v.strip() or chr(0) in v for v in (checkpoint, variant)):
        return None
    if (type(device) is not str or not (device in ('cpu', 'cuda')
            or re.fullmatch(r'cuda:(?:0|[1-9][0-9]*)', device))):
        return None
    if precision not in ('fp32', 'fp16', 'bf16') or type(precision) is not str:
        return None
    if (type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
            or type(seed) is not int or not -(2**63) <= seed < 2**63
            or type(chunk) is not int or type(overlap) is not int
            or overlap < 0 or chunk <= 2 * overlap):
        return None
    return {'audio_dir': audio, 'checkpoint_dir': checkpoint, 'variant': variant,
            'device': device, 'precision': precision, 'max_duration': float(duration),
            'seed': seed, 'chunk': chunk, 'overlap': overlap}


def _request_recipe(request: CacheRequest) -> dict[str, Any] | None:
    p = request.preprocess
    return _recipe({'audio_dir': p.audio_dir, 'checkpoint_dir': p.checkpoint_dir,
                    'variant': p.variant, 'device': p.device, 'precision': p.precision,
                    'max_duration': p.max_duration, 'seed': p.seed,
                    'chunk': p.chunk, 'overlap': p.overlap})


def _selection_digest(selected: SelectedAssets) -> str | None:
    if (type(selected) is not SelectedAssets or selected.checkpoint is None or selected.unknown
            or set(selected.paths) != set(_ROLES) or set(selected.inventories) != set(_DIR_ROLES)):
        return None
    document = {'checkpoint': str(selected.checkpoint),
                'paths': {role: str(selected.paths[role]) for role in _ROLES},
                'inventories': {role: list(selected.inventories[role].files) for role in _DIR_ROLES}}
    return _sha(canonical_bytes(document))


def _selected_paths(selected: SelectedAssets) -> set[str]:
    paths = {str(selected.paths['silence_latent'])}
    for role in _DIR_ROLES:
        paths.update(str(selected.paths[role] / name) for name in selected.inventories[role].files)
    return paths


def _loading_complete(value: Any) -> bool:
    if (type(value) is not dict or set(value) != {'scope', 'status', 'roles'}
            or value['scope'] != 'loader-reported-completeness-only'
            or value['status'] != 'reported-complete' or type(value['roles']) is not dict
            or set(value['roles']) != {'vae', 'text_encoder', 'condition_encoder'}):
        return False
    return all(_valid_loading_summary(item) and item['status'] == 'reported-complete'
               for item in value['roles'].values())


def _facets(evidence: ProducerEvidence) -> dict[str, Any]:
    samples = []
    for sample in evidence.samples:
        item = asdict(sample)
        sampling = item['sampling']
        item['sampling'] = {key: sampling[key] for key in ('seed', 'rng_state_sha256', 'rng_device')}
        samples.append(item)
    return {'dataset_header': evidence.dataset_header,
            'effective_dataset_metadata': evidence.effective_dataset_metadata, 'samples': samples}


def _probe_facets(receipt: dict[str, Any]) -> dict[str, Any]:
    samples = []
    for sample in receipt['samples']:
        item = {key: sample[key] for key in ('identity', 'effective_metadata', 'transform', 'audio', 'prompt')}
        item['sampling'] = {key: sample['sampling'][key]
                            for key in ('seed', 'rng_state_sha256', 'rng_device')}
        samples.append(item)
    return {'dataset_header': receipt['dataset_header'],
            'effective_dataset_metadata': receipt['effective_dataset_metadata'], 'samples': samples}


def _discovery_digest(files: tuple[Path, ...]) -> str:
    return _sha(canonical_bytes([str(path) for path in files]))


def _source_and_assets(evidence: ProducerEvidence, profile: ManagedProducerProfile,
                       selected: SelectedAssets) -> bool:
    try:
        document = evidence.revisions.as_dict()
        roles = document['roles']
        source = document['revisions']['source_revision']
        material = {'kind': 'selected-active-source-files-v1',
                    'identity': _managed_profile_identity(profile),
                    'files': roles['preprocess']['files']}
        revision = 'selected-source-sha256:' + _sha(canonical_bytes(material))
        if (source != {'status': 'declared', 'value': revision}
                or evidence.execution.preprocess_revision != revision
                or evidence.selected_assets_complete is not True):
            return False
        for role in _ROLES:
            expected = ([str(selected.paths[role])] if role == 'silence_latent' else
                        [str(selected.paths[role] / name) for name in selected.inventories[role].files])
            item = roles[role]
            actual = [entry['path'] for entry in item['files']]
            if (item['status'] != 'complete' or type(item['selected']) is not int
                    or item['selected'] != len(expected) or item['failures'] != []
                    or len(set(actual)) != len(actual) or sorted(actual) != sorted(expected)):
                return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError, UnicodeError):
        return False


def _asset_paths(evidence: ProducerEvidence) -> set[str]:
    document = evidence.revisions.as_dict()
    return {entry['path'] for role in document['roles'].values() for entry in role['files']}


def _profile_paths(profile: ManagedProducerProfile) -> set[str] | None:
    document = profile.document
    paths = {item['path'] for item in document['sources']}
    paths.update(item['path'] for item in document['modules'])
    for dependency in document['dependencies']:
        paths.update(item['path'] for item in dependency['files'])
        if len(paths) > _MAX_PROFILE_FILES:
            return None
    return paths if len(paths) <= _MAX_PROFILE_FILES else None


def _file_stamp(path: str | Path) -> tuple[Any, ...]:
    path = Path(path)
    if not path.is_absolute():
        raise ValueError('watched path is not absolute')
    link, target = os.lstat(path), os.stat(path)
    if (not stat.S_ISREG(link.st_mode) or not stat.S_ISREG(target.st_mode)
            or _stamp(link) != _stamp(target)):
        raise ValueError('watched file is not a regular non-symlink')
    return link.st_mode, _stamp(link)


def _capture_stamps(paths: set[str], poll: _Poll, *, changed: bool) -> dict[str, tuple[Any, ...]] | None:
    result = {}
    for path in sorted(paths):
        poll()
        try:
            result[path] = _file_stamp(path)
        except (OSError, ValueError, TypeError) as exc:
            if changed:
                raise PreparedEvidenceChanged('revision', 'managed file became unavailable: ' + str(path)) from exc
            return None
    return result


def _check_stamps(stamps: dict[str, tuple[Any, ...]], poll: _Poll, label: str) -> None:
    for path, expected in stamps.items():
        poll()
        try:
            current = _file_stamp(path)
        except (OSError, ValueError, TypeError) as exc:
            raise PreparedEvidenceChanged('revision', label + ' became unavailable: ' + path) from exc
        if current != expected:
            raise PreparedEvidenceChanged('revision', label + ' changed: ' + path)


def _assert_profile(profile: ManagedProducerProfile, binding_check: Callable[[], None], poll: _Poll) -> None:
    binding_check()
    try:
        profile.assert_unchanged(cancel_check=poll)
    except ManagedProfileChanged as exc:
        raise PreparedEvidenceChanged('revision', 'managed producer profile changed') from exc
    binding_check()
    poll()


def _runtime_dependencies() -> dict[str, str] | None:
    result = {'python': ' '.join(sys.version.splitlines())}
    for name in ('torch', 'torchaudio', 'transformers', 'diffusers'):
        module = sys.modules.get(name)
        try:
            version = getattr(module, '__version__', None) if module is not None else None
        except Exception:
            return None
        if not isinstance(version, str) or not _known(version):
            return None
        result[name] = str(version)
    git = getattr(torch.version, 'git_version', None)
    if _known(git):
        result['torch_git_version'] = str(git)
    return result


def _read_generation(directory: Path) -> tuple[dict[str, Any], str, ProducerEvidence]:
    data, digest = _read_manifest_snapshot(directory / 'manifest.json')
    fields = {'format', 'version', 'generation', 'identity', 'identity_sha256',
              'inspector', 'samples', 'num_samples', 'records'}
    if (type(data) is not dict or set(data) != fields or data['format'] != GENERATION_FORMAT
            or type(data['version']) is not int or data['version'] != GENERATION_VERSION
            or data['generation'] != directory.name or data['inspector'] != TORCH_INSPECTOR
            or not _digest(data['identity_sha256']) or not validate_identity(data['identity']).valid
            or identity_digest(data['identity']) != data['identity_sha256']):
        raise CacheValidationError('warm generation manifest is invalid')
    identity = data['identity']
    metadata, model = identity['metadata'], identity['model']
    if model['inventory_complete'] is not True:
        raise CacheValidationError('warm generation has incomplete selected assets')
    samples = []
    for item in metadata['samples']:
        plan = item['identity']
        source = FileSnapshot(**plan['source'])
        transform = dict(item['transform'])
        transform['crop'] = CropReceipt(**transform['crop'])
        audio = item['audio']
        samples.append(SampleReceipt(
            SampleIdentity(plan['sample_id'], source, plan['sample_fields']),
            item['effective_metadata'], AudioTransform(**transform),
            TensorReceipt(audio['sha256'], audio['dtype'], tuple(audio['shape'])),
            PromptReceipt(**item['prompt']), SamplingReceipt(**item['sampling']),
        ))
    evidence = ProducerEvidence(
        metadata['dataset_header'], metadata['effective_dataset_metadata'], tuple(samples),
        RevisionEvidence(canonical_bytes(model['selected_files'])), True,
        ExecutionReceipt(**identity['policy']['execution']),
    )
    return data, digest, evidence


def _read_companion(path: Path) -> dict[str, Any]:
    document, _ = _json(_read_bytes(path, MAX_COMPANION_BYTES), canonical=True)
    if (type(document) is not dict or set(document) != _FIELDS or document['format'] != FORMAT
            or type(document['version']) is not int or document['version'] != VERSION
            or type(document['generation']) is not str or not _GEN.fullmatch(document['generation'])
            or path.name != 'warm-' + document['generation'] + '.json'
            or type(document['num_samples']) is not int or not 0 < document['num_samples'] <= 100_000
            or not _loading_complete(document['loading_info'])):
        raise CacheValidationError('warm companion header is invalid')
    for name in ('manifest_sha256', 'identity_sha256', 'profile_sha256', 'selection_sha256',
                 'facets_sha256', 'discovery_sha256', 'sha256'):
        if not _digest(document[name]):
            raise CacheValidationError('warm companion digest is invalid')
    recipe = document['recipe']
    if type(recipe) is not dict or set(recipe) != _RECIPE_KEYS:
        raise CacheValidationError('warm companion recipe is invalid')
    normalized = _recipe(recipe)
    if normalized is None or canonical_bytes(normalized) != canonical_bytes(recipe):
        raise CacheValidationError('warm companion recipe is unsupported')
    body = {key: value for key, value in document.items() if key != 'sha256'}
    if _sha(canonical_bytes(body)) != document['sha256']:
        raise CacheValidationError('warm companion checksum differs')
    return document


def _write_companion(root: Path, body: dict[str, Any]) -> Path:
    document = {**body, 'sha256': _sha(canonical_bytes(body))}
    raw = canonical_bytes(document)
    if len(raw) > MAX_COMPANION_BYTES:
        raise CacheValidationError('warm companion exceeds its size limit')
    _directory(root)
    path = root / ('warm-' + body['generation'] + '.json')
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0))
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, 'wb') as handle:
        if handle.write(raw) != len(raw):
            raise OSError('short warm companion write')
        handle.flush()
        os.fsync(handle.fileno())
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise CacheValidationError('warm companion is not a private regular file')
        _finish_read(handle, path, info)
    if _read_bytes(path, MAX_COMPANION_BYTES) != raw:
        raise CacheValidationError('warm companion changed while writing')
    return path


def persist_managed_companion(session: Any, result: SessionResult) -> Path | None:
    '''Record only an actual complete managed publication, after its final bookends.'''
    profile = session._managed_profile
    recipe = _recipe(session._args)
    if profile is None or result.status != 'published' or recipe is None:
        return None
    observer = session.assets
    if (type(result) is not SessionResult or type(observer) is not SelectedAssetsObserver
            or observer._managed_profile is not profile or not observer._profile_finalized
            or not callable(session._managed_binding_check) or not result.store_result.training_usable
            or result.store_result.decision != 'published'
            or result.store_result.generation != result.generation_dir
            or result.output_dir != result.generation_dir
            or result.generation_dir.parent != session.store.root
            or not _GEN.fullmatch(result.generation_dir.name)):
        raise CacheValidationError('managed publication binding is incomplete')
    observation = result.asset_observation
    record = observation.record if observation is not None else None
    if (observation is None or observation.selected_assets_complete is not True
            or type(record) is not dict or record.get('source_identity') != _managed_profile_identity(profile)
            or record.get('managed_profile', {}).get('status') != 'revalidated'
            or record.get('managed_profile', {}).get('identity') != profile.identity
            or not _loading_complete(record.get('neural_loading_info'))
            or canonical_bytes(observation.revisions.as_dict()) != canonical_bytes(result.evidence.revisions.as_dict())):
        raise CacheValidationError('managed publication lacks its actual loading and profile observations')
    selected = observer._selected
    selection = _selection_digest(selected)
    if selection is None or not _source_and_assets(result.evidence, profile, selected):
        raise CacheValidationError('managed publication selection does not match its evidence')
    profile_paths = _profile_paths(profile)
    if profile_paths is None:
        return None
    poll = _Poll(session._args['cancel_check'])
    profile_stamps = _capture_stamps(profile_paths, poll, changed=True)
    asset_stamps = _capture_stamps(_asset_paths(result.evidence) | {str(result.generation_dir / 'manifest.json')},
                                   poll, changed=True)
    _assert_profile(profile, session._managed_binding_check, poll)
    _check_stamps(profile_stamps, poll, 'managed profile')
    session._all_inputs(rediscover=True)
    from acestep.training_v2 import model_loader as resolver
    current = select_assets(recipe['checkpoint_dir'], recipe['variant'], resolver)
    if _selection_digest(current) != selection:
        raise PreparedEvidenceChanged('revision', 'selected checkpoint trees changed after publication')
    data, manifest_sha, _ = _read_generation(result.generation_dir)
    assessment = _assess(result.evidence)
    if assessment[0] is None or canonical_bytes(assessment[0]) != canonical_bytes(data['identity']):
        raise PreparedEvidenceChanged('revision', 'published evidence changed before companion creation')
    binding = bind_generation_reader(result.output_dir, [str(path) for path in result.sample_paths])
    if binding is None or binding.manifest_sha256 != manifest_sha:
        raise CacheValidationError('published generation changed before companion creation')
    ids = tuple(sample.identity.sample_id for sample in result.evidence.samples)
    if (tuple(record.sample_id for record in result.records) != ids
            or len(ids) != len(session._files) or not ids):
        raise CacheValidationError('published discovery plan differs from its evidence')
    _check_stamps(asset_stamps, poll, 'published assets or manifest')
    _check_stamps(profile_stamps, poll, 'managed profile')
    session._all_inputs(rediscover=True)
    poll()
    body = {'format': FORMAT, 'version': VERSION, 'generation': result.generation_dir.name,
            'manifest_sha256': manifest_sha, 'identity_sha256': data['identity_sha256'],
            'profile_sha256': profile.identity, 'recipe': recipe, 'selection_sha256': selection,
            'facets_sha256': _sha(canonical_bytes(_facets(result.evidence))),
            'discovery_sha256': _discovery_digest(session._files), 'num_samples': len(ids),
            'loading_info': record['neural_loading_info']}
    path = _write_companion(session.store.root, body)
    _check_stamps(asset_stamps, poll, 'published assets or manifest')
    _check_stamps(profile_stamps, poll, 'managed profile')
    session._all_inputs(rediscover=True)
    session._managed_binding_check()
    poll()
    return path


def _current_inputs(request: CacheRequest, poll: _Poll) -> tuple[Any, tuple[Path, ...], tuple[Any, ...]] | None:
    p = request.preprocess
    try:
        dataset = _watch(p.dataset_json)
        from acestep.training_v2.preprocess import _discover_audio_files
        files = tuple(Path(path) for path in _discover_audio_files(p.audio_dir, p.dataset_json))
    except (AsyncCancelledError, FutureCancelledError, PreparedEvidenceChanged):
        raise
    except (OSError, ValueError, TypeError, UnicodeError):
        return None
    if not files:
        return None
    watches = []
    for path in files:
        poll()
        try:
            watches.append(_watch(path))
        except PreparedEvidenceChanged:
            raise
        except (OSError, ValueError, UnicodeError):
            return None
    result = dataset, files, tuple(watches)
    _check_inputs(request, result, poll)
    return result


def _check_inputs(request: CacheRequest, watched: tuple[Any, tuple[Path, ...], tuple[Any, ...]],
                  poll: _Poll) -> None:
    dataset, files, sources = watched
    for path, watch in [(Path(request.preprocess.dataset_json), dataset), *zip(files, sources)]:
        poll()
        try:
            current = (_stamp(os.lstat(path)), _stamp(os.stat(path)))
        except (OSError, ValueError) as exc:
            raise PreparedEvidenceChanged('input', 'warm input became unavailable: ' + str(path)) from exc
        if current != watch[1]:
            raise PreparedEvidenceChanged('input', 'warm input changed: ' + str(path))
    from acestep.training_v2.preprocess import _discover_audio_files
    try:
        current_files = tuple(Path(path) for path in _discover_audio_files(
            request.preprocess.audio_dir, request.preprocess.dataset_json))
    except (AsyncCancelledError, FutureCancelledError):
        raise
    except Exception as exc:
        raise PreparedEvidenceChanged('input', 'warm discovery became unavailable') from exc
    if current_files != files:
        raise PreparedEvidenceChanged('input', 'warm discovery changed during validation')
    poll()


def _probe_document(request: CacheRequest, selected: SelectedAssets, watched: Any,
                    poll: _Poll) -> tuple[dict[str, Any], dict[str, Any]] | None:
    p = request.preprocess
    kwargs = {'audio_dir': p.audio_dir, 'checkpoint_dir': p.checkpoint_dir, 'variant': p.variant,
              'max_duration': p.max_duration, 'dataset_json': p.dataset_json,
              'device': p.device, 'precision': p.precision, 'vae_sampling_seed': p.seed,
              'vae_chunk_size': p.chunk, 'vae_overlap': p.overlap}
    entered = False
    try:
        with deterministic_math_policy(configure=True) as math_receipt:
            entered = True
            probe = current_input_probe(**kwargs, cancel_check=poll)
            poll()
            math_receipt.assert_unchanged()
        policy = math_receipt.execution_policy
    except MathPolicyUnavailable as exc:
        if entered:
            raise
        if (any(issue.startswith('math setup error:') for issue in exc.receipt.issues)
                and exc.receipt.restored != exc.receipt.prior):
            raise MathPolicyRestoreError(exc.receipt) from exc
        return None
    _check_inputs(request, watched, poll)
    document = probe.as_dict()
    if document.get('status') != 'complete':
        if any(isinstance(issue, str) and issue.startswith('input changed:')
               for issue in document.get('issues', [])):
            raise PreparedEvidenceChanged('input', 'input changed during warm projection')
        return None
    try:
        selection, receipt = document['selection'], document['receipt']
        if (document['format'] != 'arrietty.acestep.current-input-probe'
                or document['version'] != 1 or document['issues'] != []
                or document['explicit_kwargs'] != kwargs or policy is None
                or document['input_sha256'] != _sha(canonical_bytes(receipt))
                or selection['tokenizer_origin'] != 'selected-text-directory'
                or selection['tokenizer_options'] != {'local_files_only': True}
                or selection['selected_text_asset_dir'] != str(selected.paths['tokenizer'])):
            return None
        controls = {'device': p.device, 'precision': p.precision,
                    'projected_vae_input_dtype': selection['projected_vae_dtype'],
                    'max_duration_seconds': p.max_duration, 'vae_sampling_seed': p.seed,
                    'vae_chunk_size': p.chunk, 'vae_overlap': p.overlap}
        if receipt['format'] != 'arrietty.acestep.input-facets.v1' or receipt['controls'] != controls:
            return None
        _, files, watches = watched
        if len(receipt['samples']) != len(files):
            return None
        for item, path, watch in zip(receipt['samples'], files, watches):
            if item['discovery_path'] != str(path) or item['identity']['source'] != asdict(watch[0]):
                raise PreparedEvidenceChanged('input', 'warm projection differs from watched discovery')
        _probe_facets(receipt)
        return document, policy
    except (KeyError, TypeError, ValueError, UnicodeError):
        return None


def _samplers_match(evidence: ProducerEvidence, receipt: dict[str, Any]) -> bool:
    try:
        version = evidence.execution.dependencies['torch']
        for sample, projected in zip(evidence.samples, receipt['samples']):
            sampling = projected['sampling']
            prefix = ('generator=' + sampling['generator_class'] + ';backend=' + sampling['rng_device']
                      + ';torch=' + version + ';posterior=')
            algorithm = sample.sampling.rng_algorithm
            if type(algorithm) is not str or not algorithm.startswith(prefix) or len(algorithm) == len(prefix):
                return False
        return len(evidence.samples) == len(receipt['samples'])
    except (AttributeError, KeyError, TypeError):
        return False


def try_managed_warm(store: AceStepCacheStore, request: CacheRequest, *,
                     profile: ManagedProducerProfile, binding_check: Callable[[], None],
                     selected: SelectedAssets, resolver: Any, progress_callback: Any,
                     cancel_check: Any) -> dict[str, Any] | None:
    '''Validate fresh facets, then use the existing store and a fresh handoff.'''
    p = request.preprocess
    recipe, selection = _request_recipe(request), _selection_digest(selected)
    if (not p.reuse or p.rebuild or recipe is None or selection is None
            or _managed_profile_identity(profile) is None or not callable(binding_check)):
        return None
    poll = _Poll(cancel_check)
    poll()
    if load_host_request(request.paths) != request:
        raise CacheValidationError('request changed before warm validation')
    binding_check()
    try:
        _directory(store.root)
        paths = sorted(path for path in store.root.iterdir() if _COMPANION.fullmatch(path.name))
    except FileNotFoundError:
        return None
    if len(paths) > _MAX_CANDIDATES:
        return None
    candidates = []
    for path in paths:
        poll()
        try:
            before = _file_stamp(path)
            document = _read_companion(path)
            after = _file_stamp(path)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, RecursionError):
            continue
        if before != after:
            raise PreparedEvidenceChanged('revision', 'warm companion changed while reading')
        if (document['profile_sha256'] == profile.identity
                and canonical_bytes(document['recipe']) == canonical_bytes(recipe)
                and document['selection_sha256'] == selection):
            candidates.append((path, document, before))
    if not candidates:
        return None
    profile_paths = _profile_paths(profile)
    if profile_paths is None:
        return None
    profile_stamps = _capture_stamps(profile_paths, poll, changed=True)
    selected_stamps = _capture_stamps(_selected_paths(selected), poll, changed=True)
    watched = _current_inputs(request, poll)
    if watched is None:
        return None

    def base_guard() -> None:
        poll()
        if load_host_request(request.paths) != request:
            raise CacheValidationError('request changed during warm validation')
        binding_check()
        _check_stamps(profile_stamps, poll, 'managed profile')
        _check_stamps(selected_stamps, poll, 'selected checkpoint asset')
        _check_inputs(request, watched, poll)
        current = select_assets(p.checkpoint_dir, p.variant, resolver)
        if _selection_digest(current) != selection:
            raise PreparedEvidenceChanged('revision', 'selected checkpoint trees changed during warm validation')
        poll()

    base_guard()
    projected = _probe_document(request, selected, watched, poll)
    base_guard()
    if projected is None:
        return None
    document, policy = projected
    receipt, projected_selection = document['receipt'], document['selection']
    facets_sha = _sha(canonical_bytes(_probe_facets(receipt)))
    discovery_sha = _discovery_digest(watched[1])
    for companion, candidate, companion_stamp in candidates:
        poll()
        if (candidate['facets_sha256'] != facets_sha or candidate['discovery_sha256'] != discovery_sha
                or candidate['num_samples'] != len(watched[1])):
            continue
        generation = store.root / candidate['generation']
        manifest = generation / 'manifest.json'
        try:
            before = _file_stamp(manifest)
            data, manifest_sha, evidence = _read_generation(generation)
            after = _file_stamp(manifest)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, RecursionError):
            continue
        if before != after:
            raise PreparedEvidenceChanged('revision', 'generation manifest changed while reading')
        if (manifest_sha != candidate['manifest_sha256']
                or data['identity_sha256'] != candidate['identity_sha256']
                or len(evidence.samples) != candidate['num_samples']
                or _sha(canonical_bytes(_facets(evidence))) != candidate['facets_sha256']
                or not _source_and_assets(evidence, profile, selected)):
            continue
        execution = evidence.execution
        if (execution.device != projected_selection['projected_device']
                or execution.encoder_device != projected_selection['projected_device']
                or execution.vae_dtype != projected_selection['projected_vae_dtype']
                or execution.tile_chunk_samples != p.chunk or execution.tile_overlap_samples != p.overlap
                or execution.max_duration_seconds != p.max_duration or execution.math_policy != policy
                or execution.dependencies != _runtime_dependencies()
                or not _samplers_match(evidence, receipt)):
            continue
        fingerprint, issue = _device_fingerprint(execution.device, execution.encoder_device)
        if issue or fingerprint != execution.device_fingerprint:
            continue
        try:
            asset_paths = _asset_paths(evidence) | {str(companion), str(manifest)}
        except (KeyError, TypeError, AttributeError):
            continue
        stamps = _capture_stamps(asset_paths, poll, changed=False)
        if stamps is None:
            continue
        if stamps[str(companion)] != companion_stamp or stamps[str(manifest)] != before:
            raise PreparedEvidenceChanged('revision', 'warm companion or generation changed during validation')

        def final_guard() -> None:
            base_guard()
            _check_stamps(stamps, poll, 'warm evidence or generation')
            if _runtime_dependencies() != execution.dependencies:
                raise PreparedEvidenceChanged('revision', 'runtime dependencies changed during warm validation')
            current_fingerprint, current_issue = _device_fingerprint(execution.device, execution.encoder_device)
            if current_issue or current_fingerprint != execution.device_fingerprint:
                raise PreparedEvidenceChanged('revision', 'execution device changed during warm validation')
            poll()

        final_guard()
        hit = store.lookup(evidence)
        final_guard()
        for error in hit.errors:
            if isinstance(error, PreparedEvidenceChanged):
                raise error
        if hit.decision != 'hit' or not hit.training_usable or hit.generation != generation:
            continue
        count = len(evidence.samples)
        if progress_callback is not None:
            progress_callback(count, count, '[Cache] Reused verified generation')
        _assert_profile(profile, binding_check, poll)
        final_guard()
        ids = tuple(sample.identity.sample_id for sample in evidence.samples)
        create_lookup_handoff(
            hit, sample_ids=ids, manifest_sha256=manifest_sha,
            request_path=request.paths.request_path, result_path=request.paths.result_path,
            run_root=request.paths.run_root, cache_root=request.paths.cache_root,
            before_write=final_guard,
        )
        final_guard()
        reader = open_current_handoff(request)
        final_guard()
        if reader.status != 'published' or reader.output_dir != generation or len(reader) != count:
            raise CacheValidationError('fresh warm handoff differs from the verified lookup')
        print('[ace-cache] ' + '{"status":"hit"}', flush=True)
        return {'total': count, 'processed': count, 'failed': 0, 'output_dir': str(reader.output_dir)}
    return None
