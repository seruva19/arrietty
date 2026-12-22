'''ACE-Step immutable-generation storage and producer-evidence contract.

The opt-in cache session can publish this contract. Declarations and selected
files do not prove what an in-memory model loaded. Published generation bytes
can be bound to the ACE reader at use time; that binding does not establish
current producer identity. Host-caller reuse is not wired by this session. The cache root and producer are assumed not to be
concurrently manipulated by an adversary.
'''
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Literal, Sequence
from uuid import uuid4

from arrietty.artifact_contracts import ValidationReport
from arrietty.cache_integrity import (
    MAX_MANIFEST_BYTES, canonical_bytes, compare_identities, file_fingerprint,
    identity_digest, is_sha256, make_identity, parse_manifest, validate_identity,
    validate_schema,
)
from arrietty.training.cache_evidence import (
    PreparedCacheReport, PreparedEvidenceChanged, PreparedSnapshot,
    RevisionEvidence, capture_prepared,
)


FORMAT = 'arrietty.acestep.generation'
VERSION = 1
TORCH_INSPECTOR = 'torch-weights-only-acestep-v2'
REQUIRED_ROLES = frozenset({
    'preprocess', 'vae', 'text_encoder', 'tokenizer', 'condition_encoder',
    'silence_latent',
})
_GENERATION = re.compile(r'gen-[0-9a-f]{32}')
_FLOATS = frozenset({'torch.float16', 'torch.bfloat16', 'torch.float32'})
_MASKS = _FLOATS | frozenset({
    'torch.bool', 'torch.uint8', 'torch.int8', 'torch.int16', 'torch.int32',
    'torch.int64',
})
_UNKNOWN = frozenset({'', 'unknown', 'unspecified', 'unresolved', 'partial', 'declared-only'})
Inspector = Callable[[BinaryIO], dict[str, Any]]


class CacheValidationError(ValueError):
    pass


class UnsafeCachePath(CacheValidationError):
    pass


class DecoderUnavailable(RuntimeError):
    status = 'unknown'


class _DifferentIdentity(Exception):
    pass


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    '''A selected file snapshot, not an attestation of loaded model state.'''
    path: str
    sha256: str
    bytes: int

    @classmethod
    def capture(cls, path: str | Path) -> FileSnapshot:
        item = file_fingerprint(path)
        return cls(item['path'], item['sha256'], item['bytes'])

    def fingerprint(self) -> dict[str, Any]:
        return {'kind': 'file_sha256_snapshot', 'path': self.path,
                'sha256': self.sha256, 'bytes': self.bytes}


@dataclass(frozen=True, slots=True)
class SampleIdentity:
    sample_id: str
    source: FileSnapshot | None
    sample_fields: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class CropReceipt:
    '''Coordinates are in samples after resampling, before the VAE call.'''
    mode: str | None
    start: int | None
    length: int | None
    seed: int | None = None
    rng_state_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class AudioTransform:
    input_sample_rate: int | None
    input_channels: int | None
    output_sample_rate: int | None
    channel_policy: str | None
    decoder: str | None
    resampler: str | None
    crop: CropReceipt | None


@dataclass(frozen=True, slots=True)
class TensorReceipt:
    '''Digest of the actual prepared input tree, including tensor dtype/layout.'''
    sha256: str | None
    dtype: str | None
    shape: tuple[int, ...] | None


def capture_audio_boundary(cpu_tensor: Any) -> tuple[TensorReceipt, PreparedSnapshot]:
    '''Capture a regular CPU copy; the producer must consume and guard the snapshot.

    This does not itself observe a vendor call. Use snapshot.value as the bound
    input (or its exact device copy), and assert_unchanged around consumption.
    '''
    import torch

    if type(cpu_tensor) is not torch.Tensor:
        raise TypeError('audio boundary must be a regular torch.Tensor')
    snapshot = capture_prepared(cpu_tensor)
    return TensorReceipt(snapshot.sha256, str(cpu_tensor.dtype), tuple(cpu_tensor.shape)), snapshot


@dataclass(frozen=True, slots=True)
class PromptReceipt:
    text: str | None
    lyrics: str | None
    text_tokens_sha256: str | None
    lyric_tokens_sha256: str | None
    tokenizer_parameters: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class SamplingReceipt:
    mode: str | None
    seed: int | None
    rng_state_sha256: str | None
    rng_algorithm: str | None
    rng_device: str | None
    deterministic: bool | None


@dataclass(frozen=True, slots=True)
class ExecutionReceipt:
    preprocess_revision: str | None
    device: str | None
    encoder_device: str | None
    device_fingerprint: str | None
    vae_dtype: str | None
    output_dtype: str | None
    encoder_dtype: str | None
    attention_implementation: str | None
    tile_chunk_samples: int | None
    tile_overlap_samples: int | None
    max_duration_seconds: float | None
    dependencies: dict[str, str] | None
    math_policy: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class SampleReceipt:
    identity: SampleIdentity
    effective_metadata: dict[str, Any] | None
    transform: AudioTransform | None
    audio: TensorReceipt | None
    prompt: PromptReceipt | None
    sampling: SamplingReceipt | None


@dataclass(frozen=True, slots=True)
class ProducerEvidence:
    '''Receipts in the actual discovery order, not inferred configuration.

    dataset_header contains all original top-level fields other than samples;
    effective_dataset_metadata contains the actual prompt defaults/settings.
    selected_assets_complete is the producer's explicit inventory assertion,
    not a loaded-state attestation. RevisionEvidence's transform field is not
    used as a substitute for the per-sample transform receipts here.
    '''
    dataset_header: dict[str, Any] | None
    effective_dataset_metadata: dict[str, Any] | None
    samples: tuple[SampleReceipt, ...]
    revisions: RevisionEvidence | None
    selected_assets_complete: bool | None
    execution: ExecutionReceipt | None


@dataclass(frozen=True, slots=True)
class FinalPayload:
    sample_id: str
    filename: str


def _payload_name(sample_id: str) -> str:
    return 'sample-' + hashlib.sha256(sample_id.encode('utf-8')).hexdigest() + '.pt'


def _plan_bytes(plans: Sequence[SampleIdentity]) -> bytes:
    if not isinstance(plans, (list, tuple)) or not plans:
        raise CacheValidationError('a nonempty complete ordered sample plan is required')
    ids: list[str] = []
    for plan in plans:
        if not isinstance(plan, SampleIdentity):
            raise CacheValidationError('sample plans must be SampleIdentity values')
        key = plan.sample_id
        if type(key) is not str or not key.strip() or len(key) > 4096 or chr(0) in key:
            raise CacheValidationError('sample identity is empty or invalid')
        key.encode('utf-8')
        ids.append(key)
    if len(set(ids)) != len(ids):
        raise CacheValidationError('duplicate sample identity')
    names = [_payload_name(key).casefold() for key in ids]
    if len(set(names)) != len(names):
        raise CacheValidationError('payload basename collision')
    return canonical_bytes([asdict(plan) for plan in plans])


@dataclass(frozen=True, slots=True)
class Generation:
    directory: Path
    sample_ids: tuple[str, ...]
    _plan: bytes
    _owner: object

    def payload_path(self, sample_id: str) -> Path:
        if sample_id not in self.sample_ids:
            raise CacheValidationError('sample is not in this generation plan')
        return self.directory / _payload_name(sample_id)

    def record(self, sample_id: str) -> FinalPayload:
        return FinalPayload(sample_id, self.payload_path(sample_id).name)


@dataclass(frozen=True, slots=True)
class StoreResult:
    decision: Literal['hit', 'miss', 'bypass', 'published']
    generation: Path | None
    evidence: PreparedCacheReport
    tensor_decoder: ValidationReport
    errors: tuple[Exception, ...] = ()

    @property
    def verified(self) -> bool:
        return self.evidence.verified

    @property
    def loaded_model_provenance(self) -> ValidationReport:
        return self.evidence.loaded_model_provenance

    @property
    def storage_hit(self) -> bool:
        return self.decision == 'hit' and self.evidence.usable_unverified

    @property
    def training_usable(self) -> bool:
        reports = (self.evidence.payload_integrity, self.evidence.expected_schema,
                   self.evidence.input_binding, self.evidence.revision_binding,
                   self.evidence.transform_binding, self.tensor_decoder)
        return self.decision in ('hit', 'published') and all(r.valid for r in reports)


def _known(value: Any) -> bool:
    return type(value) is str and value.strip().lower() not in _UNKNOWN


def _has_unknown(value: Any) -> bool:
    if value is None:
        return True
    if type(value) is str:
        return value.strip().lower() in _UNKNOWN
    if isinstance(value, dict):
        return any(_has_unknown(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_has_unknown(v) for v in value)
    return False


def _file_issue(item: Any) -> str | None:
    if not isinstance(item, dict) or set(item) != {'kind', 'path', 'sha256', 'bytes'}:
        return 'malformed selected-file snapshot'
    if (item['kind'] != 'file_sha256_snapshot' or type(item['path']) is not str
            or not Path(item['path']).is_absolute() or not is_sha256(item['sha256'])
            or type(item['bytes']) is not int or item['bytes'] < 0):
        return 'invalid selected-file snapshot'
    try:
        current = file_fingerprint(item['path'])
    except (OSError, ValueError, UnicodeError) as exc:
        return 'selected file unavailable: ' + repr(exc)
    if current != item:
        return 'selected file changed since capture: ' + item['path']
    return None


def _assess(e: ProducerEvidence) -> tuple[dict[str, Any] | None, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    inputs: list[str] = []
    revisions: list[str] = []
    transforms: list[str] = []
    if not isinstance(e, ProducerEvidence):
        return None, ('producer evidence is missing',), ('revisions are missing',), ('transform is missing',)
    samples = e.samples if isinstance(e.samples, (tuple, list)) else ()
    try:
        _plan_bytes([s.identity for s in samples])
    except (AttributeError, TypeError, ValueError, UnicodeError, RecursionError) as exc:
        inputs.append('invalid sample plan: ' + str(exc))
    if not isinstance(e.dataset_header, dict):
        inputs.append('original dataset header is missing')
    ds = e.effective_dataset_metadata
    if (not isinstance(ds, dict) or not _known(ds.get('tag_position'))
            or type(ds.get('genre_ratio')) is not int or not 0 <= ds['genre_ratio'] <= 100
            or type(ds.get('custom_tag')) is not str):
        inputs.append('effective dataset prompt metadata is missing or invalid')

    x = e.execution if isinstance(e.execution, ExecutionReceipt) else None
    if x is None:
        transforms.append('effective execution receipt is missing')
    else:
        for field in ('preprocess_revision', 'device', 'encoder_device',
                      'device_fingerprint', 'attention_implementation'):
            if not _known(getattr(x, field)):
                transforms.append('execution ' + field + ' is unknown')
        for field in ('vae_dtype', 'output_dtype', 'encoder_dtype'):
            if getattr(x, field) not in _FLOATS:
                transforms.append('execution ' + field + ' is unknown or unsupported')
        if (type(x.tile_chunk_samples) is not int or type(x.tile_overlap_samples) is not int
                or x.tile_overlap_samples < 0
                or x.tile_chunk_samples <= 2 * x.tile_overlap_samples):
            transforms.append('effective tile settings are missing or invalid')
        duration = x.max_duration_seconds
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            transforms.append('effective maximum duration is missing or invalid')
        deps = x.dependencies
        required_deps = {'python', 'torch', 'torchaudio', 'transformers', 'diffusers'}
        if (not isinstance(deps, dict) or not required_deps.issubset(deps)
                or any(not _known(v) for v in deps.values())):
            transforms.append('dependency revisions are missing or unknown')
        policy = x.math_policy
        if (not isinstance(policy, dict) or policy.get('deterministic_algorithms') is not True
                or type(policy.get('allow_tf32')) is not bool
                or not _known(policy.get('matmul_precision')) or _has_unknown(policy)):
            transforms.append('effective deterministic math policy is missing or unknown')

    for index, sample in enumerate(samples):
        label = 'sample ' + str(index) + ': '
        if not isinstance(sample, SampleReceipt) or not isinstance(sample.identity, SampleIdentity):
            inputs.append(label + 'receipt or identity is missing')
            continue
        plan = sample.identity
        if not isinstance(plan.source, FileSnapshot):
            inputs.append(label + 'source snapshot is missing')
        else:
            issue = _file_issue(plan.source.fingerprint())
            if issue:
                inputs.append(label + issue)
        if not isinstance(plan.sample_fields, dict) or not isinstance(sample.effective_metadata, dict):
            inputs.append(label + 'original or effective sample metadata is missing')
        # The generation identity may include discovery position and source path;
        # the original dataset's id remains independently bound in sample_fields.
        audio = sample.audio if isinstance(sample.audio, TensorReceipt) else None
        if (audio is None or not is_sha256(audio.sha256) or audio.dtype not in _FLOATS
                or not isinstance(audio.shape, (tuple, list)) or len(audio.shape) != 3
                or any(type(n) is not int or n <= 0 for n in audio.shape)
                or tuple(audio.shape[:2]) != (1, 2)):
            inputs.append(label + 'consumed stereo tensor receipt is missing or invalid')
            audio = None
        elif x is not None and audio.dtype != x.vae_dtype:
            transforms.append(label + 'consumed audio dtype differs from the VAE dtype')
        tr = sample.transform if isinstance(sample.transform, AudioTransform) else None
        if tr is None:
            transforms.append(label + 'actual audio transform is missing')
        else:
            if (type(tr.input_sample_rate) is not int or tr.input_sample_rate <= 0
                    or type(tr.input_channels) is not int or tr.input_channels <= 0
                    or tr.output_sample_rate != 48000 or not _known(tr.decoder)
                    or not _known(tr.resampler)):
                transforms.append(label + 'decode/resample receipt is missing or invalid')
            if type(tr.input_channels) is int and tr.input_channels > 0:
                expected_policy = ('duplicate_mono' if tr.input_channels == 1 else
                                   'stereo' if tr.input_channels == 2 else 'first_two')
                if tr.channel_policy != expected_policy:
                    transforms.append(label + 'channel transform is unknown or inconsistent')
            if (type(tr.input_sample_rate) is int and tr.input_sample_rate != 48000
                    and tr.resampler in ('none', 'not_applied')):
                transforms.append(label + 'resampling implementation is missing')
            crop = tr.crop if isinstance(tr.crop, CropReceipt) else None
            if (crop is None or crop.mode not in ('none', 'fixed', 'random')
                    or type(crop.start) is not int or crop.start < 0
                    or type(crop.length) is not int or crop.length <= 0):
                transforms.append(label + 'actual crop receipt is missing or invalid')
            else:
                if crop.mode == 'none' and crop.start != 0:
                    transforms.append(label + 'uncropped input has a nonzero start')
                if audio is not None and crop.length != audio.shape[-1]:
                    transforms.append(label + 'crop length differs from consumed tensor')
                if crop.mode == 'random' and (type(crop.seed) is not int or crop.seed < 0
                                               or not is_sha256(crop.rng_state_sha256)):
                    transforms.append(label + 'random crop seed or RNG state is unknown')
                if (x is not None and type(x.max_duration_seconds) in (int, float)
                        and math.isfinite(x.max_duration_seconds) and x.max_duration_seconds > 0
                        and crop.length > int(x.max_duration_seconds * 48000)):
                    transforms.append(label + 'crop exceeds the effective maximum duration')
        prompt = sample.prompt if isinstance(sample.prompt, PromptReceipt) else None
        if (prompt is None or type(prompt.text) is not str or type(prompt.lyrics) is not str
                or not is_sha256(prompt.text_tokens_sha256)
                or not is_sha256(prompt.lyric_tokens_sha256)):
            inputs.append(label + 'actual prompt or token-tree receipts are missing')
        else:
            p = prompt.tokenizer_parameters
            if (not isinstance(p, dict) or type(p.get('text_max_length')) is not int
                    or p['text_max_length'] <= 0 or type(p.get('lyric_max_length')) is not int
                    or p['lyric_max_length'] <= 0 or not _known(p.get('padding'))
                    or type(p.get('truncation')) is not bool or p.get('return_tensors') != 'pt'
                    or _has_unknown(p)):
                inputs.append(label + 'effective tokenizer parameters are missing')
        sampling = sample.sampling if isinstance(sample.sampling, SamplingReceipt) else None
        if (sampling is None or sampling.mode != 'latent_dist.sample'
                or type(sampling.seed) is not int or not 0 <= sampling.seed < 2**64
                or not is_sha256(sampling.rng_state_sha256) or not _known(sampling.rng_algorithm)
                or not _known(sampling.rng_device) or sampling.deterministic is not True
                or (x is not None and sampling.rng_device != x.device)):
            transforms.append(label + 'VAE sampling seed, RNG state, device or determinism is unknown')

    revision_doc: dict[str, Any] | None = None
    if e.selected_assets_complete is not True or not isinstance(e.revisions, RevisionEvidence):
        revisions.append('complete resolved asset inventory and revision evidence are required')
    else:
        try:
            revision_doc = e.revisions.as_dict()
            report = e.revisions.revision_report()
            if not report.valid:
                revisions.extend(report.issues)
            roles = revision_doc['roles']
            required = revision_doc['required_roles']
            labels = revision_doc['revisions']
            if (revision_doc.get('version') != 1 or not isinstance(roles, dict)
                    or not REQUIRED_ROLES.issubset(set(required))
                    or not {'source_revision', 'model_revision'}.issubset(
                        set(revision_doc['required_revisions']))):
                revisions.append('required asset roles or revision labels were not selected')
            for name in ('source_revision', 'model_revision'):
                label = labels[name]
                if label.get('status') != 'declared' or not _known(label.get('value')):
                    revisions.append(name + ' is unknown')
            for role in REQUIRED_ROLES:
                if role not in roles:
                    revisions.append('required asset role is missing: ' + role)
            for role, item in roles.items():
                if (not isinstance(item, dict) or item.get('status') != 'complete'
                        or type(item.get('selected')) is not int or item['selected'] <= 0
                        or not isinstance(item.get('files'), list)
                        or len(item['files']) != item['selected'] or item.get('failures') != []):
                    revisions.append('asset role is incomplete: ' + str(role))
                    continue
                for selected in item['files']:
                    issue = _file_issue(selected)
                    if issue:
                        revisions.append(str(role) + ': ' + issue)
        except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
            revisions.append('revision evidence is malformed: ' + repr(exc))

    identity = None
    if not inputs and not revisions and not transforms:
        try:
            metadata = {'dataset_header': e.dataset_header,
                        'effective_dataset_metadata': e.effective_dataset_metadata,
                        'samples': [asdict(s) for s in samples]}
            sample_digest = hashlib.sha256(canonical_bytes(metadata['samples'])).hexdigest()
            identity = make_identity(
                namespace='acestep.two-pass.generation.v1',
                caller={'contract': 'observed-producer-boundaries-v1'},
                model={'selected_files': revision_doc, 'inventory_complete': True},
                policy={'execution': asdict(x)}, metadata=metadata, input_sha256=sample_digest,
            )
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            inputs.append('evidence is not canonical JSON: ' + repr(exc))
    return identity, tuple(inputs), tuple(revisions), tuple(transforms)


def _directory(path: Path, *, create: bool = False) -> None:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            if not create:
                raise
            try:
                os.mkdir(current, 0o700)
            except FileExistsError:
                pass
            info = os.lstat(current)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise UnsafeCachePath('cache directory is not a real directory: ' + str(current))


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_nlink)


def _open_regular(path: Path) -> tuple[BinaryIO, os.stat_result]:
    before = os.lstat(path)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise UnsafeCachePath('cache file is a symlink, hard link or non-file: ' + str(path))
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    handle = os.fdopen(os.open(path, flags), 'rb')
    if _stamp(os.fstat(handle.fileno())) != _stamp(before):
        handle.close()
        raise OSError('cache file changed while opening')
    return handle, before


def _finish_read(handle: BinaryIO, path: Path, before: os.stat_result) -> None:
    if (_stamp(os.fstat(handle.fileno())) != _stamp(before)
            or _stamp(os.lstat(path)) != _stamp(before)):
        raise OSError('cache file changed while reading: ' + str(path))


def _hash_handle(handle: BinaryIO) -> tuple[str, int]:
    handle.seek(0)
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _schema_tree(value: Any, torch: Any) -> dict[str, Any]:
    kind = type(value)
    if kind is torch.Tensor:
        if value.device.type != 'cpu' or value.layout != torch.strided or value.is_quantized:
            raise CacheValidationError('payload tensors must be regular strided CPU tensors')
        if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all().item()):
            raise CacheValidationError('payload contains a non-finite tensor')
        return {'type': 'tensor', 'shape': list(value.shape),
                'dtype': str(value.dtype), 'layout': str(value.layout)}
    if kind is dict:
        if any(type(key) is not str for key in value):
            raise CacheValidationError('payload dictionary keys must be strings')
        return {'type': 'dict', 'items': {key: _schema_tree(v, torch) for key, v in value.items()}}
    if kind in (list, tuple):
        return {'type': kind.__name__, 'items': [_schema_tree(v, torch) for v in value]}
    if value is None:
        return {'type': 'none'}
    if kind in (bool, int, float, str, bytes):
        if kind is float and not math.isfinite(value):
            raise CacheValidationError('non-finite metadata scalar')
        return {'type': kind.__name__}
    raise CacheValidationError('unsupported payload value: ' + kind.__name__)


def inspect_torch_payload(handle: BinaryIO) -> dict[str, Any]:
    '''Safely decode an actual CPU payload; importing torch is deliberately lazy.'''
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as exc:
        raise DecoderUnavailable('PyTorch payload decoder is unavailable') from exc
    try:
        value = torch.load(handle, map_location='cpu', weights_only=True)
    except TypeError as exc:
        if 'weights_only' in str(exc):
            raise DecoderUnavailable('PyTorch does not provide weights_only loading') from exc
        raise
    return _schema_tree(value, torch)


def _ace_schema_issue(schema: Any, execution: ExecutionReceipt) -> str | None:
    report = validate_schema(schema)
    if not report.valid:
        return '; '.join(report.issues)
    if schema['type'] != 'dict':
        return 'payload must be a dictionary'
    items = schema['items']
    names = {'target_latents', 'attention_mask', 'encoder_hidden_states',
             'encoder_attention_mask', 'context_latents', 'metadata'}
    if set(items) != names or items['metadata']['type'] != 'dict':
        return 'payload fields differ from the active producer contract'
    for name in names - {'metadata'}:
        if items[name]['type'] != 'tensor' or items[name]['layout'] != 'torch.strided':
            return name + ' must be a strided tensor'
    target = items['target_latents']
    attention = items['attention_mask']
    encoder = items['encoder_hidden_states']
    encoder_mask = items['encoder_attention_mask']
    context = items['context_latents']
    ts, es = target['shape'], encoder['shape']
    if len(ts) != 2 or ts[0] <= 0 or ts[1] != 64:
        return 'target_latents must have shape [T, 64] with T positive'
    if attention['shape'] != [ts[0]] or attention['dtype'] != target['dtype']:
        return 'attention_mask must match target length and dtype'
    if context['shape'] != [ts[0], 128]:
        return 'context_latents must have shape [T, 128]'
    if len(es) != 2 or es[0] <= 0 or es[1] <= 0 or encoder_mask['shape'] != [es[0]]:
        return 'encoder states and mask have incompatible shapes'
    if (target['dtype'] not in _FLOATS or context['dtype'] not in _FLOATS
            or encoder['dtype'] not in _FLOATS or encoder_mask['dtype'] not in _MASKS):
        return 'payload tensor dtype is unsupported'
    if target['dtype'] != execution.output_dtype or context['dtype'] != execution.encoder_dtype:
        return 'payload dtype differs from the observed producer dtype'
    return None


def _entries(directory: Path, expected: set[str]) -> None:
    actual = {entry.name for entry in directory.iterdir()}
    if actual != expected:
        raise CacheValidationError('generation entries differ; missing=' + repr(sorted(expected - actual))
                                   + ' extra=' + repr(sorted(actual - expected)))


def _read_manifest_snapshot(path: Path) -> tuple[Any, str]:
    handle, before = _open_regular(path)
    with handle:
        raw = handle.read(MAX_MANIFEST_BYTES + 1)
        _finish_read(handle, path, before)
    return parse_manifest(raw), hashlib.sha256(raw).hexdigest()


def _read_manifest(path: Path) -> Any:
    return _read_manifest_snapshot(path)[0]


class AceStepCacheStore:
    '''Append-only generation store. External inspectors are explicitly scoped.

    An external inspector may validate another representation for storage tests,
    but cannot establish that the ACE Torch reader can decode it: such results
    always have tensor_decoder=unknown and training_usable=False.
    '''

    def __init__(self, root: str | Path, *, inspector: Inspector | None = None,
                 inspector_id: str | None = None) -> None:
        raw = Path(root).expanduser()
        if '..' in raw.parts:
            raise UnsafeCachePath('cache root must not contain parent traversal')
        self.root = Path(os.path.abspath(raw))
        if inspector is None:
            if inspector_id is not None:
                raise ValueError('inspector_id is only for an external inspector')
            self._inspect = inspect_torch_payload
            self._inspector_id = TORCH_INSPECTOR
            self._native = True
        else:
            if not callable(inspector) or not _known(inspector_id) or inspector_id == TORCH_INSPECTOR:
                raise ValueError('external inspector requires a distinct nonempty identifier')
            self._inspect = inspector
            self._inspector_id = inspector_id
            self._native = False
        self._owner = object()

    def begin(self, plans: Sequence[SampleIdentity]) -> Generation:
        snapshot = _plan_bytes(plans)
        _directory(self.root, create=True)
        for _ in range(16):
            path = self.root / ('gen-' + uuid4().hex)
            try:
                os.mkdir(path, 0o700)
            except FileExistsError:
                continue
            _directory(path)
            return Generation(path, tuple(plan.sample_id for plan in plans), snapshot, self._owner)
        raise FileExistsError('could not allocate a fresh generation')

    def _check_generation(self, generation: Generation) -> None:
        if (not isinstance(generation, Generation) or generation._owner is not self._owner
                or generation.directory.parent != self.root
                or not _GENERATION.fullmatch(generation.directory.name)):
            raise UnsafeCachePath('generation is not owned by this store')
        _directory(self.root)
        _directory(generation.directory)

    def _payload(self, path: Path, execution: ExecutionReceipt,
                 expected: dict[str, Any] | None = None) -> dict[str, Any]:
        handle, before = _open_regular(path)
        with handle:
            digest, size = _hash_handle(handle)
            if size != before.st_size or size <= 0:
                raise CacheValidationError('payload is empty or changed while hashing')
            if expected is not None and (digest != expected['sha256'] or size != expected['bytes']):
                raise CacheValidationError('payload digest or size differs from manifest')
            handle.seek(0)
            schema = self._inspect(handle)
            issue = _ace_schema_issue(schema, execution)
            if issue:
                raise CacheValidationError(issue)
            schema = json.loads(canonical_bytes(schema).decode('utf-8'))
            second_digest, second_size = _hash_handle(handle)
            _finish_read(handle, path, before)
            if (digest, size) != (second_digest, second_size):
                raise OSError('payload changed during inspection')
        return {'sha256': digest, 'bytes': size, 'schema': schema}

    def _result(self, decision: Literal['hit', 'miss', 'bypass', 'published'],
                path: Path | None, assessment: tuple[Any, tuple[str, ...], tuple[str, ...], tuple[str, ...]],
                *, integrity: str = 'unknown', schema: str = 'unknown',
                decoded: bool = False, reasons: tuple[str, ...] = (),
                errors: tuple[Exception, ...] = ()) -> StoreResult:
        _, inputs, revisions, transforms = assessment
        def binding(issues: tuple[str, ...]) -> ValidationReport:
            return ValidationReport('unknown' if issues else 'valid', issues)
        prep = PreparedCacheReport(
            decision={'hit': 'reused', 'published': 'built', 'miss': 'bypassed', 'bypass': 'bypassed'}[decision],
            payload_integrity=ValidationReport(integrity, reasons if integrity == 'invalid' else ()),
            expected_schema=ValidationReport(schema), input_binding=binding(inputs),
            revision_binding=binding(revisions), transform_binding=binding(transforms),
            candidate=str(path) if decision == 'hit' else None,
            published=str(path) if decision == 'published' else None,
            reasons=inputs + revisions + transforms + reasons,
        )
        decoder = ValidationReport(
            'valid' if decoded and self._native else 'unknown',
            () if decoded and self._native else ('actual ACE Torch decoding is not established',),
        )
        return StoreResult(decision, path, prep, decoder, errors)

    def publish(self, generation: Generation, evidence: ProducerEvidence,
                records: Sequence[FinalPayload]) -> StoreResult:
        '''Validate exact final outputs and atomically publish a new manifest.

        Unknown evidence returns bypass with the partial generation retained.
        Validation and inspector exceptions propagate unchanged; no repair or
        cleanup of failed generations is performed.
        '''
        self._check_generation(generation)
        assessment = _assess(evidence)
        identity = assessment[0]
        if identity is None:
            return self._result('bypass', generation.directory, assessment)
        if _plan_bytes([sample.identity for sample in evidence.samples]) != generation._plan:
            raise CacheValidationError('observed sample plan differs from the generation plan')
        if not isinstance(records, (list, tuple)):
            raise CacheValidationError('final records must be a complete sequence')
        by_id: dict[str, FinalPayload] = {}
        for record in records:
            if not isinstance(record, FinalPayload) or record.sample_id in by_id:
                raise CacheValidationError('invalid or duplicate final sample record')
            if (record.sample_id not in generation.sample_ids
                    or record.filename != _payload_name(record.sample_id)):
                raise CacheValidationError('unexpected sample or unsafe payload basename')
            by_id[record.sample_id] = record
        if set(by_id) != set(generation.sample_ids):
            raise CacheValidationError('final sample records are missing or extra')
        names = [_payload_name(key) for key in generation.sample_ids]
        _entries(generation.directory, set(names))
        entries = []
        for key, name in zip(generation.sample_ids, names):
            measured = self._payload(generation.directory / name, evidence.execution)
            entries.append({'id': key, 'file': name, **measured})
        _entries(generation.directory, set(names))
        manifest = {
            'format': FORMAT, 'version': VERSION, 'generation': generation.directory.name,
            'identity': identity, 'identity_sha256': identity_digest(identity),
            'inspector': self._inspector_id, 'samples': names, 'num_samples': len(names),
            'records': entries,
        }
        raw = canonical_bytes(manifest)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise CacheValidationError('manifest exceeds the supported size limit')
        temp = self.root / ('.acestep-manifest-' + uuid4().hex + '.tmp')
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(temp, flags, 0o600)
        with os.fdopen(fd, 'wb') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        temp_info = os.lstat(temp)
        again = _assess(evidence)
        if again[0] is None or canonical_bytes(again[0]) != canonical_bytes(identity):
            raise PreparedEvidenceChanged('input', 'producer evidence changed before publication')
        self._check_generation(generation)
        _entries(generation.directory, set(names))
        destination = generation.directory / 'manifest.json'
        os.link(temp, destination, follow_symlinks=False)
        if not os.path.samestat(temp_info, os.lstat(temp)) or not os.path.samestat(temp_info, os.lstat(destination)):
            raise OSError('owned manifest staging file changed during publication')
        os.unlink(temp)
        return self._result('published', generation.directory, again,
                            integrity='valid', schema='valid', decoded=True)

    def _verify_candidate(self, directory: Path, identity: dict[str, Any],
                          evidence: ProducerEvidence) -> None:
        _directory(directory)
        data = _read_manifest(directory / 'manifest.json')
        fields = {'format', 'version', 'generation', 'identity', 'identity_sha256',
                  'inspector', 'samples', 'num_samples', 'records'}
        if not isinstance(data, dict) or set(data) != fields:
            raise CacheValidationError('manifest fields are missing or unexpected')
        if (data['format'] != FORMAT or type(data['version']) is not int
                or data['version'] != VERSION or data['generation'] != directory.name):
            raise CacheValidationError('manifest format, version or generation is invalid')
        if not validate_identity(data['identity']).valid or not is_sha256(data['identity_sha256']):
            raise CacheValidationError('manifest identity is malformed')
        if identity_digest(data['identity']) != data['identity_sha256']:
            raise CacheValidationError('manifest identity digest differs')
        comparison = compare_identities(data['identity'], identity)
        if comparison.status == 'incompatible' or data['inspector'] != self._inspector_id:
            raise _DifferentIdentity()
        if comparison.status != 'compatible':
            raise CacheValidationError('manifest identity is invalid')
        ids = [sample.identity.sample_id for sample in evidence.samples]
        names = [_payload_name(key) for key in ids]
        records = data['records']
        if (type(data['num_samples']) is not int or data['num_samples'] != len(ids)
                or data['samples'] != names or not isinstance(records, list)
                or len(records) != len(ids)):
            raise CacheValidationError('manifest sample set differs from the complete plan')
        for key, name, record in zip(ids, names, records):
            if (not isinstance(record, dict) or set(record) != {'id', 'file', 'sha256', 'bytes', 'schema'}
                    or record['id'] != key or record['file'] != name
                    or not is_sha256(record['sha256']) or type(record['bytes']) is not int
                    or record['bytes'] <= 0):
                raise CacheValidationError('sample record is malformed, duplicated or unsafe')
            issue = _ace_schema_issue(record['schema'], evidence.execution)
            if issue:
                raise CacheValidationError('recorded schema: ' + issue)
        _entries(directory, set(names) | {'manifest.json'})
        for name, record in zip(names, records):
            actual = self._payload(directory / name, evidence.execution, record)
            if canonical_bytes(actual['schema']) != canonical_bytes(record['schema']):
                raise CacheValidationError('decoded schema differs from manifest')
        _entries(directory, set(names) | {'manifest.json'})

    def lookup(self, evidence: ProducerEvidence) -> StoreResult:
        '''Check all bytes and schemas before returning a scoped storage hit.'''
        assessment = _assess(evidence)
        identity = assessment[0]
        if identity is None:
            return self._result('bypass', None, assessment)
        try:
            _directory(self.root)
            candidates = sorted((p for p in self.root.iterdir() if _GENERATION.fullmatch(p.name)),
                                key=lambda p: p.name)
        except FileNotFoundError:
            return self._result('miss', None, assessment, reasons=('cache root is absent',))
        except (OSError, CacheValidationError) as exc:
            return self._result('bypass', None, assessment, reasons=(repr(exc),), errors=(exc,))
        errors: list[Exception] = []
        unavailable = False
        for candidate in candidates:
            try:
                self._verify_candidate(candidate, identity, evidence)
            except _DifferentIdentity:
                continue
            except DecoderUnavailable as exc:
                unavailable = True
                errors.append(exc)
                continue
            except Exception as exc:
                errors.append(exc)
                continue
            again = _assess(evidence)
            if again[0] is None or canonical_bytes(again[0]) != canonical_bytes(identity):
                changed = PreparedEvidenceChanged('input', 'producer evidence changed during lookup')
                return self._result('bypass', None, again, reasons=(str(changed),), errors=(changed,))
            return self._result('hit', candidate, again, integrity='valid', schema='valid',
                                decoded=True, errors=tuple(errors))
        reasons = tuple(repr(exc) for exc in errors)
        if unavailable:
            return self._result('bypass', None, assessment, reasons=reasons, errors=tuple(errors))
        return self._result('miss', None, assessment, integrity='invalid' if errors else 'unknown',
                            reasons=reasons or ('no matching complete generation',), errors=tuple(errors))


@dataclass(frozen=True, slots=True)
class ReaderBinding:
    directory: Path
    manifest_sha256: str
    samples: tuple[str, ...]
    records: tuple[bytes, ...]
    execution: ExecutionReceipt


def bind_generation_reader(directory: str | Path, resolved_paths: Sequence[str]) -> ReaderBinding | None:
    '''Bind an upstream reader to a published generation, not to current inputs.'''
    raw = Path(directory).expanduser()
    if '..' in raw.parts:
        raise UnsafeCachePath('reader directory contains parent traversal')
    directory = Path(os.path.abspath(raw))
    _directory(directory)
    manifest_path = directory / 'manifest.json'
    try:
        data, manifest_sha = _read_manifest_snapshot(manifest_path)
    except FileNotFoundError:
        if _GENERATION.fullmatch(directory.name):
            raise CacheValidationError('generation manifest is missing')
        return None
    if not isinstance(data, dict) or data.get('format') != FORMAT:
        if _GENERATION.fullmatch(directory.name):
            raise CacheValidationError('generation manifest format is unrecognized')
        return None
    fields = {'format', 'version', 'generation', 'identity', 'identity_sha256',
              'inspector', 'samples', 'num_samples', 'records'}
    if (set(data) != fields or type(data['version']) is not int or data['version'] != VERSION
            or not _GENERATION.fullmatch(directory.name) or data['generation'] != directory.name
            or data['inspector'] != TORCH_INSPECTOR):
        raise CacheValidationError('generation manifest header is invalid')
    identity = data['identity']
    if (not validate_identity(identity).valid or not is_sha256(data['identity_sha256'])
            or identity_digest(identity) != data['identity_sha256']):
        raise CacheValidationError('generation identity is malformed')
    try:
        ids = [item['identity']['sample_id'] for item in identity['metadata']['samples']]
        if any(type(key) is not str or not key for key in ids) or len(set(ids)) != len(ids):
            raise ValueError('invalid sample ids')
        names = [_payload_name(key) for key in ids]
        execution = ExecutionReceipt(**identity['policy']['execution'])
    except (KeyError, TypeError, ValueError) as exc:
        raise CacheValidationError('generation sample plan or execution is malformed') from exc
    records = data['records']
    if (not ids or data['samples'] != names or type(data['num_samples']) is not int
            or data['num_samples'] != len(names) or not isinstance(records, list)
            or len(records) != len(names)):
        raise CacheValidationError('generation sample set differs from its identity')
    expected_paths = [(directory / name).resolve(strict=True) for name in names]
    if [Path(path).resolve(strict=True) for path in resolved_paths] != expected_paths:
        raise CacheValidationError('upstream reader resolved a different sample set')
    store = AceStepCacheStore(directory.parent)
    _entries(directory, set(names) | {'manifest.json'})
    for key, name, record in zip(ids, names, records):
        if (not isinstance(record, dict) or set(record) != {'id', 'file', 'sha256', 'bytes', 'schema'}
                or record['id'] != key or record['file'] != name
                or not is_sha256(record['sha256']) or type(record['bytes']) is not int
                or record['bytes'] <= 0):
            raise CacheValidationError('generation sample record is invalid')
        actual = store._payload(directory / name, execution, record)
        if canonical_bytes(actual['schema']) != canonical_bytes(record['schema']):
            raise CacheValidationError('generation payload schema differs from its record')
    _entries(directory, set(names) | {'manifest.json'})
    if _read_manifest_snapshot(manifest_path)[1] != manifest_sha:
        raise CacheValidationError('generation manifest changed while binding the reader')
    return ReaderBinding(directory, manifest_sha, tuple(names),
                         tuple(canonical_bytes(record) for record in records), execution)


def load_bound_reader_sample(binding: ReaderBinding, index: int) -> dict[str, Any]:
    '''Hash and decode the exact open file consumed by the training reader.'''
    if not isinstance(binding, ReaderBinding):
        raise CacheValidationError('reader binding is missing')
    name = binding.samples[index]
    record = json.loads(binding.records[index].decode('utf-8'))
    directory = binding.directory
    _directory(directory)
    _entries(directory, set(binding.samples) | {'manifest.json'})
    if _read_manifest_snapshot(directory / 'manifest.json')[1] != binding.manifest_sha256:
        raise CacheValidationError('generation manifest changed after reader binding')
    path = directory / name
    handle, before = _open_regular(path)
    with handle:
        digest, size = _hash_handle(handle)
        if digest != record['sha256'] or size != record['bytes'] or size != before.st_size:
            raise CacheValidationError('reader payload digest or size differs')
        handle.seek(0)
        import torch
        value = torch.load(handle, map_location='cpu', weights_only=True)
        schema = _schema_tree(value, torch)
        issue = _ace_schema_issue(schema, binding.execution)
        if issue or canonical_bytes(schema) != canonical_bytes(record['schema']):
            raise CacheValidationError(issue or 'reader payload schema differs')
        second = _hash_handle(handle)
        _finish_read(handle, path, before)
        if second != (digest, size):
            raise CacheValidationError('reader payload changed during decoding')
    if _read_manifest_snapshot(directory / 'manifest.json')[1] != binding.manifest_sha256:
        raise CacheValidationError('generation manifest changed during reading')
    _entries(directory, set(binding.samples) | {'manifest.json'})
    return value
