'''Versioned references and conservative metadata compatibility checks.

An artifact_id is an opaque selection key, not a content digest. A verified
manifest digest is a producer attestation; this module does not hash files.
'''
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

if TYPE_CHECKING:
    from arrietty.configs.eval import EvalConfig


CONTRACT_VERSION = 1


class ContractError(ValueError):
    pass


class UnsupportedContractVersion(ContractError):
    pass


@dataclass(slots=True, kw_only=True)
class Provenance:
    source: str | None = None
    transform: str | None = None
    model: str | None = None
    model_revision: str | None = None
    encoder: str | None = None
    encoder_revision: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _record_dict(self, {})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Provenance:
        if not isinstance(data, dict):
            raise ContractError('provenance must be an object')
        names = {item.name for item in fields(cls) if item.name != 'extra'}
        return cls(
            **{name: data[name] for name in names if name in data},
            extra={name: value for name, value in data.items() if name not in names},
        )


@dataclass(frozen=True, slots=True)
class ValidationReport:
    status: Literal['valid', 'unknown', 'invalid']
    issues: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status == 'valid'

    def __bool__(self) -> bool:
        return self.valid

    def to_dict(self) -> dict[str, Any]:
        return {'status': self.status, 'issues': list(self.issues)}


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    status: Literal['compatible', 'incompatible', 'unknown', 'invalid']
    issues: tuple[str, ...] = ()

    @property
    def compatible(self) -> bool:
        return self.status == 'compatible'

    def __bool__(self) -> bool:
        return self.compatible

    def to_dict(self) -> dict[str, Any]:
        return {'status': self.status, 'issues': list(self.issues)}


@dataclass(slots=True, kw_only=True)
class ArtifactRef:
    kind: ClassVar[str] = 'artifact'
    version: ClassVar[int] = CONTRACT_VERSION
    path: str | None = None
    artifact_id: str | None = None
    provenance: Provenance | None = field(default_factory=Provenance)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _record_dict(self, {'kind': self.kind, 'version': self.version})

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactRef:
        return parse_reference(data, kind=cls.kind)

    @classmethod
    def from_json(cls, data: str) -> ArtifactRef:
        return parse_reference(data, kind=cls.kind)

    def validate(self) -> ValidationReport:
        return validate_reference(self)

    def compatible_with(self, other: ArtifactRef) -> CompatibilityReport:
        return check_compatibility(self, other)


@dataclass(slots=True, kw_only=True)
class DatasetRef(ArtifactRef):
    kind: ClassVar[str] = 'dataset'
    manifest_format: str | None = None
    example_count: int | None = None
    digest: str | None = None
    digest_algorithm: str | None = None
    digest_verified: bool | None = None


@dataclass(slots=True, kw_only=True)
class AudioRef(ArtifactRef):
    kind: ClassVar[str] = 'audio'
    sample_rate_hz: int | None = None
    channels: int | None = None

    @classmethod
    def from_wav(cls, path: Path, *, artifact_id: str, provenance: Provenance) -> AudioRef:
        try:
            rate, channels = _wav_format(path)
        except (OSError, ValueError, struct.error) as exc:
            raise ContractError(f'Audio handoff requires a readable PCM or float WAV: {path.name} ({exc})') from exc
        return cls(path=str(path), artifact_id=artifact_id, provenance=provenance,
                   sample_rate_hz=rate, channels=channels)

    def require_format(self, expected: AudioRef, *, link: str) -> None:
        for attribute, label in (('sample_rate_hz', 'sample rate (Hz)'), ('channels', 'channel count')):
            actual, required = getattr(self, attribute), getattr(expected, attribute)
            if actual is not None and required is not None and actual != required:
                raise ContractError(
                    f'Audio contract mismatch for {link}: producer {label} {actual}, consumer requires {required}. '
                    'Select compatible audio or insert an explicit conversion.'
                )


@dataclass(slots=True, kw_only=True)
class VideoRef(ArtifactRef):
    kind: ClassVar[str] = 'video'
    width: int | None = None
    height: int | None = None
    frame_rate_hz: float | None = None


@dataclass(slots=True, kw_only=True)
class MidiRef(ArtifactRef):
    kind: ClassVar[str] = 'midi'


@dataclass(slots=True, kw_only=True)
class AnnotationRef(ArtifactRef):
    kind: ClassVar[str] = 'music_annotation'
    prompt: str = ''
    lyrics: str = ''
    row_count: int | None = None


def _wav_format(path: Path) -> tuple[int, int]:
    # Read the RIFF chunks without an audio library in the Studio environment.
    # The backend may write IEEE float or WAVE_FORMAT_EXTENSIBLE in addition to PCM.
    with path.open('rb') as stream:
        audio_format: tuple[int, int, int] | None = None
        container, length, kind = struct.unpack('<4sI4s', stream.read(12))
        end = length + 8
        if (container, kind) != (b'RIFF', b'WAVE') or end > path.stat().st_size:
            raise ValueError('invalid or truncated RIFF/WAVE container')
        while stream.tell() + 8 <= end:
            chunk, size = struct.unpack('<4sI', stream.read(8))
            next_chunk = stream.tell() + size
            if next_chunk > end:
                raise ValueError('truncated WAV chunk')
            if chunk == b'fmt ':
                header = stream.read(min(size, 40))
                encoding, channels, rate, _, alignment, bits = struct.unpack_from('<HHIIHH', header)
                if encoding == 0xFFFE and len(header) == 40:
                    subtype = header[24:40]
                    if subtype[4:] == bytes.fromhex('00001000800000aa00389b71'):
                        encoding = int.from_bytes(subtype[:4], 'little')
                if (bits not in {1: {8, 16, 24, 32}, 3: {32, 64}}.get(encoding, set())
                        or channels < 1 or rate < 1 or alignment != channels * (bits // 8)):
                    raise ValueError('unsupported WAV sample format')
                audio_format = rate, channels, alignment
            if chunk == b'data':
                if audio_format is None or size == 0 or size % audio_format[2]:
                    raise ValueError('missing format, empty audio or incomplete frame')
                return audio_format[0], audio_format[1]
            stream.seek(next_chunk + (size & 1))
        raise ValueError('missing WAV data chunk')


@dataclass(slots=True, kw_only=True)
class FeatureRef(ArtifactRef):
    kind: ClassVar[str] = 'feature'
    feature_space: str | None = None
    sample_rate_hz: int | None = None
    token_rate_hz: float | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    normalization: str | None = None


@dataclass(slots=True, kw_only=True)
class AdapterRef(ArtifactRef):
    kind: ClassVar[str] = 'adapter'
    adapter_format: str | None = None
    adapter_type: str | None = None
    rank: int | None = None
    target_modules: tuple[str, ...] | None = None


@dataclass(slots=True, kw_only=True)
class RunRef(ArtifactRef):
    kind: ClassVar[str] = 'run'
    run_id: str | None = None
    project_name: str | None = None
    backend: str | None = None


class _ImplicitLegacyOutputPolicy(str):
    '''A legacy policy that may be omitted from the reference wire format.'''

    __slots__ = ()


_IMPLICIT_LEGACY_OUTPUT_POLICY = _ImplicitLegacyOutputPolicy('legacy_explicit')


@dataclass(slots=True, kw_only=True)
class EvalRef(ArtifactRef):
    kind: ClassVar[str] = 'eval'
    eval_id: str | None = None
    run_id: str | None = None
    adapter: AdapterRef | None = None
    ar_adapter: AdapterRef | None = None
    nar_adapter: AdapterRef | None = None
    checkpoint_step: int | None = None
    prompt_id: str = ''
    lyrics: str = ''
    style_prompt: str = ''
    reference_audio: AudioRef | None = None
    duration_seconds: float = 30.0
    seed: int = 0
    steps: int = 16
    cfg_strength: float = 2.0
    candidate_count: int = 1
    compare_base: bool = False
    evaluate_saved_checkpoints: bool = False
    compare_base_once: bool = True
    seeds_per_prompt: int = 1
    prompt_suite: dict[str, Any] | None = None
    prompt_suite_base_dir: str | None = None
    audio_output: AudioRef | None = None
    output_policy: str = _IMPLICIT_LEGACY_OUTPUT_POLICY

    def to_eval_config(self) -> EvalConfig:
        return eval_config_from_ref(self)


_REF_TYPES: dict[str, type[ArtifactRef]] = {
    'dataset': DatasetRef,
    'audio': AudioRef,
    'midi': MidiRef,
    'music_annotation': AnnotationRef,
    'video': VideoRef,
    'feature': FeatureRef,
    'adapter': AdapterRef,
    'run': RunRef,
    'eval': EvalRef,
}
_EVAL_CHILDREN = {
    'adapter': ('adapter_path', 'adapter'),
    'ar_adapter': ('ar_adapter_path', 'adapter'),
    'nar_adapter': ('nar_adapter_path', 'adapter'),
    'reference_audio': ('reference_audio', 'audio'),
    'audio_output': ('audio_output', 'audio'),
}
# These are runtime state, not reference metadata.
_EVAL_RUNTIME_FIELDS = frozenset({'_output_bound', '_requested_audio_output'})


def _encode(value: Any) -> Any:
    if isinstance(value, (ArtifactRef, Provenance)):
        return value.to_dict()
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    return value


def _record_dict(value: Any, header: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value.extra, dict) or any(not isinstance(key, str) for key in value.extra):
        raise ContractError('extra fields must be an object with string keys')
    names = {item.name for item in fields(value) if item.name != 'extra'}
    if set(value.extra) & (names | set(header)):
        raise ContractError('extra fields collide with contract fields')
    ignored = _EVAL_RUNTIME_FIELDS if isinstance(value, EvalRef) else ()
    result = {key: _encode(item) for key, item in value.extra.items() if key not in ignored}
    result.update(header)
    for item in fields(value):
        if item.name == 'extra':
            continue
        if (isinstance(value, EvalRef)
                and item.name in {'prompt_suite', 'prompt_suite_base_dir'}
                and getattr(value, item.name) is None):
            continue
        if (
            isinstance(value, EvalRef) and item.name == 'output_policy'
            and isinstance(value.output_policy, _ImplicitLegacyOutputPolicy)
            and value.output_policy == 'legacy_explicit'
        ):
            # An absent policy retains the historical explicit meaning.
            continue
        result[item.name] = _encode(getattr(value, item.name))
    return result


def _migrate_v0(data: dict[str, Any], kind: str) -> dict[str, Any]:
    result = dict(data)
    aliases = {
        'dataset': {'path': ('output_manifest', 'manifest_path', 'manifest_csv'), 'example_count': ('output_examples',)},
        'audio': {'path': ('audio_path',), 'sample_rate_hz': ('sample_rate',)},
        'feature': {
            'path': ('feature_path',), 'feature_space': ('space',),
            'sample_rate_hz': ('sample_rate',), 'token_rate_hz': ('token_rate',),
        },
        'adapter': {'path': ('adapter_path',), 'adapter_format': ('format',), 'adapter_type': ('peft_type',)},
        'run': {'path': ('output_dir',)},
    }
    for target, sources in aliases.get(kind, {}).items():
        if target not in result:
            for source in sources:
                if source in result:
                    result[target] = result[source]
                    break

    had_provenance = 'provenance' in result
    provenance = result.get('provenance')
    if provenance is None:
        provenance = {}
    if isinstance(provenance, dict):
        provenance = dict(provenance)
        for name in ('source', 'transform', 'model', 'model_revision', 'encoder', 'encoder_revision'):
            if name in result:
                provenance.setdefault(name, result[name])
        if kind == 'run' and 'model_variant' in result:
            provenance.setdefault('model', result['model_variant'])
        if kind == 'dataset' and 'input_manifest' in result:
            provenance.setdefault('source', result['input_manifest'])
            if 'output_manifest' in result and 'steps' in result:
                provenance.setdefault('transform', 'dataset_pipeline')
                provenance.setdefault('steps', result['steps'])
        if provenance or had_provenance:
            result['provenance'] = provenance

    if kind == 'eval':
        for target, (source, child_kind) in _EVAL_CHILDREN.items():
            if target not in result and source in result:
                result[target] = result[source]
            if isinstance(result.get(target), str):
                result[target] = {'kind': child_kind, 'path': result[target]}
    return result


def parse_reference(data: dict[str, Any] | str, *, kind: str | None = None) -> ArtifactRef:
    '''Parse JSON or a mapping, explicitly migrating unversioned/version-0 data.'''
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (TypeError, ValueError) as exc:
            raise ContractError('invalid reference JSON') from exc
    if not isinstance(data, dict):
        raise ContractError('reference must be an object')
    if 'kind' in data:
        ref_kind = data['kind']
        if not isinstance(ref_kind, str) or (kind is not None and ref_kind != kind):
            raise ContractError('reference kind does not match')
    else:
        ref_kind = kind
    if not isinstance(ref_kind, str) or ref_kind not in _REF_TYPES:
        raise ContractError('unknown or missing reference kind')
    version = data.get('version', 0)
    if type(version) is not int or version < 0:
        raise ContractError('reference version must be a nonnegative integer')
    if version > CONTRACT_VERSION:
        raise UnsupportedContractVersion(f'unsupported {ref_kind} reference version: {version}')
    migrated = _migrate_v0(data, ref_kind) if version == 0 else dict(data)
    cls = _REF_TYPES[ref_kind]
    names = {item.name for item in fields(cls) if item.name != 'extra'}
    values = {name: migrated[name] for name in names if name in migrated}
    if isinstance(values.get('provenance'), dict):
        values['provenance'] = Provenance.from_dict(values['provenance'])
    if ref_kind == 'feature' and isinstance(values.get('shape'), list):
        values['shape'] = tuple(values['shape'])
    if ref_kind == 'adapter' and isinstance(values.get('target_modules'), list):
        values['target_modules'] = tuple(values['target_modules'])
    if ref_kind == 'eval':
        for name, (_, child_kind) in _EVAL_CHILDREN.items():
            if isinstance(values.get(name), dict):
                values[name] = parse_reference(values[name], kind=child_kind)
    extras = {name: value for name, value in migrated.items() if name not in names and name not in {'kind', 'version'}}
    if ref_kind == 'eval':
        for name in _EVAL_RUNTIME_FIELDS:
            extras.pop(name, None)
    return cls(**values, extra=extras)


def validate_reference(data: ArtifactRef | dict[str, Any] | str, *, kind: str | None = None) -> ValidationReport:
    try:
        ref = data if isinstance(data, ArtifactRef) else parse_reference(data, kind=kind)
        if kind is not None and ref.kind != kind:
            raise ContractError('reference kind does not match')
    except ContractError as exc:
        return ValidationReport('invalid', (str(exc),))
    return _validate(ref)


def _validate(ref: ArtifactRef) -> ValidationReport:
    errors: list[str] = []
    unknown: list[str] = []
    if type(ref) not in _REF_TYPES.values():
        return ValidationReport('invalid', ('unsupported reference type',))

    def string(value: Any, name: str, required: bool = False) -> None:
        if value is None:
            if required:
                unknown.append(f'{name} is missing')
        elif not isinstance(value, str):
            errors.append(f'{name} must be a string')
        elif required and not value.strip():
            unknown.append(f'{name} is missing')

    def integer(value: Any, name: str, required: bool = False, minimum: int | None = None) -> None:
        if value is None:
            if required:
                unknown.append(f'{name} is missing')
        elif type(value) is not int or (minimum is not None and value < minimum):
            errors.append(f'{name} must be an integer in range')

    def number(value: Any, name: str, required: bool = False, positive: bool = False) -> None:
        if value is None:
            if required:
                unknown.append(f'{name} is missing')
            return
        if type(value) not in (int, float):
            errors.append(f'{name} must be a finite number')
            return
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or (positive and value <= 0):
            errors.append(f'{name} must be a finite number in range')

    string(ref.path, 'path', required=not isinstance(ref, EvalRef))
    string(ref.artifact_id, 'artifact_id')
    provenance = ref.provenance
    if provenance is None:
        provenance = Provenance()
    elif not isinstance(provenance, Provenance):
        errors.append('provenance must be an object')
        provenance = Provenance()
    model_required = isinstance(ref, (FeatureRef, AdapterRef, EvalRef))
    for name in ('source', 'transform', 'model', 'model_revision', 'encoder', 'encoder_revision'):
        required = (model_required and name in {'model', 'model_revision'}) or (
            isinstance(ref, FeatureRef) and name in {'transform', 'encoder', 'encoder_revision'}
        )
        string(getattr(provenance, name), f'provenance.{name}', required=required)

    if isinstance(ref, DatasetRef):
        string(ref.manifest_format, 'manifest_format', required=True)
        integer(ref.example_count, 'example_count', minimum=0)
        string(ref.digest, 'digest', required=True)
        string(ref.digest_algorithm, 'digest_algorithm', required=True)
        if ref.digest_verified is not None and type(ref.digest_verified) is not bool:
            errors.append('digest_verified must be a boolean')
        elif ref.digest_verified is not True:
            unknown.append('digest is not verified')
        if ref.digest_verified is True and (
            not isinstance(ref.digest, str) or not ref.digest.strip()
            or not isinstance(ref.digest_algorithm, str) or not ref.digest_algorithm.strip()
        ):
            errors.append('a verified digest requires a digest and algorithm')
        if isinstance(ref.digest, str) and ref.digest.strip() and isinstance(ref.digest_algorithm, str) and ref.digest_algorithm.strip():
            length = {'sha1': 40, 'sha256': 64, 'sha512': 128}.get(ref.digest_algorithm.lower())
            if length is None:
                unknown.append('digest algorithm is not recognized')
            elif len(ref.digest) != length or any(char not in '0123456789abcdefABCDEF' for char in ref.digest):
                errors.append('digest is not valid hexadecimal for its algorithm')
    elif isinstance(ref, AudioRef):
        integer(ref.sample_rate_hz, 'sample_rate_hz', required=True, minimum=1)
        integer(ref.channels, 'channels', required=True, minimum=1)
    elif isinstance(ref, VideoRef):
        integer(ref.width, 'width', minimum=1)
        integer(ref.height, 'height', minimum=1)
        number(ref.frame_rate_hz, 'frame_rate_hz', positive=True)
    elif isinstance(ref, AnnotationRef):
        string(ref.prompt, 'prompt')
        string(ref.lyrics, 'lyrics')
        integer(ref.row_count, 'row_count', minimum=0)
    elif isinstance(ref, FeatureRef):
        string(ref.feature_space, 'feature_space', required=True)
        integer(ref.sample_rate_hz, 'sample_rate_hz', required=True, minimum=1)
        number(ref.token_rate_hz, 'token_rate_hz', required=True, positive=True)
        if ref.shape is None:
            unknown.append('shape is missing')
        elif not isinstance(ref.shape, (tuple, list)) or not ref.shape or any(type(dim) is not int or dim <= 0 for dim in ref.shape):
            errors.append('shape must contain positive integer dimensions')
        string(ref.dtype, 'dtype', required=True)
        string(ref.normalization, 'normalization', required=True)
    elif isinstance(ref, AdapterRef):
        string(ref.adapter_format, 'adapter_format', required=True)
        string(ref.adapter_type, 'adapter_type', required=True)
        integer(ref.rank, 'rank', required=True, minimum=1)
        if ref.target_modules is None:
            unknown.append('target_modules is missing')
        elif not isinstance(ref.target_modules, (tuple, list)) or not ref.target_modules or any(
            not isinstance(item, str) or not item.strip() for item in ref.target_modules
        ):
            errors.append('target_modules must contain nonempty strings')
    elif isinstance(ref, RunRef):
        string(ref.run_id, 'run_id', required=True)
        string(ref.project_name, 'project_name')
        string(ref.backend, 'backend')
    elif isinstance(ref, EvalRef):
        if not isinstance(ref.output_policy, str) or ref.output_policy not in {'legacy_explicit', 'run_relative'}:
            errors.append('output_policy must be legacy_explicit or run_relative')
        elif ref.output_policy == 'run_relative' and isinstance(ref.audio_output, AudioRef):
            from arrietty.config_base import ConfigError
            from arrietty.configs.eval import run_relative_output

            try:
                destination = ref.audio_output.path
                # Reject POSIX roots on Windows as well as on POSIX.
                if isinstance(destination, str) and destination.strip().startswith('/'):
                    raise ConfigError('run-relative audio_output must not be absolute or escape the run')
                run_relative_output(destination)
            except ConfigError as exc:
                errors.append(f'audio_output: {exc}')
        string(ref.eval_id, 'eval_id', required=True)
        string(ref.run_id, 'run_id')
        integer(ref.checkpoint_step, 'checkpoint_step', minimum=0)
        for name in ('prompt_id', 'lyrics', 'style_prompt'):
            if not isinstance(getattr(ref, name), str):
                errors.append(f'{name} must be a string')
        number(ref.duration_seconds, 'duration_seconds', required=True, positive=True)
        number(ref.cfg_strength, 'cfg_strength', required=True)
        integer(ref.seed, 'seed', required=True)
        for name in ('steps', 'candidate_count', 'seeds_per_prompt'):
            integer(getattr(ref, name), name, required=True, minimum=1)
        for name in ('compare_base', 'evaluate_saved_checkpoints', 'compare_base_once'):
            if type(getattr(ref, name)) is not bool:
                errors.append(f'{name} must be a boolean')
        if ref.prompt_suite is not None:
            from arrietty.config_base import ConfigError
            from arrietty.prompt_suites import PromptSuite

            try:
                PromptSuite.from_dict(ref.prompt_suite)
            except (ConfigError, ValueError, TypeError) as exc:
                errors.append(f'prompt_suite: {exc}')
        if ref.prompt_suite_base_dir is not None:
            if (not isinstance(ref.prompt_suite_base_dir, str)
                    or not ref.prompt_suite_base_dir.strip()
                    or '\x00' in ref.prompt_suite_base_dir
                    or not Path(ref.prompt_suite_base_dir).is_absolute()):
                errors.append('prompt_suite_base_dir must be an absolute path')
            elif ref.prompt_suite is None:
                errors.append('prompt_suite_base_dir requires prompt_suite')
        for name, (_, child_kind) in _EVAL_CHILDREN.items():
            child = getattr(ref, name)
            if child is None:
                continue
            if not isinstance(child, _REF_TYPES[child_kind]):
                errors.append(f'{name} must be a {child_kind} reference')
                continue
            report = _validate(child)
            if report.status != 'valid':
                destination = errors if report.status == 'invalid' else unknown
                destination.extend(f'{name}: {issue}' for issue in report.issues)

    try:
        json.dumps(ref.to_dict(), allow_nan=False)
    except (TypeError, ValueError, AttributeError, RecursionError) as exc:
        errors.append(f'reference is not JSON serializable: {exc}')
    status = 'invalid' if errors else 'unknown' if unknown else 'valid'
    return ValidationReport(status, tuple(errors + unknown))


def _known(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _feature_pairs(left: FeatureRef, right: FeatureRef) -> list[tuple[str, Any, Any]]:
    lp = left.provenance if isinstance(left.provenance, Provenance) else Provenance()
    rp = right.provenance if isinstance(right.provenance, Provenance) else Provenance()
    return [
        ('feature_space', left.feature_space, right.feature_space),
        ('encoder', lp.encoder, rp.encoder),
        ('encoder_revision', lp.encoder_revision, rp.encoder_revision),
        ('model', lp.model, rp.model),
        ('model_revision', lp.model_revision, rp.model_revision),
        ('transform', lp.transform, rp.transform),
        ('sample_rate_hz', left.sample_rate_hz, right.sample_rate_hz),
        ('token_rate_hz', left.token_rate_hz, right.token_rate_hz),
        ('shape', tuple(left.shape) if left.shape is not None else None, tuple(right.shape) if right.shape is not None else None),
        ('dtype', left.dtype, right.dtype),
        ('normalization', left.normalization, right.normalization),
    ]


def check_compatibility(left: ArtifactRef, right: ArtifactRef) -> CompatibilityReport:
    '''Compare declared contract metadata, not bytes or actual model loadability.'''
    if not isinstance(left, ArtifactRef) or not isinstance(right, ArtifactRef):
        return CompatibilityReport('invalid', ('both values must be references',))
    left_report, right_report = left.validate(), right.validate()
    if left_report.status == 'invalid' or right_report.status == 'invalid':
        issues = tuple(f'{side}: {issue}' for side, report in (('left', left_report), ('right', right_report)) for issue in report.issues)
        return CompatibilityReport('invalid', issues)
    if type(left) is not type(right):
        return CompatibilityReport('incompatible', ('reference kinds differ',))
    if isinstance(left, FeatureRef):
        for name, first, second in _feature_pairs(left, right):
            if _known(first) and _known(second) and first != second:
                return CompatibilityReport('incompatible', (f'{name} differs',))
    if left_report.status == 'unknown' or right_report.status == 'unknown':
        issues = tuple(f'{side}: {issue}' for side, report in (('left', left_report), ('right', right_report)) for issue in report.issues)
        return CompatibilityReport('unknown', issues)

    pairs: list[tuple[str, Any, Any]] = []
    if isinstance(left, FeatureRef):
        pairs = _feature_pairs(left, right)
    elif isinstance(left, DatasetRef):
        pairs = [
            ('manifest_format', left.manifest_format, right.manifest_format),
            ('digest_algorithm', left.digest_algorithm.lower(), right.digest_algorithm.lower()),
            ('digest', left.digest.lower(), right.digest.lower()),
        ]
    elif isinstance(left, AudioRef):
        pairs = [('sample_rate_hz', left.sample_rate_hz, right.sample_rate_hz), ('channels', left.channels, right.channels)]
    elif isinstance(left, VideoRef):
        names = ('width', 'height', 'frame_rate_hz')
        metadata = [(name, getattr(left, name), getattr(right, name)) for name in names]
        pairs = [(name, first, second) for name, first, second in metadata if first is not None and second is not None]
    elif isinstance(left, AdapterRef):
        pairs = [
            ('adapter_format', left.adapter_format, right.adapter_format),
            ('adapter_type', left.adapter_type, right.adapter_type),
            ('rank', left.rank, right.rank),
            ('target_modules', tuple(left.target_modules), tuple(right.target_modules)),
            ('model', left.provenance.model, right.provenance.model),
            ('model_revision', left.provenance.model_revision, right.provenance.model_revision),
        ]
    elif isinstance(left, RunRef):
        pairs = [('run_id', left.run_id, right.run_id), ('path', left.path, right.path)]
    elif isinstance(left, EvalRef):
        names = (
            'eval_id', 'run_id', 'checkpoint_step', 'prompt_id', 'lyrics', 'style_prompt',
            'duration_seconds', 'seed', 'steps', 'cfg_strength', 'candidate_count',
            'compare_base', 'evaluate_saved_checkpoints', 'compare_base_once', 'seeds_per_prompt',
            'prompt_suite_base_dir', 'output_policy',
        )
        pairs = [(name, getattr(left, name), getattr(right, name)) for name in names]
        from arrietty.prompt_suites import PromptSuite

        left_suite = PromptSuite.from_dict(left.prompt_suite).to_dict() if left.prompt_suite is not None else None
        right_suite = PromptSuite.from_dict(right.prompt_suite).to_dict() if right.prompt_suite is not None else None
        pairs.append(('prompt_suite', left_suite, right_suite))
        pairs.extend([
            ('model', left.provenance.model, right.provenance.model),
            ('model_revision', left.provenance.model_revision, right.provenance.model_revision),
        ])
    differences = tuple(f'{name} differs' for name, first, second in pairs if first != second)
    if differences:
        return CompatibilityReport('incompatible', differences)

    if isinstance(left, RunRef):
        lp = left.provenance if isinstance(left.provenance, Provenance) else Provenance()
        rp = right.provenance if isinstance(right.provenance, Provenance) else Provenance()
        optional = [
            ('project_name', left.project_name, right.project_name), ('backend', left.backend, right.backend),
            ('model', lp.model, rp.model), ('model_revision', lp.model_revision, rp.model_revision),
        ]
        for name, first, second in optional:
            if first != second:
                if not _known(first) or not _known(second):
                    return CompatibilityReport('unknown', (f'{name} is missing',))
                return CompatibilityReport('incompatible', (f'{name} differs',))
    if isinstance(left, EvalRef):
        for name in _EVAL_CHILDREN:
            first, second = getattr(left, name), getattr(right, name)
            if first is None and second is None:
                continue
            if first is None or second is None or first.path != second.path:
                return CompatibilityReport('incompatible', (f'{name} differs',))
            report = check_compatibility(first, second)
            if not report:
                return report
    return CompatibilityReport('compatible')


def run_ref_from_record(record: dict[str, Any]) -> RunRef:
    '''Extract stable identity without copying mutable run status into the reference.'''
    return RunRef(
        run_id=record.get('run_id'),
        path=record.get('output_dir'),
        project_name=record.get('project_name'),
        backend=record.get('backend'),
        provenance=Provenance(model=record.get('model_variant')),
    )


def eval_ref_from_config(
    config: EvalConfig, *, eval_id: str | None = None, run_id: str | None = None,
    model: str | None = None, model_revision: str | None = None,
) -> EvalRef:
    def adapter(path: Path | None) -> AdapterRef | None:
        return AdapterRef(path=str(path)) if path is not None else None

    def audio(path: Path | None, *, portable: bool = False) -> AudioRef | None:
        if path is None:
            return None
        text = path.as_posix() if portable and isinstance(path, Path) else str(path)
        return AudioRef(path=text)

    # Binding changes the live destination, not the declared request.
    requested = config._requested_audio_output if config._output_bound else config.audio_output
    policy = config.output_policy
    if isinstance(policy, str) and policy == 'legacy_explicit':
        policy = _IMPLICIT_LEGACY_OUTPUT_POLICY

    return EvalRef(
        eval_id=eval_id, run_id=run_id, provenance=Provenance(model=model, model_revision=model_revision),
        adapter=adapter(config.adapter_path), ar_adapter=adapter(config.ar_adapter_path),
        nar_adapter=adapter(config.nar_adapter_path), checkpoint_step=config.checkpoint_step,
        prompt_id=config.prompt_id, lyrics=config.lyrics, style_prompt=config.style_prompt,
        reference_audio=audio(config.reference_audio), duration_seconds=config.duration_seconds,
        seed=config.seed, steps=config.steps, cfg_strength=config.cfg_strength,
        candidate_count=config.candidate_count, compare_base=config.compare_base,
        evaluate_saved_checkpoints=config.evaluate_saved_checkpoints, compare_base_once=config.compare_base_once,
        seeds_per_prompt=config.seeds_per_prompt,
        prompt_suite=config.prompt_suite.to_dict() if config.prompt_suite is not None else None,
        prompt_suite_base_dir=str(config.prompt_suite_base_dir) if config.prompt_suite_base_dir is not None else None,
        audio_output=audio(requested, portable=isinstance(policy, str) and policy == 'run_relative'),
        output_policy=policy,
    )


def eval_config_from_ref(ref: EvalRef) -> EvalConfig:
    from arrietty.configs.eval import EvalConfig
    from arrietty.prompt_suites import PromptSuite

    if not isinstance(ref, EvalRef):
        raise ContractError('expected an eval reference')
    report = ref.validate()
    if report.status == 'invalid':
        raise ContractError('; '.join(report.issues))
    for name in ('duration_seconds', 'seed', 'steps', 'cfg_strength', 'candidate_count', 'seeds_per_prompt'):
        if getattr(ref, name) is None:
            raise ContractError(f'{name} is required to reconstruct an eval config')

    def path(child: ArtifactRef | None) -> Path | None:
        if child is None:
            return None
        if not isinstance(child.path, str) or not child.path.strip():
            raise ContractError('a configured reference requires a path')
        return Path(child.path)

    return EvalConfig(
        adapter_path=path(ref.adapter), ar_adapter_path=path(ref.ar_adapter), nar_adapter_path=path(ref.nar_adapter),
        checkpoint_step=ref.checkpoint_step, prompt_id=ref.prompt_id, lyrics=ref.lyrics,
        style_prompt=ref.style_prompt, reference_audio=path(ref.reference_audio),
        duration_seconds=ref.duration_seconds, seed=ref.seed, steps=ref.steps, cfg_strength=ref.cfg_strength,
        candidate_count=ref.candidate_count, compare_base=ref.compare_base,
        evaluate_saved_checkpoints=ref.evaluate_saved_checkpoints, compare_base_once=ref.compare_base_once,
        seeds_per_prompt=ref.seeds_per_prompt,
        prompt_suite=PromptSuite.from_dict(ref.prompt_suite) if ref.prompt_suite is not None else None,
        prompt_suite_base_dir=Path(ref.prompt_suite_base_dir) if ref.prompt_suite_base_dir is not None else None,
        audio_output=path(ref.audio_output), output_policy=str(ref.output_policy),
    )
