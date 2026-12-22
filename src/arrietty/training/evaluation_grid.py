'''Sequential, backend-independent evaluation execution and evidence.

The renderer is a cooperative callback, not a sandbox. It must write only in
request.output_dir, honor every requested field, and disable checkpoint
adapters for base requests. For base reuse, base_identity must identify all
base-model and rendering settings relevant to the output. Integration must
validate backend capabilities and implement actual config and RNG isolation.

Checkpoint paths and identities are declarations, not weight attestations.
The optional audio-seconds limit applies to planned requested durations, not a
measurement or a hard runtime limit. A limit cannot be checked when any
requested duration is unknown. Non-WAV media is accepted only as nonempty
bytes with a digest; its decoder and quality remain unknown.

Cancellation observed after a renderer returns marks that attempt cancelled,
even if it left readable files. Those files remain evidence, not reusable
baseline success. Original renderer and event exceptions are re-raised; when
possible they receive an evaluation_manifest_path attribute and an exception
note. Filesystem checks reject ordinary symlink and escape attempts, but do not
isolate a malicious callback or eliminate concurrent filesystem races.
'''
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import stat
import struct
import tempfile
import uuid
import wave
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from arrietty.artifact_contracts import AudioRef, Provenance
from arrietty.config_base import ConfigError
from arrietty.prompt_suites import PromptCase, PromptSuite


_AUDIO = frozenset({'.wav', '.flac', '.mp3', '.ogg', '.m4a'})
_MIDI = frozenset({'.mid', '.midi'})
_MEDIA = _AUDIO | _MIDI


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False,
    ).encode('ascii')


def _stable_id(namespace: str, value: Any) -> str:
    return hashlib.sha256(_canonical({'namespace': namespace, 'value': value})).hexdigest()


def _valid_string(value: Any, name: str) -> str:
    if type(value) is not str or chr(0) in value:
        raise ConfigError(f'{name} must be UTF-8 text without NUL')
    try:
        value.encode('utf-8')
    except UnicodeError as exc:
        raise ConfigError(f'{name} must be UTF-8 text without NUL') from exc
    return value


def _declared_text(value: Any, name: str) -> str:
    value = _valid_string(value, name)
    if not value.strip() or value != value.strip():
        raise ConfigError(f'{name} must be nonempty and have no surrounding whitespace')
    return value


def _absolute_path(value: Any, name: str) -> Path:
    if not isinstance(value, Path) or not value.is_absolute() or '..' in value.parts:
        raise ConfigError(f'{name} must be an absolute Path without parent traversal')
    _valid_string(str(value), name)
    return value


def _nonnegative_number(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ConfigError(f'{name} must be a finite nonnegative number')
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ConfigError(f'{name} must be a finite nonnegative number') from exc
    if not math.isfinite(number) or number < 0:
        raise ConfigError(f'{name} must be a finite nonnegative number')
    return 0.0 if number == 0 else number


@dataclass(frozen=True, slots=True)
class GridCheckpoint:
    '''Caller-declared checkpoint identity and location; no bytes are verified.'''

    identity: str
    path: Path
    step: int | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        _declared_text(self.identity, 'checkpoint identity')
        _absolute_path(self.path, 'checkpoint path')
        if self.step is not None and (type(self.step) is not int or self.step < 0):
            raise ConfigError('checkpoint step must be a nonnegative integer or None')
        if self.label is not None:
            _declared_text(self.label, 'checkpoint label')


@dataclass(frozen=True, slots=True)
class GridBudgetLimits:
    max_renders: int | None = None
    max_audio_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_renders is not None and (
            type(self.max_renders) is not int or self.max_renders < 0
        ):
            raise ConfigError('max_renders must be a nonnegative integer or None')
        if self.max_audio_seconds is not None:
            object.__setattr__(
                self, 'max_audio_seconds',
                _nonnegative_number(self.max_audio_seconds, 'max_audio_seconds'),
            )


@dataclass(frozen=True, slots=True)
class GridRenderRequest:
    suite_id: str
    suite_revision: str
    source_case_id: str
    source_case_revision: str
    case_id: str
    render_id: str
    checkpoint_identity: str
    checkpoint_path: Path
    checkpoint_step: int | None
    checkpoint_label: str | None
    seed: int
    adapter_strength: float
    variant: Literal['base', 'adapter']
    base_identity: str | None
    style_prompt: str
    lyrics: str
    reference_audio: str | None
    duration_seconds: float | None
    steps: int | None
    cfg_strength: float | None
    output_dir: Path


@dataclass(frozen=True, slots=True)
class GridEvent:
    index: int
    event_id: str
    kind: Literal['execution', 'case', 'file']
    status: str
    execution_id: str
    execution_dir: Path
    manifest_path: Path
    suite_id: str
    suite_revision: str
    case_id: str | None = None
    render_id: str | None = None
    source_case_id: str | None = None
    source_case_revision: str | None = None
    checkpoint_identity: str | None = None
    checkpoint_step: int | None = None
    seed: int | None = None
    adapter_strength: float | None = None
    variant: str | None = None
    case_status: str | None = None
    file_id: str | None = None
    relative_path: str | None = None
    file_selection: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    source_render_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.update(
            version=1, execution_dir=str(self.execution_dir), manifest_path=str(self.manifest_path),
        )
        return value


@dataclass(frozen=True, slots=True)
class GridCounts:
    logical_cases: int
    attempted: int
    generated: int
    reused: int
    missing: int
    failed: int
    cancelled: int
    not_attempted: int
    running: int
    recorded_files: int


@dataclass(frozen=True, slots=True)
class GridExecutionResult:
    execution_id: str
    generation_dir: Path
    manifest_path: Path
    suite_snapshot_path: Path
    status: Literal['generated', 'cancelled']
    counts: GridCounts


class GridOutputError(ConfigError):
    '''The callback did not leave acceptable, confined output evidence.'''


@dataclass(frozen=True, slots=True)
class _Axis:
    prompt: PromptCase
    checkpoint: GridCheckpoint
    seed: int
    strength: float
    variant: Literal['base', 'adapter']
    case_id: str
    render_id: str


@dataclass(slots=True)
class _Inspection:
    status: Literal['recorded', 'missing', 'invalid']
    files: list[dict[str, Any]]
    issues: list[str]
    unsafe: bool


def _binding_copy(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if type(value) is not dict:
        raise ConfigError('binding must be a JSON object or None')
    active: set[int] = set()

    def copy_json(item: Any) -> Any:
        kind = type(item)
        if item is None or kind in (bool, int):
            return item
        if kind is float:
            if not math.isfinite(item):
                raise ConfigError('binding numbers must be finite')
            return item
        if kind is str:
            return _valid_string(item, 'binding text')
        if kind not in (dict, list):
            raise ConfigError('binding must contain only JSON values')
        marker = id(item)
        if marker in active:
            raise ConfigError('binding must not contain cycles')
        active.add(marker)
        try:
            if kind is list:
                return [copy_json(child) for child in item]
            return {
                _valid_string(key, 'binding key'): copy_json(child)
                for key, child in item.items()
            }
        finally:
            active.remove(marker)

    try:
        result = copy_json(value)
        _canonical(result)
        return result
    except ConfigError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ConfigError('binding must be a finite JSON object') from exc


def _note(exc: BaseException, text: str) -> None:
    add_note = getattr(exc, 'add_note', None)
    if callable(add_note):
        try:
            add_note(text)
        except BaseException:
            pass


def _error_info(exc: BaseException, stage: str) -> dict[str, str]:
    try:
        message = str(exc)
    except BaseException:
        message = '<exception message unavailable>'
    return {'type': type(exc).__name__, 'message': message, 'stage': stage}


def _attach_manifest(exc: BaseException, path: Path) -> None:
    try:
        setattr(exc, 'evaluation_manifest_path', path)
    except BaseException:
        pass
    _note(exc, f'Evaluation manifest: {path}')


def _require_dir(path: Path) -> None:
    if not path.is_absolute():
        raise ConfigError('owned directory must be absolute')
    current = Path(path.anchor)
    parts = (current,) + tuple(Path(part) for part in path.parts[1:])
    for index, part in enumerate(parts):
        if index:
            current = current / part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise ConfigError(f'owned directory must not traverse a symlink or non-directory: {current}')


def _make_root(root: Path) -> None:
    current = Path(root.anchor)
    _require_dir(current)
    for part in root.parts[1:]:
        current = current / part
        try:
            current.mkdir(mode=0o700)
        except FileExistsError:
            pass
        _require_dir(current)


def _new_generation(root: Path) -> tuple[Path, str]:
    _make_root(root)
    execution_id = uuid.uuid4().hex
    generation = root / ('generation-' + execution_id)
    try:
        generation.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise ConfigError('execution generation destination already exists') from exc
    _require_dir(generation)
    return generation, execution_id


def _manifest_target_safe(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ConfigError('owned manifest must be a regular, unlinked file')


def _write_manifest(generation: Path, payload: dict[str, Any]) -> None:
    _require_dir(generation)
    target = generation / 'manifest.json'
    _manifest_target_safe(target)
    encoded = _canonical(payload)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='wb', dir=generation, prefix='.manifest-', delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
        _require_dir(generation)
        _manifest_target_safe(target)
        os.replace(temporary, target)
        temporary = None
    except BaseException as exc:
        if temporary is not None:
            try:
                _require_dir(generation)
                temporary.unlink(missing_ok=True)
            except BaseException as cleanup:
                _note(exc, 'Could not remove the current generation temporary manifest: ' + str(cleanup))
        raise


def _discover(directory: Path) -> tuple[list[Path], list[str]]:
    found: list[Path] = []
    issues: list[str] = []

    def visit(folder: Path) -> None:
        _require_dir(folder)
        with os.scandir(folder) as iterator:
            entries = sorted(iterator, key=lambda item: item.name)
        for entry in entries:
            path = folder / entry.name
            relative = path.relative_to(directory)
            try:
                info = path.lstat()
            except FileNotFoundError:
                issues.append(f'output entry disappeared: {relative}')
                continue
            if stat.S_ISLNK(info.st_mode):
                issues.append(f'symlink in assigned output directory: {relative}')
            elif stat.S_ISDIR(info.st_mode):
                visit(path)
            elif path.suffix.lower() in _MEDIA:
                if stat.S_ISREG(info.st_mode):
                    found.append(relative)
                else:
                    issues.append(f'non-regular media entry: {relative}')

    visit(directory)
    return found, issues


def _candidate(value: Any, directory: Path) -> Path:
    if not isinstance(value, Path):
        raise ConfigError('renderer outputs must be Path values')
    _valid_string(str(value), 'renderer output path')
    if value.is_absolute():
        try:
            relative = value.relative_to(directory)
        except ValueError as exc:
            raise ConfigError('renderer output escapes its assigned directory') from exc
    else:
        if value.anchor:
            raise ConfigError('renderer output has an unsafe path anchor')
        relative = value
    if not relative.parts or relative == Path('.') or '..' in relative.parts:
        raise ConfigError('renderer output has an unsafe relative path')
    if relative.suffix.lower() not in _MEDIA:
        raise ConfigError('renderer output is not recognized audio or MIDI')
    return relative


def _stat_signature(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
        info.st_mtime_ns, info.st_ctime_ns,
    )


def _file_record(directory: Path, render_id: str, relative: Path) -> tuple[dict[str, Any], bool]:
    path = directory / relative
    file_id = _stable_id('grid-file/1', {
        'render_id': render_id, 'case_relative_path': relative.as_posix(),
    })
    item: dict[str, Any] = {
        'file_id': file_id,
        'case_relative_path': relative.as_posix(),
        'relative_path': (Path('cases') / render_id / relative).as_posix(),
        'format': relative.suffix.lower().lstrip('.'),
        'status': 'missing', 'size_bytes': None, 'sha256': None,
        'wav': None, 'artifact_ref': None,
        'validation': {'scope': 'unavailable', 'decoder_status': 'unknown', 'quality': 'unknown'},
    }

    def problem(status: str, message: str, unsafe: bool = False,
                decoder: str = 'unknown') -> tuple[dict[str, Any], bool]:
        item['status'] = status
        item['validation'] = {
            'scope': 'wav_container_and_frames' if decoder == 'invalid' else 'output_integrity',
            'decoder_status': decoder, 'quality': 'unknown', 'issue': message,
        }
        return item, unsafe

    try:
        _require_dir(path.parent)
        before = path.lstat()
    except FileNotFoundError:
        return problem('missing', 'output file does not exist')
    except ConfigError as exc:
        return problem('invalid', str(exc), True)
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        return problem('invalid', 'output must be a regular non-symlink file without hardlinks', True)

    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    flags |= getattr(os, 'O_NONBLOCK', 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return problem('missing', 'output file disappeared before inspection')
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return problem('invalid', 'output became a symlink', True)
        raise

    with os.fdopen(descriptor, 'rb') as handle:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode) or _stat_signature(opened) != _stat_signature(before):
            return problem('invalid', 'output changed before inspection', True)
        item['size_bytes'] = opened.st_size
        if opened.st_size <= 0:
            return problem('invalid', 'output file is empty')
        digest = hashlib.sha256()
        total = 0
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            total += len(block)
            digest.update(block)
        item['sha256'] = 'sha256:' + digest.hexdigest()
        wav_metadata: dict[str, Any] | None = None
        if relative.suffix.lower() == '.wav':
            try:
                handle.seek(0)
                with wave.open(handle, 'rb') as reader:
                    channels = reader.getnchannels()
                    rate = reader.getframerate()
                    width = reader.getsampwidth()
                    frames = reader.getnframes()
                    if channels <= 0 or rate <= 0 or width <= 0 or frames <= 0 or reader.getcomptype() != 'NONE':
                        raise wave.Error('WAV must contain readable nonempty PCM frames')
                    frame_bytes = channels * width
                    chunk_frames = max(1, (1024 * 1024) // frame_bytes)
                    remaining = frames
                    while remaining:
                        take = min(remaining, chunk_frames)
                        if len(reader.readframes(take)) != take * frame_bytes:
                            raise wave.Error('truncated WAV frame data')
                        remaining -= take
                    wav_metadata = {
                        'sample_rate_hz': rate, 'channels': channels,
                        'sample_width_bytes': width, 'frames': frames,
                        'duration_seconds': frames / rate,
                    }
            except (wave.Error, EOFError, ValueError, struct.error, OSError) as exc:
                return problem('invalid', f'invalid WAV: {exc}', decoder='invalid')
        after = os.fstat(handle.fileno())
        try:
            _require_dir(path.parent)
            final = path.lstat()
        except FileNotFoundError:
            return problem('missing', 'output disappeared during inspection')
        except ConfigError as exc:
            return problem('invalid', str(exc), True)
        if (total != opened.st_size or _stat_signature(opened) != _stat_signature(after)
                or _stat_signature(opened) != _stat_signature(final)):
            return problem('invalid', 'output changed during inspection', True)

    item['status'] = 'recorded'
    item['wav'] = wav_metadata
    item['validation'] = {
        'scope': 'wav_container_and_frames' if wav_metadata is not None else 'nonempty_bytes_and_sha256',
        'decoder_status': 'readable' if wav_metadata is not None else 'unknown',
        'decoder': 'stdlib.wave' if wav_metadata is not None else None,
        'quality': 'unknown',
    }
    suffix = relative.suffix.lower()
    if suffix in _AUDIO:
        item['artifact_ref'] = AudioRef(
            path=str(path), artifact_id=file_id,
            sample_rate_hz=wav_metadata['sample_rate_hz'] if wav_metadata else None,
            channels=wav_metadata['channels'] if wav_metadata else None,
            provenance=Provenance(),
        ).to_dict()
    else:
        item['artifact_ref'] = {
            'kind': 'midi', 'version': 1, 'path': str(path),
            'artifact_id': file_id, 'format': item['format'],
        }
    return item, False


def _inspect(directory: Path, render_id: str, returned: Any) -> _Inspection:
    try:
        discovered, issues = _discover(directory)
    except FileNotFoundError:
        return _Inspection('missing', [], ['assigned output directory is missing'], False)
    except ConfigError as exc:
        return _Inspection('invalid', [], [str(exc)], True)
    invalid = bool(issues)
    unsafe = bool(issues)
    if returned is None:
        raw = discovered
        selection = 'discovered'
    elif isinstance(returned, Sequence) and not isinstance(returned, (str, bytes, bytearray)):
        raw = returned
        selection = 'returned'
    else:
        raw = ()
        selection = 'returned'
        issues.append('renderer must return a sequence of Path values or None')
        invalid = True
        unsafe = True
    candidates: list[Path] = []
    seen: set[Path] = set()
    for value in raw:
        try:
            relative = _candidate(value, directory)
        except ConfigError as exc:
            issues.append(str(exc))
            invalid = True
            unsafe = True
            continue
        if relative in seen:
            issues.append(f'duplicate renderer output: {relative}')
            invalid = True
            continue
        seen.add(relative)
        candidates.append(relative)
    files: list[dict[str, Any]] = []
    missing = not candidates
    for relative in sorted(candidates, key=lambda item: item.as_posix()):
        item, item_unsafe = _file_record(directory, render_id, relative)
        item['selection'] = selection
        files.append(item)
        unsafe = unsafe or item_unsafe
        if item['status'] == 'invalid':
            invalid = True
        elif item['status'] == 'missing':
            missing = True
        if item['status'] != 'recorded':
            issues.append(relative.as_posix() + ': ' + item['validation'].get('issue', 'not recorded'))
    if not candidates and not invalid:
        issues.append('renderer returned or produced no recognized files')
    status = 'invalid' if invalid else 'missing' if missing else 'recorded'
    return _Inspection(status, files, issues, unsafe)


def _counts(cases: list[dict[str, Any]]) -> GridCounts:
    def count(status: str) -> int:
        return sum(item['status'] == status for item in cases)

    return GridCounts(
        logical_cases=len(cases), attempted=sum(item['attempted'] for item in cases),
        generated=count('generated'), reused=count('reused'), missing=count('missing'),
        failed=count('failed'), cancelled=count('cancelled'), not_attempted=count('not_attempted'),
        running=count('running'),
        recorded_files=sum(file['status'] == 'recorded' for item in cases for file in item['files']),
    )


class _State:
    def __init__(self, generation: Path, execution_id: str, data: dict[str, Any],
                 on_event: Callable[[GridEvent], None] | None) -> None:
        self.generation = generation
        self.execution_id = execution_id
        self.manifest_path = generation / 'manifest.json'
        self.data = data
        self.on_event = on_event
        self.event_broken = False

    def write(self) -> None:
        self.data['counts'] = asdict(_counts(self.data['cases']))
        _write_manifest(self.generation, self.data)

    def emit(self, kind: Literal['execution', 'case', 'file'], status: str,
             case: dict[str, Any] | None = None, file: dict[str, Any] | None = None) -> None:
        case = case or {}
        file = file or {}
        reference = case.get('baseline') or {}
        identity = {
            'suite_revision': self.data['requested']['suite_revision'],
            'kind': kind, 'status': status, 'case_id': case.get('case_id'),
            'render_id': case.get('render_id'), 'file_id': file.get('file_id'),
            'source_render_id': reference.get('source_render_id'),
        }
        event = GridEvent(
            index=len(self.data['events']), event_id=_stable_id('grid-event/1', identity),
            kind=kind, status=status, execution_id=self.execution_id,
            execution_dir=self.generation, manifest_path=self.manifest_path,
            suite_id=self.data['requested']['suite_id'],
            suite_revision=self.data['requested']['suite_revision'],
            case_id=case.get('case_id'), render_id=case.get('render_id'),
            source_case_id=case.get('source_case_id'),
            source_case_revision=case.get('source_case_revision'),
            checkpoint_identity=case.get('checkpoint_identity'),
            checkpoint_step=case.get('checkpoint_step'), seed=case.get('seed'),
            adapter_strength=case.get('adapter_strength'), variant=case.get('variant'),
            case_status=case.get('status'), file_id=file.get('file_id'),
            relative_path=file.get('relative_path'), file_selection=file.get('selection'),
            sha256=file.get('sha256'), size_bytes=file.get('size_bytes'),
            source_render_id=reference.get('source_render_id'),
        )
        self.data['events'].append(event.to_dict())
        self.write()
        if self.on_event is not None and not self.event_broken:
            try:
                self.on_event(event)
            except BaseException:
                self.event_broken = True
                raise


def _case_record(axis: _Axis, suite_id: str, revision: str,
                 base_identity: str | None) -> dict[str, Any]:
    prompt = axis.prompt
    checkpoint = axis.checkpoint
    return {
        'suite_id': suite_id, 'suite_revision': revision,
        'source_case_id': prompt.id, 'source_case_revision': prompt.revision,
        'case_id': axis.case_id, 'render_id': axis.render_id,
        'checkpoint_identity': checkpoint.identity, 'checkpoint_path': str(checkpoint.path),
        'checkpoint_step': checkpoint.step, 'checkpoint_label': checkpoint.label,
        'seed': axis.seed, 'adapter_strength': axis.strength, 'variant': axis.variant,
        'base_identity': base_identity,
        'conditioning': {
            'style_prompt': prompt.style_prompt, 'lyrics': prompt.lyrics,
            'reference_audio': prompt.reference_audio, 'duration_seconds': prompt.duration_seconds,
            'steps': prompt.steps, 'cfg_strength': prompt.cfg_strength,
        },
        'relative_output_dir': (Path('cases') / axis.render_id).as_posix(),
        'status': 'not_attempted', 'attempted': False, 'not_attempted_reason': None,
        'files': [], 'baseline': None, 'error': None, 'inspection_issues': [],
        'evidence_status': None, 'evidence_issue': None,
    }


def _request(axis: _Axis, suite_id: str, revision: str, base_identity: str | None,
             generation: Path) -> GridRenderRequest:
    prompt = axis.prompt
    checkpoint = axis.checkpoint
    return GridRenderRequest(
        suite_id=suite_id, suite_revision=revision, source_case_id=prompt.id,
        source_case_revision=prompt.revision, case_id=axis.case_id, render_id=axis.render_id,
        checkpoint_identity=checkpoint.identity, checkpoint_path=checkpoint.path,
        checkpoint_step=checkpoint.step, checkpoint_label=checkpoint.label,
        seed=axis.seed, adapter_strength=axis.strength, variant=axis.variant,
        base_identity=base_identity, style_prompt=prompt.style_prompt, lyrics=prompt.lyrics,
        reference_audio=prompt.reference_audio, duration_seconds=prompt.duration_seconds,
        steps=prompt.steps, cfg_strength=prompt.cfg_strength,
        output_dir=generation / 'cases' / axis.render_id,
    )


def _observe_partial(state: _State, axis: _Axis, case: dict[str, Any]) -> bool:
    inspection = _inspect(state.generation / 'cases' / axis.render_id, axis.render_id, None)
    known = {item['file_id'] for item in case['files']}
    for item in inspection.files:
        if item['file_id'] not in known:
            item['selection'] = 'unreported'
            case['files'].append(item)
            known.add(item['file_id'])
    for issue in inspection.issues:
        if issue not in case['inspection_issues']:
            case['inspection_issues'].append(issue)
    return inspection.unsafe


def _base_reference(source: dict[str, Any], comparison_render_id: str) -> dict[str, Any]:
    return {
        'comparison_render_id': comparison_render_id,
        'source_render_id': source['render_id'], 'source_grid_case_id': source['case_id'],
        'source_checkpoint_identity': source['checkpoint_identity'],
        'evidence_status': 'validated_at_reference',
        'files': [
            {
                'file_id': item['file_id'], 'relative_path': item['relative_path'],
                'size_bytes': item['size_bytes'], 'sha256': item['sha256'],
                'artifact_ref': deepcopy(item['artifact_ref']),
            }
            for item in source['files']
            if item['status'] == 'recorded' and item['selection'] in ('returned', 'discovered')
        ],
    }


def _revalidate(state: _State, axis: _Axis, case: dict[str, Any]) -> tuple[bool, str]:
    expected = [
        item for item in case['files']
        if item['status'] == 'recorded' and item['selection'] in ('returned', 'discovered')
    ]
    if not expected:
        return False, 'no previously recorded output files'
    paths = [Path(item['case_relative_path']) for item in expected]
    inspection = _inspect(state.generation / 'cases' / axis.render_id, axis.render_id, paths)
    if inspection.status != 'recorded':
        return False, '; '.join(inspection.issues) or 'output is no longer valid'
    old = [(item['file_id'], item['size_bytes'], item['sha256']) for item in expected]
    new = [(item['file_id'], item['size_bytes'], item['sha256']) for item in inspection.files]
    if old != new:
        return False, 'recorded output contents changed'
    return True, ''


def _invalidate(state: _State, source: dict[str, Any], reason: str) -> None:
    source['evidence_status'] = 'invalidated'
    source['evidence_issue'] = reason
    for item in state.data['cases']:
        reference = item.get('baseline')
        if reference and reference['source_render_id'] == source['render_id']:
            reference['evidence_status'] = 'invalidated'
            if item['status'] == 'reused':
                item['evidence_status'] = 'invalidated'


def _secondary(state: _State, primary: BaseException, secondary: BaseException, stage: str) -> None:
    info = _error_info(secondary, stage)
    state.data['secondary_errors'].append(info)
    _note(primary, stage + ': ' + info['type'] + ': ' + info['message'])


def _result(state: _State) -> GridExecutionResult:
    return GridExecutionResult(
        execution_id=state.execution_id, generation_dir=state.generation,
        manifest_path=state.manifest_path, suite_snapshot_path=state.generation / 'suite.json',
        status=state.data['status'], counts=_counts(state.data['cases']),
    )


def _finish_cancelled(state: _State) -> GridExecutionResult:
    state.data['status'] = 'cancelled'
    for item in state.data['cases']:
        if item['status'] == 'not_attempted':
            item['not_attempted_reason'] = 'cancelled'
    state.write()
    for item in state.data['cases']:
        if item['status'] == 'not_attempted':
            state.emit('case', 'not_attempted', item)
    state.emit('execution', 'cancelled')
    return _result(state)


def _finish_failed(state: _State, current: dict[str, Any] | None, exc: BaseException) -> None:
    if current is not None and current['status'] == 'running':
        current['status'] = 'failed'
        current['error'] = _error_info(exc, 'execution')
    elif current is not None and current['status'] in ('failed', 'missing') and current['error'] is None:
        current['error'] = _error_info(exc, 'execution')
    for item in state.data['cases']:
        if item['status'] == 'not_attempted':
            item['not_attempted_reason'] = 'failure'
    status = 'missing' if current is not None and current['status'] == 'missing' else 'failed'
    state.data['status'] = status
    state.data['error'] = _error_info(exc, 'execution')

    def guarded(action: Callable[[], None]) -> None:
        try:
            action()
        except BaseException as secondary:
            _secondary(state, exc, secondary, 'failure_reporting')

    guarded(state.write)
    if current is not None and current['status'] in ('failed', 'missing'):
        for file in current['files']:
            guarded(lambda file=file: state.emit('file', file['status'], current, file))
        guarded(lambda: state.emit('case', current['status'], current))
    elif current is not None and current['evidence_status'] == 'invalidated':
        guarded(lambda: state.emit('case', 'evidence_invalidated', current))
    for item in state.data['cases']:
        if item['status'] == 'not_attempted':
            guarded(lambda item=item: state.emit('case', 'not_attempted', item))
    guarded(lambda: state.emit('execution', status))
    guarded(state.write)


def _never_cancel() -> bool:
    return False


def _is_cancelled(callback: Callable[[], bool]) -> bool:
    value = callback()
    if type(value) is not bool:
        raise ConfigError('should_cancel must return a boolean')
    return value


def execute_grid(
    suite: PromptSuite | dict[str, Any],
    checkpoints: Sequence[GridCheckpoint],
    output_root: Path,
    render: Callable[[GridRenderRequest], Sequence[Path] | None],
    *,
    should_cancel: Callable[[], bool] | None = None,
    compare_base: bool = False,
    compare_base_once: bool = True,
    base_identity: str | None = None,
    binding: dict[str, Any] | None = None,
    budget_limits: GridBudgetLimits | None = None,
    on_event: Callable[[GridEvent], None] | None = None,
) -> GridExecutionResult:
    '''Validate the complete request, then execute every planned axis sequentially.

    A mapping is accepted only through the strict PromptSuite parser. Output and
    checkpoint paths must be absolute. Returned relative media paths are relative
    to the assigned output directory. Event records are also retained in the
    versioned manifest. Generated counts describe successful validation at
    recording time; evidence_status separately reports later invalidation.
    '''
    try:
        if type(suite) is PromptSuite:
            clean_suite = PromptSuite.from_dict(suite.to_dict())
            if clean_suite != suite:
                raise ConfigError('PromptSuite is not in its validated canonical form')
        elif type(suite) is dict:
            clean_suite = PromptSuite.from_dict(suite)
        else:
            raise ConfigError('suite must be a PromptSuite or a strict suite object')
        snapshot = clean_suite.to_json().encode('ascii')
        revision = clean_suite.revision
    except ConfigError:
        raise
    except (TypeError, ValueError, AttributeError, OverflowError, UnicodeError, RecursionError) as exc:
        raise ConfigError('invalid PromptSuite') from exc

    if not isinstance(checkpoints, Sequence) or isinstance(checkpoints, (str, bytes, bytearray)):
        raise ConfigError('checkpoints must be a nonempty sequence')
    if not checkpoints:
        raise ConfigError('checkpoints must be a nonempty sequence')
    clean_checkpoints: list[GridCheckpoint] = []
    for checkpoint in checkpoints:
        if type(checkpoint) is not GridCheckpoint:
            raise ConfigError('every checkpoint must be a GridCheckpoint')
        clean_checkpoints.append(GridCheckpoint(
            checkpoint.identity, checkpoint.path, checkpoint.step, checkpoint.label,
        ))
    identities = [checkpoint.identity for checkpoint in clean_checkpoints]
    if len(set(identities)) != len(identities):
        raise ConfigError('duplicate checkpoint identity')
    _absolute_path(output_root, 'output_root')
    if output_root == Path(output_root.anchor):
        raise ConfigError('output_root must not be a filesystem root')
    if not callable(render):
        raise ConfigError('render must be callable')
    if should_cancel is not None and not callable(should_cancel):
        raise ConfigError('should_cancel must be callable or None')
    if on_event is not None and not callable(on_event):
        raise ConfigError('on_event must be callable or None')
    if type(compare_base) is not bool or type(compare_base_once) is not bool:
        raise ConfigError('comparison settings must be booleans')
    if base_identity is not None:
        _declared_text(base_identity, 'base identity')
    if compare_base and base_identity is None:
        raise ConfigError('base_identity is required for base comparison')
    if budget_limits is None:
        limits = GridBudgetLimits()
    elif type(budget_limits) is GridBudgetLimits:
        limits = GridBudgetLimits(budget_limits.max_renders, budget_limits.max_audio_seconds)
    else:
        raise ConfigError('budget_limits must be GridBudgetLimits or None')
    clean_binding = _binding_copy(binding)
    budget = clean_suite.budget_preview(
        checkpoint_count=len(clean_checkpoints), compare_base=compare_base,
        compare_base_once=compare_base_once,
    )
    planned = budget['planned_renders']
    if limits.max_renders is not None and planned > limits.max_renders:
        raise ConfigError(f'requested {planned} renders exceeds max_renders {limits.max_renders}')
    seconds = budget['planned_requested_audio_seconds']
    if limits.max_audio_seconds is not None:
        if seconds is None:
            raise ConfigError('requested audio seconds are unknown; the explicit limit cannot be verified')
        if seconds > limits.max_audio_seconds:
            raise ConfigError(f'requested {seconds} audio seconds exceeds max_audio_seconds {limits.max_audio_seconds}')

    axes: list[_Axis] = []
    try:
        for checkpoint in clean_checkpoints:
            for prompt in clean_suite.cases:
                for seed in prompt.seeds:
                    for strength in clean_suite.adapter_strengths:
                        variants = ('base', 'adapter') if compare_base else ('adapter',)
                        for variant in variants:
                            identity = {
                                'suite_id': clean_suite.suite_id, 'suite_revision': revision,
                                'source_case_id': prompt.id, 'source_case_revision': prompt.revision,
                                'checkpoint_identity': checkpoint.identity, 'seed': seed,
                                'adapter_strength': strength, 'variant': variant,
                                'base_identity': base_identity,
                            }
                            axes.append(_Axis(
                                prompt, checkpoint, seed, strength, variant,
                                _stable_id('grid-case/1', identity), _stable_id('grid-render/1', identity),
                            ))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ConfigError('grid identities cannot be encoded') from exc
    if len({axis.case_id for axis in axes}) != len(axes) or len({axis.render_id for axis in axes}) != len(axes):
        raise ConfigError('grid identity collision')
    records = [_case_record(axis, clean_suite.suite_id, revision, base_identity) for axis in axes]
    cancel = should_cancel if should_cancel is not None else _never_cancel

    generation, execution_id = _new_generation(output_root)
    data: dict[str, Any] = {
        'version': 1, 'kind': 'eval_manifest', 'execution_id': execution_id,
        'generation_dir': str(generation), 'status': 'running',
        'status_scope': 'callback_output_evidence_not_neural_or_perceptual_quality',
        'checkpoint_attestation': 'not_performed_declarations_only',
        'binding_verification': 'not_performed', 'model_provenance': 'unknown',
        'quality': 'unknown',
        'suite_snapshot': {'relative_path': 'suite.json', 'sha256': revision, 'status': 'planned'},
        'requested': {
            'suite_id': clean_suite.suite_id, 'suite_revision': revision,
            'checkpoints': [
                {'identity': item.identity, 'path': str(item.path), 'step': item.step, 'label': item.label}
                for item in clean_checkpoints
            ],
            'prompts': [
                {'source_case_id': item.id, 'source_case_revision': item.revision,
                 'seeds': list(item.seeds), 'duration_seconds': item.duration_seconds,
                 'steps': item.steps, 'cfg_strength': item.cfg_strength}
                for item in clean_suite.cases
            ],
            'adapter_strengths': list(clean_suite.adapter_strengths),
            'compare_base': compare_base, 'compare_base_once': compare_base_once,
            'base_identity': base_identity, 'binding': clean_binding,
            'logical_cases': len(axes),
            'logical_adapter_cases': sum(axis.variant == 'adapter' for axis in axes),
            'logical_base_cases': sum(axis.variant == 'base' for axis in axes),
        },
        'budget': {'planned': budget, 'limits': asdict(limits)},
        'cases': records, 'counts': asdict(_counts(records)), 'events': [],
        'error': None, 'secondary_errors': [],
    }
    state = _State(generation, execution_id, data, on_event)
    current: dict[str, Any] | None = None
    cache: dict[tuple[Any, ...], tuple[_Axis, dict[str, Any]]] = {}
    baselines: dict[tuple[Any, ...], dict[str, Any]] = {}
    try:
        _require_dir(generation)
        (generation / 'cases').mkdir(mode=0o700)
        _require_dir(generation / 'cases')
        with (generation / 'suite.json').open('xb') as handle:
            handle.write(snapshot)
        data['suite_snapshot']['status'] = 'written'
        state.write()
        state.emit('execution', 'running')

        for axis, current in zip(axes, records):
            if _is_cancelled(cancel):
                return _finish_cancelled(state)
            combo = (axis.checkpoint.identity, axis.prompt.id, axis.seed, axis.strength)
            cache_key = (
                revision, axis.prompt.id, axis.prompt.revision, axis.seed,
                axis.strength, base_identity,
            )
            if axis.variant == 'base' and compare_base_once and cache_key in cache:
                source_axis, source = cache[cache_key]
                valid, reason = _revalidate(state, source_axis, source)
                if not valid:
                    _invalidate(state, source, reason)
                    current['status'] = 'failed'
                    error = GridOutputError('baseline cannot be reused: ' + reason)
                    current['error'] = _error_info(error, 'reuse')
                    raise error
                current['status'] = 'reused'
                current['evidence_status'] = 'validated_at_reuse'
                current['baseline'] = _base_reference(source, axis.render_id)
                baselines[combo] = deepcopy(current['baseline'])
                state.emit('case', 'reused', current)
                continue
            if axis.variant == 'adapter' and compare_base:
                current['baseline'] = deepcopy(baselines[combo])

            current['status'] = 'running'
            directory = generation / 'cases' / axis.render_id
            _require_dir(generation / 'cases')
            try:
                directory.mkdir(mode=0o700)
            except FileExistsError as exc:
                raise ConfigError('assigned output directory already exists') from exc
            _require_dir(directory)
            state.emit('case', 'running', current)
            request = _request(axis, clean_suite.suite_id, revision, base_identity, generation)
            current['attempted'] = True
            try:
                state.write()
            except BaseException:
                current['attempted'] = False
                raise
            try:
                returned = render(request)
            except BaseException as exc:
                current['status'] = 'failed'
                current['error'] = _error_info(exc, 'render')
                try:
                    _observe_partial(state, axis, current)
                except BaseException as secondary:
                    _secondary(state, exc, secondary, 'partial_output_inspection')
                raise

            inspection = _inspect(directory, axis.render_id, returned)
            current['files'] = inspection.files
            current['inspection_issues'] = list(inspection.issues)
            cancelled = _is_cancelled(cancel)
            if cancelled and not inspection.unsafe:
                if returned is not None and _observe_partial(state, axis, current):
                    current['status'] = 'failed'
                    error = GridOutputError('unsafe output encountered during cancellation')
                    current['error'] = _error_info(error, 'output')
                    raise error
                current['status'] = 'cancelled'
                current['evidence_status'] = 'partial_not_reusable'
                for file in current['files']:
                    state.emit('file', file['status'], current, file)
                state.emit('case', 'cancelled', current)
                return _finish_cancelled(state)
            if inspection.status != 'recorded':
                current['status'] = 'missing' if inspection.status == 'missing' else 'failed'
                error = GridOutputError('; '.join(inspection.issues) or 'output was not recorded')
                current['error'] = _error_info(error, 'output')
                if returned is not None:
                    try:
                        _observe_partial(state, axis, current)
                    except BaseException as secondary:
                        _secondary(state, error, secondary, 'partial_output_inspection')
                raise error

            current['status'] = 'generated'
            current['evidence_status'] = 'validated_at_recording'
            if axis.variant == 'base':
                current['baseline'] = _base_reference(current, axis.render_id)
            for file in current['files']:
                state.emit('file', file['status'], current, file)
            state.emit('case', 'generated', current)
            if axis.variant == 'base':
                baselines[combo] = deepcopy(current['baseline'])
                if compare_base_once:
                    cache[cache_key] = (axis, current)

        for axis, current in zip(axes, records):
            if current['status'] != 'generated':
                continue
            valid, reason = _revalidate(state, axis, current)
            if not valid:
                _invalidate(state, current, reason)
                raise GridOutputError('generated evidence changed: ' + reason)
            current['evidence_status'] = 'validated_at_finish'
        data['status'] = 'generated'
        state.write()
        state.emit('execution', 'generated')
        return _result(state)
    except BaseException as exc:
        try:
            _finish_failed(state, current, exc)
        except BaseException as secondary:
            _note(exc, 'Failure evidence could not be finalized: ' + str(secondary))
        _attach_manifest(exc, state.manifest_path)
        raise


def write_evaluation_ab_report(
    pairs: Sequence[Any],
    output_dir: Path,
    *,
    title: str = 'Base vs Best Epoch',
    embed_audio: bool = True,
) -> Any:
    """Optional post-evaluation hook emitting a 100%-offline LUFS Base vs Best Epoch report."""
    from arrietty.training.ab_report import generate_base_vs_best_report

    return generate_base_vs_best_report(pairs, output_dir, title=title, embed_audio=embed_audio)
