'''One-shot opt-in ACE two-pass production and scoped publication.

The owner explicitly supplies source paths and directory inventories; neither is
an automatically discovered exhaustive inventory or an attestation of loaded
models. Managed publications can leave a separately checked warm companion;
the controller itself does not call lookup. Run-only outputs have a separate
layout and reader, not a generation manifest.
'''
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import re
import stat
import sys
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError as FutureCancelledError
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from arrietty.cache_integrity import canonical_bytes, is_sha256
from arrietty.training.acestep_cache_assets import (
    AceStepAssetObserver, AssetObservation, DirectoryInventory, MathPolicyRestoreError,
    MathPolicyUnavailable, deterministic_math_policy,
)
from arrietty.training.acestep_cache_pipeline import (
    AceStepCacheStore, AudioTransform, CacheValidationError, CropReceipt,
    ExecutionReceipt, FileSnapshot, FinalPayload, ProducerEvidence, PromptReceipt,
    SampleIdentity, SampleReceipt, SamplingReceipt, StoreResult,
    _ace_schema_issue, _directory, _entries, _finish_read, _hash_handle,
    _open_regular, _schema_tree, _stamp, bind_generation_reader,
    load_bound_reader_sample,
)
from arrietty.training.acestep_cache_producer import AceStepBoundaryObserver
from arrietty.training.acestep_cache_profile import (
    ManagedProducerProfile, ManagedProfileCancelled, ManagedProfileChanged,
)
from arrietty.training.acestep_cache_selected_assets import (
    SelectedAssetsObserver, _managed_profile_identity,
)
from arrietty.training.cache_evidence import PreparedEvidenceChanged, input_tree_sha256
from arrietty.training.acestep_cache_inputs import (
    _check_watch, _discovery_sample_id, _project_discovery_metadata, _watch,
)


_UNKNOWN = frozenset({'', 'unknown', 'unspecified', 'unresolved', 'partial', 'none', 'null'})


def _known(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() not in _UNKNOWN


def _json_state(value: Any) -> bytes:
    # JSON inputs may contain non-finite numbers accepted by json.loads. They
    # remain guarded here, but cannot become canonical publication evidence.
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=True,
                      separators=(',', ':')).encode('ascii')


def _device_digest(value: torch.Tensor) -> str:
    cpu = value.detach().to(device='cpu', copy=True).contiguous()
    return input_tree_sha256(cpu)


class _TensorGuard:
    def __init__(self, values: tuple[torch.Tensor, ...]) -> None:
        self._values = tuple((v, v._version, _device_digest(v)) for v in values)

    def check(self, primary: BaseException | None = None) -> None:
        try:
            for value, version, digest in self._values:
                if value._version != version or _device_digest(value) != digest:
                    raise PreparedEvidenceChanged('input', 'bound encoder input changed during consumption')
        except BaseException as exc:
            if primary is None:
                raise
            # Never replace a producer exception or control signal with a guard
            # cleanup error, but retain the secondary observation when possible.
            try:
                primary.add_note('Encoder input guard: ' + repr(exc))
            except BaseException:
                pass


class _SessionBoundary(AceStepBoundaryObserver):
    def __init__(self, session: AceStepCacheSession) -> None:
        super().__init__()
        self._session = session

    def before_audio(self, index: int, path: str | Path) -> None:
        expected = self._session._plans[index].source
        try:
            super().before_audio(index, path)
        except (OSError, UnicodeError) as exc:
            if expected is not None:
                raise PreparedEvidenceChanged('input', 'audio source became unavailable') from exc
            self._session._issues.append(f'sample {index}: audio source fingerprint unavailable')
            return
        if expected is not None and self.sources[index] != expected:
            raise PreparedEvidenceChanged('input', 'audio source differs from the discovery snapshot')

    def after_audio(self, index: int, path: str | Path) -> None:
        if index not in self.sources:
            return
        try:
            super().after_audio(index, path)
        except (OSError, UnicodeError) as exc:
            raise PreparedEvidenceChanged('input', 'audio source became unavailable after decoding') from exc


def _probe(target_dtype: str, context_dtype: str) -> ExecutionReceipt:
    # This is solely a structural decoder probe using actual output dtypes. It
    # is never substituted for the possibly incomplete ProducerEvidence.
    return ExecutionReceipt(None, None, None, None, None, target_dtype, context_dtype,
                            None, None, None, None, None, None)


@dataclass(frozen=True, slots=True)
class _RunOnlyReader:
    directory: Path
    names: tuple[str, ...]
    snapshots: tuple[FileSnapshot, ...]
    probes: tuple[ExecutionReceipt, ...]
    marker_sha256: str

    def read(self, index: int) -> dict[str, Any]:
        if type(index) is not int or not 0 <= index < len(self.names):
            raise IndexError(index)
        _directory(self.directory)
        expected = set(self.names) | {'run-only.json'}
        _entries(self.directory, expected)
        marker = self.directory / 'run-only.json'
        handle, before = _open_regular(marker)
        with handle:
            marker_hash, _ = _hash_handle(handle)
            _finish_read(handle, marker, before)
        if marker_hash != self.marker_sha256:
            raise CacheValidationError('run-only marker changed')
        path = self.directory / self.names[index]
        handle, before = _open_regular(path)
        with handle:
            digest, size = _hash_handle(handle)
            snapshot = self.snapshots[index]
            if digest != snapshot.sha256 or size != snapshot.bytes or size != before.st_size:
                raise CacheValidationError('run-only payload changed')
            handle.seek(0)
            value = torch.load(handle, map_location='cpu', weights_only=True)
            issue = _ace_schema_issue(_schema_tree(value, torch), self.probes[index])
            if issue:
                raise CacheValidationError(issue)
            if _hash_handle(handle) != (digest, size):
                raise CacheValidationError('run-only payload changed while decoding')
            _finish_read(handle, path, before)
        _entries(self.directory, expected)
        handle, before = _open_regular(marker)
        with handle:
            marker_hash, _ = _hash_handle(handle)
            _finish_read(handle, marker, before)
        if marker_hash != self.marker_sha256:
            raise CacheValidationError('run-only marker changed during decoding')
        return value


@dataclass(frozen=True, slots=True)
class SessionResult:
    status: Literal['published', 'run-only']
    output_dir: Path
    generation_dir: Path
    work_dir: Path
    sample_paths: tuple[Path, ...]
    records: tuple[FinalPayload, ...]
    evidence: ProducerEvidence
    store_result: StoreResult
    producer_result: dict[str, Any]
    asset_observation: AssetObservation | None
    diagnostics: tuple[str, ...]
    _run_reader: _RunOnlyReader | None = None

    def read_sample(self, index: int) -> dict[str, Any]:
        '''Read a checked current-run payload; this does not establish reuse.'''
        if self.status == 'run-only':
            if self._run_reader is None:
                raise CacheValidationError('run-only reader is missing')
            return self._run_reader.read(index)
        binding = bind_generation_reader(self.output_dir, [str(p) for p in self.sample_paths])
        if binding is None:
            raise CacheValidationError('published generation reader binding is missing')
        return load_bound_reader_sample(binding, index)


def _host_material() -> tuple[dict[str, Any] | None, str | None]:
    '''Read a bounded CPU/build fingerprint; unavailable fields stay unknown.'''
    try:
        machine = platform.machine()
        capability = torch.backends.cpu.get_cpu_capability()
        build = torch.__config__.show()
        fields = {
            'vendor_id', 'model name', 'cpu family', 'model', 'stepping', 'microcode',
            'flags', 'CPU implementer', 'CPU architecture', 'CPU variant', 'CPU part',
            'CPU revision', 'Features',
        }
        found: dict[str, set[str]] = {}
        if os.name == 'nt':
            import ctypes

            supported = ctypes.windll.kernel32.IsProcessorFeaturePresent
            features = ' '.join(str(i) for i in range(64) if supported(i))
            lines = [f'model name: {platform.processor()}', f'Features: {features}']
        else:
            lines = Path('/proc/cpuinfo').read_text(encoding='utf-8', errors='replace').splitlines()
        for line in lines:
            key, sep, value = line.partition(':')
            key, value = key.strip(), value.strip()
            if sep and key in fields and value:
                found.setdefault(key, set()).add(value)
        if (not _known(machine) or not _known(capability) or not _known(build)
                or not (found.get('model name') or found.get('CPU part'))
                or not (found.get('flags') or found.get('Features'))):
            return None, 'CPU model, feature flags, Torch build or capability unavailable'
        return {
            'machine': machine, 'system': platform.system(), 'release': platform.release(),
            'byteorder': sys.byteorder, 'cpu': {k: sorted(v) for k, v in sorted(found.items())},
            'torch_build': build, 'torch_cpu_capability': capability,
            'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(),
        }, None
    except Exception as exc:
        return None, 'CPU fingerprint readback unavailable: ' + type(exc).__name__


_NVIDIA_KERNEL_MODULE_REPORT_PATH = Path('/proc/driver/nvidia/version')
_NVIDIA_KERNEL_MODULE_REPORT_MAX_BYTES = 16 * 1024


def _nvidia_kernel_module_report_sha256() -> tuple[str | None, str | None]:
    '''Hash the Linux module report; this is not a CUDA driver API version.'''
    try:
        with _NVIDIA_KERNEL_MODULE_REPORT_PATH.open('rb') as handle:
            raw = handle.read(_NVIDIA_KERNEL_MODULE_REPORT_MAX_BYTES + 1)
    except (OSError, ValueError):
        return None, 'Linux NVIDIA kernel module report unavailable'
    if len(raw) > _NVIDIA_KERNEL_MODULE_REPORT_MAX_BYTES:
        return None, 'Linux NVIDIA kernel module report exceeds size limit'
    if not raw.strip():
        return None, 'Linux NVIDIA kernel module report is empty'
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        return None, 'Linux NVIDIA kernel module report is malformed'
    if any(not char.isprintable() and char not in '\t\r\n' for char in text):
        return None, 'Linux NVIDIA kernel module report is malformed'

    # Normalize whitespace but retain all report content in the hash. Never
    # put the raw build or host strings into evidence or diagnostics.
    lines = [' '.join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    gcc_prefix = 'GCC version: '
    if (len(lines) != 2
            or re.fullmatch(
                r'NVRM version: NVIDIA UNIX '
                r'(?:Open Kernel Module for [A-Za-z0-9_.+-]+|[A-Za-z0-9_.+-]+ Kernel Module) '
                r'[0-9]+(?:\.[0-9]+)+ .+', lines[0]) is None
            or not lines[1].startswith(gcc_prefix)
            or re.search(r'(?<![A-Za-z0-9_.])[0-9]+(?:\.[0-9]+)+(?![A-Za-z0-9_.])',
                         lines[1][len(gcc_prefix):]) is None):
        return None, 'Linux NVIDIA kernel module report is malformed'
    return hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest(), None


def _device_fingerprint(device: str | None, encoder_device: str | None) -> tuple[str | None, str | None]:
    if not _known(device) or not _known(encoder_device):
        return None, 'actual VAE or encoder device is unavailable or inconsistent'
    host, issue = _host_material()
    if host is None:
        return None, issue
    material: dict[str, Any] = {'host': host, 'devices': {}}
    nvidia_report_sha256 = None
    try:
        for name in sorted({device, encoder_device}):
            selected = torch.device(name)
            if selected.type == 'cpu':
                material['devices'][name] = {'backend': 'cpu'}
            elif selected.type == 'cuda':
                if not torch.cuda.is_initialized():
                    return None, 'CUDA was not initialized at the observed device boundary'
                if nvidia_report_sha256 is None:
                    nvidia_report_sha256, report_issue = _nvidia_kernel_module_report_sha256()
                    if not is_sha256(nvidia_report_sha256):
                        return None, report_issue or 'Linux NVIDIA kernel module report unavailable'
                # The public property wrapper calls device_count(). Initialization
                # installs the native reader it delegates to; read only the chosen
                # device, and fail closed if that reader is unavailable.
                property_read = getattr(torch.cuda, '_get_device_properties', None)
                if not callable(property_read):
                    return None, 'initialized CUDA device properties readback is unavailable'
                index = selected.index if selected.index is not None else torch.cuda.current_device()
                if type(index) is not int or index < 0:
                    return None, 'actual CUDA device index is unavailable'
                props = property_read(index)
                cuda_build = torch.version.cuda
                cudnn = torch.backends.cudnn.version()
                if not (_known(cuda_build) and type(cudnn) is int and cudnn > 0
                        and _known(props.name)):
                    return None, 'CUDA properties, build or cuDNN readback is unavailable'
                material['devices'][name] = {
                    'backend': 'cuda', 'name': props.name, 'major': int(props.major),
                    'minor': int(props.minor), 'total_memory': int(props.total_memory),
                    'multiprocessors': int(props.multi_processor_count),
                    'nvidia_kernel_module_report_sha256': nvidia_report_sha256,
                    'cuda_build': cuda_build, 'cudnn': cudnn,
                }
            else:
                return None, 'device fingerprint unavailable for backend ' + selected.type
        return 'observed-device-sha256:' + hashlib.sha256(canonical_bytes(material)).hexdigest(), None
    except Exception as exc:
        return None, 'device fingerprint readback unavailable: ' + type(exc).__name__


class AceStepCacheSession:
    '''Single-use controller. Source files and inventories are owner declarations.

    The owner must serialize other users of Torch's process-wide math flags.
    When math setup is unavailable but safely restored, the producer still runs
    without a math receipt and can only return run-only output.
    '''

    def __init__(self, store: AceStepCacheStore, *, source_files: tuple[str | Path, ...],
                 inventories: dict[str, DirectoryInventory], source_identity: str | None = None,
                 managed_profile: ManagedProducerProfile | None = None,
                 _managed_binding_check: Callable[[], None] | None = None) -> None:
        if not isinstance(store, AceStepCacheStore) or not store._native:
            raise ValueError('a native Torch AceStepCacheStore is required')
        identity = _managed_profile_identity(managed_profile)
        profile_unknown = managed_profile is not None and identity is None
        if profile_unknown:
            source_identity = None
            managed_profile = None
            _managed_binding_check = None
        elif identity is not None:
            if source_identity is not None and source_identity != identity:
                raise ValueError('source identity differs from the managed profile')
            if not callable(_managed_binding_check):
                raise ValueError('managed profile requires its owned binding check')
            source_identity = identity
        elif _managed_binding_check is not None:
            raise ValueError('managed binding check requires a managed profile')
        self._managed_profile = managed_profile
        self._managed_profile_unknown = profile_unknown
        self._managed_binding_check = _managed_binding_check
        self.store = store
        self.assets = AceStepAssetObserver(source_files=source_files, inventories=inventories,
                                           source_identity=source_identity)
        self.boundary = _SessionBoundary(self)
        self._used = False
        self._running = False
        self._started = False
        self._math = None
        self._issues: list[str] = (['managed producer profile is unknown'] if profile_unknown else [])
        self._versions: dict[str, tuple[int, str | None]] = {}
        self._dataset_path: Path | None = None
        self._dataset_state = 'none'
        self._dataset_watch = None
        self._raw = None
        self._metadata: dict[str, Any] | None = None
        self._metadata_state: bytes | None = None
        self._files: tuple[Path, ...] = ()
        self._plans: tuple[SampleIdentity, ...] = ()
        self._source_watches: list[Any] = []
        self._generation = None
        self._work: Path | None = None
        self._temps: dict[int, tuple[Path, Any]] = {}
        self._finals: dict[int, dict[str, Any]] = {}
        self._args: dict[str, Any] = {}

    def require_hooks(self, boundary: Any, assets: Any) -> None:
        if not self._running or boundary is not self.boundary or assets is not self.assets:
            raise RuntimeError('cache sessions must run with their own boundary and asset observers')

    def _observe_versions(self) -> None:
        for name in ('torch', 'torchaudio', 'transformers', 'diffusers'):
            module = sys.modules.get(name)
            if module is None:
                continue
            try:
                value = getattr(module, '__version__', None)
                version = str(value) if isinstance(value, str) and _known(value) else None
            except Exception:
                version = None
            current = (id(module), version)
            if name in self._versions and self._versions[name] != current:
                raise PreparedEvidenceChanged('revision', 'imported dependency changed during run: ' + name)
            self._versions[name] = current

    def _guard(self) -> None:
        if self._math is not None:
            self._math.assert_unchanged()
        if self._dataset_watch is not None:
            _check_watch(self._dataset_path, self._dataset_watch, 'original dataset metadata')
        elif self._dataset_state == 'missing' and self._dataset_path.is_file():
            raise PreparedEvidenceChanged('input', 'previously missing dataset metadata appeared')
        if self._metadata_state is not None:
            try:
                current = _json_state(self._metadata)
            except Exception as exc:
                raise PreparedEvidenceChanged('input', 'bound metadata became unsupported') from exc
            if current != self._metadata_state:
                raise PreparedEvidenceChanged('input', 'bound original or effective metadata changed')
        self._observe_versions()

    def before_discovery(self, audio_dir: str | None, dataset_json: str | None, out_path: Path) -> None:
        if self._started or not self._running or Path(out_path) != self.store.root:
            raise RuntimeError('unexpected cache session discovery boundary')
        if audio_dir != self._args['audio_dir'] or dataset_json != self._args['dataset_json']:
            raise RuntimeError('discovery arguments differ from the session call')
        self._started = True
        if dataset_json:
            self._dataset_path = Path(dataset_json)
            if not self._dataset_path.is_file():
                self._dataset_state = 'missing'
                self._issues.append('original dataset metadata file is missing')
            else:
                try:
                    self._dataset_watch = _watch(self._dataset_path)
                except (OSError, ValueError, UnicodeError) as exc:
                    self._dataset_state = 'unknown'
                    self._issues.append('original dataset metadata snapshot unavailable: ' + type(exc).__name__)
                else:
                    self._dataset_state = 'observed'
                    try:
                        self._raw = json.loads(self._dataset_path.read_text(encoding='utf-8'))
                    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                        self._issues.append('original dataset metadata parse unavailable: ' + type(exc).__name__)
                    self._guard()
        self._guard()

    def _json_dict(self, value: Any, label: str) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            self._issues.append(label + ' is unavailable')
            return None
        try:
            canonical_bytes(value)
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            self._issues.append(label + ' is not canonical JSON: ' + type(exc).__name__)
            return None
        return copy.deepcopy(value)

    def discovered(self, audio_files: list[Path], sample_meta: dict[str, Any],
                   ds_meta: dict[str, Any]) -> dict[str, Any]:
        if not self._started or self._generation is not None or not audio_files:
            raise CacheValidationError('invalid or empty discovery boundary')
        self._guard()
        self._files = tuple(Path(p) for p in audio_files)
        self._metadata = _project_discovery_metadata(
            self._files, sample_meta, ds_meta, self._dataset_path, self._raw,
        )
        originals = self._metadata['originals']
        self._metadata_state = _json_state(self._metadata)

        plans = []
        for index, path in enumerate(self._files):
            try:
                watched = _watch(path)
                source = watched[0]
                canonical_bytes(source.fingerprint())
            except (OSError, ValueError, TypeError, UnicodeError) as exc:
                watched = None
                source = None
                self._issues.append(f'sample {index}: source snapshot unavailable: {type(exc).__name__}')
            self._source_watches.append(watched)
            sample_id = _discovery_sample_id(index, path)
            fields = self._json_dict(originals[index], f'sample {index} original metadata')
            plans.append(SampleIdentity(sample_id, source, fields))
        self._plans = tuple(plans)
        self._generation = self.store.begin(self._plans)
        self._work = self.store.root / ('work-' + self._generation.directory.name)
        os.mkdir(self._work, 0o700)
        self._guard()
        return self._metadata['dataset']

    def _source(self, index: int) -> None:
        watched = self._source_watches[index]
        if watched is not None:
            _check_watch(self._files[index], watched, 'audio source')

    def before_sample(self, index: int, path: Path) -> None:
        if not 0 <= index < len(self._files) or Path(path) != self._files[index]:
            raise CacheValidationError('sample boundary differs from discovery order')
        self._guard()
        self._source(index)

    def sample_metadata(self, index: int, path: Path) -> dict[str, Any]:
        self.before_sample(index, path)
        return self._metadata['effective'][index]

    def _new_intermediate_path(self, index: int) -> Path:
        if type(index) is not int or not 0 <= index < len(self._plans) or index in self._temps:
            raise CacheValidationError('duplicate or unknown intermediate')
        if (not self._running or not self._started or self._generation is None or self._work is None
                or self._metadata_state is None
                or len(self._files) != len(self._plans) or len(self._source_watches) != len(self._plans)
                or self._work != self.store.root / ('work-' + self._generation.directory.name)):
            raise CacheValidationError('intermediate session plan is unavailable or changed')
        planned = self._planned_temp(index)
        if any(planned == known for known, _ in self._temps.values()):
            raise CacheValidationError('duplicate intermediate path')
        return planned

    def intermediate_path(self, index: int) -> Path:
        path = self._new_intermediate_path(index)
        if os.path.lexists(path):
            raise CacheValidationError('intermediate path already exists')
        return path

    def intermediate_written(self, index: int, path: Path) -> None:
        expected = self._new_intermediate_path(index)
        try:
            path = Path(path)
        except (TypeError, ValueError) as exc:
            raise CacheValidationError('unexpected intermediate path') from exc
        if path != expected:
            raise CacheValidationError('unexpected intermediate path')

        self._guard()
        self._source(index)
        try:
            work_before = os.lstat(self._work)
            if not stat.S_ISDIR(work_before.st_mode):
                raise CacheValidationError('intermediate work directory is not a real directory')
            file_before = os.lstat(path)
            if not stat.S_ISREG(file_before.st_mode):
                raise CacheValidationError('intermediate must be a regular non-symlink file')
            work_real = self._work.resolve(strict=True)
            if (work_real.parent != self.store.root.resolve(strict=True)
                    or path.resolve(strict=True).parent != work_real):
                raise CacheValidationError('intermediate path escapes the work directory')
            handle, before = _open_regular(path)
            with handle:
                digest, size = _hash_handle(handle)
                watched = _watch(path)
                _finish_read(handle, path, before)
            stamp = _stamp(before)
            if (size != before.st_size or (digest, size) != (watched[0].sha256, watched[0].bytes)
                    or _stamp(file_before) != stamp or watched[1] != (stamp, stamp)
                    or _stamp(os.lstat(self._work)) != _stamp(work_before)):
                raise PreparedEvidenceChanged('input', 'intermediate changed while being recorded')
        except (CacheValidationError, PreparedEvidenceChanged):
            raise
        except (OSError, ValueError, UnicodeError) as exc:
            raise CacheValidationError('intermediate is missing or unsafe') from exc

        self._guard()
        self._source(index)
        try:
            work_after = os.lstat(self._work)
            file_after = os.lstat(path)
            target_after = os.stat(path)
        except (OSError, ValueError, UnicodeError) as exc:
            raise PreparedEvidenceChanged('input', 'intermediate became unavailable while being recorded') from exc
        if (_stamp(work_after) != _stamp(work_before)
                or (_stamp(file_after), _stamp(target_after)) != watched[1]):
            raise PreparedEvidenceChanged('input', 'intermediate or work directory changed while being recorded')
        self._temps[index] = (path, watched)

    def _planned_temp(self, index: int) -> Path:
        name = self._generation.payload_path(self._plans[index].sample_id).name
        return self._work / (name[:-3] + '.tmp.pt')

    def _temp_index(self, path: Path) -> int:
        matches = [i for i, (item, _) in self._temps.items() if item == Path(path)]
        if len(matches) != 1:
            raise CacheValidationError('unknown or duplicate intermediate path')
        return matches[0]

    def before_intermediate(self, path: Path) -> None:
        index = self._temp_index(path)
        self._guard()
        self._source(index)
        _check_watch(path, self._temps[index][1], 'intermediate')

    def after_intermediate(self, path: Path) -> None:
        self.before_intermediate(path)

    def encoder_guard(self, *values: torch.Tensor) -> _TensorGuard:
        self._guard()
        return _TensorGuard(values)

    def final_path(self, tmp_path: Path) -> Path:
        index = self._temp_index(tmp_path)
        if index in self._finals:
            raise CacheValidationError('duplicate final output')
        path = self._generation.payload_path(self._plans[index].sample_id)
        if os.path.lexists(path):
            raise CacheValidationError('final path already exists')
        return path

    def final_written(self, tmp_path: Path, path: Path, model_device: str, model_dtype: str,
                      target_dtype: str, context_dtype: str, encoder_dtype: str) -> None:
        index = self._temp_index(tmp_path)
        if index in self._finals or Path(path) != self._generation.payload_path(self._plans[index].sample_id):
            raise CacheValidationError('unexpected final output path')
        self._guard()
        self._source(index)
        _check_watch(tmp_path, self._temps[index][1], 'intermediate')
        self._finals[index] = {
            'path': Path(path), 'watch': _watch(path), 'model_device': model_device,
            'model_dtype': model_dtype, 'target_dtype': target_dtype,
            'context_dtype': context_dtype, 'encoder_dtype': encoder_dtype,
        }

    def _cancel(self) -> None:
        check = self._args['cancel_check']
        if check is not None and check():
            raise RuntimeError('Cancelled cache session; no generation published')

    def _all_inputs(self, *, rediscover: bool) -> None:
        self._guard()
        if rediscover:
            from acestep.training_v2.preprocess import _discover_audio_files
            current = tuple(_discover_audio_files(self._args['audio_dir'], self._args['dataset_json']))
            if current != self._files:
                raise PreparedEvidenceChanged('input', 'audio discovery changed during the run')
            self._guard()
        for index in range(len(self._plans)):
            self._source(index)
        for path, watched in self._temps.values():
            _check_watch(path, watched, 'intermediate')
        for item in self._finals.values():
            _check_watch(item['path'], item['watch'], 'final output')

    def _validate_outputs(self, result: dict[str, Any]) -> tuple[tuple[FinalPayload, ...], tuple[ExecutionReceipt, ...]]:
        count = len(self._plans)
        if not isinstance(result, dict) or count == 0:
            raise CacheValidationError('nonempty complete producer result is required')
        for key, expected in (('total', count), ('processed', count), ('failed', 0)):
            if type(result.get(key)) is not int or result[key] != expected:
                raise CacheValidationError('incomplete producer count ' + key + ': ' + repr(result.get(key)))
        if result.get('output_dir') != str(self.store.root):
            raise CacheValidationError('producer output directory differs from the session')
        indices = set(range(count))
        if set(self._temps) != indices or set(self._finals) != indices:
            raise CacheValidationError('intermediate or final observations are missing or extra')
        names = [self._generation.payload_path(p.sample_id).name for p in self._plans]
        _entries(self._work, {self._planned_temp(i).name for i in range(count)})
        _entries(self._generation.directory, set(names))
        probes = []
        for index in range(count):
            item = self._finals[index]
            expected = self._generation.payload_path(self._plans[index].sample_id)
            if item['path'] != expected or self._temps[index][0] != self._planned_temp(index):
                raise CacheValidationError('output path differs from the discovery plan')
            _check_watch(item['path'], item['watch'], 'final output')
            probe = _probe(item['target_dtype'], item['context_dtype'])
            measured = self.store._payload(expected, probe)
            snapshot = item['watch'][0]
            if measured['sha256'] != snapshot.sha256 or measured['bytes'] != snapshot.bytes:
                raise PreparedEvidenceChanged('input', 'final output changed since production')
            _check_watch(item['path'], item['watch'], 'final output')
            probes.append(probe)
        _entries(self._work, {self._planned_temp(i).name for i in range(count)})
        _entries(self._generation.directory, set(names))
        return tuple(self._generation.record(p.sample_id) for p in self._plans), tuple(probes)

    def _dependencies(self) -> dict[str, str]:
        self._observe_versions()
        result = {'python': ' '.join(sys.version.splitlines())}
        for name in ('torch', 'torchaudio', 'transformers', 'diffusers'):
            version = self._versions.get(name, (0, None))[1]
            if version is None:
                self._issues.append('dependency ' + name + ': imported module version unavailable')
            else:
                result[name] = version
        git = getattr(torch.version, 'git_version', None)
        if _known(git):
            result['torch_git_version'] = str(git)
        return result

    def _common(self, label: str, values: list[Any]) -> Any:
        if not values or any(value is None for value in values) or any(value != values[0] for value in values):
            self._issues.append(label + ' is unavailable or inconsistent: ' + repr(values))
            return None
        return values[0]

    @staticmethod
    def _runtime_ok(item: dict[str, Any]) -> bool:
        if not item:
            return False
        return not any(error == 'parameter_or_buffer_runtime_metadata_missing_or_mixed'
                       or error.startswith('runtime_readback_error:')
                       for error in item.get('errors', []))

    def _sampling(self, index: int, tile: dict[str, Any], policy: dict[str, Any] | None,
                  dependencies: dict[str, str]) -> SamplingReceipt:
        events = self.boundary.sample_events.get(index, [])
        chunks = self.boundary.chunks.get(index, [])
        first = events[0] if events and events[0].get('phase') == 'before' else {}
        seed, state = first.get('seed'), first.get('rng_state_sha256')
        device, generator_class = first.get('rng_device'), first.get('generator_class')
        posterior = first.get('posterior_class')
        version = dependencies.get('torch')
        # The version-qualified class/backend is an observed implementation
        # identifier, not a claim about an unexposed internal RNG algorithm.
        algorithm = None
        if all(_known(v) for v in (device, generator_class, posterior, version)):
            algorithm = f'generator={generator_class};backend={device};torch={version};posterior={posterior}'
        if type(seed) is not int:
            self._issues.append(f'sample {index}: actual sampling generator or seed unavailable')
        if algorithm is None:
            self._issues.append(f'sample {index}: sampling implementation identifier unavailable')
        if policy is None:
            self._issues.append(f'sample {index}: closed deterministic math readback unavailable')

        valid = bool(chunks) and len(events) == 2 * len(chunks)
        audio = self.boundary.audio.get(index)
        size, overlap = tile.get('chunk_samples'), tile.get('overlap_samples')
        if (audio is None or type(size) is not int or type(overlap) is not int
                or overlap < 0 or size <= 2 * overlap):
            valid = False
        else:
            length = audio.shape[-1]
            if length <= size:
                windows = [(0, length)]
                mode = 'direct'
            else:
                stride = size - 2 * overlap
                windows = [(max(0, start - overlap), min(length, min(start + stride, length) + overlap))
                           for start in range(0, length, stride)]
                mode = 'tiled'
            if tile.get('mode') != mode or [(c['start'], c['end']) for c in chunks] != windows:
                valid = False
        if (type(seed) is not int or not 0 <= seed < 2**64 or not is_sha256(state)
                or algorithm is None or tile.get('seed') != seed
                or tile.get('rng_state_sha256') != state or tile.get('rng_device') != device):
            valid = False
        previous = None
        if len(events) == 2 * len(chunks):
            for offset in range(0, len(events), 2):
                before, after = events[offset], events[offset + 1]
                if (before.get('phase') != 'before' or after.get('phase') != 'after'
                        or any(before.get(k) != first.get(k) or after.get(k) != first.get(k)
                               for k in ('seed', 'rng_device', 'generator_class', 'posterior_class'))
                        or not is_sha256(before.get('rng_state_sha256'))
                        or not is_sha256(after.get('rng_state_sha256'))
                        or before.get('rng_state_sha256') == after.get('rng_state_sha256')
                        or (previous is not None and before.get('rng_state_sha256') != previous)):
                    valid = False
                previous = after.get('rng_state_sha256')
        if not valid:
            self._issues.append(f'sample {index}: sampling/tile windows or generator state progression incomplete')
        deterministic = True if valid and policy is not None else None
        mode = 'latent_dist.sample' if first else None
        return SamplingReceipt(mode, seed, state, algorithm, device, deterministic)

    def _sample(self, index: int, tile: dict[str, Any], policy: dict[str, Any] | None,
                dependencies: dict[str, str]) -> SampleReceipt:
        event = self.boundary.transforms.get(index)
        transform = None
        if event is None:
            self._issues.append(f'sample {index}: audio transform observation unavailable')
        else:
            for name in ('input_sample_rate', 'input_channels', 'output_sample_rate',
                         'channel_policy', 'decoder', 'resampler', 'crop'):
                if event.get(name) is None:
                    self._issues.append(f'sample {index}: audio transform {name} unavailable')
            crop_event = event.get('crop')
            crop = None if not isinstance(crop_event, dict) else CropReceipt(
                crop_event.get('mode'), crop_event.get('start'), crop_event.get('length'),
                crop_event.get('seed'), crop_event.get('rng_state_sha256'))
            transform = AudioTransform(event.get('input_sample_rate'), event.get('input_channels'),
                                       event.get('output_sample_rate'), event.get('channel_policy'),
                                       event.get('decoder'), event.get('resampler'), crop)
        tokens = self.boundary.tokens.get(index, {})
        text, lyrics = tokens.get('text'), tokens.get('lyrics')
        prompt = None
        if text is None or lyrics is None:
            self._issues.append(f'sample {index}: text or lyric token boundary unavailable')
        else:
            text_kw, lyric_kw = text['kwargs'], lyrics['kwargs']
            def shared(name: str) -> Any:
                return text_kw.get(name) if text_kw.get(name) == lyric_kw.get(name) else None
            parameters = {
                'text_max_length': text_kw.get('max_length'),
                'lyric_max_length': lyric_kw.get('max_length'),
                'padding': shared('padding'), 'truncation': shared('truncation'),
                'return_tensors': shared('return_tensors'),
                'text_call': text_kw, 'lyric_call': lyric_kw,
            }
            prompt = PromptReceipt(text.get('prompt'), lyrics.get('prompt'), text.get('sha256'),
                                   lyrics.get('sha256'), parameters)
        effective = self._json_dict(self._metadata['effective'][index],
                                    f'sample {index} effective metadata')
        if index not in self.boundary.audio:
            self._issues.append(f'sample {index}: consumed audio boundary unavailable')
        return SampleReceipt(self._plans[index], effective, transform, self.boundary.audio.get(index),
                             prompt, self._sampling(index, tile, policy, dependencies))

    def _evidence(self, observation: AssetObservation | None,
                  policy: dict[str, Any] | None) -> ProducerEvidence:
        dependencies = self._dependencies()
        returns = observation.returns if observation is not None else {}
        vae = returns.get('vae') or {}
        text = returns.get('text_encoder') or {}
        silence = returns.get('silence_latent') or {}
        encoder = returns.get('condition_encoder') or {}
        tiles = []
        for index in range(len(self._plans)):
            events = self.boundary.tile_events.get(index, [])
            if len(events) != 1:
                self._issues.append(f'sample {index}: expected one tile selection observation')
                tiles.append({})
            else:
                tiles.append(events[0])
        device_values = [v for tile in tiles for v in (tile.get('audio_device'), tile.get('vae_device'))]
        device_values += [vae.get('device'), text.get('device'), silence.get('device')]
        vae_values = [v for tile in tiles for v in (tile.get('audio_dtype'), tile.get('vae_dtype'))]
        vae_values += [vae.get('dtype'), vae.get('module_dtype')]
        output_values = [tile.get('output_dtype') for tile in tiles]
        output_values += [self._finals[i]['target_dtype'] for i in range(len(self._plans))]
        output_values += [text.get('dtype'), silence.get('dtype')]
        encoder_devices = [self._finals[i]['model_device'] for i in range(len(self._plans))] + [encoder.get('device')]
        encoder_dtypes = [v for i in range(len(self._plans)) for v in (
            self._finals[i]['model_dtype'], self._finals[i]['context_dtype'],
            self._finals[i]['encoder_dtype'])] + [encoder.get('dtype')]
        if not self._runtime_ok(vae):
            device_values.append(None)
            vae_values.append(None)
        if not self._runtime_ok(text):
            device_values.append(None)
            output_values.append(None)
        if not self._runtime_ok(encoder):
            encoder_devices.append(None)
            encoder_dtypes.append(None)
        device = self._common('execution.device', device_values)
        vae_dtype = self._common('execution.vae_dtype', vae_values)
        output_dtype = self._common('execution.output_dtype', output_values)
        encoder_device = self._common('execution.encoder_device', encoder_devices)
        encoder_dtype = self._common('execution.encoder_dtype', encoder_dtypes)
        fingerprint, issue = _device_fingerprint(device, encoder_device)
        if issue:
            self._issues.append('execution.device_fingerprint: ' + issue)
        # AutoencoderOobleck may have no attention config field. Leave that
        # asset readback unknown; only the consumed transformer settings are
        # required for this execution receipt.
        attention_values = {'text_encoder': text.get('config_attention_implementation'),
                            'condition_encoder': encoder.get('config_attention_implementation')}
        missing_attention = [role for role, value in attention_values.items() if not _known(value)]
        if missing_attention:
            attention = None
            self._issues.append('execution.attention_implementation unavailable for: ' + ', '.join(missing_attention))
        else:
            attention = ';'.join(role + '=' + value for role, value in attention_values.items())
        chunk = self._common('execution.tile_chunk_samples', [tile.get('chunk_samples') for tile in tiles])
        overlap = self._common('execution.tile_overlap_samples', [tile.get('overlap_samples') for tile in tiles])
        duration = self._args['max_duration']
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            self._issues.append('execution.max_duration_seconds is unavailable or invalid')
            duration = None
        revision = None
        if observation is not None:
            if not self._managed_profile_unknown:
                label = observation.revisions.as_dict()['revisions']['source_revision']
                if label.get('status') == 'declared' and _known(label.get('value')):
                    revision = label['value']
            self._issues.extend('asset observation: ' + issue for issue in observation.issues)
        if revision is None:
            self._issues.append('execution.preprocess_revision: selected source revision unavailable')
        execution = ExecutionReceipt(revision, device, encoder_device, fingerprint, vae_dtype,
                                     output_dtype, encoder_dtype, attention, chunk, overlap,
                                     duration, dependencies, policy)
        header = self._json_dict(self._metadata['header'], 'original dataset header')
        effective_dataset = self._json_dict(self._metadata['dataset'], 'effective dataset metadata')
        samples = tuple(self._sample(i, tiles[i], policy, dependencies) for i in range(len(self._plans)))
        bound_observation = observation if not self._managed_profile_unknown else None
        return ProducerEvidence(header, effective_dataset, samples,
                                bound_observation.revisions if bound_observation is not None else None,
                                bound_observation.selected_assets_complete if bound_observation is not None else False,
                                execution)

    def _run_only(self, records: tuple[FinalPayload, ...], probes: tuple[ExecutionReceipt, ...]) -> _RunOnlyReader:
        directory = self.store.root / ('run-only-' + self._generation.directory.name[4:])
        os.mkdir(directory, 0o700)
        snapshots = []
        for index, record in enumerate(records):
            source = self._generation.payload_path(record.sample_id)
            destination = directory / record.filename
            expected = self._finals[index]['watch'][0]
            handle, before = _open_regular(source)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
            fd = os.open(destination, flags, 0o600)
            digest = hashlib.sha256()
            size = 0
            with handle, os.fdopen(fd, 'wb') as output:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    output.write(block)
                    digest.update(block)
                    size += len(block)
                output.flush()
                os.fsync(output.fileno())
                _finish_read(handle, source, before)
            if digest.hexdigest() != expected.sha256 or size != expected.bytes:
                raise PreparedEvidenceChanged('input', 'final output changed while making run-only copy')
            copied = FileSnapshot.capture(destination)
            if copied.sha256 != expected.sha256 or copied.bytes != expected.bytes:
                raise CacheValidationError('run-only copy differs from produced output')
            snapshots.append(copied)
        marker = canonical_bytes({'format': 'arrietty.acestep.run-only', 'version': 1,
                                  'status': 'run-only', 'reusable': False,
                                  'samples': [r.filename for r in records], 'num_samples': len(records)})
        marker_path = directory / 'run-only.json'
        with marker_path.open('xb') as output:
            output.write(marker)
            output.flush()
            os.fsync(output.fileno())
        _entries(directory, {r.filename for r in records} | {'run-only.json'})
        return _RunOnlyReader(directory, tuple(r.filename for r in records), tuple(snapshots), probes,
                              hashlib.sha256(marker).hexdigest())

    def _finish(self, result: dict[str, Any], policy: dict[str, Any] | None) -> SessionResult:
        if self._generation is None or self._work is None:
            raise CacheValidationError('no complete nonempty discovery plan was produced')
        self._cancel()
        self._all_inputs(rediscover=True)
        records, probes = self._validate_outputs(result)
        if self._managed_profile is not None:
            if (type(self.assets) is not SelectedAssetsObserver
                    or self.assets._managed_profile is not self._managed_profile):
                raise CacheValidationError('managed profile is not bound to the owned selected observer')
            self._managed_binding_check()
            try:
                self.assets._finish_managed_profile(cancel_check=self._args['cancel_check'])
            except ManagedProfileChanged as exc:
                raise PreparedEvidenceChanged(
                    'revision', 'managed producer profile changed before publication',
                ) from exc
        try:
            observation = self.assets.report()
        except (AsyncCancelledError, FutureCancelledError, ManagedProfileCancelled):
            raise
        except Exception as exc:
            observation = None
            self._issues.append('asset observation report unavailable: ' + type(exc).__name__)
        evidence = self._evidence(observation, policy)
        self._all_inputs(rediscover=False)
        self._cancel()
        stored = self.store.publish(self._generation, evidence, records)
        self._issues.extend(stored.evidence.reasons)
        if stored.decision == 'published':
            paths = tuple(self._generation.payload_path(p.sample_id) for p in self._plans)
            published = SessionResult('published', self._generation.directory, self._generation.directory,
                                      self._work, paths, records, evidence, stored, dict(result), observation,
                                      tuple(dict.fromkeys(self._issues)))
            if self._managed_profile is not None:
                from arrietty.training.acestep_cache_warm import persist_managed_companion
                persist_managed_companion(self, published)
            return published
        if stored.decision != 'bypass':
            raise CacheValidationError('unexpected store publication decision: ' + stored.decision)
        self._all_inputs(rediscover=True)
        self._validate_outputs(result)
        self._cancel()
        reader = self._run_only(records, probes)
        self._all_inputs(rediscover=False)
        return SessionResult('run-only', reader.directory, self._generation.directory, self._work,
                             tuple(reader.directory / name for name in reader.names), records,
                             evidence, stored, dict(result), observation,
                             tuple(dict.fromkeys(self._issues)), reader)

    def run(self, *, audio_dir: str | None, checkpoint_dir: str, variant: str = 'turbo',
            max_duration: float = 240.0, dataset_json: str | None = None,
            device: str = 'auto', precision: str = 'auto', progress_callback: Any = None,
            cancel_check: Any = None, vae_sampling_seed: int | None = None,
            vae_chunk_size: int | None = None, vae_overlap: int = 96000,
            vae_tile_observer: Any = None) -> SessionResult:
        if self._used:
            raise RuntimeError('cache sessions are single-use')
        self._used = True
        self._running = True
        self._args = {'audio_dir': audio_dir, 'dataset_json': dataset_json,
                      'checkpoint_dir': checkpoint_dir, 'variant': variant,
                      'device': device, 'precision': precision, 'max_duration': max_duration,
                      'seed': vae_sampling_seed, 'chunk': vae_chunk_size, 'overlap': vae_overlap,
                      'cancel_check': cancel_check}
        from acestep.training_v2.preprocess import preprocess_audio_files
        kwargs = dict(audio_dir=audio_dir, output_dir=str(self.store.root), checkpoint_dir=checkpoint_dir,
                      variant=variant, max_duration=max_duration, dataset_json=dataset_json,
                      device=device, precision=precision, progress_callback=progress_callback,
                      cancel_check=cancel_check, vae_sampling_seed=vae_sampling_seed,
                      vae_chunk_size=vae_chunk_size, vae_overlap=vae_overlap,
                      vae_tile_observer=vae_tile_observer, boundary_observer=self.boundary,
                      asset_observer=self.assets, cache_session=self)
        entered = False
        try:
            try:
                with deterministic_math_policy(configure=True) as receipt:
                    entered = True
                    self._math = receipt
                    try:
                        result = preprocess_audio_files(**kwargs)
                    finally:
                        self._math = None
                # Only a closed, stable, successfully restored receipt is usable.
                policy = receipt.execution_policy
                if policy is None:
                    self._issues.extend('math policy: ' + issue for issue in receipt.issues)
                    self._issues.append('closed deterministic math policy unavailable')
            except MathPolicyUnavailable as exc:
                if entered:
                    raise
                if (any(issue.startswith('math setup error:') for issue in exc.receipt.issues)
                        and exc.receipt.restored != exc.receipt.prior):
                    raise MathPolicyRestoreError(exc.receipt) from exc
                self._issues.extend('math policy: ' + issue for issue in exc.receipt.issues)
                self._issues.append('math policy unavailable; producing run-only output')
                result = preprocess_audio_files(**kwargs)
                policy = None
            return self._finish(result, policy)
        finally:
            self._math = None
            self._running = False
