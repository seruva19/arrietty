'''Fresh, input-only projection for a future ACE-Step warm router.

No Session, model, VAE, condition encoder, generation, or lookup is run here.
The supported selections are explicit cpu, cuda, or cuda:N and explicit
fp32/fp16/bf16 precision. For CUDA the caller must already hold a managed GPU
lease and own an initialized PyTorch backend context for the target. This
function does not verify ownership or enumerate or reserve unrelated GPUs.
Unspecified cuda is resolved once using the current owned device. Invalid or
unavailable selections return uncacheable, never a CPU RNG fallback.

selection.projected_device is the canonical device used for audio and the
sampling generator; explicit_kwargs and controls retain the request. The dtype
is projected from requested precision, not observed from a model or detect_gpu.
Tokenization uses CPU tensors and the producer's shared helpers. Auto, MPS and
other backends, automatic chunk selection, and unseeded sampling are uncacheable.

On success, as_dict()['receipt'] maps to cold ProducerEvidence as follows:
  dataset_header and effective_dataset_metadata map directly;
  samples[i].identity, effective_metadata, transform, audio, and prompt map
  to the same fields of evidence.samples[i], in discovery order;
  samples[i].sampling.seed, rng_state_sha256, and rng_device map to those
  fields of evidence.samples[i].sampling. generator_class maps to the first
  boundary sampling event, not to a posterior or execution receipt.
  discovery_path is the producer's path spelling, also used in its output
  metadata. controls are explicit requested controls plus the projected dtype;
  they are not an observed ExecutionReceipt.

input_sha256 hashes that receipt only. explicit_kwargs, selection, and the
bookending dataset_snapshot are reported separately; in particular the JSON
file's location and formatting are not substituted for its cold evidence
fields. The digest is a probe-to-probe input signature, not the generation
identity. A later router must compare the mapped facets and separately close
source, asset, dependency, device, math, runtime, and payload evidence. It must
revalidate inputs at use time. A complete probe alone never authorizes reuse.

The default tokenizer is loaded from the vendor-selected text directory with
local_files_only=True and the same implicit trust_remote_code default as the
cold load_text_encoder call. An injected tokenizer is only an input fixture;
its origin is reported and it is not a loaded-neural-model claim. Tokenizer
code is not sandboxed. Source watches assume the same non-hostile-writer
scope as the Session.
'''
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from arrietty.cache_integrity import canonical_bytes, is_sha256, normalize_json
from arrietty.training.acestep_cache_pipeline import (
    AudioTransform, CacheValidationError, CropReceipt, FileSnapshot, PromptReceipt,
    SampleIdentity, TensorReceipt, _stamp, capture_audio_boundary,
)
from arrietty.training.cache_evidence import PreparedEvidenceChanged, capture_prepared


_FORMAT = 'arrietty.acestep.current-input-probe'
_UNKNOWN = frozenset({'', 'unknown', 'unspecified', 'unresolved', 'partial', 'none', 'null', 'declared-only'})
_FLOATS = frozenset({'torch.float16', 'torch.bfloat16', 'torch.float32'})


def _watch(path: str | Path) -> tuple[FileSnapshot, tuple[Any, ...]]:
    path = Path(path)
    before = (_stamp(os.lstat(path)), _stamp(os.stat(path)))
    snapshot = FileSnapshot.capture(path)
    after = (_stamp(os.lstat(path)), _stamp(os.stat(path)))
    if before != after:
        raise PreparedEvidenceChanged('input', 'file changed during snapshot: ' + str(path))
    return snapshot, after


def _check_watch(path: str | Path, previous: tuple[FileSnapshot, tuple[Any, ...]], label: str) -> None:
    try:
        current = _watch(path)
    except (OSError, ValueError, UnicodeError) as exc:
        raise PreparedEvidenceChanged('input', label + ' became unavailable: ' + str(path)) from exc
    if current != previous:
        raise PreparedEvidenceChanged('input', label + ' changed during the run: ' + str(path))


def _discovery_sample_id(index: int, path: Path) -> str:
    source_key = hashlib.sha256(os.fsencode(str(path.resolve()))).hexdigest()
    return f'discovery-{index:012d}-{source_key}'


def _assemble_metadata(files: tuple[Path, ...], sample_meta: dict[str, Any],
                       ds_meta: dict[str, Any], header: Any, originals: list[Any],
                       direct: bool) -> dict[str, Any]:
    '''Pure metadata assembly after discovery and row validation.'''
    effective = []
    ds_tag = ds_meta.get('custom_tag', '')
    for index, path in enumerate(files):
        if direct:
            sm = copy.deepcopy(originals[index])
            if ds_tag and not sm.get('custom_tag'):
                sm['custom_tag'] = ds_tag
        else:
            sm = copy.deepcopy(sample_meta.get(path.name, {}))
        effective.append(sm)
    return {'header': copy.deepcopy(header), 'originals': originals,
            'effective': effective, 'dataset': copy.deepcopy(ds_meta)}


def _project_discovery_metadata(files: tuple[Path, ...], sample_meta: dict[str, Any],
                                ds_meta: dict[str, Any], dataset_path: Path | None,
                                raw: Any) -> dict[str, Any]:
    '''Apply the Session's strict row validation before pure metadata assembly.'''
    direct = False
    if dataset_path is None:
        header: Any = {}
        originals: list[Any] = [{} for _ in files]
    elif isinstance(raw, (dict, list)):
        if isinstance(raw, dict):
            header = {k: copy.deepcopy(v) for k, v in raw.items() if k != 'samples'}
            raw_samples = raw.get('samples', [])
        else:
            header = {}
            raw_samples = raw
        if not isinstance(raw_samples, list):
            raise CacheValidationError('original dataset samples are not a list')
        entries: list[tuple[Path, dict[str, Any]]] = []
        unresolved = 0
        for entry in raw_samples:
            if not isinstance(entry, dict):
                raise CacheValidationError('original dataset sample is not a mapping')
            raw_path = entry.get('audio_path') or entry.get('filename', '')
            if not raw_path:
                unresolved += 1
                continue
            path = Path(raw_path)
            if not path.is_absolute():
                path = dataset_path.parent / path
            if path.is_file():
                entries.append((path, entry))
            else:
                unresolved += 1
        if unresolved:
            raise CacheValidationError(f'dataset has {unresolved} unresolved sample paths')
        entries.sort(key=lambda item: item[0])
        if entries:
            direct = True
            if tuple(path for path, _ in entries) != files:
                raise PreparedEvidenceChanged('input', 'actual discovery differs from original dataset samples')
            originals = [copy.deepcopy(entry) for _, entry in entries]
        else:
            originals = [{} for _ in files]
    else:
        header = None
        originals = [None for _ in files]
    return _assemble_metadata(files, sample_meta, ds_meta, header, originals, direct)


@dataclass(frozen=True, slots=True)
class CurrentInputProbe:
    '''Immutable canonical result; as_dict returns a fresh JSON-safe copy.'''
    _canonical: bytes

    def __post_init__(self) -> None:
        if type(self._canonical) is not bytes:
            raise TypeError('probe result must contain immutable bytes')
        document = json.loads(self._canonical.decode('utf-8'))
        if canonical_bytes(document) != self._canonical:
            raise ValueError('probe result is not canonical JSON')

    def as_dict(self) -> dict[str, Any]:
        return json.loads(self._canonical.decode('utf-8'))

    @property
    def status(self) -> str:
        return self.as_dict()['status']

    @property
    def issues(self) -> tuple[str, ...]:
        return tuple(self.as_dict()['issues'])

    @property
    def input_sha256(self) -> str | None:
        return self.as_dict()['input_sha256']


class _Uncacheable(Exception):
    pass


def _result(document: dict[str, Any]) -> CurrentInputProbe:
    return CurrentInputProbe(canonical_bytes(document))


def _failure(issue: str) -> CurrentInputProbe:
    message = str(issue).encode('utf-8', 'backslashreplace').decode('utf-8')[:2048]
    return _result({'format': _FORMAT, 'version': 1, 'status': 'uncacheable',
                    'issues': [message], 'explicit_kwargs': None, 'selection': None,
                    'dataset_snapshot': None, 'receipt': None, 'input_sha256': None})


def _known(value: Any) -> bool:
    return type(value) is str and value.strip().lower() not in _UNKNOWN


def _has_unknown(value: Any) -> bool:
    if value is None:
        return True
    if type(value) is str:
        return value.strip().lower() in _UNKNOWN
    if isinstance(value, dict):
        return any(_has_unknown(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_unknown(v) for v in value)
    return False


def _mapping(value: Any, label: str) -> None:
    if not isinstance(value, dict):
        raise _Uncacheable(label + ' is unavailable')
    try:
        canonical_bytes(value)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise _Uncacheable(label + ' is not canonical JSON: ' + type(exc).__name__) from exc


def _cancel(check: Callable[[], Any] | None) -> None:
    if check is not None and check():
        raise _Uncacheable('cancelled at an input probe boundary')


def _validate_args(args: dict[str, Any], cancel_check: Any) -> None:
    if cancel_check is not None and not callable(cancel_check):
        raise _Uncacheable('cancel_check must be callable or None')
    for name in ('audio_dir', 'dataset_json'):
        value = args[name]
        if value is not None and (type(value) is not str or chr(0) in value):
            raise _Uncacheable(name + ' must be a path string or None')
    for name in ('checkpoint_dir', 'variant'):
        value = args[name]
        if type(value) is not str or not value.strip() or chr(0) in value:
            raise _Uncacheable(name + ' must be a nonempty string')
    requested_device = args['device']
    if (type(requested_device) is not str
            or not (requested_device in ('cpu', 'cuda')
                    or re.fullmatch(r'cuda:(?:0|[1-9][0-9]*)', requested_device))):
        raise _Uncacheable(
            'device selection is unresolved or unsupported; explicit cpu, cuda, or cuda:N is required')
    if type(args['precision']) is not str or args['precision'] not in ('fp32', 'fp16', 'bf16'):
        raise _Uncacheable('precision selection is unresolved or unsupported')
    duration = args['max_duration']
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise _Uncacheable('maximum duration is invalid or unknown')
    if type(args['vae_sampling_seed']) is not int:
        raise _Uncacheable('an explicit integer VAE sampling seed is required')
    chunk, overlap = args['vae_chunk_size'], args['vae_overlap']
    if (type(chunk) is not int or type(overlap) is not int
            or overlap < 0 or chunk <= 2 * overlap):
        raise _Uncacheable('explicit valid VAE chunk and overlap are required')


def _resolve_device(requested: str) -> str:
    if requested == 'cpu':
        return 'cpu'
    try:
        parsed = torch.device(requested)
        # Reject an invalid ordinal even if a device parser wraps its index.
        if parsed.type != 'cuda' or (requested != 'cuda' and str(parsed) != requested):
            raise _Uncacheable('CUDA device selection is invalid')
        if not torch.cuda.is_initialized():
            raise _Uncacheable(
                'CUDA device selection is unavailable: initialize the owned backend under a managed GPU lease')
        if requested == 'cuda':
            index = torch.cuda.current_device()
            if type(index) is not int or index < 0:
                raise _Uncacheable('CUDA current device is unavailable or invalid')
            parsed = torch.device('cuda', index)
            if parsed.index != index:
                raise _Uncacheable('CUDA current device is invalid')
        return str(parsed)
    except (_Uncacheable, FutureCancelledError):
        raise
    except Exception as exc:
        raise _Uncacheable(
            'CUDA device selection is invalid or unavailable (' + type(exc).__name__ + '): ' + str(exc)) from exc


def _dataset_settings(ds: dict[str, Any]) -> None:
    if (not _known(ds.get('tag_position')) or type(ds.get('genre_ratio')) is not int
            or not 0 <= ds['genre_ratio'] <= 100 or type(ds.get('custom_tag')) is not str):
        raise _Uncacheable('effective dataset prompt settings are unknown or invalid')


def _audio_transform(event: Any, audio: TensorReceipt, duration: float,
                     index: int) -> AudioTransform:
    label = f'sample {index}: '
    if not isinstance(event, dict) or not isinstance(event.get('crop'), dict):
        raise _Uncacheable(label + 'audio transform observation is unavailable')
    item = event['crop']
    crop = CropReceipt(item.get('mode'), item.get('start'), item.get('length'),
                       item.get('seed'), item.get('rng_state_sha256'))
    transform = AudioTransform(event.get('input_sample_rate'), event.get('input_channels'),
                               event.get('output_sample_rate'), event.get('channel_policy'),
                               event.get('decoder'), event.get('resampler'), crop)
    if (type(transform.input_sample_rate) is not int or transform.input_sample_rate <= 0
            or type(transform.input_channels) is not int or transform.input_channels <= 0
            or transform.output_sample_rate != 48000 or not _known(transform.decoder)
            or not _known(transform.resampler)):
        raise _Uncacheable(label + 'decode or resample observation is unknown')
    policy = ('duplicate_mono' if transform.input_channels == 1 else
              'stereo' if transform.input_channels == 2 else 'first_two')
    if transform.channel_policy != policy:
        raise _Uncacheable(label + 'channel transformation is inconsistent')
    if transform.input_sample_rate != 48000 and transform.resampler in ('none', 'not_applied'):
        raise _Uncacheable(label + 'resampling implementation is missing')
    if (not is_sha256(audio.sha256) or audio.dtype not in _FLOATS
            or not isinstance(audio.shape, tuple) or len(audio.shape) != 3
            or tuple(audio.shape[:2]) != (1, 2)
            or any(type(n) is not int or n <= 0 for n in audio.shape)):
        raise _Uncacheable(label + 'prepared stereo audio is invalid')
    if (crop.mode not in ('none', 'fixed', 'random') or type(crop.start) is not int
            or crop.start < 0 or type(crop.length) is not int or crop.length <= 0
            or crop.length != audio.shape[-1] or crop.length > int(duration * 48000)
            or (crop.mode == 'none' and crop.start != 0)):
        raise _Uncacheable(label + 'crop observation is invalid')
    if crop.mode == 'random' and (type(crop.seed) is not int or crop.seed < 0
                                   or not is_sha256(crop.rng_state_sha256)):
        raise _Uncacheable(label + 'random crop state is unknown')
    return transform


def _prepare_audio(audio: torch.Tensor, device: str, dtype: torch.dtype) -> torch.Tensor:
    return audio.unsqueeze(0).to(device=device, dtype=dtype)


def _sampling(seed: int, index: int, path: Path, device: str) -> dict[str, Any]:
    material = f'{seed}\0{index}\0{path.resolve()}'.encode('utf-8')
    selected = int.from_bytes(hashlib.sha256(material).digest()[:8], 'big')
    generator = torch.Generator(device=device).manual_seed(selected)
    if str(generator.device) != device:
        raise _Uncacheable('sampling generator device does not match resolved device')
    state = generator.get_state().detach().cpu()
    cls = type(generator)
    return {'seed': int(generator.initial_seed()),
            'rng_state_sha256': hashlib.sha256(bytes(state.tolist())).hexdigest(),
            'rng_device': str(generator.device),
            'generator_class': f'{cls.__module__}.{cls.__qualname__}'}


def _tokenize(function: Any, tokenizer: Any, prompt: str) -> tuple[dict[str, Any], str]:
    kwargs, ids, mask = function(tokenizer, prompt)
    if (not isinstance(ids, torch.Tensor) or not isinstance(mask, torch.Tensor)
            or ids.device.type != 'cpu' or mask.device.type != 'cpu'):
        raise _Uncacheable('tokenization must return CPU input ids and attention mask')
    snapshot = capture_prepared({'input_ids': ids, 'attention_mask': mask})
    normalized = normalize_json(kwargs)
    snapshot.assert_unchanged()
    return normalized, snapshot.sha256


def _prompt_receipt(tokenizer: Any, text: str, lyrics: str,
                    tokenize_text: Any, tokenize_lyrics: Any, index: int) -> PromptReceipt:
    if type(text) is not str or type(lyrics) is not str:
        raise _Uncacheable(f'sample {index}: prompt or lyrics are not strings')
    with torch.no_grad():
        text_kw, text_hash = _tokenize(tokenize_text, tokenizer, text)
        lyric_kw, lyric_hash = _tokenize(tokenize_lyrics, tokenizer, lyrics)
    def shared(name: str) -> Any:
        return text_kw.get(name) if text_kw.get(name) == lyric_kw.get(name) else None
    parameters = {'text_max_length': text_kw.get('max_length'),
                  'lyric_max_length': lyric_kw.get('max_length'),
                  'padding': shared('padding'), 'truncation': shared('truncation'),
                  'return_tensors': shared('return_tensors'),
                  'text_call': text_kw, 'lyric_call': lyric_kw}
    if (not is_sha256(text_hash) or not is_sha256(lyric_hash)
            or type(parameters['text_max_length']) is not int or parameters['text_max_length'] <= 0
            or type(parameters['lyric_max_length']) is not int or parameters['lyric_max_length'] <= 0
            or not _known(parameters['padding']) or type(parameters['truncation']) is not bool
            or parameters['return_tensors'] != 'pt' or _has_unknown(parameters)):
        raise _Uncacheable(f'sample {index}: token inputs or parameters are unknown')
    return PromptReceipt(text, lyrics, text_hash, lyric_hash, parameters)


def _collect(args: dict[str, Any], tokenizer: Any, cancel_check: Any) -> CurrentInputProbe:
    _validate_args(args, cancel_check)
    _cancel(cancel_check)
    actual_device = _resolve_device(args['device'])
    from acestep.training_v2 import preprocess as producer
    from acestep.training_v2.model_loader import _resolve_dtype, _text_dir
    from acestep.training.dataset_builder_modules.preprocess_audio import load_audio_stereo
    from acestep.training.dataset_builder_modules.preprocess_text import tokenize_text
    from acestep.training.dataset_builder_modules.preprocess_lyrics import tokenize_lyrics

    if producer._TARGET_SR != 48000:
        raise _Uncacheable('unsupported producer target sample rate')
    dtype = _resolve_dtype(args['precision'])
    if str(dtype) not in _FLOATS:
        raise _Uncacheable('projected VAE input dtype is unsupported')

    dataset_path = Path(args['dataset_json']) if args['dataset_json'] else None
    dataset_watch = None
    raw = None
    if dataset_path is not None:
        if not dataset_path.is_file():
            raise _Uncacheable('original dataset metadata file is missing')
        dataset_watch = _watch(dataset_path)
        raw = json.loads(dataset_path.read_text(encoding='utf-8'))
        _check_watch(dataset_path, dataset_watch, 'original dataset metadata')

    def check_dataset() -> None:
        if dataset_watch is not None:
            _check_watch(dataset_path, dataset_watch, 'original dataset metadata')

    _cancel(cancel_check)
    files = tuple(Path(p) for p in producer._discover_audio_files(args['audio_dir'], args['dataset_json']))
    check_dataset()
    if not files:
        raise _Uncacheable('discovery produced no audio files')
    sample_meta = producer._load_sample_metadata(args['dataset_json'], list(files))
    check_dataset()
    ds_meta = producer._load_dataset_metadata(args['dataset_json'])
    check_dataset()
    if not isinstance(sample_meta, dict) or not isinstance(ds_meta, dict):
        raise _Uncacheable('vendor metadata discovery is unavailable')
    ds_tag = ds_meta.get('custom_tag', '')
    if ds_tag:
        for sm in sample_meta.values():
            if not sm.get('custom_tag'):
                sm['custom_tag'] = ds_tag
    projected = _project_discovery_metadata(files, sample_meta, ds_meta, dataset_path, raw)
    _mapping(projected['header'], 'original dataset header')
    _mapping(projected['dataset'], 'effective dataset metadata')
    _dataset_settings(projected['dataset'])
    for index in range(len(files)):
        _mapping(projected['originals'][index], f'sample {index} original metadata')
        _mapping(projected['effective'][index], f'sample {index} effective metadata')
    metadata_state = canonical_bytes(projected)

    def guard() -> None:
        check_dataset()
        try:
            current = canonical_bytes(projected)
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            raise PreparedEvidenceChanged('input', 'bound metadata became unsupported') from exc
        if current != metadata_state:
            raise PreparedEvidenceChanged('input', 'bound original or effective metadata changed')

    plans = []
    for index, path in enumerate(files):
        _cancel(cancel_check)
        guard()
        watched = _watch(path)
        canonical_bytes(watched[0].fingerprint())
        identity = SampleIdentity(_discovery_sample_id(index, path), watched[0],
                                  copy.deepcopy(projected['originals'][index]))
        plans.append((identity, watched))
    guard()

    text_dir = _text_dir(args['checkpoint_dir'])
    if not text_dir.is_dir():
        raise _Uncacheable('selected text asset directory is missing')
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(text_dir), local_files_only=True)
        origin = 'selected-text-directory'
        tokenizer_options = {'local_files_only': True}
    else:
        origin = 'injected'
        tokenizer_options = {}
    if not callable(tokenizer):
        raise _Uncacheable('tokenizer is unavailable or not callable')
    guard()
    _cancel(cancel_check)
    ds = projected['dataset']
    genre_indices = producer._select_genre_indices(len(files), ds.get('genre_ratio', 0))
    samples = []
    for index, path in enumerate(files):
        _cancel(cancel_check)
        guard()
        identity, watched = plans[index]
        _check_watch(path, watched, 'audio source')
        events = []
        audio, _ = load_audio_stereo(
            str(path), producer._TARGET_SR, args['max_duration'],
            observer=lambda event: events.append(normalize_json(event)),
        )
        _check_watch(path, watched, 'audio source')
        _cancel(cancel_check)
        if len(events) != 1:
            raise _Uncacheable(f'sample {index}: expected one audio transform observation')
        try:
            prepared = _prepare_audio(audio, actual_device, dtype)
            if str(prepared.device) != actual_device or prepared.dtype != dtype:
                raise _Uncacheable('prepared audio differs from resolved device or requested dtype')
            cpu = prepared.detach().to(device='cpu', copy=True).contiguous()
        except (_Uncacheable, FutureCancelledError):
            raise
        except Exception as exc:
            if actual_device != 'cpu':
                raise _Uncacheable(
                    'CUDA audio preparation failed (' + type(exc).__name__ + '): ' + str(exc)) from exc
            raise
        audio_receipt, snapshot = capture_audio_boundary(cpu)
        snapshot.assert_unchanged()
        transform = _audio_transform(events[0], audio_receipt, args['max_duration'], index)
        try:
            sampling = _sampling(args['vae_sampling_seed'], index, path, actual_device)
        except (_Uncacheable, FutureCancelledError):
            raise
        except Exception as exc:
            if actual_device != 'cpu':
                raise _Uncacheable(
                    'CUDA sampling generator failed (' + type(exc).__name__ + '): ' + str(exc)) from exc
            raise
        sm = projected['effective'][index]
        text = producer._build_simple_prompt(
            sm, tag_position=ds.get('tag_position', 'prepend'), use_genre=index in genre_indices,
        )
        lyrics = sm.get('lyrics', '[Instrumental]')
        prompt = _prompt_receipt(tokenizer, text, lyrics, tokenize_text, tokenize_lyrics, index)
        guard()
        _check_watch(path, watched, 'audio source')
        _cancel(cancel_check)
        samples.append({'discovery_path': str(path), 'identity': asdict(identity),
                        'effective_metadata': copy.deepcopy(sm), 'transform': asdict(transform),
                        'audio': asdict(audio_receipt), 'prompt': asdict(prompt),
                        'sampling': sampling})

    _cancel(cancel_check)
    guard()
    rediscovered = tuple(Path(p) for p in producer._discover_audio_files(args['audio_dir'], args['dataset_json']))
    if rediscovered != files:
        raise PreparedEvidenceChanged('input', 'audio discovery changed during the probe')
    guard()
    for index, path in enumerate(files):
        _cancel(cancel_check)
        _check_watch(path, plans[index][1], 'audio source')
    guard()
    _cancel(cancel_check)
    controls = {'device': args['device'], 'precision': args['precision'],
                'projected_vae_input_dtype': str(dtype),
                'max_duration_seconds': args['max_duration'],
                'vae_sampling_seed': args['vae_sampling_seed'],
                'vae_chunk_size': args['vae_chunk_size'], 'vae_overlap': args['vae_overlap']}
    receipt = {'format': 'arrietty.acestep.input-facets.v1',
               'dataset_header': copy.deepcopy(projected['header']),
               'effective_dataset_metadata': copy.deepcopy(ds),
               'samples': samples, 'controls': controls}
    signature = hashlib.sha256(canonical_bytes(receipt)).hexdigest()
    selection = {'projected_device': actual_device, 'projected_vae_dtype': str(dtype),
                 'selected_text_asset_dir': str(text_dir), 'tokenizer_origin': origin,
                 'tokenizer_options': tokenizer_options}
    return _result({'format': _FORMAT, 'version': 1, 'status': 'complete', 'issues': [],
                    'explicit_kwargs': copy.deepcopy(args), 'selection': selection,
                    'dataset_snapshot': asdict(dataset_watch[0]) if dataset_watch else None,
                    'receipt': receipt, 'input_sha256': signature})


def current_input_probe(*, audio_dir: str | None, checkpoint_dir: str, variant: str = 'turbo',
                        max_duration: float = 240.0, dataset_json: str | None = None,
                        device: str = 'auto', precision: str = 'auto',
                        vae_sampling_seed: int | None = None, vae_chunk_size: int | None = None,
                        vae_overlap: int = 96000, tokenizer: Any = None,
                        cancel_check: Callable[[], Any] | None = None) -> CurrentInputProbe:
    '''Project fresh CPU or explicit-CUDA input facets, or return uncacheable.

    CUDA requires the caller's existing managed lease and initialized owned
    backend; ownership is not verified here. A true cancel_check returns
    uncacheable. Cancellation exceptions and control signals propagate.
    This function never creates or calls a neural model.
    '''
    args = {'audio_dir': audio_dir, 'checkpoint_dir': checkpoint_dir, 'variant': variant,
            'max_duration': max_duration, 'dataset_json': dataset_json,
            'device': device, 'precision': precision, 'vae_sampling_seed': vae_sampling_seed,
            'vae_chunk_size': vae_chunk_size, 'vae_overlap': vae_overlap}
    try:
        return _collect(args, tokenizer, cancel_check)
    except _Uncacheable as exc:
        return _failure(str(exc))
    except PreparedEvidenceChanged as exc:
        return _failure('input changed: ' + str(exc))
    except FutureCancelledError:
        raise
    except Exception as exc:
        return _failure('input projection failed (' + type(exc).__name__ + '): ' + str(exc))
