from __future__ import annotations

import argparse
import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import re
import sys
from collections.abc import Callable
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError as FutureCancelledError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.acestep_cache_protocol import (
    CacheRequest, load_host_request, open_current_handoff, paths_from_values,
)
from arrietty.training.acestep_cache_profile import (
    ManagedProducerProfile, ManagedProfileCancelled, capture_managed_profile,
)
from arrietty.training.cache_evidence import PreparedEvidenceChanged


class _Once(argparse.Action):
    def __call__(self, parser: Any, namespace: Any, values: Any, option_string: str | None = None) -> None:
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, 'option may only be supplied once')
        setattr(namespace, self.dest, values)


def _wrapper_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run ACE-Step training with composable Arrietty optimizations.', allow_abbrev=False)
    parser.add_argument('--vendor-repo', type=Path, required=True)
    parser.add_argument('--quantization-mode', choices=['none', 'int8', 'nf4', 'convrot8'], default='none')
    parser.add_argument('--quantize-frozen-only', action='store_true')
    parser.add_argument('--quantization-fail-if-unsupported', action='store_true')
    parser.add_argument('--block-swap-count', type=int, default=0)
    parser.add_argument('--block-swap-resident-blocks', type=int, default=-1)
    parser.add_argument('--block-swap-resident-fraction', type=float, default=1.0)
    parser.add_argument('--no-block-swap-pin-memory', action='store_true')
    parser.add_argument('--no-block-swap-async-prefetch', action='store_true')
    parser.add_argument('--block-swap-ring-size', type=int, default=2)
    parser.add_argument('--block-swap-stream-encoder', action='store_true')
    parser.add_argument('--block-swap-warn-if-unsupported', action='store_true')
    parser.add_argument('--arrietty-preprocess-seed', type=int)
    parser.add_argument('--arrietty-vae-chunk-samples', type=int)
    parser.add_argument('--arrietty-vae-overlap-samples', type=int, default=96000)
    for name in ('request', 'result', 'run-root', 'root'):
        parser.add_argument('--arrietty-cache-' + name, action=_Once)
    return parser


def _install_preprocessing_sampling(seed: int, chunk: int, overlap: int) -> None:
    if chunk is None or overlap < 0 or chunk <= 2 * overlap:
        raise ValueError("explicit VAE chunk size must exceed twice the overlap")
    from acestep.training_v2 import preprocess

    original = preprocess.preprocess_audio_files
    required = {"vae_sampling_seed", "vae_chunk_size", "vae_overlap", "vae_tile_observer"}
    if not required.issubset(inspect.signature(original).parameters):
        raise RuntimeError("configured ACE vendor does not provide the Arrietty VAE observation hook")

    def observe(event: dict[str, Any]) -> None:
        print("[ace-preprocess-vae] " + json.dumps(event, sort_keys=True), flush=True)

    @functools.wraps(original)
    def configured(*args: Any, **kwargs: Any) -> Any:
        if required.intersection(kwargs):
            raise ValueError("VAE sampling options were supplied twice")
        return original(
            *args, **kwargs, vae_sampling_seed=seed, vae_chunk_size=chunk,
            vae_overlap=overlap, vae_tile_observer=observe,
        )

    preprocess.preprocess_audio_files = configured


def _request_from_args(args: Any) -> CacheRequest | None:
    values = (args.arrietty_cache_request, args.arrietty_cache_result,
              args.arrietty_cache_run_root, args.arrietty_cache_root)
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError('all current-run cache handshake flags are required')
    paths = paths_from_values(request_path=values[0], result_path=values[1], run_root=values[2], cache_root=values[3])
    return load_host_request(paths)


def _flag(argv: list[str], name: str, *, required: bool = True) -> str | None:
    values = []
    for index, word in enumerate(argv):
        if word == name:
            if index + 1 >= len(argv) or argv[index + 1].startswith('--'):
                raise ValueError('missing value for ' + name)
            values.append(argv[index + 1])
        elif word.startswith(name + '='):
            values.append(word[len(name) + 1:])
    if not values and not required:
        return None
    if len(values) != 1 or not values[0]:
        raise ValueError('missing or duplicate ' + name)
    return values[0]


def _validate_vendor_argv(request: CacheRequest, argv: list[str], *, preprocessing: bool, output: Path) -> None:
    if argv[:3] != ['--plain', '--yes', 'fixed']:
        raise ValueError('the handoff requires the owned fixed training command')
    if (argv.count('--preprocess') != (1 if preprocessing else 0)
            or any(word.startswith('--preprocess=') for word in argv)):
        raise ValueError('preprocessing mode differs from the handshake')
    p = request.preprocess
    expected = {
        '--dataset-dir': str(output), '--output-dir': str(request.paths.run_root),
        '--checkpoint-dir': p.checkpoint_dir, '--model-variant': p.variant,
        '--device': p.device, '--precision': p.precision,
    }
    for name, value in expected.items():
        if _flag(argv, name) != value:
            raise ValueError(name + ' differs from the current request')
    if preprocessing:
        if _flag(argv, '--dataset-json') != p.dataset_json or _flag(argv, '--tensor-output') != p.output_dir:
            raise ValueError('preprocessing input or output differs from the current request')
        if _flag(argv, '--audio-dir', required=False) != p.audio_dir:
            raise ValueError('audio directory differs from the current request')
        try:
            duration = float(_flag(argv, '--max-duration'))
        except (TypeError, ValueError) as exc:
            raise ValueError('invalid maximum duration') from exc
        if not math.isfinite(duration) or duration != p.max_duration:
            raise ValueError('maximum duration differs from the current request')
    else:
        for name in ('--dataset-json', '--tensor-output', '--audio-dir', '--max-duration'):
            if _flag(argv, name, required=False) is not None:
                raise ValueError(name + ' is not part of the owned training command')


def _known_sources(vendor: Path) -> tuple[Path, ...]:
    # Selected source snapshots are not proof of a fully verified active
    # producer identity or loaded-model provenance.
    parts = (
        'training_v2/model_loader.py', 'training_v2/preprocess.py',
        'training_v2/preprocess_discovery.py', 'training_v2/preprocess_prompt.py',
        'training_v2/preprocess_vae.py', 'training_v2/gpu_utils.py', 'constants.py',
        'training/dataset_builder_modules/preprocess_audio.py',
        'training/dataset_builder_modules/preprocess_text.py',
        'training/dataset_builder_modules/preprocess_lyrics.py',
        'training/dataset_builder_modules/preprocess_encoder.py',
        'training/dataset_builder_modules/preprocess_context.py',
    )
    own = Path(__file__).resolve().parent
    names = ('acestep_train.py', 'acestep_cache_protocol.py', 'acestep_cache_handoff.py',
             'acestep_cache_session.py', 'acestep_cache_inputs.py',
             'acestep_cache_pipeline.py', 'acestep_cache_producer.py',
             'acestep_cache_assets.py', 'acestep_cache_selected_assets.py',
             'acestep_cache_profile.py', 'acestep_cache_warm.py', 'cache_evidence.py')
    return (vendor / 'train.py', *(vendor / 'acestep' / name for name in parts), *(own / name for name in names))


_MANAGED_PACKAGES = (
    ('torch', 'torch', 'torch/__init__.py'),
    ('torchaudio', 'torchaudio', 'torchaudio/__init__.py'),
    ('transformers', 'transformers', 'transformers/__init__.py'),
    ('diffusers', 'diffusers', 'diffusers/__init__.py'),
    ('numpy', 'numpy', 'numpy/__init__.py'),
    ('safetensors', 'safetensors', 'safetensors/__init__.py'),
    ('tokenizers', 'tokenizers', 'tokenizers/__init__.py'),
    ('accelerate', 'accelerate', 'accelerate/__init__.py'),
    ('einops', 'einops', 'einops/__init__.py'),
    ('huggingface-hub', 'huggingface_hub', 'huggingface_hub/__init__.py'),
    ('vector-quantize-pytorch', 'vector_quantize_pytorch', 'vector_quantize_pytorch/__init__.py'),
    ('PyYAML', 'yaml', 'yaml/__init__.py'),
)
_OPTIONAL_MANAGED_PACKAGES = (
    ('flash-attn', 'flash_attn', 'flash_attn/__init__.py'),
    ('triton', 'triton', 'triton/__init__.py'),
)
_MANAGED_VARIANTS = {
    'turbo': 'acestep-v15-turbo', 'base': 'acestep-v15-base',
    'sft': 'acestep-v15-sft', 'xl_turbo': 'acestep-v15-xl-turbo',
    'xl_base': 'acestep-v15-xl-base', 'xl_sft': 'acestep-v15-xl-sft',
}
_RESOLVER_FUNCTIONS = (
    '_asset_event', '_asset_call', '_asset_place', '_loading_info_unsupported',
    '_resolve_model_dir', '_vae_dir', '_text_dir', '_resolve_silence_latent_path',
    '_resolve_dtype', '_is_flash_attention_available', 'load_decoder_for_training',
    'load_preprocessing_models', 'load_vae', 'load_text_encoder', 'load_silence_latent',
)


def _managed_expected_modules(vendor: Path) -> dict[str, Path]:
    vendor_modules = (
        'training_v2.model_loader', 'training_v2.preprocess',
        'training_v2.preprocess_discovery', 'training_v2.preprocess_prompt',
        'training_v2.preprocess_vae', 'training_v2.gpu_utils', 'constants',
        'training.dataset_builder_modules.preprocess_audio',
        'training.dataset_builder_modules.preprocess_text',
        'training.dataset_builder_modules.preprocess_lyrics',
        'training.dataset_builder_modules.preprocess_encoder',
        'training.dataset_builder_modules.preprocess_context',
    )
    own_modules = (
        'acestep_train', 'acestep_cache_protocol', 'acestep_cache_handoff',
        'acestep_cache_session', 'acestep_cache_inputs', 'acestep_cache_pipeline',
        'acestep_cache_producer', 'acestep_cache_assets', 'acestep_cache_selected_assets',
        'acestep_cache_profile', 'acestep_cache_warm', 'cache_evidence',
    )
    own = Path(__file__).resolve().parent
    expected = {
        'acestep.' + name: vendor / 'acestep' / (name.replace('.', '/') + '.py')
        for name in vendor_modules
    }
    expected.update({'arrietty.training.' + name: own / (name + '.py') for name in own_modules})
    return expected


def _module_at(name: str, expected: Path) -> None:
    module = sys.modules.get(name)
    if module is None:
        raise ValueError('managed module is not loaded: ' + name)
    actual = getattr(module, '__file__', None)
    spec = getattr(module, '__spec__', None)
    origin = getattr(spec, 'origin', None) if spec is not None else None
    if not isinstance(actual, (str, Path)) or not isinstance(origin, (str, Path)):
        raise ValueError('managed module origin is unavailable: ' + name)
    target = expected.resolve(strict=True)
    if Path(actual).resolve(strict=True) != target or Path(origin).resolve(strict=True) != target:
        raise ValueError('managed module origin differs: ' + name)


def _vendor_function(module: Any, function: Any, name: str, expected: Path) -> None:
    if (not inspect.isfunction(function) or function.__module__ != module.__name__
            or function.__name__ != name or function.__qualname__ != name
            or function.__globals__ is not vars(module) or function.__closure__ is not None
            or getattr(function, '__wrapped__', None) is not None
            or function.__code__.co_name != name):
        raise ValueError('managed vendor callable differs: ' + name)
    source = inspect.getsourcefile(function)
    target = expected.resolve(strict=True)
    if (source is None or Path(source).resolve(strict=True) != target
            or Path(function.__code__.co_filename).resolve(strict=True) != target):
        raise ValueError('managed vendor callable source differs: ' + name)


def _vendor_bindings(vendor: Path, preprocess: Any, original: Any, resolver: Any) -> tuple[Any, ...]:
    preprocess_name = 'acestep.training_v2.preprocess'
    loader_name = 'acestep.training_v2.model_loader'
    if sys.modules.get(preprocess_name) is not preprocess or sys.modules.get(loader_name) is not resolver:
        raise ValueError('managed vendor module binding differs')
    preprocess_path = vendor / 'acestep/training_v2/preprocess.py'
    loader_path = vendor / 'acestep/training_v2/model_loader.py'
    _module_at(preprocess_name, preprocess_path)
    _module_at(loader_name, loader_path)
    if getattr(preprocess, 'preprocess_audio_files', None) is not original:
        raise ValueError('managed preprocessing binding differs')
    _vendor_function(preprocess, original, 'preprocess_audio_files', preprocess_path)
    mapping = getattr(resolver, '_VARIANT_DIR', None)
    if type(mapping) is not dict or mapping != _MANAGED_VARIANTS:
        raise ValueError('managed model variant mapping differs')
    functions = []
    for name in _RESOLVER_FUNCTIONS:
        function = getattr(resolver, name, None)
        _vendor_function(resolver, function, name, loader_path)
        functions.append(function)
    return tuple(functions)


def _installed_optional_packages() -> tuple[tuple[str, str, str], ...]:
    found = []
    for item in _OPTIONAL_MANAGED_PACKAGES:
        try:
            importlib.metadata.distribution(item[0])
        except importlib.metadata.PackageNotFoundError:
            continue
        found.append(item)
    return tuple(found)


def _installed_nvidia_distributions() -> tuple[str, ...]:
    names: set[str] = set()
    for dist in importlib.metadata.distributions():
        raw = dist.metadata.get('Name')
        if not isinstance(raw, str):
            continue
        name = re.sub(r'[-_.]+', '-', raw).lower()
        if not name.startswith('nvidia-'):
            continue
        if name in names:
            raise ValueError('duplicate installed NVIDIA distribution: ' + name)
        names.add(name)
    return tuple(sorted(names))


def _profile_unknown(reason: str) -> None:
    detail = ' '.join(reason.split())[:240]
    print('[ace-cache-profile] ' + json.dumps({'status': 'unknown', 'reason': detail}, sort_keys=True),
          flush=True)


def _owned_managed_profile(
    vendor: Path, preprocess: Any, original: Any, resolver: Any, *,
    selected: Any, checkpoint_dir: str, variant: str, progress_callback: Any,
    cancel_check: Any,
) -> tuple[ManagedProducerProfile | None, Callable[[], None] | None]:
    '''Capture the owned standard-install profile, or leave this cold run unverified.

    Expected origins come from fixed vendor paths and distribution metadata, not
    from the loaded modules. The optional binding check only denies; it is not
    an alternative to fingerprinting or the selected-asset observations.
    '''
    try:
        mapped = _MANAGED_VARIANTS.get(variant)
        if (mapped is None or selected.paths.get('condition_encoder')
                != Path(checkpoint_dir).absolute() / mapped):
            raise ValueError('selection is not a canonical managed model variant')
        if progress_callback is not None:
            train_path = (vendor / 'train.py').resolve(strict=True)
            if (not inspect.isfunction(progress_callback)
                    or Path(progress_callback.__code__.co_filename).resolve(strict=True) != train_path
                    or Path(progress_callback.__globals__.get('__file__', '')).resolve(strict=True) != train_path):
                raise ValueError('custom progress callback is outside the managed route')
        sources = _known_sources(vendor)
        optional = _installed_optional_packages()
        nvidia = _installed_nvidia_distributions()
        packages = _MANAGED_PACKAGES + optional
        expected = _managed_expected_modules(vendor)
        for distribution, module_name, relative in packages:
            dist = importlib.metadata.distribution(distribution)
            files = dist.files
            if files is None or not any(str(item) == relative for item in files):
                raise ValueError('distribution does not list its package origin: ' + distribution)
            origin = Path(dist.locate_file(relative))
            if not origin.is_absolute() or module_name in expected:
                raise ValueError('nonstandard package origin: ' + module_name)
            importlib.import_module(module_name)
            _module_at(module_name, origin)
            expected[module_name] = origin
        functions = _vendor_bindings(vendor, preprocess, original, resolver)
        # Keep the fingerprint's origin set stable when the producer lazily
        # imports additional modules. All managed source files are still
        # fingerprinted, and every loaded or newly loaded expected module is
        # checked by current_binding below.
        modules: dict[str, Any] = {}
        for name, path in expected.items():
            if sys.modules.get(name) is not None:
                _module_at(name, path)
                modules[name] = sys.modules[name]
        anchors = {'acestep.training_v2.preprocess', 'acestep.training_v2.model_loader'}
        anchors.update(item[1] for item in packages)
        origins = {name: expected[name] for name in sorted(anchors)}

        def current_binding() -> None:
            current = _vendor_bindings(vendor, preprocess, original, resolver)
            if any(before is not after for before, after in zip(functions, current)):
                raise ValueError('managed loader callable changed')
            if (_installed_optional_packages() != optional
                    or _installed_nvidia_distributions() != nvidia):
                raise ValueError('managed optional distributions changed')
            for name, module in modules.items():
                if sys.modules.get(name) is not module:
                    raise ValueError('managed module binding changed: ' + name)
            # Modules first imported by the producer still have fixed expected
            # vendor/owned paths, whose source files are in the profile.
            for name, path in expected.items():
                if name not in modules and sys.modules.get(name) is not None:
                    _module_at(name, path)

        current_binding()
    except (AsyncCancelledError, FutureCancelledError, ManagedProfileCancelled):
        raise
    except Exception as exc:
        _profile_unknown(type(exc).__name__ + ': ' + str(exc))
        return None, None

    # Keep callback exceptions outside the diagnostic handler. The profile helper
    # distinguishes ordinary incomplete captures from cancellation/control signals.
    profile = capture_managed_profile(
        source_files=sources, dependency_names=tuple(item[0] for item in packages) + nvidia,
        module_origins=origins, cancel_check=cancel_check,
    )
    if not profile.known or profile.identity is None:
        _profile_unknown(profile.issues[0] if profile.issues else 'capture incomplete')
        return None, None
    try:
        current_binding()
    except (AsyncCancelledError, FutureCancelledError, ManagedProfileCancelled):
        raise
    except Exception as exc:
        _profile_unknown(type(exc).__name__ + ': ' + str(exc))
        return None, None

    def binding_check() -> None:
        try:
            current_binding()
        except (AsyncCancelledError, FutureCancelledError, ManagedProfileCancelled):
            raise
        except Exception as exc:
            raise PreparedEvidenceChanged('revision', 'owned managed producer binding changed') from exc

    print('[ace-cache-profile] ' + json.dumps({
        'status': 'known', 'identity': profile.identity[:12],
        'source_count': len(profile._source_files),
        'distribution_count': len(profile._dependency_names),
        'module_count': len(profile._module_origins),
    }, sort_keys=True), flush=True)
    return profile, binding_check


def _install_session_preprocessor(vendor: Path, request: CacheRequest) -> tuple[dict[str, bool], Any]:
    from acestep.training_v2 import preprocess
    from arrietty.training.acestep_cache_handoff import create_session_handoff
    from arrietty.training.acestep_cache_pipeline import AceStepCacheStore, CacheValidationError
    from arrietty.training.acestep_cache_session import AceStepCacheSession, SessionResult
    from arrietty.training.acestep_cache_warm import try_managed_warm
    from arrietty.training.acestep_cache_selected_assets import (
        SelectedAssetsObserver, _managed_profile_identity, select_assets,
    )

    original = preprocess.preprocess_audio_files
    signature = inspect.signature(original)
    required = {'audio_dir', 'output_dir', 'checkpoint_dir', 'variant', 'max_duration',
                'dataset_json', 'device', 'precision', 'progress_callback', 'cancel_check',
                'vae_sampling_seed', 'vae_chunk_size', 'vae_overlap', 'vae_tile_observer',
                'boundary_observer', 'asset_observer', 'cache_session'}
    if not required.issubset(signature.parameters):
        raise RuntimeError('configured ACE vendor lacks the session preprocessing hooks')
    # Noncanonical origins are handled as run-only by the owned profile.
    state = {'started': False, 'success': False}

    @functools.wraps(original)
    def intercept(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if state['started']:
            raise RuntimeError('the current request permits exactly one preprocessing call')
        state['started'] = True
        if load_host_request(request.paths) != request:
            raise CacheValidationError('request changed before preprocessing')
        bound = signature.bind(*args, **kwargs)
        supplied = set(bound.arguments)
        bound.apply_defaults()
        call = bound.arguments
        if supplied.intersection({'vae_sampling_seed', 'vae_chunk_size', 'vae_overlap', 'vae_tile_observer'}):
            raise ValueError('VAE sampling options were supplied twice')
        if any(call[name] is not None for name in ('boundary_observer', 'asset_observer', 'cache_session')):
            raise ValueError('session hooks must be owned by this wrapper')
        p = request.preprocess
        expected = {'audio_dir': p.audio_dir, 'output_dir': p.output_dir,
                    'checkpoint_dir': p.checkpoint_dir, 'variant': p.variant,
                    'dataset_json': p.dataset_json, 'device': p.device, 'precision': p.precision}
        for name, value in expected.items():
            actual = call[name]
            if actual != value or (value is not None and type(actual) is not str):
                raise ValueError('actual preprocessing ' + name + ' differs from the request')
        duration = call['max_duration']
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration != p.max_duration:
            raise ValueError('actual preprocessing duration differs from the request')

        def observe(event: dict[str, Any]) -> None:
            print('[ace-preprocess-vae] ' + json.dumps(event, sort_keys=True), flush=True)

        # The resolver is the actual vendor loader module, not a second copy
        # of its directory names. An unavailable or different loader makes
        # selection unknown without preventing the producer from running.
        try:
            from acestep.training_v2 import model_loader as resolver
            if Path(resolver.__file__).resolve(strict=True) != (
                vendor / 'acestep/training_v2/model_loader.py'
            ).resolve(strict=True):
                resolver = None
        except (AsyncCancelledError, FutureCancelledError):
            raise
        except Exception:
            resolver = None
        selected = select_assets(call['checkpoint_dir'], call['variant'], resolver)
        sources = _known_sources(vendor)
        # The session imports this attribute. Capture and check the profile with
        # the real producer bound, then retain interception after the session.
        preprocess.preprocess_audio_files = original
        try:
            profile, binding_check = _owned_managed_profile(
                vendor, preprocess, original, resolver, selected=selected,
                checkpoint_dir=call['checkpoint_dir'], variant=call['variant'],
                progress_callback=call['progress_callback'], cancel_check=call['cancel_check'],
            )
            store = AceStepCacheStore(request.paths.cache_root)
            if p.reuse and not p.rebuild and profile is not None:
                warm = try_managed_warm(
                    store, request, profile=profile, binding_check=binding_check,
                    selected=selected, resolver=resolver,
                    progress_callback=call['progress_callback'], cancel_check=call['cancel_check'],
                )
                if warm is not None:
                    state['success'] = True
                    return warm
            session = AceStepCacheSession(
                store, source_files=sources,
                inventories=dict(selected.inventories),
                source_identity=_managed_profile_identity(profile), managed_profile=profile,
                _managed_binding_check=binding_check,
            )
            session.assets = SelectedAssetsObserver(
                source_files=sources, selected=selected, managed_profile=profile,
            )
            result = session.run(
                audio_dir=call['audio_dir'], checkpoint_dir=call['checkpoint_dir'],
                variant=call['variant'], max_duration=duration, dataset_json=call['dataset_json'],
                device=call['device'], precision=call['precision'],
                progress_callback=call['progress_callback'], cancel_check=call['cancel_check'],
                vae_sampling_seed=p.seed, vae_chunk_size=p.chunk, vae_overlap=p.overlap,
                vae_tile_observer=observe,
            )
        finally:
            preprocess.preprocess_audio_files = intercept
        if (type(result) is not SessionResult or not isinstance(result.output_dir, Path)
                or result.output_dir.parent != request.paths.cache_root
                or type(result.records) is not tuple or type(result.producer_result) is not dict):
            raise CacheValidationError('session returned an invalid current-run result')
        count = len(result.records)
        for name, expected_count in (('total', count), ('processed', count), ('failed', 0)):
            if type(result.producer_result.get(name)) is not int or result.producer_result[name] != expected_count:
                raise CacheValidationError('partial or invalid producer result: ' + name)
        if load_host_request(request.paths) != request:
            raise CacheValidationError('request changed during preprocessing')
        create_session_handoff(result, request_path=request.paths.request_path,
                               result_path=request.paths.result_path, run_root=request.paths.run_root,
                               cache_root=request.paths.cache_root)
        reader = open_current_handoff(request)
        if reader.output_dir != result.output_dir or reader.status != result.status or len(reader) != count:
            raise CacheValidationError('handoff differs from the actual session result')
        state['success'] = True
        # The vendor caller prints output_dir. Forward actual producer counts and
        # replace or add that field with the actual checked session directory.
        return {**result.producer_result, 'output_dir': str(reader.output_dir)}

    preprocess.preprocess_audio_files = intercept

    def restore() -> None:
        if preprocess.preprocess_audio_files is intercept:
            preprocess.preprocess_audio_files = original

    return state, restore


class SessionHandoffDataset(torch.utils.data.Dataset):
    def __init__(self, reader: Any) -> None:
        self.reader = reader

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> dict[str, Any]:
        value = self.reader.read_sample(index)
        return {name: value[name] for name in (
            'target_latents', 'attention_mask', 'encoder_hidden_states',
            'encoder_attention_mask', 'context_latents', 'metadata',
        )}


def _install_session_reader(request: CacheRequest, reader: Any) -> Any:
    from acestep.training import data_module
    original = data_module.PreprocessedTensorDataset

    def factory(tensor_dir: str) -> SessionHandoffDataset:
        if not isinstance(tensor_dir, (str, Path)) or str(tensor_dir) != str(reader.output_dir):
            raise ValueError('dataset directory differs from the checked handoff output')
        current = open_current_handoff(request)
        if current.output_dir != reader.output_dir or current.status != reader.status:
            raise ValueError('handoff changed before dataset construction')
        return SessionHandoffDataset(current)

    factory._arrietty_reader_binding = True
    factory._arrietty_session_handoff = True
    data_module.PreprocessedTensorDataset = factory

    def restore() -> None:
        if data_module.PreprocessedTensorDataset is factory:
            data_module.PreprocessedTensorDataset = original

    return restore


def _prepare_handoff_training(request: CacheRequest, args: Any, vendor_args: list[str]) -> tuple[Any, Any]:
    if args.arrietty_preprocess_seed is not None or args.arrietty_vae_chunk_samples is not None:
        raise ValueError('preprocessing sampling options are not training options')
    reader = open_current_handoff(request)
    _validate_vendor_argv(request, vendor_args, preprocessing=False, output=reader.output_dir)
    return reader, _install_session_reader(request, reader)


class IntegrityBoundDataset(torch.utils.data.Dataset):
    """Read the same bytes that were checked against a generation manifest.

    This binds payload integrity only; it does not revalidate current producer
    inputs or attest loaded model state.
    """

    def __init__(self, binding: Any) -> None:
        self.binding = binding

    def __len__(self) -> int:
        return len(self.binding.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from arrietty.training.acestep_cache_pipeline import load_bound_reader_sample

        data = load_bound_reader_sample(self.binding, index)
        return {name: data[name] for name in (
            "target_latents", "attention_mask", "encoder_hidden_states",
            "encoder_attention_mask", "context_latents", "metadata",
        )}


def _select_integrity_dataset(tensor_dir: str, *, upstream: Any) -> Any:
    from arrietty.training.acestep_cache_pipeline import bind_generation_reader

    reader = upstream(tensor_dir)
    binding = bind_generation_reader(reader.tensor_dir, reader.valid_paths)
    return reader if binding is None else IntegrityBoundDataset(binding)


def _install_generation_reader() -> None:
    from acestep.training import data_module

    upstream = data_module.PreprocessedTensorDataset
    if getattr(upstream, "_arrietty_reader_binding", False):
        return
    factory = functools.partial(_select_integrity_dataset, upstream=upstream)
    factory._arrietty_reader_binding = True
    data_module.PreprocessedTensorDataset = factory


def _install_quantized_module(mode: str, frozen_only: bool, fail_if_unsupported: bool) -> Callable[[], None]:
    if mode == "none":
        return lambda: None
    from acestep.training_v2 import trainer_fixed

    original = trainer_fixed.FixedLoRAModule
    sessions = []

    class OptimizedFixedLoRAModule(original):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            config = SimpleNamespace(trainer=SimpleNamespace(
                quantization_mode=mode, quantize_frozen_only=frozen_only,
                quantization_fail_if_unsupported=fail_if_unsupported, gradient_checkpointing=False,
            ))
            sessions.append(optimize_loaded_model(self.model.decoder, config, device=self.device, mode='train',
                log_event=lambda _level, kind, message, _payload: print(f"[{kind}] {message}", flush=True)))

    trainer_fixed.FixedLoRAModule = OptimizedFixedLoRAModule
    return lambda: [session.close() for session in reversed(sessions)]


def _install_trainer_optimization(options: Any) -> Callable[[], None]:
    from acestep.training_v2 import trainer_fixed
    from arrietty.block_swap_config import block_swap_requested
    from arrietty.training.model_optimization import optimize_loaded_model

    original_train = trainer_fixed.FixedLoRATrainer.train
    original_basic = trainer_fixed.run_basic_training_loop
    fabric_class = getattr(trainer_fixed, 'Fabric', None)
    original_setup = getattr(fabric_class, 'setup', None)
    state: dict[str, Any] = {'owner': None, 'sessions': []}

    def open_session(decoder: Any, model: Any, device: Any, world_size: int) -> None:
        # Upstream configures checkpointing and quantizes before its training loop.
        config = SimpleNamespace(trainer=SimpleNamespace(
            quantization_mode='none', gradient_checkpointing=False,
            block_swap_count=options.block_swap_count,
            block_swap_resident_blocks=options.block_swap_resident_blocks,
            block_swap_resident_fraction=options.block_swap_resident_fraction,
            block_swap_pin_memory=not options.no_block_swap_pin_memory,
            block_swap_async_prefetch=not getattr(options, 'no_block_swap_async_prefetch', False),
            block_swap_ring_size=int(getattr(options, 'block_swap_ring_size', 2)),
            block_swap_stream_encoder=bool(getattr(options, 'block_swap_stream_encoder', False)),
            block_swap_fail_if_unsupported=not options.block_swap_warn_if_unsupported,
        ))
        if block_swap_requested(config) and world_size != 1:
            message = 'ACE-Step block swapping requires single-process training'
            if config.trainer.block_swap_fail_if_unsupported:
                raise RuntimeError(message)
            print(f'[warning] {message}', flush=True)
            config.trainer.block_swap_count = 0
            config.trainer.block_swap_resident_blocks = -1
            config.trainer.block_swap_resident_fraction = 1.0
        state['sessions'].append(optimize_loaded_model(
            model, config, device=device, mode='train', blocks=getattr(decoder, 'layers', ()),
        ))

    def close_sessions() -> None:
        for session in reversed(state['sessions']):
            session.close()
        state['sessions'].clear()

    def train(owner: Any, *args: Any, **kwargs: Any):
        if state['owner'] is not None:
            raise RuntimeError('ACE-Step optimization session is already active')
        state['owner'] = owner
        try:
            yield from original_train(owner, *args, **kwargs)
        finally:
            close_sessions()
            state['owner'] = None

    def basic(owner: Any, *args: Any, **kwargs: Any):
        decoder = owner.module.model.decoder
        open_session(decoder, decoder, owner.module.device, 1)
        yield from original_basic(owner, *args, **kwargs)

    trainer_fixed.FixedLoRATrainer.train = train
    trainer_fixed.run_basic_training_loop = basic
    if original_setup is not None:
        def setup(fabric: Any, *args: Any, **kwargs: Any):
            result = original_setup(fabric, *args, **kwargs)
            owner = state['owner']
            if owner is not None and args and args[0] is owner.module.model.decoder:
                model = result[0] if isinstance(result, tuple) else result
                open_session(args[0], model, fabric.device, fabric.world_size)
            return result

        fabric_class.setup = setup

    def cleanup() -> None:
        close_sessions()
        trainer_fixed.FixedLoRATrainer.train = original_train
        trainer_fixed.run_basic_training_loop = original_basic
        if original_setup is not None:
            fabric_class.setup = original_setup

    return cleanup


def _install_transformers_meta_compat() -> None:
    """Keep quantizer constants off meta during Transformers 5 model init."""
    from vector_quantize_pytorch.finite_scalar_quantization import FSQ
    from vector_quantize_pytorch.residual_fsq import ResidualFSQ

    for cls in (FSQ, ResidualFSQ):
        original = cls.__init__
        if getattr(original, "_arrietty_meta_compat", False):
            continue

        @functools.wraps(original)
        def init_on_cpu(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> None:
            with torch.device("cpu"):
                _original(self, *args, **kwargs)

        init_on_cpu._arrietty_meta_compat = True  # type: ignore[attr-defined]
        cls.__init__ = init_on_cpu


def main() -> int:
    wrapper_args, vendor_args = _wrapper_parser().parse_known_args()
    if any(arg.startswith('--arrietty-cache-') for arg in vendor_args):
        raise ValueError('unknown cache wrapper option')
    vendor = wrapper_args.vendor_repo.resolve()
    train_script = vendor / 'train.py'
    if not train_script.is_file():
        raise FileNotFoundError(f'ACE-Step train.py not found: {train_script}')
    sys.path.insert(0, str(vendor))
    request = _request_from_args(wrapper_args)
    preprocessing = '--preprocess' in vendor_args
    cleanup = lambda: None
    cleanup_optimization = lambda: None
    cleanup_quantization = lambda: None
    state = None
    try:
        if request is not None:
            if preprocessing:
                _validate_vendor_argv(request, vendor_args, preprocessing=True, output=request.paths.cache_root)
                p = request.preprocess
                if (wrapper_args.arrietty_preprocess_seed != p.seed
                        or wrapper_args.arrietty_vae_chunk_samples != p.chunk
                        or wrapper_args.arrietty_vae_overlap_samples != p.overlap):
                    raise ValueError('sampling options differ from the current request')
                state, cleanup = _install_session_preprocessor(vendor, request)
            else:
                _, cleanup = _prepare_handoff_training(request, wrapper_args, vendor_args)
        else:
            if wrapper_args.arrietty_preprocess_seed is not None:
                if not preprocessing:
                    raise ValueError('Arrietty VAE sampling controls require --preprocess')
                _install_preprocessing_sampling(
                    wrapper_args.arrietty_preprocess_seed,
                    wrapper_args.arrietty_vae_chunk_samples,
                    wrapper_args.arrietty_vae_overlap_samples,
                )
            elif wrapper_args.arrietty_vae_chunk_samples is not None:
                raise ValueError('an explicit VAE chunk requires an explicit preprocessing seed')
            if not preprocessing:
                _install_generation_reader()
        _install_transformers_meta_compat()
        cleanup_quantization = _install_quantized_module(
            wrapper_args.quantization_mode, wrapper_args.quantize_frozen_only,
            wrapper_args.quantization_fail_if_unsupported,
        )
        if not preprocessing:
            cleanup_optimization = _install_trainer_optimization(wrapper_args)
        spec = importlib.util.spec_from_file_location('arrietty_acestep_train_entry', train_script)
        if spec is None or spec.loader is None:
            raise RuntimeError(f'Cannot import ACE-Step train entry: {train_script}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.argv = [str(train_script), *vendor_args]
        code = int(module.main())
        if state is not None and code == 0 and not state['success']:
            raise RuntimeError('vendor preprocessing did not produce the current-run handoff')
        return code
    finally:
        try:
            cleanup_optimization()
        finally:
            try:
                cleanup_quantization()
            finally:
                cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
