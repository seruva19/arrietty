'''Partial observation hooks for the ACE-Step two-pass producer.

AceStepBoundaryObserver can be passed as ``boundary_observer`` to the
vendored preprocess_audio_files function. It records actual call boundaries;
it does not construct ProducerEvidence, allocate a generation, publish, or
establish loaded-model provenance. It is not a cache session or a cache hit.
'''
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from arrietty.cache_integrity import normalize_json
from arrietty.training.acestep_cache_pipeline import FileSnapshot, TensorReceipt, capture_audio_boundary
from arrietty.training.cache_evidence import (
    PreparedEvidenceChanged, PreparedSnapshot, capture_prepared, input_tree_sha256,
)


def _device_tensor_digest(value: torch.Tensor) -> str:
    cpu = value.detach().to(device='cpu', copy=True).contiguous()
    return input_tree_sha256(cpu)


class _AudioGuard:
    def __init__(self, snapshot: PreparedSnapshot, used: torch.Tensor) -> None:
        self.snapshot = snapshot
        self.used = used
        self.version = used._version
        self.assert_unchanged()

    def assert_unchanged(self) -> None:
        self.snapshot.assert_unchanged()
        if self.used._version != self.version or _device_tensor_digest(self.used) != self.snapshot.sha256:
            raise PreparedEvidenceChanged('input', 'bound VAE input changed during consumption')


class _TokenGuard:
    def __init__(self, snapshot: PreparedSnapshot) -> None:
        self.snapshot = snapshot
        self.watched: list[tuple[torch.Tensor, int, str]] = []

    def watch(self, *values: torch.Tensor) -> None:
        self.snapshot.assert_unchanged()
        self.watched = [(value, value._version, _device_tensor_digest(value)) for value in values]

    def assert_unchanged(self) -> None:
        self.snapshot.assert_unchanged()
        for value, version, digest in self.watched:
            if value._version != version or _device_tensor_digest(value) != digest:
                raise PreparedEvidenceChanged('input', 'bound token input changed during consumption')


class AceStepBoundaryObserver:
    '''Single-run observer for actual producer calls, not a publication controller.'''

    def __init__(self) -> None:
        self.sources: dict[int, FileSnapshot] = {}
        self.transforms: dict[int, dict[str, Any]] = {}
        self.audio: dict[int, TensorReceipt] = {}
        self.chunks: dict[int, list[dict[str, Any]]] = {}
        self.tokens: dict[int, dict[str, dict[str, Any]]] = {}
        self.tile_events: dict[int, list[dict[str, Any]]] = {}
        self.sample_events: dict[int, list[dict[str, Any]]] = {}
        self._active_audio: dict[int, PreparedSnapshot] = {}

    def before_audio(self, index: int, path: str | Path) -> None:
        if index in self.sources:
            raise ValueError('sample audio was observed more than once')
        self.sources[index] = FileSnapshot.capture(path)

    def after_audio(self, index: int, path: str | Path) -> None:
        if self.sources[index] != FileSnapshot.capture(path):
            raise PreparedEvidenceChanged('input', 'audio source changed while decoding')

    def audio_transform(self, index: int, event: dict[str, Any]) -> None:
        if index in self.transforms:
            raise ValueError('sample audio transform was observed more than once')
        self.transforms[index] = normalize_json(event)

    def bind_audio(self, index: int, audio: torch.Tensor) -> tuple[torch.Tensor, _AudioGuard]:
        if index in self.audio or index in self._active_audio:
            raise ValueError('sample audio boundary was observed more than once')
        cpu = audio.detach().to(device='cpu', copy=True).contiguous()
        receipt, snapshot = capture_audio_boundary(cpu)
        bound = snapshot.value.to(device=audio.device, dtype=audio.dtype, copy=True)
        guard = _AudioGuard(snapshot, bound)
        self.audio[index] = receipt
        self._active_audio[index] = snapshot
        return bound, guard

    def bind_vae_input(
        self, index: int, chunk: torch.Tensor, start: int, end: int,
    ) -> tuple[torch.Tensor, _AudioGuard]:
        snapshot = self._active_audio[index]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= snapshot.value.shape[-1]:
            raise ValueError('invalid VAE input window')
        cpu = chunk.detach().to(device='cpu', copy=True).contiguous()
        expected = snapshot.value[:, :, start:end]
        if cpu.dtype != expected.dtype or cpu.shape != expected.shape or not torch.equal(cpu, expected):
            raise PreparedEvidenceChanged('input', 'VAE input window differs from the bound audio')
        receipt, chunk_snapshot = capture_audio_boundary(cpu)
        bound = chunk_snapshot.value.to(device=chunk.device, dtype=chunk.dtype, copy=True)
        guard = _AudioGuard(chunk_snapshot, bound)
        self.chunks.setdefault(index, []).append({'start': start, 'end': end, 'receipt': receipt})
        return bound, guard

    def finish_audio(self, index: int) -> None:
        self._active_audio.pop(index, None)

    def observe_tile(self, index: int, event: dict[str, Any]) -> None:
        self.tile_events.setdefault(index, []).append(normalize_json(event))

    def sample_event(self, index: int, phase: str, generator: Any, posterior: Any) -> None:
        if phase not in ('before', 'after'):
            raise ValueError('unknown sampling event')
        seed = None
        device = None
        state_sha256 = None
        generator_class = None
        if generator is not None:
            if not isinstance(generator, torch.Generator):
                raise TypeError('sampling generator is not a torch.Generator')
            generator_type = type(generator)
            generator_class = f'{generator_type.__module__}.{generator_type.__qualname__}'
            seed = int(generator.initial_seed())
            device = str(generator.device)
            state = generator.get_state().detach().cpu()
            state_sha256 = hashlib.sha256(bytes(state.tolist())).hexdigest()
        cls = type(posterior)
        self.sample_events.setdefault(index, []).append({
            'phase': phase, 'seed': seed, 'rng_device': device,
            'generator_class': generator_class, 'rng_state_sha256': state_sha256,
            'posterior_class': f'{cls.__module__}.{cls.__qualname__}',
        })

    def bind_tokens(
        self, index: int, kind: str, prompt: str, kwargs: dict[str, Any],
        ids: torch.Tensor, mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, _TokenGuard]:
        if kind not in ('text', 'lyrics'):
            raise ValueError('unknown token boundary')
        observed = self.tokens.setdefault(index, {})
        if kind in observed:
            raise ValueError('token boundary was observed more than once')
        snapshot = capture_prepared({'input_ids': ids, 'attention_mask': mask})
        observed[kind] = {
            'prompt': prompt, 'kwargs': normalize_json(kwargs), 'sha256': snapshot.sha256,
        }
        return snapshot.value['input_ids'], snapshot.value['attention_mask'], _TokenGuard(snapshot)
