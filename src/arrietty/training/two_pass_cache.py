"""Content-addressed frozen encoder outputs with an explicit phase boundary."""
from __future__ import annotations

import gc
import hashlib
import inspect
import io
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from arrietty import workspace_controls
from arrietty.cache_integrity import canonical_bytes, file_fingerprint
from arrietty.config_base import ConfigError


@dataclass(frozen=True, slots=True)
class PrecomputeSpec:
    cache_dir: Path
    backend_id: str
    encoder_revision: str
    dtype: str = "fp32"
    sample_rate: int = 44100
    max_duration_sec: float = 0.0
    deterministic_crops: bool = True
    augmentation_signature: str = ""
    multi_crop_k: int = 1
    allow_static_cache_with_aug: bool = False
    reuse: bool = True
    rebuild: bool = False
    verify_vram_budget_gb: int = 0

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.backend_id, self.encoder_revision)):
            raise ConfigError("Cache requires a backend and encoder revision")
        if type(self.multi_crop_k) is not int or self.multi_crop_k < 1:
            raise ConfigError("multi_crop_k must be a positive integer")
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ConfigError("Invalid cache sample rate")
        d = self.max_duration_sec
        if type(d) not in (int, float) or not math.isfinite(d) or d < 0:
            raise ConfigError("Invalid cache duration")
        if type(self.verify_vram_budget_gb) is not int or self.verify_vram_budget_gb not in (0, 16, 24):
            raise ConfigError("Invalid cache VRAM budget")


@dataclass(frozen=True, slots=True)
class CacheBuildReceipt:
    backend_id: str
    cache_dir: Path
    total_items: int
    hits: int
    misses: int
    disk_bytes: int
    pass1_seconds: float
    pass1_peak_vram_mb: float | None
    pass2_peak_vram_mb: float | None = None
    fits_16gb_budget: bool | None = None
    fits_24gb_budget: bool | None = None
    budget_exceeded: bool = False
    manifest_path: Path | None = None

    def with_pass2_vram(self, peak_vram_mb, *, verify_vram_budget_gb=0):
        peak = max((x for x in (self.pass1_peak_vram_mb, peak_vram_mb) if x is not None), default=None)
        fits = {gb: None if peak is None else peak < (gb - 1) * 1024 for gb in (16, 24)}
        return replace(self, pass2_peak_vram_mb=peak_vram_mb, fits_16gb_budget=fits[16],
                       fits_24gb_budget=fits[24], budget_exceeded=fits.get(verify_vram_budget_gb) is False)

    def as_dict(self):
        return dict(asdict(self), cache_dir=str(self.cache_dir),
                    manifest_path=str(self.manifest_path) if self.manifest_path else None)


def validate_cache_augmentation_compatibility(spec, *, dynamic_waveform_augmentations=False,
                                              stochastic_vae_sampling=False) -> None:
    if (dynamic_waveform_augmentations or stochastic_vae_sampling) and (
        spec.multi_crop_k <= 1 and not spec.allow_static_cache_with_aug
    ):
        raise ConfigError("Dynamic augmentation or stochastic VAE requires multiple crops or explicit static caching")


def derive_crop_seed(shard_key: str, crop_index: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{shard_key}:{crop_index}".encode()).digest()[:4], "big")


def select_crop_variant(variants: Sequence[Any], *, epoch: int, step: int = 0) -> Any:
    return variants[(epoch + step) % len(variants)]


def compute_shard_key(audio_path: Path | str | None, caption: str, spec: PrecomputeSpec, *,
                      crop_index: int = 0, extra: Mapping[str, Any] | None = None) -> str:
    path = Path(audio_path) if audio_path else None
    identity = {k: getattr(spec, k) for k in (
        "backend_id", "encoder_revision", "dtype", "sample_rate", "max_duration_sec",
        "deterministic_crops", "augmentation_signature", "multi_crop_k",
    )}
    identity.update(audio=file_fingerprint(path) if path and path.is_file() else str(audio_path),
                    caption=caption, crop_index=crop_index, extra=dict(extra or {}))
    return hashlib.sha256(canonical_bytes(identity)).hexdigest()


@contextmanager
def _publish(path):
    tmp = path.with_name(f"{path.name}.part.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def _manifest_lock(path):
    with path.with_suffix(".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            yield  # Closing the sidecar releases the lock.


def _normalize(value):
    if isinstance(value, Path):
        return file_fingerprint(value) if value.is_file() else str(value)
    if isinstance(value, Mapping):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _records(path):
    try:
        data = json.loads(path.read_bytes())
        if isinstance(data, dict) and data.get("format_version") == 1 and isinstance(data.get("shards"), dict):
            return data["shards"]
    except (OSError, ValueError):
        pass
    return {}


def _load(path, key, record, load):
    if load is not None:
        if record != _record(path, key):
            raise ValueError("Invalid cache shard")
        return load(path)
    raw = path.read_bytes()
    if (record["identity_key"] != key or len(raw) != record["bytes"]
            or hashlib.sha256(raw).hexdigest() != record["sha256"]):
        raise ValueError("Invalid cache shard")
    if path.suffix == ".json":
        return json.loads(raw)
    import torch

    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def _record(path, key):
    fingerprint = file_fingerprint(path)
    return dict(identity_key=key, format=path.suffix[1:], bytes=fingerprint["bytes"], sha256=fingerprint["sha256"])


def _shard(spec, key, record, encode, save, load):
    if spec.reuse and not spec.rebuild and isinstance(record, dict) and record.get("format") in ("pt", "json"):
        path = spec.cache_dir / f"{key}.{record['format']}"
        try:
            return _load(path, key, record, load), record, True
        except Exception:
            pass  # A decode failure invalidates this shard only.
    value = encode()
    fmt = "pt" if save or callable(getattr(sys.modules.get("torch"), "save", None)) else "json"
    path = spec.cache_dir / f"{key}.{fmt}"
    with _publish(path) as tmp:
        if save:
            save(value, tmp)
        elif fmt == "json":
            tmp.write_bytes(canonical_bytes(value))
        else:
            sys.modules["torch"].save(value, tmp)
    record = _record(path, key)
    try:
        return _load(path, key, record, load), record, False
    except Exception as exc:
        raise ConfigError(f"Cannot load rebuilt cache shard {path}") from exc


def run_two_pass_cache(rows, encode_fn, teardown_fn, spec, *, key_fn=None, save_fn=None, load_fn=None,
                       dynamic_waveform_augmentations=False, stochastic_vae_sampling=False, device="cpu",
                       fail_on_budget_exceeded=False) -> tuple[list[Any], CacheBuildReceipt]:
    start = time.monotonic()
    with ExitStack() as cleanup:
        cleanup.callback(workspace_controls.flush_vram, load_torch=False)
        cleanup.callback(gc.collect)
        cleanup.callback(teardown_fn)
        validate_cache_augmentation_compatibility(
            spec, dynamic_waveform_augmentations=dynamic_waveform_augmentations,
            stochastic_vae_sampling=stochastic_vae_sampling,
        )
        cuda = getattr(sys.modules.get("torch"), "cuda", None)
        measure = str(device).startswith("cuda") and cuda is not None and cuda.is_available()
        if measure:
            cuda.reset_peak_memory_stats(device)
        spec.cache_dir.mkdir(parents=True, exist_ok=True)
        path = spec.cache_dir / "two_pass_manifest.json"
        with _manifest_lock(path):
            records = _records(path)
        written = {}
        hits = misses = 0
        items = []
        try:
            inspect.signature(encode_fn).bind(None, crop_index=0, seed=0)
            seeded = True
        except (ValueError, TypeError):
            seeded = False
        for row in rows:
            row_key = key_fn(row) if key_fn is not None else None
            if key_fn is None and isinstance(row, Mapping):
                extra = _normalize({k: v for k, v in row.items() if k not in ("audio_path", "caption")})
            variants = []
            for index in range(spec.multi_crop_k):
                if key_fn is not None:
                    key = compute_shard_key(None, "", spec, crop_index=index, extra={"row": row_key})
                elif isinstance(row, Mapping):
                    key = compute_shard_key(row.get("audio_path"), row.get("caption", ""), spec,
                                            crop_index=index, extra=extra)
                else:
                    key = compute_shard_key(None, str(row), spec, crop_index=index)
                kwargs = dict(crop_index=index, seed=derive_crop_seed(key, index)) if seeded else {}
                value, record, hit = _shard(spec, key, records.get(key), lambda: encode_fn(row, **kwargs),
                                            save_fn, load_fn)
                records[key] = written[key] = record
                hits += int(hit)
                misses += int(not hit)
                variants.append(value)
            items.append(variants if spec.multi_crop_k > 1 else variants[0])
        with _manifest_lock(path):
            merged = {**_records(path), **written}
            with _publish(path) as tmp:
                tmp.write_bytes(canonical_bytes(dict(format_version=1, shards=merged)))
        peak = cuda.max_memory_allocated(device) / 2**20 if measure else None
    receipt = CacheBuildReceipt(spec.backend_id, spec.cache_dir, len(items), hits, misses,
                                sum(r["bytes"] for r in written.values()), time.monotonic() - start,
                                peak, manifest_path=path).with_pass2_vram(
                                    None, verify_vram_budget_gb=spec.verify_vram_budget_gb)
    if fail_on_budget_exceeded and receipt.budget_exceeded:
        raise ConfigError("Precompute exceeded VRAM budget")
    return items, receipt
