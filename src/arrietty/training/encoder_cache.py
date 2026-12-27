"""Adapt frozen training stages to the shared cache and report both CUDA peaks."""
from __future__ import annotations

import hashlib
from pathlib import Path

from arrietty.cache_integrity import file_fingerprint
from arrietty.training.two_pass_cache import PrecomputeSpec, run_two_pass_cache, select_crop_variant


def rng_devices(device):
    import torch

    return list(range(torch.cuda.device_count())) if device.type == "cuda" and torch.cuda.is_available() else []


def enabled(config):
    t = config.trainer
    return getattr(t, "precompute_vae_latents", False) or getattr(t, "precompute_conditioning_embeddings", False)


def file_identity(path: str | Path):
    """Fingerprint a resolved source, keeping optional absent paths distinct from files."""
    source = Path(path)
    return file_fingerprint(source) if source.is_file() else str(source)


def identity(value):
    if isinstance(value, Path):
        return file_fingerprint(value)
    if isinstance(value, (tuple, list)):
        return [identity(v) for v in value]
    if isinstance(value, dict):
        return {k: identity(v) for k, v in value.items()}
    if hasattr(value, "detach"):
        import torch

        t = value.detach().cpu().contiguous()
        raw_t = torch.view_as_real(t).contiguous() if t.is_complex() else t
        raw = raw_t.reshape(-1).view(torch.uint8).numpy().tobytes()
        return [str(t.dtype), list(t.shape), hashlib.sha256(raw).hexdigest()]
    return value


def move(value, device):
    if isinstance(value, (tuple, list)):
        return type(value)(move(v, device) for v in value)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    return value.to(device) if hasattr(value, "to") else value


class EncoderCache:
    def __init__(self, config, rows, encode, teardown, log_event, *, device, section,
                 rate=44100, duration=0, dynamic=False, stochastic=False, key=identity):
        import torch
        from arrietty.backend_manifest import BACKEND_MANIFESTS

        t = config.trainer
        revision = ("frozen-features-v1", BACKEND_MANIFESTS[t.backend].provenance, t.model_variant, t.checkpoints_dir,
                    section, config.eval.seed, t.quantization_mode)
        self.spec = PrecomputeSpec(
            Path(t.precompute_cache_dir) / t.backend, t.backend,
            hashlib.sha256(repr(revision).encode()).hexdigest(), t.precision, rate, duration,
            multi_crop_k=t.precompute_multi_crop_k, reuse=t.precompute_reuse, rebuild=t.precompute_rebuild,
            allow_static_cache_with_aug=t.precompute_allow_static_cache_with_aug,
            verify_vram_budget_gb=t.precompute_verify_vram_budget_gb,
        )
        self.device = device
        self.log = log_event
        with torch.no_grad():
            self.items, self.receipt = run_two_pass_cache(
                rows, encode, teardown, self.spec, key_fn=key, device=device,
                dynamic_waveform_augmentations=dynamic, stochastic_vae_sampling=stochastic,
            )
        self._report()
        if self.receipt.pass1_peak_vram_mb is not None:
            torch.cuda.reset_peak_memory_stats(device)

    def cpu_rows(self, epoch=0):
        """Keep full rows on the host for trainers that collate or window before transfer."""
        if self.spec.multi_crop_k == 1:
            return list(self.items)
        return [select_crop_variant(item, epoch=epoch, step=0) for item in self.items]

    def get(self, index, epoch, step=0):
        item = self.items[index]
        if self.spec.multi_crop_k > 1:
            item = select_crop_variant(item, epoch=epoch, step=step)
        return move(item, self.device)

    def _report(self):
        self.log("warning" if self.receipt.budget_exceeded else "info", "precompute",
                 "Frozen encoder cache", self.receipt.as_dict())

    def finish(self):
        import torch

        if self.receipt.pass1_peak_vram_mb is not None:
            self.receipt = self.receipt.with_pass2_vram(
                torch.cuda.max_memory_allocated(self.device) / 2**20,
                verify_vram_budget_gb=self.spec.verify_vram_budget_gb,
            )
            self._report()
