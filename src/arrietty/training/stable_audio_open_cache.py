from __future__ import annotations

from types import MethodType
from typing import Any

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature


class StableAudioOpenCache:
    def __init__(self, rows: list[tuple[Any, dict[str, Any]]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        return self.rows[index]


def build_stable_audio_open_cache(
    config: RunConfig, dataset: Any, wrapper: Any, device: Any,
) -> tuple[Any, int] | None:
    if not precompute_requested(config):
        return None
    import torch

    store = PrecomputeStore(config, "stable_audio_open_encoded")
    pretransform = wrapper.diffusion.pretransform
    conditioner = wrapper.diffusion.conditioner
    if config.trainer.precompute_vae_latents and pretransform is None:
        raise RuntimeError("Stable Audio Open model has no pretransform to cache")
    if pretransform is not None:
        pretransform.to(device).eval()
    conditioner.to(device).eval()
    rows: list[tuple[Any, dict[str, Any]]] = []
    hits = 0
    for index in range(len(dataset)):
        audio, metadata = dataset[index]
        source = _metadata_path(metadata)
        signature = source_signature(source)
        identity = {
            "format": 2,
            "source": {"sha256": signature["sha256"], "bytes": signature["bytes"]},
            "metadata": _identity_metadata(metadata),
            "sample_size": int(audio.shape[-1]),
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
        }

        def build(audio: Any = audio, metadata: dict[str, Any] = metadata) -> dict[str, Any]:
            with torch.no_grad(), _autocast(device, config.stable_audio_open.base_precision):
                encoded = audio.unsqueeze(0).to(device)
                if config.trainer.precompute_vae_latents:
                    encoded = pretransform.encode(encoded)
                conditioning = None
                if config.trainer.precompute_conditioning_embeddings:
                    conditioning = conditioner([metadata], device)
            cached_metadata = _tree_cpu(metadata)
            if conditioning is not None:
                cached_metadata["_arrietty_conditioning"] = _tree_unbatch(_tree_cpu(conditioning))
            return {"audio": encoded.detach().cpu()[0], "metadata": cached_metadata}

        payload, hit = store.get(identity, build)
        hits += int(hit)
        rows.append((payload["audio"], payload["metadata"]))
    if config.trainer.precompute_vae_latents:
        wrapper.pre_encoded = True
    if config.trainer.precompute_conditioning_embeddings:
        _install_cached_conditioner(conditioner)
    _offload_cached_components(config, wrapper)
    return StableAudioOpenCache(rows), hits


def _install_cached_conditioner(conditioner: Any) -> None:
    original = conditioner.forward

    def forward(_self: Any, metadata: list[dict[str, Any]], device: Any) -> Any:
        if metadata and all("_arrietty_conditioning" in item for item in metadata):
            return _tree_collate([item["_arrietty_conditioning"] for item in metadata], device)
        return original(metadata, device)

    conditioner.forward = MethodType(forward, conditioner)


def _offload_cached_components(config: RunConfig, wrapper: Any) -> None:
    if not config.trainer.offload_after_precompute:
        return
    if config.trainer.precompute_vae_latents and wrapper.diffusion.pretransform is not None:
        wrapper.diffusion.pretransform.to("cpu")
    conditioner = wrapper.diffusion.conditioner
    if config.trainer.precompute_conditioning_embeddings and not any(p.requires_grad for p in conditioner.parameters()):
        conditioner.to("cpu")
    torch = __import__("torch")
    if str(config.trainer.device).startswith("cuda"):
        torch.cuda.empty_cache()


def _metadata_path(metadata: dict[str, Any]):
    from pathlib import Path

    raw = metadata.get("path") or metadata.get("audio_path")
    if not raw:
        raise RuntimeError("Stable Audio Open dataset metadata has no source path")
    return Path(str(raw))


def _identity_metadata(metadata: dict[str, Any]) -> dict[str, str]:
    return {
        key: str(value) for key, value in metadata.items()
        if key in {"prompt", "seconds_start", "seconds_total"}
    }


def _autocast(device: Any, precision: str):
    import torch
    from contextlib import nullcontext

    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def _tree_cpu(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _tree_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_tree_cpu(item) for item in value)
    return value


def _tree_unbatch(value: Any) -> Any:
    if hasattr(value, "ndim") and value.ndim > 0 and value.shape[0] == 1:
        return value[0]
    if isinstance(value, dict):
        return {key: _tree_unbatch(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_tree_unbatch(item) for item in value)
    return value


def _tree_collate(values: list[Any], device: Any) -> Any:
    import torch

    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.stack(values).to(device)
    if isinstance(first, dict):
        return {key: _tree_collate([value[key] for value in values], device) for key in first}
    if isinstance(first, (list, tuple)):
        return type(first)(_tree_collate([value[index] for value in values], device) for index in range(len(first)))
    if first is None and all(value is None for value in values):
        return None
    return values
