from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.nn.functional as F

from arrietty.config import RunConfig
from arrietty.training.songbloom_tensors import pad_sketch

if TYPE_CHECKING:
    from arrietty.training.songbloom_support import SongBloomAudioDataset


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]


def _cpu_conditions(conditions: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {key: (value.detach().cpu(), mask.detach().cpu()) for key, (value, mask) in conditions.items()}


def _tensor_digest(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _cache_key(item: dict[str, Any], config: RunConfig) -> str:
    payload = {
        "backend": "songbloom",
        "variant": config.trainer.model_variant,
        "example_id": item["example_id"],
        "samples": int(item["waveform"].shape[-1]),
        "prompt_samples": int(item["prompt"].shape[-1]),
        "waveform_sha256": _tensor_digest(item["waveform"]),
        "prompt_sha256": _tensor_digest(item["prompt"]),
        "lyrics": item["lyrics"],
        "max_duration": config.dataset.max_duration,
        "sketch_seed": config.songbloom.sketch_seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def materialize_songbloom_cache(
    dataset: SongBloomAudioDataset,
    *,
    model: Any,
    config: RunConfig,
    sample_rate: int,
    device: torch.device,
    block_size: int,
    num_pitch: int,
    lyric_processor_key: str | None,
    log_event: LogFn,
) -> dict[str, Path]:
    from arrietty.training.songbloom_support import build_condition_tensors, build_latent_hash_sketch

    cache_dir = config.trainer.precompute_cache_dir / "songbloom" / config.trainer.model_variant
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    built = 0
    reused = 0
    for index in range(len(dataset)):
        item = dataset[index]
        path = cache_dir / f"{_cache_key(item, config)}.pt"
        paths[str(item["example_id"])] = path
        if path.is_file() and config.trainer.precompute_reuse and not config.trainer.precompute_rebuild:
            reused += 1
            continue
        waveform = item["waveform"].unsqueeze(0).to(device=device)
        with torch.no_grad():
            latent = model.vae.encode(waveform.float())[0]
        latent_length = int(latent.shape[-1] // block_size * block_size)
        if latent_length <= 0:
            continue
        latent = latent[:, :latent_length].contiguous()
        sketch = build_latent_hash_sketch(
            latent.unsqueeze(0),
            vocab_size=num_pitch,
            seed=config.songbloom.sketch_seed,
            lengths=torch.tensor([latent_length], device=device),
        )[0]
        payload: dict[str, Any] = {
            "example_id": item["example_id"],
            "latent": latent.detach().cpu(),
            "latent_length": latent_length,
            "sketch": sketch.detach().cpu(),
            "lyrics": item["lyrics"],
            "prompt": item["prompt"].detach().cpu(),
        }
        if config.trainer.precompute_conditioning_embeddings:
            conditions = build_condition_tensors(
                model,
                prompts=[item["prompt"].to(device=device)],
                lyrics=[item["lyrics"]],
                lyric_processor_key=lyric_processor_key,
                sample_rate=sample_rate,
                device=device,
            )
            payload["conditions"] = _cpu_conditions(conditions)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        built += 1
    log_event(
        "info",
        "precompute",
        f"SongBloom precompute cache ready: {built} built, {reused} reused.",
        {"cache_dir": str(cache_dir), "built": built, "reused": reused},
    )
    return paths


def load_cached_songbloom_batch(
    example_ids: list[str],
    paths: dict[str, Path],
    *,
    device: torch.device,
    eos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]] | None]:
    items = [torch.load(paths[example_id], map_location="cpu", weights_only=True) for example_id in example_ids]
    lengths = torch.tensor([item["latent_length"] for item in items], device=device, dtype=torch.long)
    max_length = int(lengths.max().item())
    channels = int(items[0]["latent"].shape[0])
    latents = torch.zeros((len(items), channels, max_length), device=device, dtype=items[0]["latent"].dtype)
    for index, item in enumerate(items):
        value = item["latent"].to(device=device)
        latents[index, :, : value.shape[-1]] = value
    sketches = pad_sketch([item["sketch"].to(device=device) for item in items], eos_token_id=eos_token_id)
    conditions = _merge_conditions([item.get("conditions") for item in items], device=device)
    return latents, lengths, sketches, conditions


def _merge_conditions(
    items: list[dict[str, tuple[torch.Tensor, torch.Tensor]] | None],
    *,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]] | None:
    if not items or any(item is None for item in items):
        return None
    result: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    first = items[0]
    assert first is not None
    for key in first:
        values = [item[key][0] for item in items if item is not None]
        masks = [item[key][1] for item in items if item is not None]
        max_tokens = max(int(value.shape[1]) for value in values)
        padded_values = [F.pad(value, (0, 0, 0, max_tokens - value.shape[1])) for value in values]
        padded_masks = [F.pad(mask, (0, max_tokens - mask.shape[1])) for mask in masks]
        result[key] = (
            torch.cat(padded_values, dim=0).to(device=device),
            torch.cat(padded_masks, dim=0).to(device=device),
        )
    return result
