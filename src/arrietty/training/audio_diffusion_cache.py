from __future__ import annotations

from typing import Any

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested


def build_diffusers_batches(config: RunConfig, pipe: Any, dataset: Any, device: Any) -> list[dict[str, Any]] | None:
    if not precompute_requested(config):
        return None
    import torch

    loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=False)
    store = PrecomputeStore(config, f"{config.trainer.backend}_encoded")
    output: list[dict[str, Any]] = []
    for index, batch in enumerate(loader):
        captions = list(batch["caption"])
        fbank = batch["fbank"]
        identity = {
            "batch": index, "captions": captions, "shape": list(fbank.shape),
            "sum": float(fbank.sum()), "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
        }

        def build(batch=batch, captions=captions) -> dict[str, Any]:
            payload: dict[str, Any] = {}
            if config.trainer.precompute_vae_latents:
                values = batch["fbank"].unsqueeze(1).to(device=device, dtype=pipe.vae.dtype)
                with torch.no_grad():
                    latents = pipe.vae.encode(values).latent_dist.sample() * pipe.vae.config.scaling_factor
                payload["latents"] = latents.cpu()
            else:
                payload["fbank"] = batch["fbank"].cpu()
            if config.trainer.precompute_conditioning_embeddings:
                with torch.no_grad():
                    payload.update(_encode_prompts(config, pipe, captions, device))
            else:
                payload["caption"] = captions
            return payload

        cached, _ = store.get(identity, build)
        output.append(cached)
    return output


def resolve_diffusers_batch(config: RunConfig, pipe: Any, batch: dict[str, Any], device: Any) -> tuple[Any, ...]:
    import torch

    if "latents" in batch:
        latents = batch["latents"].to(device=device, dtype=pipe.vae.dtype)
    else:
        values = batch["fbank"].unsqueeze(1).to(device=device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            latents = pipe.vae.encode(values).latent_dist.sample() * pipe.vae.config.scaling_factor
    encoded = batch if "prompt" in batch else _encode_prompts(config, pipe, list(batch["caption"]), device)
    return latents, encoded["prompt"].to(device), _to_device(encoded.get("mask"), device), _to_device(encoded.get("generated"), device)


def offload_precomputed_components(config: RunConfig, pipe: Any) -> None:
    if not config.trainer.offload_after_precompute:
        return
    if config.trainer.precompute_vae_latents:
        pipe.vae.to("cpu")
    if config.trainer.precompute_conditioning_embeddings:
        pipe.text_encoder.to("cpu")
        second = getattr(pipe, "text_encoder_2", None)
        language = getattr(pipe, "language_model", None)
        if second is not None: second.to("cpu")
        if language is not None: language.to("cpu")
    import torch
    if str(config.trainer.device).startswith("cuda"):
        torch.cuda.empty_cache()


def _encode_prompts(config: RunConfig, pipe: Any, captions: list[str], device: Any) -> dict[str, Any]:
    if config.trainer.backend == "audioldm2":
        prompt, mask, generated = pipe.encode_prompt(captions, device, 1, False)
        return {"prompt": prompt.cpu(), "mask": mask.cpu(), "generated": generated.cpu()}
    return {"prompt": pipe._encode_prompt(captions, device, 1, False).cpu()}


def _to_device(value: Any, device: Any) -> Any:
    return value.to(device) if value is not None else None
