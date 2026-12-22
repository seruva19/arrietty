from __future__ import annotations

from typing import Any

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature


def _encoded_cache_identity(config: RunConfig) -> dict[str, Any]:
    checkpoint = config.trainer.checkpoints_dir / "qa_mdt" / "checkpoint_389999.ckpt"
    model_config = config.trainer.vendor_repo / "audioldm_train" / "config" / "mos_as_token" / "qa_mdt.yaml"
    return {
        "checkpoint": source_signature(checkpoint),
        "model_config": source_signature(model_config),
        "precision": config.trainer.precision,
        "variant": config.trainer.model_variant,
    }


def build_openmusic_cache(config: RunConfig, dataset: Any, model: Any, device: Any) -> list[dict[str, Any]] | None:
    if not precompute_requested(config):
        return None
    import torch
    from torch.utils.data._utils.collate import default_collate

    store = PrecomputeStore(config, "openmusic_encoded")
    model_identity = _encoded_cache_identity(config)
    output: list[dict[str, Any]] = []
    for index, row in enumerate(dataset.rows):
        identity = {
            "format": 3, "model": model_identity,
            "audio": source_signature(row["audio"]), "caption": row["caption"],
            "mos": row["mos"], "duration": dataset.duration,
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
        }

        def build(index: int = index) -> dict[str, Any]:
            batch = _tree_to(default_collate([dataset[index]]), device)
            with torch.no_grad():
                latent, conditioning = model.get_input(batch, model.first_stage_key, unconditional_prob_cfg=0.0)
            payload = _tree_cpu(batch)
            if config.trainer.precompute_vae_latents:
                payload["cached_latent"] = latent.detach().cpu()[0]
            if config.trainer.precompute_conditioning_embeddings:
                payload["cached_conditioning"] = _tree_unbatch(_tree_cpu(conditioning))
            return payload

        cached, _ = store.get(identity, build)
        output.append(cached)
    return output


def resolve_openmusic_batch(config: RunConfig, model: Any, batch: dict[str, Any], device: Any) -> tuple[Any, Any]:
    latent = batch.pop("cached_latent", None)
    conditioning = batch.pop("cached_conditioning", None)
    batch = _tree_to(batch, device)
    if latent is None or conditioning is None:
        computed_latent, computed_conditioning = model.get_input(
            batch, model.first_stage_key,
            return_first_stage_encode=latent is None, unconditional_prob_cfg=0.0,
        )
        latent = computed_latent if latent is None else latent
        conditioning = computed_conditioning if conditioning is None else conditioning
    return _tree_to(latent, device), _tree_to(conditioning, device)


def offload_openmusic_encoders(config: RunConfig, model: Any) -> None:
    if not config.trainer.offload_after_precompute:
        return
    if config.trainer.precompute_vae_latents:
        model.first_stage_model.to("cpu")
    if config.trainer.precompute_conditioning_embeddings:
        model.cond_stage_models.to("cpu")
    torch = __import__("torch")
    if str(config.trainer.device).startswith("cuda"):
        torch.cuda.empty_cache()


def _tree_to(value: Any, device: Any) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _tree_to(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_tree_to(item, device) for item in value)
    return value


def _tree_cpu(value: Any) -> Any:
    return _tree_to(value, "cpu")


def _tree_unbatch(value: Any) -> Any:
    if hasattr(value, "shape") and value.ndim > 0 and value.shape[0] == 1:
        return value[0]
    if isinstance(value, dict):
        return {key: _tree_unbatch(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_tree_unbatch(item) for item in value)
    return value
