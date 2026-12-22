from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from arrietty.config import RunConfig
from arrietty.assets.fluxmusic import AUDIOLDM2_REVISION, CLAP_REVISION, T5_REVISION
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature


def build_fluxmusic_cache(
    config: RunConfig,
    dataset: Any,
    encode_latent: Callable[[Any], Any],
    encode_prompt: Callable[[str], tuple[Any, Any]],
) -> list[dict[str, Any]] | None:
    if not precompute_requested(config):
        return None
    store = PrecomputeStore(config, "fluxmusic_encoded")
    assets = _cache_asset_identity(config)
    output: list[dict[str, Any]] = []
    for index, (audio, caption) in enumerate(dataset.rows):
        identity = {
            "format": 2,
            "precision": config.trainer.precision,
            "audio": source_signature(audio), "caption": caption,
            "duration": config.fluxmusic.duration_seconds,
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
            "assets": assets,
        }

        def build(index: int = index, caption: str = caption) -> dict[str, Any]:
            item = dataset[index]
            payload: dict[str, Any] = {"caption": caption}
            if config.trainer.precompute_vae_latents:
                payload["latents"] = encode_latent(item["fbank"]).detach().cpu()[0]
            else:
                payload["fbank"] = item["fbank"].cpu()
            if config.trainer.precompute_conditioning_embeddings:
                text, pooled = encode_prompt(caption)
                payload.update(text=text.detach().cpu()[0], pooled=pooled.detach().cpu()[0])
            return payload

        cached, _ = store.get(identity, build)
        output.append(cached)
    return output


def _cache_asset_identity(config: RunConfig) -> dict[str, Any]:
    root = config.trainer.checkpoints_dir
    identity: dict[str, Any] = {}
    if config.trainer.precompute_vae_latents:
        vae = root / "audioldm2" / "vae"
        identity["vae"] = {
            "revision": AUDIOLDM2_REVISION,
            "config": source_signature(vae / "config.json"),
            "weights": _file_stamp(_preferred_weight(vae, "diffusion_pytorch_model")),
        }
    if config.trainer.precompute_conditioning_embeddings:
        t5, clap = root / "t5-v1_1-xxl", root / "clap"
        identity["t5"] = {
            "revision": T5_REVISION,
            "config": source_signature(t5 / "config.json"),
            "weights": _file_stamp(t5 / "pytorch_model.bin"),
            "tokenizer": source_signature(t5 / "spiece.model"),
        }
        identity["clap"] = {
            "revision": CLAP_REVISION,
            "config": source_signature(clap / "config.json"),
            "weights": _file_stamp(clap / "pytorch_model.bin"),
            "tokenizer": source_signature(clap / "tokenizer.json"),
        }
    return identity


def _preferred_weight(root: Path, stem: str) -> Path:
    safetensors = root / f"{stem}.safetensors"
    return safetensors if safetensors.exists() else root / f"{stem}.bin"


def _file_stamp(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {"path": str(resolved), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def offload_fluxmusic_encoders(config: RunConfig, vae: Any, t5: Any, clap: Any) -> None:
    if not config.trainer.offload_after_precompute:
        return
    if config.trainer.precompute_vae_latents:
        vae.to("cpu")
    if config.trainer.precompute_conditioning_embeddings:
        t5[1].to("cpu"); clap[1].to("cpu")
    import gc
    import torch
    gc.collect()
    if str(config.trainer.device).startswith("cuda"):
        torch.cuda.empty_cache()
