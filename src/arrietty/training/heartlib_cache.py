from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch

from arrietty.config import RunConfig
from arrietty.training.heartlib_objective import build_prompt, build_prompt_hidden
from arrietty.training.heartlib_tokens import load_heartcodec_tokens
from arrietty.training.precompute_store import PrecomputeStore, source_signature


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]


def _normalise_encoder_codes(codes: torch.Tensor, max_code: int) -> torch.Tensor:
    """Copy inference output into a regular tensor before bounding token IDs."""
    return codes.clone().clamp(0, max_code)


def _token_identity(value: str, manifest_dir: Path) -> dict[str, Any]:
    if value.lstrip().startswith("["):
        return {"inline": value}
    path = Path(value)
    if not path.is_absolute():
        path = (manifest_dir / path).resolve()
    try:
        return source_signature(path) if path.is_file() else {"inline": value}
    except OSError:
        return {"inline": value}


def materialize_heartlib_cache(
    config: RunConfig,
    rows: list[Any],
    *,
    model: Any,
    tokenizer: Any,
    gen_config: dict[str, Any],
    num_quantizers: int,
    bridge_encoder: Any | None,
    load_audio: Callable[..., torch.Tensor],
    sample_rate: int,
    max_code: int,
    encoder_identity: dict[str, Any] | None,
    log_event: LogFn,
) -> dict[str, dict[str, Any]]:
    store = PrecomputeStore(config, "heartlib")
    if not store.enabled:
        return {}
    manifest_dir = config.dataset.manifest_csv.parent if config.dataset.manifest_csv else Path.cwd()
    cached: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        source = (
            _token_identity(row.token_value, manifest_dir)
            if row.token_value is not None
            else source_signature(row.audio_path)
        )
        identity = {
            "source": source, "token_source": config.heartlib.token_source,
            "tags": row.tags, "lyrics": row.lyrics, "codebooks": num_quantizers,
            "max_duration": config.dataset.max_duration,
            "vae_latents": config.trainer.precompute_vae_latents,
            "conditioning_embeddings": config.trainer.precompute_conditioning_embeddings,
            "encoder_identity": encoder_identity,
        }

        def build() -> dict[str, Any]:
            payload: dict[str, Any] = {}
            if config.trainer.precompute_vae_latents:
                if row.token_value is not None:
                    codes = load_heartcodec_tokens(row.token_value, manifest_dir=manifest_dir, codebooks=num_quantizers)
                else:
                    if bridge_encoder is None or row.audio_path is None:
                        raise RuntimeError("HeartMuLa audio-token cache requires an initialized encoder and audio")
                    waveform = load_audio(
                        row.audio_path, sample_rate=sample_rate, channels=1,
                        max_seconds=min(config.dataset.max_duration, config.heartlib.max_audio_length_ms / 1000.0),
                    )
                    codes = _normalise_encoder_codes(bridge_encoder.encode(waveform, sample_rate), max_code)
                payload["codes"] = codes.cpu()
            if config.trainer.precompute_conditioning_embeddings:
                prompt = build_prompt(
                    tokenizer=tokenizer, gen_config=gen_config, tags=row.tags, lyrics=row.lyrics,
                    parallel_number=num_quantizers + 1,
                )
                tokens, mask, muq_embed, muq_idx = prompt
                payload.update(
                    prompt_tokens=tokens, prompt_mask=mask, muq_embed=muq_embed, muq_idx=muq_idx,
                    prompt_hidden=build_prompt_hidden(model, tokens, mask, muq_embed, muq_idx).cpu(),
                )
            return payload

        payload, reused = store.get(identity, build)
        cached[row.example_id] = payload
        log_event(
            "info", "cache", f"{'Reused' if reused else 'Built'} HeartMuLa cache {index}/{len(rows)}.",
            {"completed": index, "total": len(rows), "reused": reused},
        )
    return cached
