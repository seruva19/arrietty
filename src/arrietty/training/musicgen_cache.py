from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import torch

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, source_signature


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
LoadAudioFn = Callable[..., torch.Tensor]
AudioLabelsFn = Callable[[Any, torch.Tensor], torch.Tensor]


@torch.no_grad()
def _text_hidden(model: Any, processor: Any, caption: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    text = processor(text=[caption], padding=True, return_tensors="pt")
    text = {key: value.to(device) for key, value in text.items()}
    hidden = model.text_encoder(
        input_ids=text["input_ids"], attention_mask=text.get("attention_mask"), return_dict=True,
    )[0]
    mask = text.get("attention_mask", torch.ones(hidden.shape[:2], device=device, dtype=torch.long))
    return hidden, mask


@torch.no_grad()
def _melody_hidden(
    model: Any,
    processor: Any,
    caption: str,
    waveform: torch.Tensor,
    sample_rate: int,
    device: torch.device,
) -> torch.Tensor:
    hidden, mask = _text_hidden(model, processor, caption, device)
    if model.text_encoder.config.hidden_size != model.decoder.config.hidden_size:
        hidden = model.enc_to_dec_proj(hidden)
    hidden = hidden * mask[..., None]
    features = processor(
        audio=waveform.squeeze(0).cpu().numpy(), sampling_rate=sample_rate, return_tensors="pt",
    )["input_features"].to(device=device, dtype=hidden.dtype)
    if model.config.num_chroma != model.decoder.config.hidden_size:
        features = model.audio_enc_to_dec_proj(features)
    if features.shape[1] < model.config.chroma_length:
        features = features.repeat(1, math.ceil(model.config.chroma_length / features.shape[1]), 1)
    features = features[:, : model.config.chroma_length]
    return torch.cat([features, hidden], dim=1)


def materialize_musicgen_cache(
    config: RunConfig,
    rows: list[dict[str, str]],
    *,
    model: Any,
    processor: Any,
    melody: bool,
    load_audio: LoadAudioFn,
    audio_labels: AudioLabelsFn,
    log_event: LogFn,
) -> dict[str, dict[str, Any]]:
    store = PrecomputeStore(config, "musicgen")
    if not store.enabled:
        return {}
    device = next(model.parameters()).device
    sample_rate = int(model.audio_encoder.config.sampling_rate)
    channels = int(model.decoder.config.audio_channels)
    cached: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        audio_path = Path(row["audio_path"])
        melody_path = Path(row.get(config.musicgen.melody_audio_column) or audio_path)
        identity = {
            "audio": source_signature(audio_path),
            "caption": row[config.musicgen.caption_column],
            "melody_audio": source_signature(melody_path) if melody else None,
            "sample_rate": sample_rate,
            "channels": channels,
            "max_duration": config.dataset.max_duration,
            "vae_latents": config.trainer.precompute_vae_latents,
            "conditioning_embeddings": config.trainer.precompute_conditioning_embeddings,
        }

        def build() -> dict[str, Any]:
            payload: dict[str, Any] = {}
            if config.trainer.precompute_vae_latents:
                target = load_audio(
                    audio_path, sample_rate=sample_rate, channels=channels, seconds=config.dataset.max_duration,
                ).unsqueeze(0).to(device)
                payload["labels"] = audio_labels(model, target).cpu()
            if config.trainer.precompute_conditioning_embeddings:
                caption = row[config.musicgen.caption_column]
                if melody:
                    waveform = load_audio(
                        melody_path, sample_rate=sample_rate, channels=1, seconds=config.dataset.max_duration,
                    )
                    payload["encoder_hidden_states"] = _melody_hidden(
                        model, processor, caption, waveform, sample_rate, device,
                    ).cpu()
                else:
                    hidden, mask = _text_hidden(model, processor, caption, device)
                    payload["encoder_hidden_states"] = hidden.cpu()
                    payload["attention_mask"] = mask.cpu()
            return payload

        payload, reused = store.get(identity, build)
        cached[row.get("review_id", row["audio_path"])] = payload
        log_event(
            "info", "cache", f"{'Reused' if reused else 'Built'} MusicGen cache {index}/{len(rows)}.",
            {"completed": index, "total": len(rows), "reused": reused},
        )
    return cached


def pad_cached(payloads: list[dict[str, Any]], key: str) -> torch.Tensor:
    tensors = [payload[key].squeeze(0) for payload in payloads]
    return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
