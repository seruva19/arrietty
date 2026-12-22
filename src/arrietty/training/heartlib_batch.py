from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

import torch

from arrietty.config import RunConfig
from arrietty.training.heartlib_bridge import MUQ_SAMPLE_RATE
from arrietty.training.heartlib_objective import HEARTLIB_MAX_CODE, build_prompt, teacher_forcing_loss, teacher_forcing_predictions
from arrietty.training.heartlib_tokens import load_heartcodec_tokens


class HeartlibExample(Protocol):
    audio_path: Path | None
    token_value: str | None
    tags: str
    lyrics: str


LoadAudio = Callable[..., torch.Tensor]


def heartlib_example_loss(**kwargs) -> torch.Tensor:
    return prepare_heartlib_example(**kwargs)()


def prepare_heartlib_example(
    *,
    row: HeartlibExample,
    payload: dict[str, Any],
    config: RunConfig,
    model: torch.nn.Module,
    tokenizer: Any,
    gen_config: dict[str, Any],
    num_quantizers: int,
    bridge_encoder: Any | None,
    probability: float,
    dtype: torch.dtype | None,
    load_audio: LoadAudio,
    tokens: bool = False,
) -> Callable[[], torch.Tensor]:
    """Draw scheduled inputs once before replaying a candidate with and without adapters."""
    codes = _target_codes(
        row=row,
        payload=payload,
        config=config,
        num_quantizers=num_quantizers,
        bridge_encoder=bridge_encoder,
        load_audio=load_audio,
    )
    if "prompt_hidden" in payload:
        prompt_tokens, prompt_mask = payload["prompt_tokens"], payload["prompt_mask"]
        muq_embed, muq_idx = payload["muq_embed"], int(payload["muq_idx"])
        prompt_hidden = payload["prompt_hidden"]
    else:
        prompt_tokens, prompt_mask, muq_embed, muq_idx = build_prompt(
            tokenizer=tokenizer,
            gen_config=gen_config,
            tags=row.tags,
            lyrics=row.lyrics,
            parallel_number=num_quantizers + 1,
        )
        prompt_hidden = None
    device_codes = codes.to(config.trainer.device)
    input_codes = _scheduled_inputs(
        model=model,
        probability=probability,
        codes=device_codes,
        prompt_tokens=prompt_tokens,
        prompt_mask=prompt_mask,
        muq_embed=muq_embed,
        muq_idx=muq_idx,
        prompt_hidden=prompt_hidden,
    )

    def evaluate():
        with torch.cuda.amp.autocast(
            enabled=dtype is not None and str(config.trainer.device).startswith("cuda"),
            dtype=dtype,
        ):
            return teacher_forcing_loss(
                model, prompt_tokens=prompt_tokens, prompt_mask=prompt_mask,
                muq_embed=muq_embed, muq_idx=muq_idx, codes=device_codes,
                input_codes=input_codes, prompt_hidden=prompt_hidden, **({"tokens": True} if tokens else {}),
            )

    return evaluate


def _target_codes(
    *, row: HeartlibExample, payload: dict[str, Any], config: RunConfig,
    num_quantizers: int, bridge_encoder: Any | None, load_audio: LoadAudio,
) -> torch.Tensor:
    if "codes" in payload:
        return payload["codes"]
    if config.heartlib.token_source == "exact":
        assert row.token_value is not None and config.dataset.manifest_csv is not None
        return load_heartcodec_tokens(
            row.token_value, manifest_dir=config.dataset.manifest_csv.parent, codebooks=num_quantizers,
        )
    assert row.audio_path is not None and bridge_encoder is not None
    waveform = load_audio(
        row.audio_path, sample_rate=MUQ_SAMPLE_RATE, channels=1,
        max_seconds=min(config.dataset.max_duration, config.heartlib.max_audio_length_ms / 1000.0),
    )
    return bridge_encoder.encode(waveform, MUQ_SAMPLE_RATE).clamp_(0, HEARTLIB_MAX_CODE)


def _scheduled_inputs(*, model: torch.nn.Module, probability: float, codes: torch.Tensor, **prompt: Any) -> torch.Tensor | None:
    if probability <= 0:
        return None
    predictions = teacher_forcing_predictions(model, codes=codes, **prompt)
    use_prediction = torch.rand((codes.shape[0], 1), device=predictions.device) < probability
    return torch.where(use_prediction, predictions, codes)
