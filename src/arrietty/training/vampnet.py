"""VampNet masked-token LoRA training and audio-token resampling.

Cross-entropy is restricted to masked codec positions. Mask ratios use a Sobol draw
and the upstream cosine schedule; conditioning codebooks remain visible to the
coarse-to-fine stage.
"""

from __future__ import annotations

import json
import math
import random
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.vampnet_data import (
    HOP_LENGTH,
    SAMPLE_RATE,
    VampNetManifestDataset,
    clip_samples,
    collate_vampnet,
    load_clip,
)
from arrietty.training.vampnet_loader import (
    decode_audio,
    encode_codes,
    upstream_context,
)
from arrietty.training.vampnet_weights import (
    freeze_upstream_loralib_parameters,
    load_vampnet_checkpoint,
    validate_peft_adapter_state,
)
from arrietty.assets.vampnet import variant_dir, verify_vampnet_assets

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]

# Upstream's `IGNORE_INDEX`, which is also PyTorch's default.
IGNORE_INDEX = -100
STAGE_FILES = {"coarse": "coarse.pth", "coarse2fine": "c2f.pth"}


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    try:
        verify_vampnet_assets(config.trainer.checkpoints_dir, config.trainer.model_variant)
    except RuntimeError as exc:
        raise ConfigError(f"VampNet checkpoint is invalid: {path}: {exc}") from exc
    return path


def _stage_path(base: Path, stage: str) -> Path:
    name = STAGE_FILES.get(stage)
    if name is None:
        raise ConfigError(f"VampNet has no checkpoint for stage {stage!r}")
    path = base / name
    if not path.is_file():
        raise ConfigError(f"VampNet {stage} checkpoint is missing: {path}")
    return path


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No VampNet PEFT adapter found under {path}")
    return candidates[-1].parent


def _both_adapter_stage(adapter: Path) -> str:
    metadata_path = adapter / "arrietty_adapter.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(
            "VampNet stage='both' requires adapter metadata naming its trained stage; "
            "select a single stage or use an Arrietty adapter with metadata"
        ) from exc
    if not isinstance(metadata, dict) or metadata.get("backend") != "vampnet" or metadata.get("stage") not in ("coarse", "coarse2fine"):
        raise ConfigError(
            "VampNet stage='both' requires adapter metadata naming its trained stage as coarse or coarse2fine"
        )
    return str(metadata["stage"])


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    section = config.vampnet
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "vampnet",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "stage": section.stage,
                "modality": "audio, masked-token resampling",
                "objective": "cross-entropy over masked codec tokens only",
                "audio": {
                    "sample_rate": SAMPLE_RATE, "hop_length": HOP_LENGTH,
                    "clip_seconds": round(clip_samples(section.clip_seconds) / SAMPLE_RATE, 4),
                },
                "terms": (
                    "The base weights are CC BY-SA 4.0, so share-alike carries over to "
                    "this adapter."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _encode(codec: Any, waveform: Any, codebooks: int) -> Any:
    """Audio -> discrete codes, truncated to the stage's codebook count."""
    import torch

    with torch.no_grad():
        codes = encode_codes(codec, waveform)
    return codes[:, :codebooks, :]


def _masked_loss(model: Any, mask_module: Any, codec: Any, codes: Any, ratio: Any) -> Any:
    """Compute cross-entropy over masked, non-conditioning codec positions."""
    import torch

    mask = mask_module.random(codes, ratio)
    # The conditioning codebooks are never masked: the fine stage refines what the
    # coarse stage wrote, so it has to be able to see it.
    mask = mask_module.codebook_unmask(mask, model.n_conditioning_codebooks)
    masked_codes, mask = mask_module.apply_mask(codes, mask, model.mask_token)

    latent = model.embedding.from_codes(masked_codes, codec)
    logits = model(latent)

    from vampnet.util import codebook_flatten

    target = codebook_flatten(codes[:, model.n_conditioning_codebooks :, :])
    flat_mask = codebook_flatten(mask[:, model.n_conditioning_codebooks :, :])
    # Only the masked positions carry a target. Everything else is IGNORE_INDEX.
    supervised = target.masked_fill(~flat_mask.bool(), IGNORE_INDEX)
    loss = torch.nn.functional.cross_entropy(logits, supervised, ignore_index=IGNORE_INDEX)
    return loss, int(flat_mask.sum())


def train_vampnet_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch

    section = config.vampnet
    if section.stage == "both":
        raise ConfigError(
            "vampnet.stage='both' is for generation; train one stage at a time so the "
            "adapter records which of the two it belongs to"
        )
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    base = _base_dir(config)
    with upstream_context(config) as upstream:
        codec = upstream.load_codec(base / "codec.pth").to(device)
        codec.requires_grad_(False)
        model = load_vampnet_checkpoint(_stage_path(base, section.stage), upstream.VampNet)
        wrapped = get_peft_model(
            model,
            LoraConfig(
                r=config.lora.rank,
                lora_alpha=config.lora.alpha,
                lora_dropout=config.lora.dropout,
                target_modules=list(config.lora.target_modules),
                bias="none",
            ),
        ).to(device)
        freeze_upstream_loralib_parameters(wrapped)
        inner = wrapped.get_base_model()
        trainable = [parameter for parameter in wrapped.parameters() if parameter.requires_grad]
        if not trainable:
            raise ConfigError(
                "VampNet LoRA matched nothing. Its attention projections are named "
                "w_qs / w_ks / w_vs, and the feed-forward one is fc - not q_proj and "
                "friends."
            )
        dataset = VampNetManifestDataset(config, seed=config.eval.seed)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=collate_vampnet,
        )
        with optimize_loaded_model(inner, config, device=device, log_event=log_event,
                                   blocks=inner.transformer.layers):
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
            accumulation = max(1, config.trainer.gradient_accumulation)
            total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
            # Upstream draws the masking ratio from a Sobol sequence rather than uniformly,
            # so the batch covers the range evenly instead of clustering.
            sobol = torch.quasirandom.SobolEngine(1, scramble=True, seed=config.eval.seed)
            log_event(
                "info", "launch", "Launching arrietty-native VampNet.",
                {
                    "clips": len(dataset), "stage": section.stage,
                    "codebooks": int(inner.n_codebooks),
                    "conditioning_codebooks": int(inner.n_conditioning_codebooks),
                    "clip_seconds": round(dataset.length / SAMPLE_RATE, 3),
                    "trainable_parameters": sum(p.numel() for p in trainable),
                },
            )

            step = 0
            wrapped.train()
            for epoch in range(config.trainer.epochs):
                optimizer.zero_grad(set_to_none=True)
                for position, clips in enumerate(loader):
                    clips = clips.to(device, dtype=torch.float32)
                    codes = _encode(codec, clips, int(inner.n_codebooks))
                    ratio = sobol.draw(clips.shape[0])[:, 0].to(device)
                    loss, masked = _masked_loss(inner, upstream.mask, codec, codes, ratio)
                    total = int(codes[:, int(inner.n_conditioning_codebooks) :, :].numel())
                    (loss / accumulation).backward()

                    if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        update_metrics(
                            step, total_steps,
                            {"loss": float(loss.detach()), "epoch": epoch + 1.0,
                             "masked_tokens": float(masked),
                             # The Sobol draw and realized masked fraction are separate:
                             # `mask.random` applies the cosine schedule before sampling.
                             "mask_schedule_draw": float(ratio.mean()),
                             "masked_fraction": float(masked) / max(1, total)},
                        )

            adapter = run_dir / "final_adapter"
            validate_peft_adapter_state(wrapped)
            wrapped.save_pretrained(str(adapter))
            _adapter_metadata(adapter, base, config)
    log_event(
        "info", "complete", "VampNet LoRA training completed.",
        {"adapter": str(adapter), "base": str(base), "stage": section.stage},
    )


def build_mask(mask_module: Any, model: Any, codes: Any, section: Any) -> Any:
    """The mask is the control surface, so it is assembled explicitly.

    Order matters. The periodic grid is laid down first, then the prefix and suffix are
    pinned, then dropout loosens the grid, and only then are the upper codebooks
    unmasked - doing that last means `upper_codebook_mask` always wins, which is what
    makes it predictable from the node.
    """
    mask = (
        mask_module.periodic_mask(codes, section.periodic_prompt, random_roll=True)
        if section.periodic_prompt > 0
        else mask_module.full_mask(codes)
    )
    frames = codes.shape[-1]
    prefix = min(frames, int(section.prefix_seconds * SAMPLE_RATE) // HOP_LENGTH)
    suffix = min(frames - prefix, int(section.suffix_seconds * SAMPLE_RATE) // HOP_LENGTH)
    if prefix or suffix:
        mask = mask_module.mask_and(
            mask, mask_module.inpaint(codes, n_prefix=prefix, n_suffix=suffix)
        )
    if section.mask_dropout > 0:
        mask = mask_module.dropout(mask, section.mask_dropout)
    mask = mask_module.codebook_unmask(mask, section.upper_codebook_mask)
    return mask.long()


def _sample_both_chunk(model: Any, codec: Any, codes: Any, mask: Any, section: Any, *, time_steps: int, seed: int) -> Any:
    import torch

    if not bool(mask.bool().any()):
        return codes
    generated = model.generate(
        codec=codec, time_steps=time_steps, start_tokens=codes, mask=mask,
        _sampling_steps=section.sampling_steps, temperature=section.temperature,
        typical_filtering=section.typical_filtering, typical_mass=section.typical_mass,
        top_p=section.top_p or None, return_signal=False, seed=seed,
    )
    if generated.shape != codes.shape:
        raise ConfigError("VampNet stage returned a different token shape than its input")
    return torch.where(mask.bool(), generated, codes)


def _generate_both_tokens(coarse: Any, fine: Any, codec: Any, codes: Any, mask: Any, section: Any, *, seed: int) -> tuple[Any, Any]:
    """Apply the upstream coarse and coarse-to-fine window and conditioning contracts."""
    import torch
    import torch.nn.functional as F

    coarse_books = int(coarse.n_codebooks)
    fine_books = int(fine.n_codebooks)
    conditioning = int(fine.n_conditioning_codebooks)
    if codes.ndim != 3 or codes.shape != mask.shape or codes.shape[1] != fine_books:
        raise ConfigError("VampNet both-stage codec tokens and mask must match the fine-stage codebooks")
    if coarse_books != conditioning or not 0 < conditioning < fine_books:
        raise ConfigError("VampNet both-stage coarse and conditioning codebooks do not match")
    frames = codes.shape[-1]
    if frames < 1:
        raise ConfigError("VampNet both-stage source contains no codec frames")

    effective_mask = mask.clone()
    coarse_chunk_frames = math.ceil(10 * SAMPLE_RATE / HOP_LENGTH)
    coarse_chunks = []
    for start in range(0, frames, coarse_chunk_frames):
        end = min(start + coarse_chunk_frames, frames)
        chunk = codes[:, :coarse_books, start:end]
        chunk_mask = mask[:, :coarse_books, start:end].clone()
        # Match upstream: when any input is fixed, pin chunk edges for continuity.
        if bool((chunk_mask == 0).any()):
            chunk_mask[:, :, 0] = 0
            chunk_mask[:, :, -1] = 0
        effective_mask[:, :coarse_books, start:end] = chunk_mask
        coarse_chunks.append(_sample_both_chunk(coarse, codec, chunk, chunk_mask, section,
                                                time_steps=coarse_chunk_frames, seed=seed))

    fine_codes = codes.clone()
    fine_codes[:, :conditioning, :] = torch.cat(coarse_chunks, dim=-1)
    fine_mask = mask.clone()
    fine_mask[:, :conditioning, :] = 0
    fine_chunk_frames = math.ceil(3 * SAMPLE_RATE / HOP_LENGTH)
    fine_chunks = []
    for start in range(0, frames, fine_chunk_frames):
        end = min(start + fine_chunk_frames, frames)
        chunk = fine_codes[:, :, start:end]
        chunk_mask = fine_mask[:, :, start:end]
        if bool(chunk_mask.bool().any()):
            padding = fine_chunk_frames - (end - start)
            if padding:
                chunk = F.pad(chunk, (0, padding))
                chunk_mask = F.pad(chunk_mask, (0, padding), value=1)
                chunk_mask[:, :conditioning, :] = 0
            chunk = _sample_both_chunk(fine, codec, chunk, chunk_mask, section,
                                       time_steps=fine_chunk_frames, seed=seed)
        fine_chunks.append(chunk[:, :, :end - start])
    return torch.cat(fine_chunks, dim=-1), effective_mask


def generate_vampnet(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Vamp a recording: keep part of its tokens, resample the rest."""
    import soundfile as sf
    import torch

    section = config.vampnet
    if section.variation_source is None:
        dataset = VampNetManifestDataset(config, seed=config.eval.seed)
        source_path = dataset.audio_path(0)
        source_length = dataset.length
    else:
        source_path = section.variation_source
        source_length = clip_samples(section.clip_seconds)
    if not source_path.is_file():
        raise ConfigError(f"VampNet generation source audio file is missing: {source_path}")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    adapter = _adapter_dir(config.eval.adapter_path) if config.eval.adapter_path and section.stage == "both" else None
    adapter_stage = _both_adapter_stage(adapter) if adapter is not None else None
    base = _base_dir(config)
    stage = section.stage
    from peft import PeftModel

    with upstream_context(config) as upstream, ExitStack() as sessions:
        codec = upstream.load_codec(base / "codec.pth").to(device)
        if stage == "both":
            models = {}
            for name in ("coarse", "coarse2fine"):
                model = load_vampnet_checkpoint(_stage_path(base, name), upstream.VampNet)
                if name == adapter_stage:
                    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
                models[name] = model.to(device).eval()
                if getattr(config.trainer, "quantization_mode", "none") != "none":
                    models[name].requires_grad_(False)
                sessions.enter_context(optimize_loaded_model(
                    models[name], config, device=device, log_event=log_event, mode="infer",
                    blocks=models[name].transformer.layers,
                ))
            coarse, fine = models["coarse"], models["coarse2fine"]
            waveform = load_clip(source_path, length=source_length, offset=0).unsqueeze(0).to(device)
            with torch.no_grad():
                codes = encode_codes(codec, waveform)
                if codes.ndim != 3 or codes.shape[1] < int(fine.n_codebooks):
                    raise ConfigError("VampNet codec returned fewer codebooks than the fine stage requires")
                codes = codes[:, :int(fine.n_codebooks), :]
                mask = build_mask(upstream.mask, coarse, codes, section)
                generated, mask = _generate_both_tokens(coarse, fine, codec, codes, mask, section, seed=config.eval.seed)
                audio = decode_audio(codec, fine, generated)
        else:
            model = load_vampnet_checkpoint(_stage_path(base, stage), upstream.VampNet)
            if config.eval.adapter_path is not None:
                model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
            inner = model.to(device).eval()
            if getattr(config.trainer, "quantization_mode", "none") != "none":
                inner.requires_grad_(False)
            sessions.enter_context(optimize_loaded_model(
                inner, config, device=device, log_event=log_event, mode="infer",
                blocks=inner.transformer.layers,
            ))
            waveform = load_clip(source_path, length=source_length, offset=0).unsqueeze(0).to(device)
            codes = _encode(codec, waveform, int(inner.n_codebooks))
            mask = build_mask(upstream.mask, inner, codes, section)
            if stage == "coarse2fine":
                mask = upstream.mask.codebook_unmask(mask, inner.n_conditioning_codebooks)
            with torch.no_grad():
                generated = inner.generate(
                    codec=codec,
                    time_steps=codes.shape[-1],
                    start_tokens=codes,
                    mask=mask,
                    _sampling_steps=section.sampling_steps,
                    temperature=section.temperature,
                    typical_filtering=section.typical_filtering,
                    typical_mass=section.typical_mass,
                    top_p=section.top_p or None,
                    return_signal=False,
                    seed=config.eval.seed,
                )
            audio = decode_audio(codec, inner, generated)
        kept = int((1 - mask).sum())

    samples = audio.detach().cpu().numpy().reshape(-1)
    if stage == "both":
        samples = samples[:source_length]
    configured = config.eval.audio_output or (run_dir / "vampnet.wav")
    wav = configured if configured.suffix else configured / "vampnet.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), samples, SAMPLE_RATE, subtype="PCM_16")

    seconds = samples.shape[-1] / SAMPLE_RATE
    total = int(mask.numel())
    log_event(
        "info", "sample", "VampNet vamped the recording.",
        {
            "path": str(wav), "source": str(source_path), "stage": stage,
            **({"adapter_stage": adapter_stage} if adapter_stage is not None else {}),
            "seconds": round(seconds, 3),
            "kept_tokens": kept, "resampled_tokens": total - kept,
            "periodic_prompt": section.periodic_prompt,
            "upper_codebook_mask": section.upper_codebook_mask,
        },
    )
    update_metrics(1, 1, {"output": str(wav), "seconds": float(seconds),
                          "resampled_tokens": float(total - kept)})
