"""Trainer and generation for Llambada.

One stage per run, as upstream trains them. Every frozen tokenizer - MERT with k-means,
EnCodec, CLAP with its RVQ - is run once per clip before the loop, so each step is only the
stage transformer. The objective is the stage wrapper's own: an eos appended to every
sequence, a forgetful causal mask on the conditioning, and cross-entropy on the predicted
(accompaniment) sequence only.

Generation calls the stage wrappers directly rather than `Llambada.generate`, for one reason:
`SemanticStage.generate` accepts `filter_thres` and never passes it on. Upstream's default
happens to equal what it asks for, so the output is unchanged at the defaults; calling the
wrapper makes the configured value real.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training import encoder_cache
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.llambada import COARSE_HZ, ENCODEC_SAMPLE_RATE, NUM_COARSE_QUANTIZERS, SEMANTIC_HZ
from arrietty.assets.llambada import roberta_dir
from arrietty.training.llambada_data import clipped_fraction, prepare_clip, read_pairs
from arrietty.training.llambada_runtime import (
    build_tokenizers,
    build_transformer,
    inject_lora,
    load_adapter,
    save_adapter,
    vendor_context,
    vendor_root,
    wrap_stage,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _batch(clip: dict[str, Any], key: str, device: Any) -> Any:
    return clip[key].unsqueeze(0).to(device)


def tokenize_pair(tokenizers: Any, pair: dict[str, Any], clap_source: str, window: float, device: Any) -> dict[str, Any]:
    import torch

    vocal = prepare_clip(pair["vocal"], window)
    accompaniment = prepare_clip(pair["accompaniment"], window)
    with torch.no_grad():
        tokens = {
            "vocal_semantic": tokenizers.wav2vec(_batch(vocal, "mert", device), flatten=False),
            "accompaniment_semantic": tokenizers.wav2vec(_batch(accompaniment, "mert", device), flatten=False),
            "vocal_coarse": tokenizers.codec(_batch(vocal, "encodec", device))[1][..., :NUM_COARSE_QUANTIZERS],
            "accompaniment_coarse": tokenizers.codec(_batch(accompaniment, "encodec", device))[1][..., :NUM_COARSE_QUANTIZERS],
        }
        if clap_source == "text":
            tokens["clap"] = tokenizers.clap(text_input=[pair["caption"]])
        else:
            tokens["clap"] = tokenizers.clap(audio_input=[accompaniment["clap"].to(device)])
    tokens["clipped_fraction"] = clipped_fraction(vocal["mert"])
    return {k: (v.cpu() if hasattr(v, "cpu") else v) for k, v in tokens.items()}


def stage_sequences(stage: str, tokens: dict[str, Any], device: Any) -> list[Any]:
    if stage == "semantic":
        keys = ("vocal_semantic", "clap", "accompaniment_semantic")
    else:
        keys = ("accompaniment_semantic", "vocal_coarse", "accompaniment_coarse")
    return [tokens[key].to(device) for key in keys]


def _optimization_blocks(transformer: Any) -> tuple[Any, ...]:
    layers = getattr(getattr(transformer, "transformer", None), "layers", None)
    if layers is None:
        raise ConfigError("Llambada transformer block layout changed")
    return tuple(module for triple in layers for module in triple if module is not None)


def train_llambada_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    section = config.llambada
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    pairs = read_pairs(config)

    with vendor_context(vendor_root(config), roberta_dir(config.trainer.checkpoints_dir)) as upstream:
        tokenizers = build_tokenizers(upstream, config, device)
        cache = None
        if encoder_cache.enabled(config):
            def _llambada_key(pair: dict[str, Any]) -> Any:
                return encoder_cache.identity((
                    pair["vocal"], pair["accompaniment"], pair.get("caption", ""),
                    section.clap_source, section.window_seconds,
                ))

            def _llambada_encode(pair: dict[str, Any]) -> dict[str, Any]:
                return tokenize_pair(tokenizers, pair, section.clap_source, section.window_seconds, device)

            def _llambada_release() -> None:
                for module in (tokenizers.wav2vec, tokenizers.codec):
                    module.to("cpu")
                if hasattr(tokenizers.clap, "to"):
                    tokenizers.clap.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            cache = encoder_cache.EncoderCache(
                config, pairs, _llambada_encode, _llambada_release, log_event,
                device=device, section=(section.clap_source, float(section.window_seconds)),
                rate=ENCODEC_SAMPLE_RATE, duration=float(section.window_seconds), key=_llambada_key,
            )
            corpus = [cache.get(i, 0) for i in range(len(pairs))]
        else:
            corpus = [tokenize_pair(tokenizers, pair, section.clap_source, section.window_seconds, device) for pair in pairs]
            for module in (tokenizers.wav2vec, tokenizers.codec):
                module.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        transformer = build_transformer(upstream, config, section.stage)
        lora = inject_lora(config, transformer)
        stage = wrap_stage(upstream, section.stage, transformer, tokenizers).to(device)
        trainable = [p for p in transformer.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError("Llambada LoRA matched nothing; the attention projections are to_q / to_kv / to_out.0")

        with optimize_loaded_model(transformer, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(transformer)):
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(transformer, config)
            accumulation = max(1, config.trainer.gradient_accumulation)
            total = max(1, math.ceil(len(corpus) / accumulation) * config.trainer.epochs)
            log_event("info", "launch", "Launching arrietty-native Llambada.", {
                "stage": section.stage, "clap_source": section.clap_source, "pairs": len(corpus),
                "semantic_tokens_per_clip": int(corpus[0]["vocal_semantic"].shape[1]),
                "coarse_frames_per_clip": int(corpus[0]["vocal_coarse"].shape[1]),
                "mert_input_clipped_fraction": round(sum(c["clipped_fraction"] for c in corpus) / len(corpus), 4),
                "trainable_parameters": sum(p.numel() for p in trainable),
            })

            autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.trainer.precision == "bf16")
            step = 0
            stage.train()
            for epoch in range(1, config.trainer.epochs + 1):
                order = list(range(len(corpus)))
                random.shuffle(order)
                losses: list[float] = []
                optimizer.zero_grad(set_to_none=True)
                for position, index in enumerate(order):
                    item = cache.get(index, epoch - 1, position) if cache is not None else corpus[index]
                    with autocast:
                        loss, _, _ = stage.base_transformer(all_token_ids=stage_sequences(section.stage, item, device), return_loss=True)
                    if not torch.isfinite(loss):
                        raise ConfigError(f"Llambada loss is not finite at epoch {epoch}")
                    (loss / accumulation).backward()
                    losses.append(float(loss.detach()))
                    if (position + 1) % accumulation == 0 or position + 1 == len(order):
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        update_metrics(step, total, {"loss": losses[-1], "epoch": float(epoch)})
                mean = sum(losses) / len(losses)
                log_event("info", "epoch", f"Llambada epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
            if cache is not None:
                cache.finish()

        final = run_dir / "final_adapter"
        save_adapter(transformer, lora, final, {
            "backend": "llambada", "stage": section.stage, "clap_source": section.clap_source,
            "variant": config.trainer.model_variant, "terms": "Apache-2.0; MERT-v0 CC-BY-NC-4.0 makes this non-commercial",
        })
        log_event("info", "complete", "Llambada LoRA training completed.", {"adapter": str(final)})


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Llambada adapter found under {path}")
    return candidates[-1].parent


def generate_llambada(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import json

    import soundfile as sf
    import torch

    section = config.llambada
    if section.vocal_path is None:
        raise ConfigError("llambada.vocal_path is required: Llambada writes an accompaniment for a vocal")
    adapted_stage = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        adapted_stage = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8")).get("stage")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with vendor_context(vendor_root(config), roberta_dir(config.trainer.checkpoints_dir)) as upstream:
        tokenizers = build_tokenizers(upstream, config, device)
        transformers = {}
        raw_transformers = {}
        for stage in ("semantic", "coarse"):
            transformer = build_transformer(upstream, config, stage)
            raw_transformers[stage] = transformer
            if stage == adapted_stage:
                load_adapter(transformer, adapter)
            transformers[stage] = wrap_stage(upstream, stage, transformer, tokenizers).to(device).eval()

        vocal = prepare_clip(section.vocal_path, section.seconds)
        for transformer in raw_transformers.values():
            freeze_loaded_model(transformer)
        with optimize_loaded_model(raw_transformers["semantic"], config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(raw_transformers["semantic"]), mode="generate"), optimize_loaded_model(raw_transformers["coarse"], config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(raw_transformers["coarse"]), mode="generate"), torch.no_grad():
            vocal_semantic = tokenizers.wav2vec(_batch(vocal, "mert", device), flatten=False)
            vocal_coarse = tokenizers.codec(_batch(vocal, "encodec", device))[1][..., :NUM_COARSE_QUANTIZERS]
            clap = tokenizers.clap(text_input=[section.caption])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.trainer.precision == "bf16"):
                accompaniment_semantic = transformers["semantic"].base_transformer.generate(
                    conditioning_token_ids=[vocal_semantic, clap], max_time_steps=int(section.seconds * SEMANTIC_HZ),
                    filter_thres=section.semantic_filter_thres, temperature=section.semantic_temperature,
                )
                accompaniment_coarse = transformers["coarse"].base_transformer.generate(
                    conditioning_token_ids=[accompaniment_semantic, vocal_coarse],
                    max_time_steps=int(section.seconds * COARSE_HZ),
                    filter_thres=section.coarse_filter_thres, temperature=section.coarse_temperature,
                )
            if (accompaniment_coarse < 0).any() or (accompaniment_semantic < 0).any():
                raise ConfigError("Llambada produced masked (-1) tokens; an end token was sampled mid-sequence")
            wave = tokenizers.codec.decode_from_codebook_indices(accompaniment_coarse)

    samples = int(section.seconds * ENCODEC_SAMPLE_RATE)
    accompaniment = wave[0, 0, :samples].float().cpu().numpy()
    configured = config.eval.audio_output or (run_dir / "llambada.wav")
    output = configured if configured.suffix else configured / "llambada.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), accompaniment, ENCODEC_SAMPLE_RATE, subtype="PCM_16")
    payload = {
        "path": str(output), "seconds": len(accompaniment) / ENCODEC_SAMPLE_RATE, "adapted_stage": adapted_stage,
        "semantic_tokens": int(accompaniment_semantic.shape[1]), "coarse_frames": int(accompaniment_coarse.shape[1]),
        "rms": float((accompaniment**2).mean() ** 0.5),
    }
    if section.mix_vocal:
        voice = vocal["encodec"][:samples].numpy()
        mix = accompaniment[: len(voice)] + voice[: len(accompaniment)]
        peak = max(1.0, float(abs(mix).max()))
        mix_path = output.with_name(output.stem + "_mix.wav")
        sf.write(str(mix_path), mix / peak, ENCODEC_SAMPLE_RATE, subtype="PCM_16")
        payload["mix"] = str(mix_path)
    log_event("info", "sample", "Llambada wrote an accompaniment.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
