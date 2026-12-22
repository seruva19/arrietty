"""Shao LoRA inference.

backbone_hf (+ PEFT adapter) -> sample interleaved q0/q1 -> DAC decode. When a super-resolution
checkpoint is present under the variant dir it expands q0/q1 to the full 64 DAC codebooks before
decoding (full audio); otherwise it decodes the two coarse codebooks and warns (coarse audio).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
import torchaudio

from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.training import shao_support as ks
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.shao_superres import ensure_superres_consolidated, superres_expand

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


def _resolve_adapter_dir(config: RunConfig, run_dir: Path) -> Path:
    """Return the PEFT adapter directory (holds adapter_config.json + adapter_model.safetensors)."""
    if config.eval.adapter_path is not None:
        p = config.eval.adapter_path
        # Accept a direct adapter dir, or a file path whose parent is the adapter dir.
        return p if p.is_dir() else p.parent
    for candidate in (run_dir / "final_adapter", *sorted((run_dir / "checkpoints").glob("epoch-*"), reverse=True)):
        if (candidate / "adapter_config.json").is_file():
            return candidate
    raise ConfigError(f"eval.adapter_path not set and no final_adapter found under {run_dir}.")


def generate_shao(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for Shao generation.")
    if config.trainer.checkpoints_dir is None:
        raise ConfigError("trainer.checkpoints_dir is required for Shao generation.")
    device = config.trainer.device
    dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16

    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="shao")
    dac_ckpt = variant_dir / "dac_rvq_2490000.ckpt"
    if not dac_ckpt.is_file():
        raise ConfigError(f"Shao DAC codec not found at {dac_ckpt}.")

    backbone_hf = ks.ensure_backbone_hf(variant_dir, log_event=log_event)
    tokenizer = ks.load_tokenizer(vendor_repo, variant_dir)

    from peft import PeftModel
    from transformers import LlamaForCausalLM, LogitsProcessor, LogitsProcessorList

    torch.manual_seed(config.eval.seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(config.eval.seed)

    metadata = config.eval.style_prompt or "electronic"
    prompt = ks.build_instrumental_prompt(metadata, duration=int(config.shao.duration_token))
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    adapter_dir = _resolve_adapter_dir(config, run_dir) if config.eval.adapter_path else None
    log_event("info", "model", "Loading Shao backbone.", {"backbone_hf": str(backbone_hf), "adapter": str(adapter_dir) if adapter_dir else None})
    model = LlamaForCausalLM.from_pretrained(str(backbone_hf), torch_dtype=dtype).to(device)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    duration = config.eval.duration_seconds if config.eval.duration_seconds > 0 else 20.0
    # 2 interleaved tokens per frame @ CODEC_FPS.
    n_new = int(duration * ks.CODEC_FPS * 2)
    temperature = float(config.shao.temperature)
    topk = int(config.shao.topk)

    class _RestrictAudio(LogitsProcessor):
        # even step -> only VQ0 window, odd step -> only VQ1 window
        def __init__(self, start_len: int) -> None:
            self.start_len = start_len

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            pos = input_ids.shape[1] - self.start_len
            lo, hi = (ks.VQ0_START, ks.VQ0_START + 1024) if pos % 2 == 0 else (ks.VQ1_START, ks.VQ1_START + 1024)
            out = torch.full_like(scores, float("-inf"))
            out[:, lo:hi] = scores[:, lo:hi]
            return out

    log_event(
        "info",
        "generate",
        "Starting Shao token generation.",
        {"metadata": metadata, "duration_s": duration, "new_tokens": n_new, "temperature": temperature, "topk": topk},
    )
    ids = torch.tensor([prompt_ids], device=device)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"), torch.no_grad():
        gen = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            pad_token_id=model.config.eos_token_id,
            max_new_tokens=n_new,
            do_sample=True,
            top_k=topk,
            temperature=temperature,
            logits_processor=LogitsProcessorList([_RestrictAudio(len(prompt_ids))]),
        )
    new = gen[0, len(prompt_ids):].tolist()
    if len(new) % 2:
        new = new[:-1]
    q0 = [t - ks.VQ0_START for t in new[0::2]]
    q1 = [t - ks.VQ1_START for t in new[1::2]]
    T = min(len(q0), len(q1))
    log_event("info", "generate", f"Generated {T} audio frames.", {"frames": T})
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    superres_pt = ensure_superres_consolidated(variant_dir, log_event=log_event)
    if superres_pt is not None:
        # Full 64-codebook path: q0/q1 (offset tokens) -> super-res refiner -> DAC decode.
        q01 = torch.stack([
            torch.tensor(q0[:T]) + ks.VQ0_START,
            torch.tensor(q1[:T]) + ks.VQ0_START + 1024,
        ])
        loaded = torch.load(str(superres_pt), map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict) or any(
            not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in loaded.items()
        ):
            raise ConfigError("Shao super-resolution checkpoint must contain only named tensors")
        sr_sd = {
            k: (v.to(device).to(dtype) if v.is_floating_point() else v.to(device))
            for k, v in loaded.items()
        }
        with torch.no_grad():
            codes = superres_expand(sr_sd, prompt_ids, q01, device)  # [64, T]
        del sr_sd
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        codes = codes.unsqueeze(1).clamp(0, 1023)  # [64, 1, T]
        mode = "full"
    else:
        log_event("warning", "generate", "No super-resolution checkpoint present; decoding coarse (2-codebook) audio.", None)
        codes = torch.tensor([q0[:T], q1[:T]], dtype=torch.long, device=device).unsqueeze(1)  # [2, 1, T]
        mode = "coarse"

    dac = ks.load_dac(dac_ckpt, vendor_repo, device)
    with torch.no_grad():
        wav = dac.decode(codes)
    wav = wav[0].float().cpu()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)

    if config.eval.audio_output is None:
        out_path = run_dir / "eval" / "generated.wav"
    elif config.eval.audio_output.suffix:
        out_path = config.eval.audio_output
    else:
        out_path = config.eval.audio_output / "generated.wav"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(
        str(out_path), wav.clamp(-1.0, 1.0).mul(32767.0).round().to(torch.int16), ks.DECODER_SAMPLE_RATE
    )

    log_event(
        "info",
        "generate",
        f"Shao {mode} audio saved to {out_path}.",
        {"path": str(out_path), "mode": mode, "sample_rate": ks.DECODER_SAMPLE_RATE, "shape": list(wav.shape)},
    )
    update_metrics(1, 1, {"frames": T, "duration_s": round(wav.shape[-1] / ks.DECODER_SAMPLE_RATE, 2), "mode": mode})
