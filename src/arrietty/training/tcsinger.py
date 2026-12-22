"""Trainer and generation for TCSinger.

One optimiser step trains all three stages on the same clips, each on its own objective and parameters:

* acoustic model (`TCSingerTask`): mel L1 + SSIM, the pitch diffusion's Gaussian and multinomial terms, the style
  quantiser's loss - clip against a random same-singer mel prompt;
* style adaptive decoder (`SADTask`): its diffusion loss, conditioned on the acoustic model's detached outputs;
* style-and-duration LM (`SDLMTask`): phone and sentence duration losses and the style-code cross-entropy on a same-singer
  prompt concatenated with the clip, differentiated only with respect to `sd_lm`.

The style encoder stays frozen and in eval mode. It assigns every phone the style code the S&D-LM learns to predict and
the decoders consume; upstream fixes that code space before training the later stages, so updating it would relabel the
targets during training.

Generation follows upstream's two inference scripts: transfer takes a reference recording with its annotation and sings
the score in its timbre and style; control takes a reference recording for timbre and sings the score with the given
emotion, singing method, pace, range and per-phone techniques.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.tcsinger import SAMPLE_RATE
from arrietty.assets.tcsinger import REPO
from arrietty.training.tcsinger_data import (
    collate_acoustic,
    collate_sdlm,
    labels,
    parse_score,
    prepare_item,
    prepare_reference,
    prompt_for,
    read_items,
    technique_flags,
)
from arrietty.training.tcsinger_runtime import acoustic_losses, build_runtime, encode_phones, phone_set, sad_loss, sdlm_losses, sing

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No fine-tuned TCSinger cascade ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def cascade_state(runtime: Any) -> dict[str, Any]:
    state = {f"sdlm.{k}": v for k, v in runtime.sdlm.state_dict().items()}
    state.update({f"sad.{k}": v for k, v in runtime.sad.state_dict().items()})
    return state


def load_cascade(runtime: Any, adapter: Path) -> None:
    from safetensors.torch import load_file

    state = load_file(str(adapter / ADAPTER_FILE))
    runtime.sdlm.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("sdlm.")}, strict=True)
    runtime.sad.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("sad.")}, strict=True)


def step_losses(runtime: Any, targets: list[dict[str, Any]], prompts: list[dict[str, Any]], sdlm_prompts: list[dict[str, Any]],
                rng: random.Random) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    device = runtime.device
    acoustic_batch = collate_acoustic(targets, prompts, device)
    acoustic, out = acoustic_losses(runtime, acoustic_batch)
    decoder = sad_loss(runtime, out, acoustic_batch["mels"])
    language = sdlm_losses(runtime, collate_sdlm(targets, sdlm_prompts, device, rng))
    return acoustic, {"sad_diff": decoder}, language


def train_tcsinger(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device, vocoder=False)
    items = read_items(config, phone_set(runtime.upstream))
    prepared = [prepare_item(runtime, item) for item in items]
    style_encoder = runtime.sdlm.style_encoder
    for parameter in style_encoder.parameters():
        parameter.requires_grad_(False)
    lm_parameters = [p for n, p in runtime.sdlm.named_parameters() if n.startswith("sd_lm.")]
    lm_ids = {id(p) for p in lm_parameters}
    acoustic_parameters = [p for p in runtime.sdlm.parameters() if id(p) not in lm_ids and p.requires_grad]
    sad_parameters = list(runtime.sad.parameters())
    parameters = acoustic_parameters + sad_parameters + lm_parameters
    optimizer = torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, betas=(0.9, 0.98), weight_decay=config.trainer.weight_decay)
    batch_size = max(1, config.trainer.batch_size)
    steps = max(1, math.ceil(len(prepared) / batch_size) * config.trainer.epochs)
    log_event("info", "launch", "Launching arrietty-native TCSinger.", {
        "clips": len(prepared), "seconds": round(sum(p["seconds"] for p in prepared), 1),
        "singers": len({p["singer"] for p in prepared}), "labelled_clips": sum(p["labels"] is not None for p in prepared),
        "trainable_parameters": sum(p.numel() for p in parameters), "acoustic_parameters": sum(p.numel() for p in acoustic_parameters),
        "sad_parameters": sum(p.numel() for p in sad_parameters), "sd_lm_parameters": sum(p.numel() for p in lm_parameters),
        "frozen_style_encoder_parameters": sum(p.numel() for p in style_encoder.parameters()),
    })

    with optimize_loaded_model(runtime.sdlm, config, device=device, log_event=log_event):
        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(prepared)))
            rng.shuffle(order)
            epoch_losses: list[float] = []
            for start in range(0, len(order), batch_size):
                chosen = order[start:start + batch_size]
                targets = [prepared[i] for i in chosen]
                prompts = [prepared[prompt_for(i, prepared, rng)] for i in chosen]
                sdlm_prompts = [prepared[prompt_for(i, prepared, rng)] for i in chosen]
                runtime.sdlm.train()
                runtime.sad.train()
                style_encoder.eval()
                optimizer.zero_grad(set_to_none=True)
                acoustic, decoder, language = step_losses(runtime, targets, prompts, sdlm_prompts, rng)
                acoustic_total = sum(v for v in acoustic.values() if torch.is_tensor(v))
                language_total = sum(language.values())
                total = acoustic_total + decoder["sad_diff"] + language_total
                if not torch.isfinite(total):
                    raise ConfigError(f"TCSinger loss is not finite at epoch {epoch}")
                # each stage's loss reaches only the parameters its upstream training updates
                lm_grads = torch.autograd.grad(language_total, lm_parameters, retain_graph=True, allow_unused=True)
                (acoustic_total + decoder["sad_diff"]).backward()
                for parameter, grad in zip(lm_parameters, lm_grads):
                    if grad is not None:
                        parameter.grad = grad if parameter.grad is None else parameter.grad + grad
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step()
                step += 1
                epoch_losses.append(float(total.detach()))
                update_metrics(step, steps, {"loss": epoch_losses[-1], "epoch": float(epoch), "acoustic": float(acoustic_total),
                                             "sad_diff": float(decoder["sad_diff"]), "sdlm": float(language_total),
                                             **{k: float(v) for k, v in {**acoustic, **language}.items()}})
            mean = sum(epoch_losses) / len(epoch_losses)
            log_event("info", "epoch", f"TCSinger epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in cascade_state(runtime).items()}, str(final / ADAPTER_FILE),
              metadata={"format": "tcsinger-cascade"})
    (final / "adapter_config.json").write_text(json.dumps({
        "backend": "tcsinger", "variant": config.trainer.model_variant, "base": f"{REPO[0]}@{REPO[1]}",
        "kind": "full fine-tune of the acoustic model (style encoder frozen), style adaptive decoder and style-and-duration LM",
        "terms": "MIT; the released checkpoint sings Chinese and English",
    }, indent=2), encoding="utf-8")
    log_event("info", "complete", "TCSinger cascade fine-tuned.", {"adapter": str(final)})


def generate_tcsinger(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch

    section = config.tcsinger
    if section.reference_path is None:
        raise ConfigError("tcsinger.reference_path is required: TCSinger takes its timbre (and in transfer, its style) from a reference recording")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    known = phone_set(runtime.upstream)
    score = parse_score(section.phones, section.notes, section.note_durations, section.note_types, known, "tcsinger score",
                        pitch_shift=section.pitch_shift)
    score["tokens"] = encode_phones(runtime, score["phones"])
    control = None
    annotation = None
    if section.mode == "transfer":
        annotation = parse_score(section.reference_phones, section.reference_notes, section.reference_note_durations,
                                 section.reference_note_types, known, "tcsinger reference annotation",
                                 phone_durations=section.reference_phone_durations)
    else:
        style = labels(section.emotion, section.singing_method, section.pace, section.range, "tcsinger control") or \
            {"emotion": "no", "singing_method": "no", "pace": "no", "range": "no"}
        flags = technique_flags(section.techniques, len(score["phones"]), "tcsinger control") or \
            {name: [0] * len(score["phones"]) for name in ("mix", "falsetto", "breathy", "pharyngeal", "vibrato", "glissando")}
        control = {**style, "techniques": flags}
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        load_cascade(runtime, adapter)
    runtime.sdlm.eval()
    runtime.sad.eval()
    freeze_loaded_model(runtime.sdlm)
    freeze_loaded_model(runtime.sad)
    reference = prepare_reference(runtime, Path(section.reference_path), annotation)
    with optimize_loaded_model(runtime.sdlm, config, device=device, log_event=log_event, mode="generate"), optimize_loaded_model(runtime.sad, config, device=device, log_event=log_event, mode="generate"):
        wave, info = sing(runtime, score, reference, control)
    configured = config.eval.audio_output or (run_dir / "tcsinger.wav")
    output = configured if configured.suffix else configured / "tcsinger.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "mode": section.mode, "phones": len(score["phones"]),
               "pitch_shift": section.pitch_shift, "adapter": str(adapter) if adapter else None,
               "rms": float((wave**2).mean() ** 0.5), **info}
    log_event("info", "sample", "TCSinger sang the score.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
