from __future__ import annotations

import json
import hashlib
import math
import random
import re
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.training.notagen_data import NotaGenManifestDataset, collate_notagen, prompt_from_config
from arrietty.training.notagen_runtime import load_base, upstream_context

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _tensor_sha256(tensor: Any) -> str:
    """Hash one tensor without retaining a model-sized CPU state copy."""
    import torch

    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _training_state_audit(model: Any) -> dict[str, Any]:
    """Digest trainable tensors individually and stream every other state tensor."""
    trainable_names = {name for name, value in model.named_parameters() if value.requires_grad}
    trainable: dict[str, dict[str, Any]] = {}
    trainable_digest = hashlib.sha256()
    frozen = hashlib.sha256()
    frozen_count = 0
    for name, value in model.state_dict().items():
        digest = _tensor_sha256(value)
        encoded = f"{name}\0{value.dtype}\0{tuple(value.shape)}\0{digest}\n".encode()
        if name in trainable_names:
            trainable[name] = {
                "dtype": str(value.dtype), "shape": list(value.shape), "sha256": digest,
            }
            trainable_digest.update(encoded)
        else:
            frozen.update(encoded)
            frozen_count += 1
    if set(trainable) != trainable_names:
        missing = sorted(trainable_names - set(trainable))
        raise ConfigError(f"NotaGen state_dict omits trainable tensors: {missing[:8]}")
    return {
        "trainable": trainable,
        "trainable_sha256": trainable_digest.hexdigest(),
        "frozen_sha256": frozen.hexdigest(),
        "frozen_tensors": frozen_count,
    }


def _optimizer_step(optimizer: Any, trainable: list[Any], max_grad_norm: float) -> tuple[float, float]:
    import torch

    norm = torch.nn.utils.clip_grad_norm_(
        trainable, max_grad_norm, error_if_nonfinite=True,
    )
    learning_rate = float(optimizer.param_groups[0]["lr"])
    if not math.isfinite(float(norm)) or float(norm) <= 0:
        raise ConfigError(f"NotaGen gradient norm must be finite and positive; got {float(norm)}")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError(f"NotaGen learning rate must be finite and positive; got {learning_rate}")
    optimizer.step()
    return float(norm), learning_rate


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(json.dumps({
        "backend": "notagen", "base_checkpoint": str(base.resolve()),
        "variant": config.trainer.model_variant, "modality": "symbolic ABC",
        "objective": "official hierarchical patch/character causal LM loss",
    }, indent=2), encoding="utf-8")


def train_notagen_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    with upstream_context(config) as upstream:
        model, base_path = load_base(config, upstream)
        adapter_config = LoraConfig(
            r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules), bias="none",
        )
        model = get_peft_model(model, adapter_config).to(device)
        with optimize_loaded_model(model, config, device=device, log_event=log_event):
            dataset = NotaGenManifestDataset(config, upstream.Patchilizer())
            loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True, num_workers=config.trainer.num_workers, collate_fn=collate_notagen)
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            if not trainable: raise ConfigError("NotaGen LoRA did not match GPT-2 projection modules")
            state_before = _training_state_audit(model)
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(model, config)
            total = config.trainer.epochs * max(1, math.ceil(len(dataset) / config.trainer.batch_size)); step = 0
            total_optimizer_steps = math.ceil(total / config.trainer.gradient_accumulation)
            optimizer_steps = 0
            model.train(); optimizer.zero_grad(set_to_none=True)
            for epoch in range(1, config.trainer.epochs + 1):
                losses = []
                for patches, masks in loader:
                    loss = model(patches.to(device), masks.to(device)).loss / config.trainer.gradient_accumulation
                    if not torch.isfinite(loss):
                        raise ConfigError(f"NotaGen loss is non-finite at batch {step + 1}")
                    loss.backward(); step += 1
                    if step % config.trainer.gradient_accumulation == 0 or step == total:
                        grad_norm, learning_rate = _optimizer_step(
                            optimizer, trainable, config.trainer.max_grad_norm,
                        )
                        optimizer_steps += 1
                        update_metrics(optimizer_steps, total_optimizer_steps, {
                            "loss": float(loss.detach()) * config.trainer.gradient_accumulation,
                            "grad_norm": grad_norm,
                            "learning_rate": learning_rate,
                            "optimizer_steps": float(optimizer_steps),
                            "epoch": float(epoch),
                        })
                        optimizer.zero_grad(set_to_none=True)
                    losses.append(float(loss.detach()) * config.trainer.gradient_accumulation)
                average = sum(losses) / max(1, len(losses))
                if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                    target = run_dir / "checkpoints" / f"epoch-{epoch:04d}"; model.save_pretrained(str(target)); _adapter_metadata(target, base_path, config)
                log_event("info", "epoch", f"NotaGen epoch {epoch}: loss={average:.6f}", {"loss": average})
            state_after = _training_state_audit(model)
            changed_trainable = sorted(
                name for name, digest in state_after["trainable"].items()
                if state_before["trainable"].get(name) != digest
            )
            if state_before["frozen_sha256"] != state_after["frozen_sha256"]:
                raise ConfigError("NotaGen training changed frozen base state")
            if not any("lora_B" in name for name in changed_trainable):
                raise ConfigError("NotaGen training did not update any lora_B tensor")
            final = run_dir / "final_adapter"; model.save_pretrained(str(final)); _adapter_metadata(final, base_path, config)
            (final / "training_audit.json").write_text(json.dumps({
                "format_version": 1,
                "optimizer_steps": optimizer_steps,
                "frozen_before_sha256": state_before["frozen_sha256"],
                "frozen_after_sha256": state_after["frozen_sha256"],
                "frozen_tensors": state_after["frozen_tensors"],
                "trainable_before": state_before["trainable"],
                "trainable_after": state_after["trainable"],
                "trainable_before_sha256": state_before["trainable_sha256"],
                "trainable_after_sha256": state_after["trainable_sha256"],
                "changed_trainable": changed_trainable,
            }, indent=2), encoding="utf-8")
    log_event("info", "complete", "NotaGen LoRA training completed.", {
        "adapter": str(final), "base": str(base_path), "optimizer_steps": optimizer_steps,
        "training_audit": str(final / "training_audit.json"),
        "changed_trainable": len(changed_trainable), "frozen_equal": True,
    })


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file(): return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates: raise ConfigError(f"No NotaGen PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed_generation(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _generate_abc(model: Any, patchilizer: Any, prompt: tuple[str, str, str], config: RunConfig, device: Any) -> str:
    import torch

    lines = [f"%{value}\n" for value in prompt]
    patches = patchilizer.patchilize_metadata(lines)
    encoded = [[ord(char) for char in patch] + [patchilizer.special_token_id] * (16 - len(patch)) for patch in patches]
    encoded.insert(0, [patchilizer.bos_token_id] * 15 + [patchilizer.eos_token_id])
    context = torch.tensor(encoded, device=device).reshape(1, -1); output = list("".join(lines))
    generator = model.get_base_model() if config.eval.adapter_path else model
    with torch.inference_mode():
        for _ in range(config.notagen.max_generated_patches):
            predicted = generator.generate(context.unsqueeze(0), top_k=config.notagen.top_k, top_p=config.notagen.top_p, temperature=config.notagen.temperature)
            if len(predicted) >= 2 and predicted[0] == patchilizer.bos_token_id and predicted[1] == patchilizer.eos_token_id: break
            text = patchilizer.decode([predicted]); output.extend(text)
            seen_end = False
            for index, token in enumerate(predicted):
                if seen_end: predicted[index] = patchilizer.special_token_id
                if token == patchilizer.eos_token_id: seen_end = True
            context = torch.cat((context, torch.tensor([predicted], device=device)), dim=1)
            maximum = getattr(generator.config, "max_position_embeddings", 1024) * 16
            if context.shape[1] >= maximum: context = context[:, -maximum:]
    text = "".join(output)
    return text if text.startswith("X:") else "X:1\n" + text


def _render_score(abc_text: str, abc_path: Path, midi_path: Path, wav_path: Path, soundfont: Path | None) -> None:
    import soundfile as sf
    from music21 import converter

    renderable = _normalize_renderable_abc(abc_text)
    abc_path.write_text(renderable, encoding="utf-8")
    score = converter.parse(renderable, format="abc").makeMeasures(inPlace=False)
    score.write("midi", fp=str(midi_path))
    if soundfont is not None and soundfont.is_file():
        from midi2audio import FluidSynth
        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        import pretty_midi
        waveform = pretty_midi.PrettyMIDI(str(midi_path)).synthesize(fs=44_100)
        sf.write(str(wav_path), waveform, 44_100, subtype="PCM_16")


def _normalize_renderable_abc(abc_text: str) -> str:
    """Convert NotaGen's official reduced multi-voice stream into portable ABC.

    NotaGen emits `[r:index/remaining]` stream markers and may omit global ABC
    defaults because they are implicit in its training corpus. Renderers do not
    understand the stream marker and require an active meter, note length, and
    key. Preserve generated notes while supplying only those missing headers.
    """
    text = re.sub(r"(?m)^\[r:[^\]]+\]", "", abc_text.strip())
    lines = text.splitlines()
    generated_voices = sorted({value for line in lines for value in re.findall(r"\[V:(\d+)\]", line)})
    declared = {match.group(1): line for line in lines if (match := re.match(r"V:(\d+)", line))}
    body_start = next((index for index, line in enumerate(lines) if "[V:" in line), len(lines))
    metadata = [line for line in lines[:body_start] if not re.match(r"(?:X|M|L|Q|K|V):", line)]
    header_values = {
        key: next((line for line in lines[:body_start] if line.startswith(key)), default)
        for key, default in (("X:", "X:1"), ("M:", "M:4/4"), ("L:", "L:1/4"), ("Q:", "Q:1/4=100"), ("K:", "K:C"))
    }
    voice_headers = [declared.get(voice, f"V:{voice} treble") for voice in generated_voices]
    # K: terminates the ABC header, so voice declarations must precede it.
    header = [header_values["X:"], *metadata, header_values["M:"], header_values["L:"], header_values["Q:"], *voice_headers, header_values["K:"]]
    return "\n".join([*header, *lines[body_start:]]) + "\n"


def generate_notagen(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import PeftModel

    adapter = _adapter_dir(config.eval.adapter_path).resolve() if config.eval.adapter_path else None
    device = torch.device(config.trainer.device)
    with upstream_context(config) as upstream:
        base, _ = load_base(config, upstream)
        model = (PeftModel.from_pretrained(base, str(adapter)) if adapter else base).to(device).eval()
        _seed_generation(config.eval.seed)
        with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
            abc_text = _generate_abc(model, upstream.Patchilizer(), prompt_from_config(config), config, device)
    configured = config.eval.audio_output or (run_dir / "notagen.wav")
    wav = configured if configured.suffix else configured / "notagen.wav"; wav.parent.mkdir(parents=True, exist_ok=True)
    abc, midi = wav.with_suffix(".abc"), wav.with_suffix(".mid")
    _render_score(abc_text, abc, midi, wav, config.notagen.soundfont_path)
    log_event("info", "sample", "NotaGen score and playback rendered.", {
        "abc": str(abc), "midi": str(midi), "path": str(wav), "adapter": str(adapter) if adapter else None,
    })
    update_metrics(1, 1, {"output": str(wav)})
