"""Trainer and voice conversion for Seed-VC.

The objective is upstream's, from `train.py`, and its shape is the whole model:

    t = rand([b, 1, 1])
    z = randn_like(x1)
    y = (1 - (1 - sigma_min) * t) * z + t * x1     # the interpolant
    u = x1 - (1 - sigma_min) * z                   # the target velocity
    y[:, :, :prompt_len] = 0                       # the prompt is removed from y
    loss = criterion(out[:, :, prompt_len:x_len], u[:, :, prompt_len:x_len])

Three details in that are load-bearing:

* **The loss covers only `[prompt_len:x_len]`.** The prompt region is excluded because
  the model is *given* it, and the padding beyond `x_len` is excluded because it is not
  audio. Supervising either would train the model to reproduce what it already has.
* **The prompt is a separate input, not part of the noisy target.** `y` is zeroed
  there while a distinct `prompt` tensor carries the real mel. That separation is what
  makes the reference voice conditioning rather than context.
* **The target is the velocity `u`,** not the noise and not the mel.

And the part that is easiest to leave out, because everything works without it:
upstream perturbs each clip's timbre with an OpenVoice converter and trains on the
*perturbed* content while keeping the original speaker embedding. This encourages the
content encoder to separate content from voice. Without perturbation, reconstruction
uses unperturbed content and may increase timbre leakage or affect conversion quality.
`timbre_perturbation` defaults on, and the adapter records the choice.

LoRA targets the flow-matching decoder. Its attention is a fused `wqkv` projection -
the same shape as MuseMorphose's problem, but here it is one `nn.Linear` rather than a
raw parameter, so PEFT reaches it.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any, Callable

from arrietty.training import music_ar, music_vocal as vocal
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.seedvc import SAMPLE_RATE
from arrietty.assets.seedvc import CONTENT_ENCODER, licences, variant_dir
from arrietty.training.seedvc_data import (
    CONTENT_RATE,
    SeedVcManifestDataset,
    clip_samples,
    collate_seedvc,
    fbank_of,
    load_clip,
    mel_of,
)
from arrietty.training.seedvc_loader import (
    build_content_encoder,
    build_dit,
    build_style_encoder,
    build_vocoder,
    resolve_seedvc_python,
    seedvc_worker_env,
    upstream_context,
    vendor_root,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "dit.pth").is_file():
        raise ConfigError(f"Seed-VC checkpoints are missing: {path}")
    return path


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Seed-VC PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    section = config.seedvc
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "seedvc",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "voice conversion",
                "objective": "conditional flow matching on mel, supervised outside the prompt",
                "timbre_perturbation": section.timbre_perturbation,
                "content_encoder": CONTENT_ENCODER,
                "component_terms": licences(),
                # The binding term for anyone distributing this adapter. Recorded here
                # so it travels with the artefact instead of being found later.
                "terms": (
                    "The flow-matching decoder is GPL-3.0, so an adapter trained on it "
                    "is a derivative of GPL-3.0 weights and carries GPL-3.0 obligations "
                    "when distributed."
                ),
                "note": (
                    "Trained without timbre perturbation; timbre leakage may affect conversion quality."
                    if not section.timbre_perturbation else
                    "Trained with timbre perturbation, as upstream does."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _content_features(extractor: Any, encoder: Any, waves_16k: Any, device: Any) -> Any:
    """XLS-R layer 12, through upstream's own half-precision path."""
    import torch

    batch = [waves_16k[index].cpu().numpy() for index in range(waves_16k.shape[0])]
    inputs = extractor(
        batch, return_tensors="pt", return_attention_mask=True,
        padding=True, sampling_rate=CONTENT_RATE,
    ).to(device)
    with torch.no_grad():
        outputs = encoder(inputs.input_values.half())
    return outputs.last_hidden_state.float()


def _style_embeddings(style_encoder: Any, waves_16k: Any, device: Any) -> Any:
    import torch

    embeddings = []
    with torch.no_grad():
        for index in range(waves_16k.shape[0]):
            features = fbank_of(waves_16k[index]).to(device)
            embeddings.append(style_encoder(features.unsqueeze(0)))
    return torch.cat(embeddings, dim=0)


class TimbrePerturber:
    """Upstream's OpenVoice tone-colour converter, used only during training.

    It re-voices each clip towards a randomly drawn reference embedding, so the content
    encoder sees audio whose timbre no longer matches the speaker embedding the model is
    given. Without that mismatch there is nothing forcing content and timbre apart.
    """

    def __init__(self, vendor: Path, checkpoints: Path, device: Any) -> None:
        import sys

        import torch

        entry = str(vendor)
        sys.path.insert(0, entry)
        try:
            from modules.openvoice.api import ToneColorConverter
        finally:
            if entry in sys.path:
                sys.path.remove(entry)

        configuration = checkpoints / "openvoice_converter.json"
        weights = checkpoints / "openvoice_converter.pth"
        for path in (configuration, weights):
            if not path.is_file():
                raise ConfigError(f"Seed-VC timbre perturber is missing: {path}")
        self.converter = ToneColorConverter(str(configuration), device=str(device))
        self.converter.load_ckpt(str(weights))
        self.converter.model.eval()
        bank = checkpoints / "se_db.pt"
        if not bank.is_file():
            raise ConfigError(f"Seed-VC reference speaker bank is missing: {bank}")
        self.bank = torch.load(str(bank), map_location="cpu", weights_only=True)
        self.device = device

    def __call__(self, waves: Any, lengths: Any) -> Any:
        """`waves` is (batch, samples), NOT (batch, 1, samples).

        Both `extract_se` and `convert` index the batch and add the channel axis
        themselves - `extract_se` does `wav_tensor[:wav_len]` then `y[None, :]`. Passing
        an extra axis fails inside `spectrogram_torch`'s reflect pad rather than
        anywhere informative.
        """
        import torch

        if waves.dim() != 2:
            raise ConfigError(
                f"the timbre perturber takes (batch, samples); got {tuple(waves.shape)}"
            )
        with torch.no_grad():
            source = self.converter.extract_se(waves, lengths)
            picks = torch.randint(0, len(self.bank), (waves.shape[0],))
            reference = self.bank[picks].to(self.device)
            converted = self.converter.convert(waves, lengths, source, reference)
        # `voice_conversion` returns (batch, 1, samples).
        return converted.squeeze(1)


def flow_matching_loss(
    cfm: Any, mel: Any, lengths: Any, prompt_lengths: Any, condition: Any, style: Any
) -> Any:
    """Upstream's `CFM.forward`, called rather than reimplemented.

    It owns `sigma_min`, the interpolant, the prompt-zeroing and the per-example loss
    window. Rewriting any of that here would be a second source of truth for the
    objective.

    The module must be in **train** mode, and not only for the usual reasons. Upstream's
    `CFM.forward` calls its estimator as

        self.estimator(y, prompt, x_lens, t, style, mu, prompt_lens)

    against the signature

        forward(self, x, prompt_x, x_lens, t, style, cond, mask_content=False)

    so `prompt_lens` arrives in the `mask_content` slot. In train mode the guard
    `if not self.training and mask_content` short-circuits; in eval mode it evaluates a
    tensor as a boolean and raises. This loss therefore requires train mode and cannot
    measure validation loss in eval mode.
    """
    if not cfm.training:
        raise ConfigError(
            "the Seed-VC flow-matching loss requires train mode: upstream passes "
            "prompt_lens into its estimator's `mask_content` argument, which only the "
            "training branch tolerates"
        )
    loss, _ = cfm(mel, lengths, prompt_lengths, condition, style)
    return loss


def _run_seedvc_worker(
    mode: str,
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    """Launch Seed-VC in an isolated GPL-3.0 subprocess worker."""
    from arrietty.configs.io import dump_run_config
    from arrietty.training.seedvc_worker import EVENT_PREFIX, METRIC_PREFIX

    py_cmd = resolve_seedvc_python()
    worker_device, env = seedvc_worker_env(str(config.trainer.device))
    run_dir.mkdir(parents=True, exist_ok=True)
    worker_cfg_path = run_dir / f".seedvc-{mode}-worker-config.yaml"
    original_device = config.trainer.device
    try:
        config.trainer.device = worker_device
        worker_cfg_path.write_text(dump_run_config(config), encoding="utf-8")
    finally:
        config.trainer.device = original_device

    cmd = [*py_cmd, "-m", "arrietty.training.seedvc_worker", mode, str(worker_cfg_path), str(run_dir)]
    log_event(
        "info", "isolation", f"Dispatching GPL-3.0 Seed-VC {mode} to isolated subprocess worker.",
        {"python": py_cmd[0], "device": worker_device},
    )
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if line.startswith(EVENT_PREFIX):
            ev = json.loads(line[len(EVENT_PREFIX):])
            log_event(ev["level"], ev["stage"], ev["message"], ev.get("payload"))
        elif line.startswith(METRIC_PREFIX):
            met = json.loads(line[len(METRIC_PREFIX):])
            update_metrics(int(met["step"]), int(met["total"]), dict(met["metrics"]))
        elif line:
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        detail = "\n".join(tail[-10:]) or f"exit code {rc}"
        raise RuntimeError(f"Isolated Seed-VC {mode} worker failed (rc={rc}): {detail}")


def train_seedvc_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    _base_dir(config)
    vendor_root(config)
    _run_seedvc_worker("train", config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)


def _train_seedvc_lora_inprocess(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    import torchaudio

    section = config.seedvc
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    base = _base_dir(config)
    vendor = vendor_root(config)

    with upstream_context(config) as upstream:
        model, _settings = build_dit(
            upstream, base, device, batch_size=config.trainer.batch_size
        )
        flow = vocal.VocalFlow(config)
        if flow.options and flow.options.audio_loss_weight:
            flow.decoder = build_vocoder(upstream, base, device).requires_grad_(False)
        style_encoder = build_style_encoder(upstream, base, device)
        perturber = (
            TimbrePerturber(vendor, base, device) if section.timbre_perturbation else None
        )
    extractor, content_encoder = build_content_encoder(device)

    cfm = model["cfm"]
    regulator = model["length_regulator"]
    if vocal.enabled(config):
        music_ar.inject(cfm, config)
        wrapped = cfm.to(device)
    else:
        from peft import LoraConfig, get_peft_model

        wrapped = get_peft_model(
            cfm,
            LoraConfig(
                r=config.lora.rank,
                lora_alpha=config.lora.alpha,
                lora_dropout=config.lora.dropout,
                target_modules=list(config.lora.target_modules),
                bias="none",
            ),
        ).to(device)
    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event):
        trainable = [parameter for parameter in wrapped.parameters() if parameter.requires_grad]
        if not trainable:
            raise ConfigError(
                "Seed-VC LoRA matched nothing. The decoder's attention is a fused `wqkv` "
                "projection, with `wo` and `w1`/`w2`/`w3` in the feed-forward - not q_proj "
                "and friends."
            )
        # The length regulator is conditioning, not the thing being adapted.
        regulator.requires_grad_(False)
        regulator.eval()

        dataset = SeedVcManifestDataset(vocal.prepare(config, run_dir), seed=config.eval.seed)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=collate_seedvc,
        )
        optimizer = music_ar.optimizer(wrapped, config) if vocal.enabled(config) else torch.optim.AdamW(trainable, lr=config.trainer.learning_rate)
        average = music_ar.Average(wrapped, config, optimizer)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info", "launch", "Launching arrietty-native Seed-VC.",
            {
                "clips": len(dataset), "clip_seconds": section.clip_seconds,
                "timbre_perturbation": section.timbre_perturbation,
                "content_encoder": CONTENT_ENCODER,
                "trainable_parameters": sum(p.numel() for p in trainable),
            },
        )

        step = 0
        wrapped.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, waves in enumerate(loader):
                waves = waves.to(device, dtype=torch.float32)
                batch = waves.shape[0]
                lengths = torch.full((batch,), waves.shape[1], device=device, dtype=torch.long)

                mel = mel_of(vendor, waves)
                frames = torch.full((batch,), mel.shape[-1], device=device, dtype=torch.long)
                waves_16k = torchaudio.functional.resample(waves, SAMPLE_RATE, CONTENT_RATE)

                original = _content_features(extractor, content_encoder, waves_16k, device)
                if perturber is not None:
                    perturbed_waves = perturber(waves, lengths)
                    perturbed_16k = torchaudio.functional.resample(
                        perturbed_waves, SAMPLE_RATE, CONTENT_RATE
                    )
                    perturbed = _content_features(
                        extractor, content_encoder, perturbed_16k, device
                    )
                else:
                    perturbed = original

                with torch.no_grad():
                    target_condition, _, _, _, _ = regulator(perturbed, ylens=frames)
                    prompt_condition, _, _, _, _ = regulator(original, ylens=frames)

                # Upstream draws the prompt length uniformly and zeroes it one time in ten,
                # so the model also learns to work with no reference at all.
                ceiling = (frames - 1).clamp(min=1)
                prompt_lengths = (torch.rand(batch, device=device) * ceiling).floor().long()
                zeroed = torch.rand(batch, device=device) < section.no_prompt_probability
                prompt_lengths[zeroed] = 0

                # The prompt region is conditioned on the UNPERTURBED content: it is the
                # reference the model is given, so its timbre must be intact.
                condition = target_condition.clone()
                for item in range(batch):
                    condition[item, : prompt_lengths[item]] = prompt_condition[
                        item, : prompt_lengths[item]
                    ]

                width = min(mel.shape[-1], condition.shape[1])
                style = _style_embeddings(style_encoder, waves_16k, device)
                loss_fn = flow.seed_loss if vocal.flow_enabled(config) else flow_matching_loss
                loss = loss_fn(
                    wrapped, mel[:, :, :width], frames.clamp(max=width),
                    prompt_lengths.clamp(max=width - 1), condition[:, :width], style,
                )
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(
                        step, total_steps,
                        {**flow.values(), "loss": float(loss.detach()), "epoch": epoch + 1.0,
                         "mean_prompt_frames": float(prompt_lengths.float().mean())},
                    )

        adapter = run_dir / "final_adapter"
        vocal.save(wrapped, config, adapter, average, lambda: wrapped.save_pretrained(str(adapter)))
        _adapter_metadata(adapter, base, config)
        log_event(
            "info", "complete", "Seed-VC LoRA training completed.",
            {"adapter": str(adapter), "base": str(base)},
        )


def generate_seedvc(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Convert the source recording into the reference voice.

    Preflights local paths in the core process, then dispatches to the isolated
    GPL-3.0 subprocess worker unless already running inside it.
    """
    section = config.seedvc
    if section.source_audio is None:
        dataset = SeedVcManifestDataset(config, seed=config.eval.seed)
        source_path = dataset.audio_path(0)
    else:
        source_path = section.source_audio
    if not source_path.is_file():
        raise ConfigError(f"Seed-VC generation source audio file is missing: {source_path}")
    reference_path = section.reference_audio
    if reference_path is None:
        raise ConfigError(
            "seedvc.reference_audio is required: the reference voice is the whole "
            "conditioning, and there is no prompt to substitute for it"
        )
    if not reference_path.is_file():
        raise ConfigError(f"Seed-VC reference audio file is missing: {reference_path}")
    _base_dir(config)
    vendor_root(config)
    _run_seedvc_worker("generate", config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)


def _generate_seedvc_inprocess(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Convert the source recording into the reference voice (inside isolated worker).

    This follows `inference.py` closely, and one part of it is easy to get wrong: the
    content encoder runs on each file SEPARATELY and the two *conditions* are
    concatenated. Concatenating the waveforms instead would hand the encoder a splice
    it was never trained on, and would tie the two files' frame counts together when
    they are meant to be independent.
    """
    import soundfile as sf
    import torch
    import torchaudio

    section = config.seedvc
    if section.source_audio is None:
        dataset = SeedVcManifestDataset(config, seed=config.eval.seed)
        source_path = dataset.audio_path(0)
        source_samples = dataset.samples
    else:
        source_path = section.source_audio
        source_samples = clip_samples(section.clip_frames)
    if not source_path.is_file():
        raise ConfigError(f"Seed-VC generation source audio file is missing: {source_path}")
    reference_path = section.reference_audio
    if reference_path is None:
        raise ConfigError(
            "seedvc.reference_audio is required: the reference voice is the whole "
            "conditioning, and there is no prompt to substitute for it"
        )
    if not reference_path.is_file():
        raise ConfigError(f"Seed-VC reference audio file is missing: {reference_path}")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    base = _base_dir(config)
    vendor = vendor_root(config)

    with upstream_context(config) as upstream:
        model, _settings = build_dit(upstream, base, device)
        style_encoder = build_style_encoder(upstream, base, device)
        vocoder = build_vocoder(upstream, base, device)
    extractor, content_encoder = build_content_encoder(device)

    def legacy(path):
        from peft import PeftModel

        model["cfm"] = PeftModel.from_pretrained(model["cfm"], str(_adapter_dir(path))).merge_and_unload()

    vocal.load(model["cfm"], config, legacy)
    cfm = model["cfm"].to(device).eval().requires_grad_(False)
    regulator = model["length_regulator"].eval()

    reference_samples = int(section.prompt_seconds * SAMPLE_RATE)
    reference = load_clip(reference_path, samples=reference_samples, offset=0)
    source = load_clip(source_path, samples=source_samples, offset=0)
    reference = reference.unsqueeze(0).to(device)
    source = source.unsqueeze(0).to(device)

    source_mel = mel_of(vendor, source)
    reference_mel = mel_of(vendor, reference)
    source_16k = torchaudio.functional.resample(source, SAMPLE_RATE, CONTENT_RATE)
    reference_16k = torchaudio.functional.resample(reference, SAMPLE_RATE, CONTENT_RATE)

    with vocal.stack(cfm, config), optimize_loaded_model(cfm, config, device=device, log_event=log_event, mode="generate"), torch.no_grad():
        source_content = _content_features(extractor, content_encoder, source_16k, device)
        reference_content = _content_features(
            extractor, content_encoder, reference_16k, device
        )
        source_frames = torch.tensor([source_mel.shape[-1]], device=device, dtype=torch.long)
        reference_frames = torch.tensor(
            [reference_mel.shape[-1]], device=device, dtype=torch.long
        )
        # Each file is regulated to its OWN mel length before the conditions meet.
        condition, _, _, _, _ = regulator(
            source_content, ylens=source_frames, n_quantizers=3
        )
        prompt_condition, _, _, _, _ = regulator(
            reference_content, ylens=reference_frames, n_quantizers=3
        )
        combined = torch.cat([prompt_condition, condition], dim=1)
        style = _style_embeddings(style_encoder, reference_16k, device)

        converted = cfm.inference(
            combined,
            torch.tensor([combined.shape[1]], device=device, dtype=torch.long),
            reference_mel, style, None, section.inference_steps,
            inference_cfg_rate=section.guidance_scale,
        )
        target = converted[0] if isinstance(converted, (tuple, list)) else converted
        # Drop the reference region: it was conditioning, not output.
        target = target[:, :, reference_mel.shape[-1] :]
        audio = vocoder(target.float())

    samples = audio.squeeze().detach().cpu().numpy()
    configured = config.eval.audio_output or (run_dir / "seedvc.wav")
    wav = configured if configured.suffix else configured / "seedvc.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), samples, SAMPLE_RATE, subtype="PCM_16")

    seconds = samples.shape[-1] / SAMPLE_RATE
    log_event(
        "info", "sample", "Seed-VC converted the recording.",
        {
            "path": str(wav), "source": str(source_path),
            "reference": str(reference_path), "seconds": round(seconds, 3),
            "source_frames": int(source_mel.shape[-1]),
            "reference_frames": int(reference_mel.shape[-1]),
            "steps": section.inference_steps,
            "guidance_scale": section.guidance_scale,
        },
    )
    update_metrics(1, 1, {"output": str(wav), "seconds": float(seconds)})
