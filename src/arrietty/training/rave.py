"""Trainer and timbre transfer for RAVE (the IIL fork of acids-ircam/RAVE, vendored and imported).

Training is the fork's transfer learning (`scripts/train.py --transfer_ckpt <release> --config <release config.gin>
--config transfer.gin`), restated as a loop over the vendored modules - Lightning's Trainer, its callbacks and the
TensorBoard logger are not used, and every term below is `RAVE.training_step`'s:

* the model is `rave.RAVE()` from the release's `config.gin` with transfer.gin's bindings (`phase_1_duration` = the
  configured reconstruction-only steps, `freeze_encoder = False`), and every tensor of the release loaded into it;
* `WarmupCallback`: before each batch, `warmed_up` becomes true once `phase_1_duration` batches have run;
  `BetaWarmupCallback` (the config's initial value, target and length, log interpolation): the KL weight for batch s
  (1-based) is `exp((1 - s/len) log initial + s/len log target)` until `len`, then the target;
* `run_model`: PQMF bands -> encoder -> reparametrised latent -> decoder, both signals cropped to the receptive field the
  release stores, the waveform recovered through the inverse PQMF;
* generator loss: `multiband_spectral_distance` + `fullband_spectral_distance` (`AudioDistanceV1`: relative L2 of
  magnitudes plus L1 of log magnitudes over five STFT scales, random crop as the config sets it), `regularization` =
  KL x beta x 2048 / block size, and once warmed up `feature_matching` = 20 x mean relative L1 over discriminator features
  (the first skipped) and `adversarial` = hinge `-mean(D(y))` over the discriminator's scales. The sum weights each term
  again by `weights.get(name, 1)`, so feature matching counts 20 x 20 - as upstream sums it;
* once warmed up, a batch whose per-epoch index is divisible by `update_discriminator_every` (4) updates only the
  discriminator on the hinge loss `mean(relu(1 - D(x))) + mean(relu(1 + D(y)))`; every other batch updates only the
  encoder and decoder;
* Adam (0.5, 0.9): encoder + decoder at `trainer.learning_rate` (upstream 1e-3) with `LinearLR(1.0 -> 0.1, total_iters =
  phase_1_duration)` stepped after every batch; discriminator at `rave.discriminator_learning_rate` (1e-4). No gradient
  clipping, float32 with TF32 matrix multiplies (`set_float32_matmul_precision('high')`).

The fixed-example loss is the full-band plus multi-band spectral distance (no random crop) of the posterior mean's
reconstruction on the first training chunks, in eval mode - how generation runs.

Timbre transfer follows `scripts/generate.py` (`model.forward` on the whole file at the model's rate), except that the
latent is the posterior mean unless `rave.temperature` > 0 (`forward` samples it), and the source is padded to a whole
number of blocks and the output cut back to the source's length.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.rave import BETAS, SAMPLE_RATE
from arrietty.assets.rave import CODE, CONFIG_GIN, MODEL_REPO, MODEL_SAFETENSORS, TERMS, variant_dir
from arrietty.training.rave_data import draw_example, epoch_batches, load_audio, prepare_chunks, read_clips, split_indices
from arrietty.training.rave_runtime import activated, build_model, encode_mean, load_vendor, spectral_distance, vendor_root

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FIXED_CHUNKS = 4


def _seed(seed: int) -> tuple[random.Random, Any]:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed), np.random.default_rng(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No RAVE fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def beta_for_step(step: int, initial: float, target: float, length: int, log: bool = True) -> float:
    """`BetaWarmupCallback.on_train_batch_start` for 1-based batch `step`."""
    if step >= length:
        return target
    ratio = step / length
    if log:
        return math.exp(math.log(initial) * (1 - ratio) + math.log(target) * ratio)
    return min(ratio * (target - initial) + initial, target)


def generator_and_discriminator_losses(model: Any, x: Any, warmed_up: bool, beta_factor: float) -> tuple[dict[str, Any], Any]:
    """`RAVE.training_step` up to the optimisation: (weighted generator terms, discriminator loss)."""
    import torch

    x_raw, y_raw, x_multiband, y_multiband, _, _, reg = model.run_model(x)
    terms: dict[str, Any] = {}
    for k, v in model.multiband_audio_distance(x_multiband, y_multiband).items():
        terms[f"multiband_{k}"] = model.weights["multiband_audio_distance"] * v
    for k, v in model.audio_distance(x_raw, y_raw).items():
        terms[f"fullband_{k}"] = model.weights["audio_distance"] * v
    loss_dis = torch.tensor(0.0).to(x_raw)
    if warmed_up:
        features = model.discriminator(torch.cat([x_raw, y_raw], 0))
        feature_real, feature_fake = model.split_features(features)
        feature_matching, loss_adv = 0.0, 0.0
        skip = model.num_skipped_features
        for scale_real, scale_fake in zip(feature_real, feature_fake):
            feature_matching = feature_matching + sum(map(model.feature_matching_fun, scale_real[skip:], scale_fake[skip:])) / len(scale_real[skip:])
            _dis, _adv = model.gan_loss(scale_real[-1], scale_fake[-1])
            loss_dis = loss_dis + _dis
            loss_adv = loss_adv + _adv
        feature_matching = feature_matching / len(feature_real)
    if reg.item():
        terms["regularization"] = reg * beta_factor * 2048 / model.block_size
    if warmed_up:
        terms["feature_matching"] = model.weights["feature_matching"] * feature_matching
        terms["adversarial"] = model.weights["adversarial"] * loss_adv
    return terms, loss_dis


def fixed_loss(model: Any, distance: Any, chunks: Any, device: Any) -> float:
    """Full-band + multi-band spectral distance of the posterior mean's reconstruction, eval mode, no random crop."""
    import torch

    was = model.training
    model.eval()
    total = 0.0
    with torch.no_grad():
        for chunk in chunks:
            x = torch.from_numpy(chunk[None, None]).to(device)
            h, x_mb = model.encode(x, return_mb=True)
            z = model.encoder.params(h)[0]
            y_mb = model.decoder(z)
            y = model.decode(z)
            n = min(x.shape[-1], y.shape[-1])
            total += float(distance(x[..., :n], y[..., :n])["spectral_distance"])
            if model.output_mode == "pqmf":  # [1, bands, t]: MultiScaleSTFT folds the bands into the batch, as in training
                m = min(x_mb.shape[-1], y_mb.shape[-1])
                total += float(distance(x_mb[..., :m], y_mb[..., :m])["spectral_distance"])
    model.train(was)
    return total / len(chunks)


def train_rave(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

    section = config.rave
    variant = config.trainer.model_variant
    device = torch.device(config.trainer.device)
    rng, np_rng = _seed(config.eval.seed)
    torch.set_float32_matmul_precision("high")
    upstream = load_vendor(vendor_root(config))
    release = variant_dir(config.trainer.checkpoints_dir, variant)
    bindings = {"RAVE.phase_1_duration": section.phase_1_steps, "RAVE.freeze_encoder": False, "BetaWarmupCallback.warmup_len": 20000}
    model, facts = build_model(upstream, release / CONFIG_GIN, load_file(str(release / MODEL_SAFETENSORS)), bindings=bindings, device=device)
    model.train()
    # Checkpoint the decoder's stateless convolutions without replaying the
    # encoder's batch statistics or the decoder's instance-normalization state.
    blocks = tuple(
        module for module in model.decoder.modules()
        if type(module).__name__ in {"ResidualLayer", "DilatedUnit"}
    )
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=blocks):
        if model.sr != SAMPLE_RATE:
            raise ConfigError(f"RAVE release {variant} runs at {model.sr} Hz, not {SAMPLE_RATE}")
        if section.n_signal % facts["block_size"]:
            raise ConfigError(f"rave.n_signal must be a multiple of the block size {facts['block_size']}")

        started = time.time()
        chunks, stats = prepare_chunks(read_clips(config), model.sr)
        train_ids, validation_ids = split_indices(len(chunks))
        batch_size = max(1, config.trainer.batch_size)
        if len(train_ids) < batch_size:
            raise ConfigError(f"RAVE holds {len(train_ids)} training chunks, fewer than one batch of {batch_size} (drop_last)")
        prep_seconds = time.time() - started

        gen_params = list(model.encoder.parameters()) + list(model.decoder.parameters())
        dis_params = list(model.discriminator.parameters())
        gen_opt = torch.optim.Adam(gen_params, config.trainer.learning_rate, BETAS)
        dis_opt = torch.optim.Adam(dis_params, section.discriminator_learning_rate, BETAS)
        scheduler = torch.optim.lr_scheduler.LinearLR(gen_opt, start_factor=1.0, end_factor=0.1, total_iters=model.warmup)
        beta = facts["beta_warmup"]
        distance = spectral_distance(upstream, model.sr, device)
        fixed = chunks[train_ids[:FIXED_CHUNKS]]
        held_out = chunks[validation_ids[:FIXED_CHUNKS]]
        with activated(upstream):
            before, held_before = fixed_loss(model, distance, fixed, device), fixed_loss(model, distance, held_out, device)
        batches_per_epoch = len(train_ids) // batch_size
        steps = max(1, config.trainer.epochs * batches_per_epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        log_event("info", "launch", "Launching arrietty-native RAVE transfer learning.", {
            **stats, "train_chunks": len(train_ids), "validation_chunks": len(validation_ids), "prep_seconds": round(prep_seconds, 1),
            "steps": steps, "batch_size": batch_size, "batches_per_epoch": batches_per_epoch, "phase_1_steps": model.warmup,
            "trainable_parameters": sum(p.numel() for p in gen_params + dis_params if p.requires_grad),
            "generator_parameters": sum(p.numel() for p in gen_params), "discriminator_parameters": sum(p.numel() for p in dis_params),
            "block_size": facts["block_size"], "weights": facts["weights"], "beta_warmup": beta,
            "fixed_spectral_loss_before": round(before, 5), "held_out_spectral_loss_before": round(held_before, 5),
        })

        started = time.time()
        step, window, dis_updates = 0, [], 0
        with activated(upstream):
            while step < steps:
                for batch_idx, ids in enumerate(epoch_batches(train_ids, batch_size, rng)):
                    if step >= steps:
                        break
                    warmed_up = step >= model.warmup
                    model.warmed_up = warmed_up
                    beta_factor = beta_for_step(step + 1, beta["initial_value"], beta["target_value"], int(beta["warmup_len"]), bool(beta["log"]))
                    model.beta_factor = beta_factor
                    model.encoder.set_warmed_up(warmed_up and model.freeze_encoder)
                    model.decoder.set_warmed_up(warmed_up)
                    x = torch.from_numpy(np.stack([draw_example(chunks[i], section.n_signal, model.sr, section.allpass_p, rng, np_rng) for i in ids])).to(device)
                    terms, loss_dis = generator_and_discriminator_losses(model, x, warmed_up, beta_factor)
                    if not (batch_idx % model.update_discriminator_every) and warmed_up:
                        dis_opt.zero_grad()
                        loss_dis.backward()
                        dis_opt.step()
                        dis_updates += 1
                        kind = "discriminator"
                        value = float(loss_dis.detach())
                    else:
                        gen_opt.zero_grad()
                        total = 0.0
                        for k, v in terms.items():
                            total = total + v * model.weights.get(k, 1.0)
                        if not torch.isfinite(total):
                            raise ConfigError(f"RAVE generator loss is not finite at step {step + 1}")
                        total.backward()
                        gen_opt.step()
                        kind = "generator"
                        value = float(total.detach())
                    scheduler.step()
                    step += 1
                    metrics = {"loss": value, "learning_rate": scheduler.get_last_lr()[0], "beta_factor": beta_factor,
                               **{k: float(v.detach()) for k, v in terms.items()}}
                    if warmed_up:
                        metrics["loss_dis"] = float(loss_dis.detach())
                    update_metrics(step, steps, metrics)
                    if kind == "generator":
                        window.append(float(sum(float(v.detach()) for k, v in terms.items() if "spectral_distance" in k)))
                    if step % max(1, config.trainer.log_every) == 0 or step == steps:
                        spectral = sum(window) / len(window) if window else math.nan
                        log_event("info", "step", f"RAVE step {step}/{steps}: spectral={spectral:.5f} {kind}_loss={value:.5f}",
                                  {"spectral": spectral, "phase": 2 if warmed_up else 1})
                        window = []
            train_seconds = time.time() - started
            after, held_after = fixed_loss(model, distance, fixed, device), fixed_loss(model, distance, held_out, device)

        final = run_dir / "final_adapter"
        final.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().float().cpu().contiguous() if v.is_floating_point() else v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                  str(final / ADAPTER_FILE), metadata={"format": "rave-state-dict", "variant": variant})
        (final / CONFIG_GIN).write_bytes((release / CONFIG_GIN).read_bytes())
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        (final / ADAPTER_CONFIG).write_text(json.dumps({
            "backend": "rave", "variant": variant, "base": f"{MODEL_REPO[0]}@{MODEL_REPO[1]} checkpoints/{variant}",
            "code": f"{CODE[0]}@{CODE[1]}", "steps": steps, "discriminator_updates": dis_updates, "phase_1_steps": model.warmup,
            "fixed_spectral_loss_before": before, "fixed_spectral_loss_after": after,
            "held_out_spectral_loss_before": held_before, "held_out_spectral_loss_after": held_after,
            "kind": "full fine-tune of RAVE's encoder, decoder and discriminator (the fork's transfer learning)", "terms": TERMS,
        }, indent=2), encoding="utf-8")
        log_event("info", "complete", "RAVE fine-tuned.", {
            "adapter": str(final), "steps": steps, "discriminator_updates": dis_updates, "train_seconds": round(train_seconds, 1),
            "peak_vram_gb": round(peak, 2), "fixed_spectral_loss_before": round(before, 5), "fixed_spectral_loss_after": round(after, 5),
            "held_out_spectral_loss_before": round(held_before, 5), "held_out_spectral_loss_after": round(held_after, 5)})


def load_model_for_generation(config: RunConfig, device: Any) -> tuple[Any, Any, Path | None]:
    from safetensors.torch import load_file

    upstream = load_vendor(vendor_root(config))
    release = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if config.eval.adapter_path is None:
        model, _ = build_model(upstream, release / CONFIG_GIN, load_file(str(release / MODEL_SAFETENSORS)), device=device)
        return model.eval(), upstream, None
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The RAVE adapter was trained from {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    model, _ = build_model(upstream, adapter / CONFIG_GIN, load_file(str(adapter / ADAPTER_FILE)), device=device)
    return model.eval(), upstream, adapter


def transfer(model: Any, audio: Any, device: Any, temperature: float = 0.0, generator: Any = None) -> tuple[Any, dict[str, Any]]:
    """Encode and decode one mono recording at the model's rate: (float32 samples of the source's length, facts)."""
    import numpy as np
    import torch

    block = int(model.block_size)
    if len(audio) < block:
        raise ConfigError(f"The RAVE source is shorter than one block ({block} samples)")
    padded = int(math.ceil(len(audio) / block) * block)
    x = torch.from_numpy(np.pad(audio, (0, padded - len(audio))).astype(np.float32))[None, None].to(device)
    with torch.no_grad():
        z = encode_mean(model, x, temperature, generator)
        y = model.decode(z)[0, 0, :len(audio)]
    return y.float().cpu().numpy(), {"latent_frames": int(z.shape[-1]), "latent_size": int(z.shape[1]), "block_size": block}


def generate_rave(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    section = config.rave
    if section.source_path is None:
        raise ConfigError("rave.source_path is required: RAVE re-synthesises a recording through the model")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, upstream, adapter = load_model_for_generation(config, device)
    audio = load_audio(Path(section.source_path), model.sr)
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    with activated(upstream):
        wave, facts = transfer(model, audio, device, section.temperature, generator)
    configured = config.eval.audio_output or (run_dir / "rave.wav")
    output = configured if configured.suffix else configured / "rave.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(wave, -1.0, 1.0), model.sr, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / model.sr, "source_seconds": len(audio) / model.sr, "sample_rate": model.sr,
               "adapter": str(adapter) if adapter else None, "temperature": section.temperature,
               "rms": float(np.sqrt(np.mean(np.square(wave)))), "peak": float(np.abs(wave).max()), **facts}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "RAVE re-synthesised the source in the model's timbre.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
