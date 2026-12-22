"""Trainer and generation for Musika.

The objective is upstream's `train.py` `train_all`, restated term for term as documented in
vendor/Musika/UPSTREAM_NOTICE.md:

* per batch, real latent windows (both channels swapped with probability 1/2) and coordinates for the generator: a
  style vector shared by three anchors, interpolated, centred and cropped at one of three offsets;
* critic: `(mean(relu(1 - D(real))) + mean(relu(1 + D(fake)))) / 2 + gp_max_weight x (-switch) x R1`, where R1 is the
  batch mean of the squared gradient of `sum(D(real))` with respect to the real latents;
* the switch moves by 1e-4 per step towards -1 (full penalty) while the critic's margin `clip(mean D(real) - mean
  D(fake), 0, 2) / 2` exceeds 0.9 and towards 0 otherwise, updated before the critic loss reads it;
* generator: `-mean(D(fake))`, from the same forward pass: both networks step from the same critic;
* Keras 2 Adam (beta_1 0.5, beta_2 0.999, epsilon 1e-7 added to the uncorrected sqrt(v)) for both, at the configured
  learning rate, their moments and step count continued from the release; float32; no clipping;
* an exponential moving average of the generator's weights (decay 0.999) starting from the released generator, which
  is the model that generates, as upstream's `gen_ema` is.

Upstream trains under mixed float16 with loss scaling; loss scaling does not change the update, and float32 is used here.

Generation follows `utils.py` `generate`: truncated-normal anchors (bound `truncation`) with one style vector,
interpolated coordinates cut into consecutive windows, the EMA generator on each, the latents decoded per channel by
the second-stage and first-stage decoders into magnitude and phase, and `inverse_stft` to 44.1 kHz stereo.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.configs.musika import (
    ADAM_BETAS,
    ADAM_EPSILON,
    HOP,
    LATDEPTH,
    N_FFT,
    SAMPLE_RATE,
    SMALL_VARIANTS,
    SWITCH_RATE,
    SWITCH_STABLE,
    TIME_COMPRESSION,
    latent_length,
)
from arrietty.assets.musika import (
    AE_REPO,
    AE_SAFETENSORS,
    CODE,
    CRITIC_SAFETENSORS,
    GAN_REPOS,
    GENERATOR_EMA_SAFETENSORS,
    GENERATOR_SAFETENSORS,
    OPTIMIZER_SAFETENSORS,
    variant_dir,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"  # the generator EMA, which generates
GENERATOR_FILE = "generator.safetensors"
CRITIC_FILE = "critic.safetensors"
OPTIMIZER_FILE = "optimizer.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
GENERATION_BATCH = 64


class KerasAdam:
    """TF 2.10 `ResourceApplyAdam`: t = iterations + 1, alpha = lr sqrt(1 - b2^t) / (1 - b1^t),
    m += (g - m)(1 - b1), v += (g^2 - v)(1 - b2), w -= alpha m / (sqrt(v) + eps)."""

    def __init__(self, params: list[tuple[str, Any]], lr: float, *, state: dict[str, Any] | None = None, prefix: str = "",
                 betas: tuple[float, float] = ADAM_BETAS, eps: float = ADAM_EPSILON):
        import torch

        self.params, self.lr, (self.b1, self.b2), self.eps = params, lr, betas, eps
        self.iterations = int(state[f"{prefix}.iterations"][0]) if state is not None else 0
        self.m, self.v = {}, {}
        for name, param in params:
            if state is not None:
                self.m[name] = state[f"{prefix}.m.{name}"].to(param.device, param.dtype).clone()
                self.v[name] = state[f"{prefix}.v.{name}"].to(param.device, param.dtype).clone()
            else:
                self.m[name], self.v[name] = torch.zeros_like(param), torch.zeros_like(param)

    def step(self, grads: list[Any]) -> None:
        import torch

        t = self.iterations + 1
        alpha = self.lr * math.sqrt(1.0 - self.b2 ** t) / (1.0 - self.b1 ** t)
        with torch.no_grad():
            for (name, param), grad in zip(self.params, grads, strict=True):
                m, v = self.m[name], self.v[name]
                m.add_((grad - m) * (1.0 - self.b1))
                v.add_((grad * grad - v) * (1.0 - self.b2))
                param.sub_(alpha * m / (v.sqrt() + self.eps))
        self.iterations = t

    def state(self, prefix: str) -> dict[str, Any]:
        import torch

        out = {f"{prefix}.iterations": torch.tensor([self.iterations], dtype=torch.int64)}
        for name, _ in self.params:
            out[f"{prefix}.m.{name}"] = self.m[name].detach().float().cpu()
            out[f"{prefix}.v.{name}"] = self.v[name].detach().float().cpu()
        return out


def gradient_norm(grads: list[Any], *, network: str) -> float:
    """Measure a network's global gradient norm and reject non-finite values before its optimizer step."""
    import torch

    if not grads:
        raise ConfigError(f"Musika {network} produced no gradients")
    squared = torch.stack([grad.detach().float().norm(2).square() for grad in grads]).sum()
    value = float(squared.sqrt())
    if not math.isfinite(value):
        raise ConfigError(f"Musika {network} gradient norm is not finite")
    return value


def update_switch(switch: float, real_score: Any, fake_score: Any) -> float:
    """utils.py `update_switch`, in float32 like the TF variable."""
    import numpy as np

    margin = np.float32(real_score.float().mean().item()) - np.float32(fake_score.float().mean().item())
    certainty = np.float32(min(max(margin, np.float32(0.0)), np.float32(2.0))) / np.float32(2.0)
    rate = np.float32(SWITCH_RATE)
    new = np.float32(switch) - rate if certainty > np.float32(SWITCH_STABLE) else np.float32(switch) + rate
    return float(np.float32(max(min(new, np.float32(0.0)), np.float32(-1.0))))


def train_step(gen: Any, critic: Any, real: Any, coords: Any, switch: float, gp_max_weight: float) -> tuple[list[Any], list[Any], float, dict[str, Any]]:
    """`train_all` with both networks training: (critic grads, generator grads, new switch, loss terms)."""
    import torch
    import torch.nn.functional as F

    real = real.detach().requires_grad_(True)
    fake = gen(coords)
    real_score, fake_score = critic(real), critic(fake)
    switch = update_switch(switch, real_score.detach(), fake_score.detach())
    grad_real = torch.autograd.grad(real_score.sum(), real, create_graph=True)[0]
    loss_gp = grad_real.square().reshape(grad_real.shape[0], -1).sum(-1).mean()
    loss_dtr = F.relu(1.0 - real_score).mean()
    loss_dtf = F.relu(1.0 + fake_score).mean()
    loss_d = (loss_dtr + loss_dtf) / 2.0 + gp_max_weight * (-switch) * loss_gp
    loss_g = (-fake_score).mean()
    grads_d = torch.autograd.grad(loss_d, list(critic.parameters()), retain_graph=True)
    grads_g = torch.autograd.grad(loss_g, list(gen.parameters()))
    terms = {"loss_d": loss_d.detach(), "loss_d_real": loss_dtr.detach(), "loss_d_fake": loss_dtf.detach(), "gradient_penalty": loss_gp.detach(),
             "loss_g": loss_g.detach(), "real_score": real_score.detach().mean(), "fake_score": fake_score.detach().mean()}
    return list(grads_d), list(grads_g), switch, terms


class GeneratorEMA:
    """`tf.train.ExponentialMovingAverage(0.999)` over the generator's variables, shadow starting at their loaded values."""

    def __init__(self, gen: Any, decay: float):
        self.decay = decay
        self.shadow = {name: param.detach().clone() for name, param in gen.named_parameters()}

    def update(self, gen: Any) -> None:
        import torch

        with torch.no_grad():
            for name, param in gen.named_parameters():
                self.shadow[name].sub_((self.shadow[name] - param) * (1.0 - self.decay))


def swap_channels(latents: Any) -> Any:
    return torch_cat_channels(latents[..., LATDEPTH:], latents[..., :LATDEPTH])


def torch_cat_channels(first: Any, second: Any) -> Any:
    import torch

    return torch.cat([first, second], dim=-1)


def load_state(path: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    return load_file(str(path))


def release_root(config: RunConfig) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / AE_SAFETENSORS).is_file():
        raise ConfigError(f"Musika checkpoints are missing under {root}")
    return root


def build_autoencoder(root: Path, device: Any) -> Any:
    from arrietty.training.musika_runtime import build_autoencoder as build

    flat = load_state(root / AE_SAFETENSORS)
    state = {name: {k[len(name) + 1:]: v for k, v in flat.items() if k.split(".", 1)[0] == name} for name in ("enc", "enc2", "dec", "dec2")}
    return build(state, device)


def build_networks(config: RunConfig, device: Any, *, generator_state: dict[str, Any], critic_state: dict[str, Any] | None = None) -> SimpleNamespace:
    from arrietty.training.musika_runtime import Critic, Generator

    small = config.trainer.model_variant in SMALL_VARIANTS
    gen = Generator(small)
    gen.load_state_dict(generator_state, strict=True)
    critic = None
    if critic_state is not None:
        critic = Critic(small)
        critic.load_state_dict(critic_state, strict=True)
        critic = critic.to(device)
    return SimpleNamespace(gen=gen.to(device), critic=critic)


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def train_musika(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.musika_data import crop, epoch_order, prepare_arrays
    from arrietty.training.musika_runtime import training_coordinates

    section, trainer = config.musika, config.trainer
    device = torch.device(trainer.device)
    rng = _seed(config.eval.seed)
    generator = torch.Generator().manual_seed(config.eval.seed)
    root = release_root(config)
    ae = build_autoencoder(root, device)
    paths, arrays, seconds = prepare_arrays(ae, config, device, rng)
    del ae
    if not arrays:
        raise ConfigError(f"No Musika training array: every file needs more than {section.max_lat_len} latent rows "
                          f"({section.max_lat_len * TIME_COMPRESSION * HOP / SAMPLE_RATE:.1f} s) once cropped")
    nets = build_networks(config, device, generator_state=load_state(root / GENERATOR_SAFETENSORS),
                          critic_state=load_state(root / CRITIC_SAFETENSORS))
    gen, critic = nets.gen.train(), nets.critic.train()
    release = load_state(root / OPTIMIZER_SAFETENSORS)
    moments = release if section.restore_optimizer else None
    opt_g = KerasAdam(list(gen.named_parameters()), trainer.learning_rate, state=moments, prefix="generator")
    opt_d = KerasAdam(list(critic.named_parameters()), trainer.learning_rate, state=moments, prefix="critic")
    switch = float(release["switch"][0])
    ema = GeneratorEMA(gen, section.ema_decay)
    batch_size = max(1, trainer.batch_size)
    latlen = latent_length(trainer.model_variant)
    per_epoch = section.samples_per_epoch // batch_size
    total = per_epoch * trainer.epochs
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native Musika.", {
        "files": len(paths), "seconds": round(seconds, 1), "arrays": len(arrays), "steps": total, "batch_size": batch_size,
        "trainable_parameters": sum(p.numel() for p in gen.parameters()), "critic_parameters": sum(p.numel() for p in critic.parameters()),
        "switch": switch, "optimizer_iterations": opt_g.iterations,
    })
    step, started = 0, time.time()
    for epoch in range(1, trainer.epochs + 1):
        sums: dict[str, float] = {}
        for ids in epoch_order(len(arrays), section.samples_per_epoch, batch_size, rng):
            real = torch.stack([crop(arrays[i], latlen, rng) for i in ids]).to(device)
            if rng.random() <= 0.5:  # rand_channel_swap keeps the order when uniform() > 0.5
                real = swap_channels(real)
            coords = training_coordinates(batch_size, latlen, generator, device)
            grads_d, grads_g, switch, terms = train_step(gen, critic, real, coords, switch, section.gp_max_weight)
            values = {k: float(v) for k, v in terms.items()}
            if not all(math.isfinite(v) for v in values.values()):
                raise ConfigError(f"Musika losses are not finite at step {step + 1}: {values}")
            grad_norm_d = gradient_norm(grads_d, network="critic")
            grad_norm_g = gradient_norm(grads_g, network="generator")
            opt_d.step(grads_d)
            opt_g.step(grads_g)
            ema.update(gen)
            step += 1
            values.update(loss=values["loss_d"] + values["loss_g"], switch=switch, gp_weight=-switch * section.gp_max_weight,
                          grad_norm_critic=grad_norm_d, grad_norm_generator=grad_norm_g,
                          learning_rate_critic=float(opt_d.lr), learning_rate_generator=float(opt_g.lr))
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + value / max(1, per_epoch)
            update_metrics(step, total, {**values, "epoch": float(epoch)})
        text = " ".join(f"{k}={v:.4f}" for k, v in sums.items() if k != "loss")
        log_event("info", "epoch", f"Musika epoch {epoch}/{trainer.epochs}: loss={sums.get('loss', math.nan):.6f} {text}", sums)

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    metadata = {"variant": trainer.model_variant}
    save_file({k: v.detach().float().cpu().contiguous() for k, v in ema.shadow.items()}, str(final / ADAPTER_FILE), metadata={"format": "musika-generator-ema", **metadata})
    save_file({k: v.detach().float().cpu().contiguous() for k, v in gen.state_dict().items()}, str(final / GENERATOR_FILE), metadata={"format": "musika-generator", **metadata})
    save_file({k: v.detach().float().cpu().contiguous() for k, v in critic.state_dict().items()}, str(final / CRITIC_FILE), metadata={"format": "musika-critic", **metadata})
    optimizer = {**opt_g.state("generator"), **opt_d.state("critic"), "switch": torch.tensor([switch], dtype=torch.float32)}
    save_file(optimizer, str(final / OPTIMIZER_FILE), metadata={"format": "musika-optimizer", **metadata})
    repo, revision, _ = GAN_REPOS[trainer.model_variant]
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "musika", "variant": trainer.model_variant, "steps": step, "switch": switch,
        "base": f"{repo}@{revision}", "autoencoder": f"{AE_REPO[0]}@{AE_REPO[1]}", "code": f"{CODE[0]}@{CODE[1]}",
        "kind": "full fine-tune of the Musika generator and critic with upstream's GAN objective; the autoencoder is frozen",
        "generates_with": ADAPTER_FILE, "terms": "MIT (marcoppasini/musika LICENSE; model card tags on marcop/musika_*)",
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "Musika fine-tuned.", {"adapter": str(final), "steps": step, "train_seconds": round(time.time() - started, 1),
                                                         "peak_vram_gb": round(peak, 2), "switch": switch})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Musika fine-tuned generator ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def generator_for_generation(config: RunConfig, root: Path, device: Any) -> tuple[Any, Path | None]:
    adapter = None
    if config.eval.adapter_path is None:
        state = load_state(root / GENERATOR_EMA_SAFETENSORS)
    else:
        adapter = _adapter_dir(Path(config.eval.adapter_path))
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if settings.get("variant") != config.trainer.model_variant:
            raise ConfigError(f"The Musika adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
        state = load_state(adapter / ADAPTER_FILE)
    return build_networks(config, device, generator_state=state).gen.eval().requires_grad_(False), adapter


def chunk_count(samples: int, latlen: int) -> int:
    """Generator windows for `samples` of audio: each window is latlen x 4096 samples, plus the STFT's final 768.

    Upstream uses `seconds // 23 + 1`, which is enough for 256-step models but leaves `misc-small` (11.9 s windows)
    short of the asked length; the window count here is computed from the actual window length."""
    per_window = latlen * TIME_COMPRESSION * HOP
    return max(1, math.ceil(max(0, samples - (N_FFT - HOP)) / per_window))


def generate_latents(gen: Any, coords: Any) -> Any:
    import torch

    with torch.no_grad():
        return torch.cat([gen(coords[i:i + GENERATION_BATCH]) for i in range(0, coords.shape[0], GENERATION_BATCH)]).reshape(-1, 2 * LATDEPTH)


def generate_musika(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    from arrietty.training.musika_runtime import decode_stereo, generation_coordinates

    device = torch.device(config.trainer.device)
    root = release_root(config)
    ae = build_autoencoder(root, device)
    gen, adapter = generator_for_generation(config, root, device)
    latlen = latent_length(config.trainer.model_variant)
    samples = int(round(config.eval.duration_seconds * SAMPLE_RATE))
    chunks = chunk_count(samples, latlen)
    configured = config.eval.audio_output or (run_dir / "musika.wav")
    base = configured if configured.suffix else configured / "musika.wav"
    count = max(1, config.eval.candidate_count)
    outputs = []
    started = time.time()
    with optimize_loaded_model(gen, config, device=device, log_event=log_event, mode="generate"):
        for index in range(count):
            seed = config.eval.seed + index
            _seed(seed)
            coords = generation_coordinates(chunks, latlen, config.musika.truncation, torch.Generator().manual_seed(seed)).to(device)
            with torch.no_grad():
                wave = decode_stereo(ae, generate_latents(gen, coords))[:, :samples].float().cpu().numpy()
            output = base if count == 1 else base.with_name(f"{base.stem}_{index:02d}{base.suffix}")
            output.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output), wave.T, SAMPLE_RATE, subtype="PCM_16")
            outputs.append({"path": str(output), "seed": seed, "seconds": wave.shape[1] / SAMPLE_RATE,
                            "rms": float(np.sqrt(np.mean(np.square(wave)))), "peak": float(np.abs(wave).max())})
    payload = {"outputs": outputs, "adapter": str(adapter) if adapter else None, "windows": chunks, "truncation": config.musika.truncation,
               "seconds_taken": round(time.time() - started, 2)}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "Musika generated audio.", payload)
    update_metrics(1, 1, {"output": outputs[0]["path"], "rms": outputs[0]["rms"]})


def frechet_distance(a: Any, b: Any) -> float:
    """Frechet distance between Gaussian fits of two sets of row vectors (n, d)."""
    import numpy as np
    from scipy import linalg

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root, _ = linalg.sqrtm(cov_a @ cov_b, disp=False)
    return float(np.sum((mu_a - mu_b) ** 2) + np.trace(cov_a + cov_b - 2.0 * np.real(root)))
