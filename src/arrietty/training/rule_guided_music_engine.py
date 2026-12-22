"""Native training and SCG sampling bridge for Rule-Guided Music Diffusion.

The caller supplies the pinned upstream DiT, VAE and diffusion objects. This
module retains upstream's latent construction and diffusion loss, while only
LoRA parameters are optimized. Rules never enter the training objective.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.lora_utils import LoRALinear


@torch.no_grad()
def encode_latent_windows(
    piano_roll: torch.Tensor, vae: nn.Module, *, scale_factor: float,
    shift_size: int = 4,
) -> torch.Tensor:
    """Match upstream ``train_util.get_kl_input`` for a 2560-frame roll.

    The VAE's posterior mode (not a stochastic draw) is used, then 128-frame
    windows are extracted every ``16 * shift_size`` latent frames.
    """
    from taming.modules.distributions.distributions import DiagonalGaussianDistribution

    if piano_roll.ndim != 4 or piano_roll.shape[-2] != 128 or piano_roll.shape[-1] % 128:
        raise ConfigError("Rule-Guided piano roll must be B×C×128×(multiple of 128)")
    if shift_size < 1 or scale_factor <= 0:
        raise ConfigError("Rule-Guided shift_size and scale_factor must be positive")
    seconds = piano_roll.shape[-1] // 128
    segments = torch.cat(torch.chunk(piano_roll, seconds, dim=-1), dim=0)
    posterior = DiagonalGaussianDistribution(vae.encode_save(segments, range_fix=False))
    latent = torch.cat(torch.chunk(posterior.mode(), seconds, dim=0), dim=-1)
    latent = latent.permute(0, 1, 3, 2)
    if latent.shape[2] < 128 or latent.shape[3] != 16:
        raise ConfigError(f"Rule-Guided VAE produced incompatible latent shape {tuple(latent.shape)}")
    windows = latent.unfold(2, 128, 16 * shift_size).permute(0, 2, 1, 4, 3)
    return windows.contiguous().view(-1, 4, 128, 16).mul_(scale_factor).detach()


def train_lora_steps(
    *, model: nn.Module, vae: nn.Module, diffusion: Any,
    batches: Iterator[tuple[torch.Tensor, dict[str, torch.Tensor]]],
    evaluation_batches: Iterator[tuple[torch.Tensor, dict[str, torch.Tensor]]],
    steps: int, learning_rate: float, scale_factor: float,
    device: torch.device, on_step: Callable[[int, float], None] | None = None,
    on_evaluation: Callable[[float, float], None] | None = None,
    optimization_config: Any | None = None,
) -> list[float]:
    """Optimize upstream denoising loss over LoRA tensors only.

    The upstream ``diffusion.training_losses`` computes its epsilon/MSE (and
    optional variance) objective; no surrogate rule loss is introduced.
    """
    if steps < 1 or learning_rate <= 0:
        raise ConfigError("Rule-Guided steps and learning rate must be positive")
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any(not name.endswith((".lora_A", ".lora_B")) for name, _ in trainable):
        raise ConfigError("Rule-Guided training requires only LoRA tensors to be trainable")
    if not any(isinstance(module, LoRALinear) for module in model.modules()):
        raise ConfigError("Rule-Guided model has no injected LoRA layers")
    model.to(device).train()
    vae.to(device).eval()
    from arrietty.training.lora_utils import build_sota_optimizer, configured_optimizer

    if optimization_config is None:
        optimizer = build_sota_optimizer(model, lr=learning_rate)
    else:
        optimizer = configured_optimizer(model, optimization_config, lr=learning_rate, weight_decay=0.01)
    fixed_roll, fixed_conditions = next(evaluation_batches)
    fixed_latent = encode_latent_windows(fixed_roll.to(device), vae, scale_factor=scale_factor)
    fixed_labels = fixed_conditions["y"].to(device=device, dtype=torch.long)
    fixed_labels = fixed_labels.repeat_interleave(fixed_latent.shape[0] // fixed_labels.shape[0])
    fixed_t = torch.full((fixed_latent.shape[0],), diffusion.num_timesteps // 2,
                         device=device, dtype=torch.long)
    fixed_noise = torch.randn(fixed_latent.shape, generator=torch.Generator().manual_seed(1701)).to(device)

    def fixed_loss() -> float:
        model.eval()
        with torch.no_grad():
            value = diffusion.training_losses(
                model, fixed_latent, fixed_t, model_kwargs={"y": fixed_labels},
                noise=fixed_noise,
            )["loss"].mean()
        model.train()
        return float(value)

    before = fixed_loss()
    values: list[float] = []
    for step in range(1, steps + 1):
        roll, conditions = next(batches)
        latent = encode_latent_windows(roll.to(device), vae, scale_factor=scale_factor)
        if "y" not in conditions:
            raise ConfigError("Rule-Guided training batch is missing dataset class labels")
        labels = conditions["y"].to(device=device, dtype=torch.long)
        if latent.shape[0] % labels.shape[0]:
            raise ConfigError("Rule-Guided latent windows do not align with class labels")
        labels = labels.repeat_interleave(latent.shape[0] // labels.shape[0])
        t = torch.randint(0, diffusion.num_timesteps, (latent.shape[0],), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion.training_losses(model, latent, t, model_kwargs={"y": labels})["loss"].mean()
        if not torch.isfinite(loss):
            raise ConfigError(f"Rule-Guided diffusion loss is non-finite at step {step}")
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        values.append(value)
        if on_step is not None:
            on_step(step, value)
    after = fixed_loss()
    if on_evaluation is not None:
        on_evaluation(before, after)
    return values


def prepare_rule_targets(
    target_rules: dict[str, list[float] | list[int]], *, batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Apply the upstream vertical/horizontal density and histogram transforms."""
    if not target_rules or batch_size < 1:
        raise ConfigError("Rule-Guided SCG requires explicit rules and positive batch size")
    values = dict(target_rules)
    if "vertical_nd" in values or "horizontal_nd" in values:
        if "vertical_nd" not in values or "horizontal_nd" not in values:
            raise ConfigError("Rule-Guided note density requires both vertical and horizontal targets")
        vertical, horizontal = values.pop("vertical_nd"), values.pop("horizontal_nd")
        if len(vertical) != len(horizontal):
            raise ConfigError("Rule-Guided vertical/horizontal density lengths differ")
        values["note_density"] = list(vertical) + [float(item) / 5 for item in horizontal]
    from music_rule_guidance.rule_maps import LOSS_DICT

    result: dict[str, torch.Tensor] = {}
    for name, raw in values.items():
        if name not in LOSS_DICT or not isinstance(raw, list) or not raw:
            raise ConfigError(f"Rule-Guided unsupported or empty target rule: {name}")
        target = torch.as_tensor(raw, device=device)
        if not torch.isfinite(target).all():
            raise ConfigError(f"Rule-Guided non-finite target rule: {name}")
        if name == "pitch_hist":
            target = target.float() / (target.float().sum() + 1e-12)
        result[name] = target[None, :].repeat(batch_size, 1)
    return result


@torch.no_grad()
def sample_scg(
    *, model: nn.Module, vae: nn.Module, diffusion: Any,
    target_rules: dict[str, list[float] | list[int]],
    batch_size: int, class_label: int, num_candidates: int,
    scale_factor: float, device: torch.device,
    guidance_start: int = 750, guidance_end: int = 0,
    guidance_interval: int = 1, rule_weights: dict[str, float] | None = None,
) -> torch.Tensor:
    """Use upstream non-differentiable SCG to select DDPM proposals.

    This intentionally supports explicit target rules and SCG only. Classifier
    guidance and DiffCollage require additional published classifier assets.
    """
    from guided_diffusion.condition_functions import model_fn
    from guided_diffusion.midi_util import decode_sample_for_midi

    if not 0 <= class_label <= 2 or batch_size < 1 or num_candidates < 2:
        raise ConfigError("Rule-Guided class must be 0..2, batch positive, and SCG candidates >= 2")
    if not 0 <= guidance_end < guidance_start < diffusion.num_timesteps or guidance_interval < 1:
        raise ConfigError("Rule-Guided guidance schedule is outside the diffusion timesteps")
    rules = prepare_rule_targets(target_rules, batch_size=batch_size, device=device)
    weights = rule_weights or {}
    if set(weights) - set(rules) or any(value <= 0 for value in weights.values()):
        raise ConfigError("Rule-Guided SCG weights must be positive and name configured rules")
    model.to(device).eval()
    vae.to(device).eval()
    labels = torch.full((batch_size,), class_label, dtype=torch.long, device=device)
    wrapped = partial(model_fn, model=model, num_classes=3, class_cond=True, cfg=False, w=0)
    guidance = SimpleNamespace(schedule=True, t_start=guidance_start,
                               t_end=guidance_end, interval=guidance_interval)
    latent = diffusion.p_sample_loop(
        wrapped, (batch_size, 4, 128, 16), clip_denoised=False,
        model_kwargs={"rule": rules, "y": labels}, device=device, cond_fn=None,
        embed_model=vae, scale_factor=scale_factor, guidance_kwargs=guidance,
        scg_kwargs={"num_samples": num_candidates, **weights}, t_end=0,
        record=False, progress=False,
    )
    return decode_sample_for_midi(latent, embed_model=vae, scale_factor=scale_factor,
                                  threshold=-0.95)


def save_midi_batch(piano_rolls: torch.Tensor, output_dir: Path, *, class_label: int) -> list[Path]:
    from guided_diffusion.midi_util import save_piano_roll_midi

    output_dir.mkdir(parents=True, exist_ok=True)
    expected = [output_dir / f"sample_{index}_y_{class_label}.midi"
                for index in range(piano_rolls.shape[0])]
    if any(path.exists() for path in expected):
        raise ConfigError("Rule-Guided MIDI output already exists; choose an empty output directory")
    before = set(output_dir.glob("*.midi")) | set(output_dir.glob("*.mid"))
    rolls = piano_rolls.detach().cpu().numpy().transpose(0, 3, 1, 2)
    labels = torch.full((rolls.shape[0],), class_label, dtype=torch.long).numpy()
    save_piano_roll_midi(rolls, str(output_dir), fs=100, y=labels, save_ind=0)
    after = set(output_dir.glob("*.midi")) | set(output_dir.glob("*.mid"))
    outputs = sorted(after - before)
    if len(outputs) != rolls.shape[0]:
        raise ConfigError("Rule-Guided upstream MIDI writer did not produce one file per sample")
    return outputs
