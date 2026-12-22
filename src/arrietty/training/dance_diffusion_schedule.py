"""The Dance Diffusion forward process and training target.

This module exists because both halves of the objective have to be written out, and
both are easy to get wrong in a way that raises nothing.

**The target is v, not epsilon.** The checkpoint and scheduler use velocity prediction,
so the target is `alpha * noise - sigma * sample`. Training against epsilon optimizes a
different objective and produces an incompatible adapter.

**There is no `add_noise` to borrow.** `IPNDMScheduler` does not implement it, so the
forward process is written here. The scheduler's own `betas` are
`sin(t * pi / 2) ** 2`, so
`sigma = sqrt(beta) = sin(t * pi / 2)` and `alpha = cos(t * pi / 2)`.
"""

from __future__ import annotations

import math
from typing import Any


def alpha_sigma(timesteps: Any) -> tuple[Any, Any]:
    """The cosine schedule, for `t` in [0, 1]: at t=0 all signal, at t=1 all noise."""
    import torch

    angle = timesteps * (math.pi / 2)
    return torch.cos(angle), torch.sin(angle)


def add_noise(sample: Any, noise: Any, timesteps: Any) -> Any:
    """`alpha * x + sigma * noise`, broadcast over (batch, channels, samples)."""
    alpha, sigma = alpha_sigma(timesteps)
    shape = (-1,) + (1,) * (sample.dim() - 1)
    return alpha.view(shape) * sample + sigma.view(shape) * noise


def velocity(sample: Any, noise: Any, timesteps: Any) -> Any:
    """The v target: `alpha * noise - sigma * x`."""
    alpha, sigma = alpha_sigma(timesteps)
    shape = (-1,) + (1,) * (sample.dim() - 1)
    return alpha.view(shape) * noise - sigma.view(shape) * sample


def target_error(model_output: Any, sample: Any, noise: Any, timesteps: Any) -> dict[str, float]:
    """Return errors against both candidate targets to distinguish v prediction.

    Returning both values preserves the magnitude and ratio of the comparison.
    """
    import torch

    epsilon_error = float(torch.mean((model_output - noise) ** 2))
    v_error = float(torch.mean((model_output - velocity(sample, noise, timesteps)) ** 2))
    return {"epsilon": epsilon_error, "v": v_error}
