"""LoRA-Pro equivalent gradients (arXiv:2407.18242)."""

import math
from typing import Any

import torch

from arrietty.config_base import ConfigError


def _positive(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ConfigError(f"LoRA-Pro {name} must be finite and positive")


def _check_matrices(*values):
    if any(not isinstance(t, torch.Tensor) or t.ndim != 2 or not t.numel()
           or not t.is_floating_point() or t.device != values[0].device for t in values):
        raise ConfigError("Expected nonempty floating matrices on the same device")


def _finite(*values):
    if not all(torch.isfinite(t).all() for t in values):
        raise ConfigError("Non-finite LoRA-Pro matrix")


def _solve_dtype(device):
    # A small ridge can disappear entirely when added to a float32 Gram matrix.
    return torch.float64 if device.type in ("cpu", "cuda") else torch.float32


def _eigh(matrix):
    if not torch.allclose(matrix, matrix.T):
        raise ConfigError("Sylvester coefficients must be symmetric")
    try:
        values, vectors = torch.linalg.eigh(matrix)
    except torch.linalg.LinAlgError as exc:
        raise ConfigError("Sylvester eigendecomposition failed") from exc
    _finite(values)
    if (values <= 0).any():
        raise ConfigError("Sylvester coefficients must be positive definite")
    return values, vectors


def solve_sylvester_spd(m_left: torch.Tensor, m_right: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve L X + X R = C in the eigenbases of L and R."""
    _check_matrices(m_left, m_right, rhs)
    n, m = rhs.shape
    if m_left.shape != (n, n) or m_right.shape != (m, m):
        raise ConfigError("Incompatible Sylvester matrix dimensions")
    with torch.autocast(rhs.device.type, enabled=False):
        left, right, c = (t.to(_solve_dtype(rhs.device)) for t in (m_left, m_right, rhs))
        _finite(left, right, c)
        d, u = _eigh(left)
        e, v = _eigh(right)
        result = u @ ((u.T @ c @ v) / (d[:, None] + e)) @ v.T
        result = result.to(rhs.dtype)
        _finite(result)
        return result


def _check_pair(a, b, scaling):
    _positive("scaling", scaling)
    _check_matrices(a, b)
    if a.shape[0] != b.shape[1]:
        raise ConfigError("LoRA factor ranks must match")


def lora_pro_equivalent_gradients(lora_a, lora_b, grad_a, grad_b, *, scaling=1.0, eps=1e-6,
                                  return_sylvester=False):
    _positive("eps", eps)
    _check_pair(lora_a, lora_b, scaling)
    _check_matrices(lora_a, grad_a, grad_b)
    if grad_a.shape != lora_a.shape or grad_b.shape != lora_b.shape:
        raise ConfigError("LoRA gradient shapes must match the factors")
    with torch.autocast(lora_a.device.type, enabled=False):
        a, b, ga, gb = (t.to(_solve_dtype(lora_a.device)) for t in (lora_a, lora_b, grad_a, grad_b))
        _finite(a, b, ga, gb)
        ridge = torch.eye(a.shape[0], device=a.device, dtype=a.dtype) * eps
        left, right = b.T @ b + ridge, a @ a.T + ridge
        # Solve on the rank dimension without materializing either inverse.
        try:
            pre_a = torch.linalg.solve(left, ga) / scaling / scaling
            pre_b = torch.linalg.solve(right, gb.T).T / scaling / scaling
            correction = torch.linalg.solve(left, b.T @ pre_b)
        except torch.linalg.LinAlgError as exc:
            raise ConfigError("Singular LoRA-Pro Gram matrix") from exc
        x = solve_sylvester_spd(left, right, -(pre_a @ a.T))
        out_a = (pre_a + x @ a).to(lora_a.dtype)
        out_b = (pre_b - b @ (x + correction)).to(lora_b.dtype)
        _finite(out_a, out_b)
        return (out_a, out_b, x.to(lora_a.dtype)) if return_sylvester else (out_a, out_b)


def active_lora_factors(module, *, peft_config=None):
    """Read a native pair or a single active PEFT linear adapter."""
    a, b = module.lora_A, module.lora_B
    if isinstance(a, torch.Tensor):
        return a, b, module.scaling
    active = getattr(module, "active_adapters", getattr(module, "active_adapter", None))
    if isinstance(active, str):
        active = [active]
    if not isinstance(active, (tuple, list)) or len(active) != 1:
        raise ConfigError("Expected one active LoRA adapter")
    key = active[0]
    config = (peft_config or {}).get(key)
    init = getattr(config, "init_lora_weights", getattr(module, "init_lora_weights", None))
    if isinstance(init, str) and init.lower().startswith("pissa"):
        raise ConfigError("PiSSA initialization is unsupported")
    if key in getattr(module, "lora_magnitude_vector", {}):
        raise ConfigError("DoRA magnitude vectors are unsupported")
    return a[key].weight, b[key].weight, module.scaling[key]


def discover_lora_pro_pairs(model):
    pairs = []
    seen = set()
    factors = set()
    for name, module in model.named_modules():
        if getattr(module, "disable_adapters", False) is True or getattr(module, "adapters_enabled", True) is False:
            continue
        if (getattr(module, "kind", None) in ("lokr", "loha", "oft", "lora_xs", "dora_rows", "dora")
                or any(hasattr(module, attr) for attr in ("lokr_w1", "hada_w1_a", "oft_R"))):
            raise ConfigError(f"Incompatible LoRA-Pro adapter at {name}")
        if not hasattr(module, "lora_A") and not hasattr(module, "lora_B"):
            continue
        if hasattr(module, "initial_A") or hasattr(module, "magnitude"):
            raise ConfigError(f"LoRA-Pro does not support PiSSA or DoRA at {name}")
        try:
            a, b, scaling = active_lora_factors(module, peft_config=getattr(model, "peft_config", None))
        except (KeyError, AttributeError, TypeError) as exc:
            raise ConfigError(f"Invalid active LoRA factors at {name}") from exc
        _check_pair(a, b, scaling)
        key = (id(a), id(b), float(scaling))
        if key in seen:
            continue
        if a is b or id(a) in factors or id(b) in factors:
            raise ConfigError(f"Conflicting shared LoRA-Pro factors at {name}")
        seen.add(key)
        factors.update((id(a), id(b)))
        pairs.append((name, module, a, b, scaling))
    if not pairs:
        raise ConfigError("LoRA-Pro requires at least one active LoRA pair")
    return pairs


@torch.no_grad()
def apply_lora_pro_gradients(model, *, eps=1e-6) -> dict[str, Any]:
    _positive("eps", eps)
    pairs = discover_lora_pro_pairs(model)
    staged = []
    flops = 0
    for _, _, a, b, scale in pairs:
        if a.grad is None or b.grad is None:
            _finite(*(g for g in (a.grad, b.grad) if g is not None))
            continue
        ga, gb = lora_pro_equivalent_gradients(a, b, a.grad, b.grad, scaling=scale, eps=eps)
        staged.append((a.grad, b.grad, ga, gb))
        # Two symmetric eigensolves and four rank-square basis transforms.
        flops += 26 * a.shape[0] ** 3
    for grad_a, grad_b, ga, gb in staged:
        grad_a.copy_(ga)
        grad_b.copy_(gb)
    return dict(paired_layers=len(pairs), updated_layers=len(staged), max_rank=max(p[2].shape[0] for p in pairs),
                sylvester_flops_estimate=flops, extra_state_bytes=0, eps=float(eps))


class LoRAProOptimizer(torch.optim.Optimizer):
    """Keep the inner optimizer's groups and checkpoint format intact."""

    def __init__(self, inner, model, *, eps=1e-6):
        _positive("eps", eps)
        discover_lora_pro_pairs(model)
        # Initialize Optimizer hooks before delegating group additions.
        super().__init__([dict(group) for group in inner.param_groups], inner.defaults)
        self.inner, self.model, self.eps = inner, model, eps
        self._sync_state()
        self._arrietty_loraplus_summary = getattr(inner, "_arrietty_loraplus_summary", None)

    def _sync_state(self):
        self.param_groups = self.inner.param_groups
        self.state = self.inner.state
        self.defaults = self.inner.defaults

    def add_param_group(self, param_group):
        if not hasattr(self, "inner"):
            return super().add_param_group(param_group)
        return self.inner.add_param_group(param_group)

    def zero_grad(self, set_to_none=True):
        return self.inner.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, state_dict):
        self.inner.load_state_dict(state_dict)
        self._sync_state()

    def step(self, closure=None):
        if closure is None:
            self.last_stats = apply_lora_pro_gradients(self.model, eps=self.eps)
            return self.inner.step()

        def transformed_closure():
            loss = closure()
            self.last_stats = apply_lora_pro_gradients(self.model, eps=self.eps)
            return loss

        return self.inner.step(transformed_closure)
