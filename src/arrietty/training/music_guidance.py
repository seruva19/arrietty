"""Scoped projected guidance for the CFG layouts used by the music samplers."""

from contextlib import contextmanager

from arrietty.config_base import ConfigError


class Guidance:
    def __init__(self, section):
        self.enabled = getattr(section, "apg_enabled", False)
        self.previous = None

    def delta(self, positive, negative):
        from arrietty.training.multilora import projected_guidance

        delta, self.previous = projected_guidance(positive, positive - negative, self.previous)
        return delta.to(positive)

    def mix(self, positive, negative, scale):
        if not self.enabled:
            return negative + scale * (positive - negative)
        return positive + (scale - 1) * self.delta(positive, negative)


@contextmanager
def projected_sampler(module, section, layout):
    """Replace only the unconditional velocity so the original solver still applies its CFG scale."""
    guidance = Guidance(section)
    if not guidance.enabled or (layout == "tangoflux" and getattr(section, "guidance_scale", 2) <= 1):
        yield
        return
    import torch

    pending = None

    def sequential(_, args, kwargs, output):
        nonlocal pending
        # Both samplers reuse x across the two CFG calls. The block sampler
        # also writes paired text and context caches outside the ODE steps.
        if layout == "diffrhythm2" and "time" in kwargs:
            time = kwargs["time"]
            if (time < 0).all() or (time == 1).all():
                pending = None
                guidance.previous = None
                return
        value = output[0] if isinstance(output, tuple) else output
        if not isinstance(value, torch.Tensor):
            return
        x = kwargs["x"]
        if pending is None or pending[0] is not x:
            pending = x, value
            return
        positive = pending[1]
        pending = None
        negative = positive - guidance.delta(positive, value)
        return (negative, *output[1:]) if isinstance(output, tuple) else negative

    def batched(output):
        values = output[0] if isinstance(output, tuple) else output
        if values.shape[0] % 2:
            raise ConfigError("Projected guidance requires both CFG branches")
        first, second = values.chunk(2)
        positive, negative = (first, second) if layout == "audiox" else (second, first)
        negative = positive - guidance.delta(positive, negative)
        result = torch.cat((positive, negative) if layout == "audiox" else (negative, positive))
        return (result, *output[1:]) if isinstance(output, tuple) else result

    if layout == "audiox":
        if section.cfg_scale == 1:
            yield
            return
        original = module._forward
        local = "_forward" in vars(module)
        module._forward = lambda *args, **kwargs: batched(original(*args, **kwargs))
        try:
            yield
        finally:
            if local:
                module._forward = original
            else:
                del module._forward
        return

    if layout == "tangoflux":
        handle = module.register_forward_hook(lambda _, args, output: batched(output))
    else:
        handle = module.register_forward_hook(sequential, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
