"""Importing the vendored RAVE (the IIL fork, with its cached_conv) and building a model from a checkpoint's config.gin.

The vendored tree requires these isolated import and compatibility adaptations:

* The tree is two top-level packages with generic names, `rave` and `cached_conv`. They are imported once with the vendor
  directory on `sys.path`, then removed from `sys.modules` and `sys.path`, and put back only inside `activated()` (gin's
  dynamic registration resolves `rave.blocks.GeneratorV2` and `cc.Conv1d` by module name while a config is parsed and the
  model is built).
* `rave/core.py` imports `GPUtil` (for `setup_gpu`, which this backend never calls) and `rave/dataset.py` / `transforms.py`
  import `udls` (the LMDB example format of upstream's preprocessing, which this backend does not use); neither is
  installed, so empty stand-in modules are present during the import only. `rave.dataset` must import: the checkpoints'
  config.gin binds `dataset.split_dataset.max_residual`.
* `rave/pqmf.py` imports `scipy.signal.kaiser` (moved to `scipy.signal.windows` in SciPy 1.13) and calls
  `firwin(..., nyq=np.pi)` (`nyq` removed in SciPy 1.14; `fs = 2 * nyq` is its replacement). The names `rave.pqmf` binds
  are the window itself and a `firwin` that translates the argument; `scipy.signal` is restored after the import. The PQMF
  filters are buffers in the checkpoint, so the strict load replaces what the constructor computed (checked equal).
* `cached_conv.use_cached_conv(False)`: the checkpoint trains and runs as whole-signal convolutions; cached streaming
  convolutions are for the TorchScript export only.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError

PACKAGES = ("rave", "cached_conv")
STUBS = {"GPUtil": {}, "udls": {"AudioExample": object}, "udls.generated": {"AudioExample": object}, "udls.transforms": {}}
OPTIONAL_KEYS = frozenset({"latent_valid_crop"})
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "rave" / "model.py").is_file() or not (Path(vendor) / "cached_conv" / "convs.py").is_file():
        raise ConfigError("RAVE's vendored source is missing: vendor/RAVE (rave/ and cached_conv/)")
    return Path(vendor)


def _tracked(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def _firwin_with_nyq(firwin):
    def firwin_nyq(*args, nyq=None, **kwargs):
        if nyq is not None:
            kwargs["fs"] = 2 * nyq
        return firwin(*args, **kwargs)

    return firwin_nyq


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    import scipy.signal
    import scipy.signal.windows

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    saved = {name: module for name, module in sys.modules.items() if _tracked(name)}
    for name in saved:
        del sys.modules[name]
    stubbed = []
    for name, attributes in STUBS.items():
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
            continue
        except ImportError:
            module = types.ModuleType(name)
            module.__dict__.update(attributes)
            module.__all__ = list(attributes)
            sys.modules[name] = module
            stubbed.append(name)
    patched = {"kaiser": getattr(scipy.signal, "kaiser", None), "firwin": scipy.signal.firwin}
    if patched["kaiser"] is None:
        scipy.signal.kaiser = scipy.signal.windows.kaiser
    scipy.signal.firwin = _firwin_with_nyq(patched["firwin"])
    path_before = list(sys.path)
    try:
        sys.path.insert(0, key)
        cached_conv = importlib.import_module("cached_conv")
        rave = importlib.import_module("rave")
        modules = {name: importlib.import_module(name) for name in ("rave.core", "rave.blocks", "rave.model", "rave.pqmf", "rave.dataset", "rave.descript_discriminator")}
        introduced = {name: module for name, module in sys.modules.items() if _tracked(name)}
    finally:
        sys.path[:] = path_before
        if patched["kaiser"] is None:
            del scipy.signal.kaiser
        scipy.signal.firwin = patched["firwin"]
        for name in stubbed:
            sys.modules.pop(name, None)
        for name in [name for name in sys.modules if _tracked(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    cached_conv.use_cached_conv(False)
    upstream = SimpleNamespace(path=key, modules=introduced, rave=rave, cc=cached_conv, core=modules["rave.core"],
                               blocks=modules["rave.blocks"], model=modules["rave.model"], stubbed=stubbed)
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    saved = {name: module for name, module in sys.modules.items() if _tracked(name)}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    try:
        yield upstream
    finally:
        for name in [name for name in sys.modules if _tracked(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


def build_model(upstream: Any, config_gin: Path, state: dict | None = None, *, bindings: dict[str, Any] | None = None, device: Any = None) -> tuple[Any, dict[str, Any]]:
    """`rave.RAVE()` from a checkpoint's operative config (plus `bindings`), its state dict loaded strictly.

    Returns (model, facts): the gin values the trainer restates (loss weights, schedule, KL warm-up)."""
    import gin

    with activated(upstream):
        gin.clear_config()
        gin.parse_config_file(str(config_gin))
        for name, value in (bindings or {}).items():
            gin.bind_parameter(name, value)
        model = upstream.rave.RAVE()
        beta = {}
        for field, default in (("initial_value", 0.2), ("target_value", 0.2), ("warmup_len", 1), ("log", True)):
            try:
                beta[field] = gin.query_parameter(f"model.BetaWarmupCallback.{field}")
            except ValueError:
                beta[field] = default
        gin.clear_config()
    if state is not None:
        import torch

        result = model.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=False)
        # The organ checkpoints predate the fork's `latent_valid_crop` buffer; it keeps its constructor value, as
        # train.py --transfer_ckpt leaves every key the checkpoint lacks. Anything else missing or unexpected is refused.
        if set(result.missing_keys) - OPTIONAL_KEYS or result.unexpected_keys:
            raise ConfigError(f"RAVE checkpoint does not match its config: missing {result.missing_keys}, unexpected {result.unexpected_keys}")
    facts = {"weights": dict(model.weights), "phase_1_duration": int(model.warmup), "freeze_encoder": bool(model.freeze_encoder),
             "update_discriminator_every": int(model.update_discriminator_every), "block_size": int(model.block_size),
             "sampling_rate": int(model.sr), "beta_warmup": beta,
             "receptive_field": [int(v) for v in model.receptive_field.tolist()]}
    return (model.to(device) if device is not None else model), facts


def spectral_distance(upstream: Any, sample_rate: int, device: Any) -> Any:
    """`core.AudioDistanceV1` over the configured scales, without random cropping."""
    core = upstream.core
    with activated(upstream):
        module = core.AudioDistanceV1(multiscale_stft=lambda: core.MultiScaleSTFT([2048, 1024, 512, 256, 128], sample_rate, magnitude=True,
                                                                                 normalized=False, num_mels=None, random_crop=False),
                                      log_epsilon=1e-7)
    return module.to(device)


def encode_mean(model: Any, audio: Any, temperature: float = 0.0, generator: Any = None) -> Any:
    """The encoder's posterior mean (`VariationalEncoder.params`), optionally moved by `temperature` x std of noise."""
    import torch

    mean, std = model.encoder.params(model.encode(audio))
    if temperature > 0:
        mean = mean + temperature * std * torch.randn(mean.shape, device=mean.device, generator=generator)
    return mean


__all__ = ["activated", "build_model", "encode_mean", "load_vendor", "spectral_distance", "vendor_root"]
