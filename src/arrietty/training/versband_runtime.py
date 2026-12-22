from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig


@contextlib.contextmanager
def source_context(root: Path) -> Iterator[None]:
    resolved = str(root.resolve())
    shimmed = _install_flash_attn_import_shim()
    scipy_compat = _install_scipy_signal_compat()
    sys.path.insert(0, resolved)
    try:
        yield
    finally:
        if resolved in sys.path: sys.path.remove(resolved)
        for name in shimmed:
            sys.modules.pop(name, None)
        if scipy_compat:
            delattr(scipy_compat, "kaiser")


def _install_scipy_signal_compat() -> Any | None:
    """Expose the legacy SciPy symbol imported by upstream ParallelWaveGAN."""
    import scipy.signal

    if hasattr(scipy.signal, "kaiser"):
        return None
    scipy.signal.kaiser = scipy.signal.windows.kaiser  # type: ignore[attr-defined]
    return scipy.signal


def _install_flash_attn_import_shim() -> tuple[str, ...]:
    """Allow upstream to select PyTorch SDPA when flash-attn is unavailable."""
    if importlib.util.find_spec("flash_attn") is not None:
        return ()
    package = types.ModuleType("flash_attn")
    package.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None, is_package=True)
    package.__path__ = []  # type: ignore[attr-defined]
    padding = types.ModuleType("flash_attn.bert_padding")
    padding.__spec__ = importlib.machinery.ModuleSpec("flash_attn.bert_padding", loader=None)
    padding.__package__ = "flash_attn"

    def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("flash-attn shim cannot execute optimized kernels")

    package.flash_attn_varlen_func = unavailable  # type: ignore[attr-defined]
    padding.index_first_axis = lambda tensor, indices: tensor[indices]  # type: ignore[attr-defined]
    padding.pad_input = unavailable  # type: ignore[attr-defined]
    padding.unpad_input = unavailable  # type: ignore[attr-defined]
    sys.modules["flash_attn"] = package
    sys.modules["flash_attn.bert_padding"] = padding
    return ("flash_attn.bert_padding", "flash_attn")


def _load_yaml(config: RunConfig, name: str):
    from omegaconf import OmegaConf

    assert config.trainer.vendor_repo is not None
    path = config.trainer.vendor_repo / "configs" / name
    if not path.is_file(): raise ConfigError(f"VersBand config is missing: {path}")
    return OmegaConf.load(str(path))


def _state(path: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    return payload.get("state_dict", payload)


def instantiate_ae(config: RunConfig):
    from ldm.util import instantiate_from_config

    cfg = _load_yaml(config, "ae_accomp.yaml").model
    model = instantiate_from_config(cfg)
    if config.versband.ae_checkpoint_path is not None:
        model.load_state_dict(_state(config.versband.ae_checkpoint_path), strict=False)
    return model


def instantiate_cfm(config: RunConfig, ae_checkpoint: Path):
    from ldm.util import instantiate_from_config

    cfg = _load_yaml(config, "vocal2music.yaml").model
    cfg.params.first_stage_config.params.ckpt_path = str(ae_checkpoint)
    cfg.params.cond_stage_config.params.version = config.versband.text_encoder
    model = instantiate_from_config(cfg)
    if config.versband.base_checkpoint_path is not None:
        model.load_state_dict(_state(config.versband.base_checkpoint_path), strict=False)
    return model


def checkpoint_state(model: Any) -> dict[str, Any]:
    return {"state_dict": model.state_dict()}


def resolve_adapter(path: Path) -> Path:
    if path.is_file(): return path
    if (path / "adapter_config.json").is_file(): return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates: raise ConfigError(f"No PEFT adapter found under {path}")
    return candidates[-1].parent
