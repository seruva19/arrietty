from __future__ import annotations

import builtins
import io
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import yaml

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.openmusic import missing_openmusic_checkpoints


def prepare_openmusic_source(config: RunConfig) -> tuple[Path, Path]:
    vendor = config.trainer.vendor_repo
    checkpoints = config.trainer.checkpoints_dir
    if vendor is None or not (vendor / "audioldm_train" / "modules" / "latent_diffusion" / "ddpm.py").is_file():
        raise ConfigError("OpenMusic source is missing; fetch the pinned openmusic-source asset")
    if checkpoints is None:
        raise ConfigError("OpenMusic requires trainer.checkpoints_dir")
    missing = missing_openmusic_checkpoints(checkpoints)
    if missing:
        raise ConfigError("OpenMusic checkpoints are incomplete: " + ", ".join(missing))
    checkpoint = checkpoints / "qa_mdt" / "checkpoint_389999.ckpt"
    return vendor.resolve(), checkpoint.resolve()


@contextmanager
def openmusic_import_context(vendor: Path, checkpoints: Path) -> Iterator[None]:
    import torch

    original_cwd = Path.cwd()
    original_path = list(sys.path)
    original_torch_load = torch.load
    original_open = builtins.open

    clap_checkpoint = (checkpoints / "clap_music_speech_audioset_epoch_15_esc_89.98.pt").resolve()

    def restricted_checkpoint_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", True)
        source = args[0] if args else kwargs.get("f")
        try:
            is_clap = Path(source).resolve() == clap_checkpoint
        except (OSError, TypeError, ValueError):
            is_clap = False
        if not is_clap:
            return original_torch_load(*args, **kwargs)

        import numpy as np

        scalar = np.core.multiarray.scalar
        allowed = [scalar, np.dtype, type(np.dtype("float64"))]
        # NumPy 2 moved this callable, while the CLAP pickle retains its old name.
        if scalar.__module__ != "numpy.core.multiarray":
            allowed.append((scalar, "numpy.core.multiarray.scalar"))
        with torch.serialization.safe_globals(allowed):
            return original_torch_load(*args, **kwargs)

    offset = vendor / "offset_pretrained_checkpoints.json"
    resolved_offset = offset.resolve()
    payload = {
        "clap_music": str(checkpoints / "clap_music_speech_audioset_epoch_15_esc_89.98.pt"),
        "flan_t5": str(checkpoints / "flan-t5-large"),
        "hifi-gan": str(checkpoints / "hifi-gan"),
        "roberta-base": str(checkpoints / "roberta-base"),
    }
    payload_bytes = json.dumps(payload, indent=2).encode("utf-8")

    def scoped_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        try:
            candidate = Path(file)
            if not candidate.is_absolute():
                candidate = Path.cwd() / candidate
            is_offset = candidate.resolve() == resolved_offset
        except (OSError, TypeError, ValueError):
            is_offset = False
        is_read = "r" in mode and not any(flag in mode for flag in "wax+")
        if not is_offset or not is_read:
            return original_open(file, mode, *args, **kwargs)
        if "b" in mode:
            return io.BytesIO(payload_bytes)
        encoding = kwargs.get("encoding") or (args[1] if len(args) > 1 else None) or "utf-8"
        errors = kwargs.get("errors") or (args[2] if len(args) > 2 else None) or "strict"
        newline = kwargs.get("newline") if "newline" in kwargs else (args[3] if len(args) > 3 else None)
        return io.TextIOWrapper(io.BytesIO(payload_bytes), encoding=encoding, errors=errors, newline=newline)

    os.chdir(vendor)
    sys.path.insert(0, str(vendor))
    torch.load = restricted_checkpoint_load
    builtins.open = scoped_open
    injected_xformers: list[str] = []
    try:
        try:
            import xformers.ops  # noqa: F401
        except Exception:
            import types

            for mod_name in ("xformers", "xformers.ops"):
                if mod_name not in sys.modules:
                    sys.modules[mod_name] = types.ModuleType(mod_name)
                    injected_xformers.append(mod_name)
            sys.modules["xformers"].ops = sys.modules["xformers.ops"]
        yield
    finally:
        for mod_name in reversed(injected_xformers):
            sys.modules.pop(mod_name, None)
        builtins.open = original_open
        torch.load = original_torch_load
        os.chdir(original_cwd)
        sys.path[:] = original_path


def _load_official_state(model: Any, state: Any) -> None:
    payload = state.get("state_dict", state) if isinstance(state, dict) else state
    if not isinstance(payload, dict):
        raise ConfigError("OpenMusic checkpoint does not contain a state_dict mapping")
    incompatible = model.load_state_dict(payload, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        missing_sample = ", ".join(missing[:5]) or "none"
        unexpected_sample = ", ".join(unexpected[:5]) or "none"
        raise ConfigError(
            "OpenMusic checkpoint is incompatible with the pinned QA-MDT runtime "
            f"(missing {len(missing)}: {missing_sample}; "
            f"unexpected {len(unexpected)}: {unexpected_sample})"
        )


def openmusic_model_config(vendor: Path, checkpoints: Path) -> dict[str, Any]:
    config = yaml.safe_load((vendor / "audioldm_train" / "config" / "mos_as_token" / "qa_mdt.yaml").read_text(encoding="utf-8"))
    config["base_root"] = str(vendor)
    config["pretrained"] = {
        "clap_music": str(checkpoints / "clap_music_speech_audioset_epoch_15_esc_89.98.pt"),
        "flan_t5": str(checkpoints / "flan-t5-large"),
        "hifi-gan": str(checkpoints / "hifi-gan"),
        "roberta-base": str(checkpoints / "roberta-base"),
    }
    config["model"]["params"]["unet_config"]["target"] = (
        "audioldm_train.modules.diffusionmodules.PixArt.PixArt_MDT_MOS_AS_TOKEN"
    )
    config["model"]["params"]["first_stage_config"]["params"]["reload_from_ckpt"] = None
    return config


def load_openmusic_model(config: RunConfig, *, adapter: Path | None = None) -> Any:
    import torch

    vendor, checkpoint = prepare_openmusic_source(config)
    assert config.trainer.checkpoints_dir is not None
    with openmusic_import_context(vendor, config.trainer.checkpoints_dir):
        from audioldm_train.utilities.model_util import instantiate_from_config

        model = instantiate_from_config(openmusic_model_config(vendor, config.trainer.checkpoints_dir)["model"])
    # The official QA-MDT checkpoint is a pickled Lightning bundle, not a bare tensor dict.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _load_official_state(model, state)
    if getattr(model, "use_ema", False):
        # Materialize the official inference weights before PEFT changes the
        # module tree; upstream EMA cannot enumerate injected LoRA parameters.
        model.model_ema.copy_to(model.model)
        model.use_ema = False
    if adapter is not None:
        from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
        from safetensors.torch import load_file

        adapter_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        diffusion = model.model.diffusion_model
        inject_adapter_in_model(LoraConfig(**adapter_config["peft"]), diffusion)
        set_peft_model_state_dict(diffusion, load_file(adapter / "adapter_model.safetensors"))
    return model
