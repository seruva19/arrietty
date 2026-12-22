"""Runtime for SongEcho: the vendored code, the processors, and the adapter format.

The vendored files are imported under private module names. Their upstream names - `pipeline`,
`melody_processing` - are generic enough to collide with MuseControlLite's own vendored `pipeline`
package in one process, and nothing here needs them importable by those names.

Adapters are written in the release's own layout: `adapters.safetensors`, keyed
`transformer_blocks.{i}.attn2.processor.{param}.weight`, beside `melody_encoder.safetensors`. A trained
adapter and a released one therefore load through the same strict path, and a trained adapter can be
handed to upstream's own pipeline unchanged.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.songecho import LATENT_FRAMES

PARAMS = ("con_proj", "hidden_proj", "proj_beta", "proj_gamma")
VENDOR_FILES = {
    "processors": "MuseControlLite_attn_processor.py",
    "melody": "melody_processing.py",
    "pipe": "stable_audio_multi_cfg_pipe.py",
}
ADAPTERS = "adapters.safetensors"
MELODY_ENCODER = "melody_encoder.safetensors"
ADAPTER_CONFIG = "adapter_config.json"

_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not all((Path(vendor) / name).is_file() for name in VENDOR_FILES.values()):
        raise ConfigError("SongEcho source is missing; provision it with `arrietty vendors fetch --backend songecho --root ./vendor`. Required files: " + ", ".join(VENDOR_FILES.values()))
    return Path(vendor)


def load_vendor(vendor: Path) -> SimpleNamespace:
    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    from arrietty.training.musecontrol_diffusers_compat import install_musecontrol_transformer_compat

    install_musecontrol_transformer_compat()
    modules = {}
    for short, filename in VENDOR_FILES.items():
        name = f"_arrietty_songecho_{short}"
        spec = importlib.util.spec_from_file_location(name, Path(vendor) / filename)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules[short] = module
    _LOADED[key] = SimpleNamespace(**modules)
    return _LOADED[key]


def processor_class(upstream: Any, variant: str, *, zero: bool = False) -> type:
    stem = "base" if variant == "songecho-base" else "large"
    return getattr(upstream.processors, f"StableAudioAttnProcessor2_0_echo_{stem}" + ("_zero" if zero else ""))


def build_melody_encoder(upstream: Any, variant: str) -> Any:
    return upstream.melody.MelodyEncoder_small() if variant == "songecho-base" else upstream.melody.MelodyEncoder()


def install_processors(upstream: Any, transformer: Any, variant: str, *, zero: bool = False) -> dict[str, Any]:
    """Self-attention keeps the stock processor; every cross-attention gets the FiLM processor, in float32."""
    import torch

    cls = processor_class(upstream, variant, zero=zero)
    processors = {}
    for name in transformer.attn_processors:
        if name.endswith("attn1.processor"):
            processors[name] = upstream.processors.StableAudioAttnProcessor2_0()
        else:
            processors[name] = cls(layer_id=name.split(".")[1], hidden_size=768, name=name, cross_attention_dim=768, scale=1.0)
    transformer.set_attn_processor(processors)
    film = {name: processor for name, processor in transformer.attn_processors.items() if isinstance(processor, cls)}
    if not film:
        raise ConfigError("SongEcho found no cross-attention layers to install its processors on")
    device = next(transformer.parameters()).device
    for processor in film.values():
        processor.to(device=device, dtype=torch.float32)
    return film


def adapter_state(film: dict[str, Any]) -> dict[str, Any]:
    return {f"{name}.{param}.weight": getattr(processor, param).weight for name, processor in film.items() for param in PARAMS}


def load_adapter_state(film: dict[str, Any], state: dict[str, Any], source: Any) -> int:
    import torch

    expected = adapter_state(film)
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ConfigError(
            f"{source} does not match SongEcho's processors: {len(missing)} missing (e.g. {missing[:2]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:2]})"
        )
    for key, target in expected.items():
        if tuple(state[key].shape) != tuple(target.shape):
            raise ConfigError(f"{source}: {key} is {tuple(state[key].shape)} but the processor has {tuple(target.shape)} - an adapter from the other variant?")
    with torch.no_grad():
        for key, target in expected.items():
            target.copy_(state[key].to(device=target.device, dtype=target.dtype))
    return len(expected)


def adapter_dir(path: Path) -> Path:
    path = Path(path)
    if (path / ADAPTERS).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTERS}"))
    if not candidates:
        raise ConfigError(f"No SongEcho adapter ({ADAPTERS}) found under {path}")
    return candidates[-1].parent


def load_adapter(directory: Path, film: dict[str, Any], encoder: Any) -> int:
    from safetensors.torch import load_file

    count = load_adapter_state(film, load_file(str(directory / ADAPTERS)), directory / ADAPTERS)
    encoder.load_state_dict(load_file(str(directory / MELODY_ENCODER)), strict=True)
    return count


def save_adapter(directory: Path, film: dict[str, Any], encoder: Any, metadata: dict[str, Any]) -> None:
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    tensors = {key: value.detach().float().cpu().contiguous() for key, value in adapter_state(film).items()}
    save_file(tensors, str(directory / ADAPTERS), metadata={"format": "songecho-release-layout"})
    encoder_state = {key: value.detach().float().cpu().contiguous() for key, value in encoder.state_dict().items()}
    save_file(encoder_state, str(directory / MELODY_ENCODER))
    (directory / ADAPTER_CONFIG).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_pipeline(upstream: Any, base: Path, dtype: Any, device: Any) -> Any:
    pipe = upstream.pipe.StableAudioPipeline.from_pretrained(str(base), torch_dtype=dtype)
    return pipe.to(device)


def encode_melody(encoder: Any, indices: Any) -> Any:
    """(B, 8, frames) bin indices -> (B, width, 1024) features, resampled to the latent length."""
    import torch.nn.functional as F

    features = encoder(indices.long())
    return F.interpolate(features, size=LATENT_FRAMES, mode="linear", align_corners=False)


def alphas_sigmas(t: Any) -> tuple[Any, Any]:
    import torch

    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)
