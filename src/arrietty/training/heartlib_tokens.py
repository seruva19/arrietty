from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from arrietty.config import ConfigError
from arrietty.training.heartlib_objective import HEARTLIB_MAX_CODE


def load_heartcodec_tokens(value: str, *, manifest_dir: Path, codebooks: int) -> torch.Tensor:
    """Load exact precomputed HeartCodec codes and normalize to [frames, codebooks]."""
    raw = value.strip()
    if not raw:
        raise ConfigError("HeartMuLa exact-token mode requires a token value for every train row")
    if raw.startswith("["):
        tensor = torch.as_tensor(json.loads(raw))
    else:
        path = Path(raw)
        if not path.is_absolute():
            path = (manifest_dir / path).resolve()
        if not path.is_file():
            raise ConfigError(f"HeartCodec token file does not exist: {path}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            import numpy as np

            tensor = torch.from_numpy(np.load(path, allow_pickle=False))
        elif suffix in {".pt", ".pth"}:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                loaded = next((loaded[key] for key in ("audio_tokens", "tokens", "codes") if key in loaded), None)
                if loaded is None:
                    raise ConfigError(f"HeartCodec checkpoint has no audio_tokens, tokens, or codes tensor: {path}")
            tensor = loaded if isinstance(loaded, torch.Tensor) else torch.as_tensor(loaded)
        elif suffix == ".safetensors":
            state = load_file(path)
            tensor = next((state[key] for key in ("audio_tokens", "tokens", "codes") if key in state), None)
            if tensor is None:
                if len(state) != 1:
                    raise ConfigError(f"HeartCodec safetensors has no audio_tokens, tokens, or codes tensor: {path}")
                tensor = next(iter(state.values()))
        elif suffix == ".json":
            tensor = torch.as_tensor(json.loads(path.read_text(encoding="utf-8")))
        else:
            raise ConfigError(f"Unsupported HeartCodec token format {suffix!r}")
    if tensor.ndim != 2:
        raise ConfigError(f"HeartCodec tokens must be rank 2, got {tuple(tensor.shape)}")
    if tensor.shape[1] != codebooks and tensor.shape[0] == codebooks:
        tensor = tensor.transpose(0, 1)
    if tensor.shape[1] != codebooks or tensor.shape[0] < 2:
        raise ConfigError(f"HeartCodec tokens must have shape [frames, {codebooks}], got {tuple(tensor.shape)}")
    if tensor.is_floating_point() and not torch.equal(tensor, tensor.round()):
        raise ConfigError("HeartCodec tokens must contain integer indices")
    tensor = tensor.long().contiguous()
    if tensor.amin() < 0 or tensor.amax() > HEARTLIB_MAX_CODE:
        raise ConfigError(f"HeartCodec tokens must be in [0, {HEARTLIB_MAX_CODE}]")
    return tensor


def scheduled_sampling_probability(epoch: int, *, total_epochs: int, start_epoch: int, maximum: float) -> float:
    if maximum <= 0 or epoch + 1 < start_epoch:
        return 0.0
    span = max(total_epochs - start_epoch + 1, 1)
    progress = min(max((epoch - start_epoch + 2) / span, 0.0), 1.0)
    return maximum * progress
