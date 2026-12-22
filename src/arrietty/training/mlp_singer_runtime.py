"""Importing the vendored MLP Singer and HiFi-GAN, and running the pieces.

Both trees use generic top-level names - MLP Singer's `model` and `data` packages, HiFi-GAN's `models` and `utils` -
so each is imported with its root on `sys.path` only while importing, and every module name it introduced is removed
from `sys.modules` afterwards. The classes and functions stay referenced by the returned namespace.

The vendored mel front-end calls two librosa functions positionally that librosa 0.10 made keyword-only. The files
are not edited: the names are replaced, in the imported modules' own namespaces, by wrappers that pass the same
values by keyword.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.mlp_singer import CHUNK, MODEL_CONFIG, PREPROCESS_CONFIG
from arrietty.assets.mlp_singer import ACOUSTIC_SAFETENSORS, VOCODER_SAFETENSORS, variant_dir

_LOADED: dict[str, SimpleNamespace] = {}


class AttrDict(dict):
    """The attribute-style config both upstreams read."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "model" / "core.py").is_file() or not (Path(vendor) / "hifi-gan" / "models.py").is_file():
        raise ConfigError("MLP Singer's vendored source is missing: vendor/MLPSinger with model/, data/ and hifi-gan/")
    return Path(vendor)


def _import_isolated(root: Path, names: list[str]) -> dict[str, Any]:
    import importlib

    before = set(sys.modules)
    sys.path.insert(0, str(root))
    try:
        return {name: importlib.import_module(name) for name in names}
    finally:
        sys.path.remove(str(root))
        for name in set(sys.modules) - before:
            if name.split(".")[0] in {"model", "data", "models", "utils", "env"}:
                del sys.modules[name]


def install_librosa_keyword_shims(dsp_core: Any, dsp_stft: Any, dsp_audio: Any) -> None:
    import librosa

    def pad_center(data, size=None, *args, **kwargs):
        return librosa.util.pad_center(data, *args, size=size, **kwargs)

    def mel(sr=None, n_fft=None, n_mels=128, fmin=0.0, fmax=None, *args, **kwargs):
        return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, *args, **kwargs)

    dsp_stft.pad_center = pad_center
    dsp_core.librosa_mel_fn = mel
    dsp_audio.librosa_util = SimpleNamespace(normalize=librosa.util.normalize, pad_center=pad_center)


def load_vendor(vendor: Path) -> SimpleNamespace:
    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    singer = _import_isolated(Path(vendor), ["model", "data.preprocess", "data.dsp.core", "data.dsp.stft", "data.dsp.audio_processing", "data.g2p"])
    install_librosa_keyword_shims(singer["data.dsp.core"], singer["data.dsp.stft"], singer["data.dsp.audio_processing"])
    vocoder = _import_isolated(Path(vendor) / "hifi-gan", ["models"])
    _LOADED[key] = SimpleNamespace(
        MLPSinger=singer["model"].MLPSinger, preprocess=singer["data.preprocess"], g2p=singer["data.g2p"],
        Generator=vocoder["models"].Generator,
    )
    return _LOADED[key]


def build_acoustic(upstream: Any) -> Any:
    return upstream.MLPSinger(AttrDict(MODEL_CONFIG))


def load_acoustic(model: Any, config: Any) -> int:
    from safetensors.torch import load_file

    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant) / ACOUSTIC_SAFETENSORS
    if not path.is_file():
        raise ConfigError(f"MLP Singer acoustic weights are missing: {path}")
    state = load_file(str(path))
    model.load_state_dict(state, strict=True)
    return len(state)


def load_vocoder(upstream: Any, config: Any, device: Any) -> Any:
    from safetensors.torch import load_file

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    settings = AttrDict(json.loads((root / "vocoder_config.json").read_text(encoding="utf-8")))
    for name in ("sampling_rate", "hop_size", "num_mels", "fmax"):
        expected = {"sampling_rate": PREPROCESS_CONFIG["sampling_rate"], "hop_size": PREPROCESS_CONFIG["hop_length"],
                    "num_mels": PREPROCESS_CONFIG["n_mel_channels"], "fmax": PREPROCESS_CONFIG["mel_fmax"]}[name]
        if float(settings[name]) != float(expected):
            raise ConfigError(f"HiFi-GAN {name} is {settings[name]}, MLP Singer's mels use {expected}")
    generator = upstream.Generator(settings)
    generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
    generator.remove_weight_norm()
    return generator.to(device).eval()


def preprocessor(upstream: Any) -> Any:
    return upstream.preprocess.Preprocessor(AttrDict(PREPROCESS_CONFIG))


def chunked_mel(model: Any, notes: Any, phonemes: Any, device: Any) -> Any:
    """Upstream's inference: pad to a multiple of 192 frames, predict independent chunks, trim. Returns (T, 80)."""
    import torch

    total = len(notes)
    pad = (-total) % CHUNK
    notes = torch.cat((notes, torch.zeros(pad, dtype=notes.dtype))).to(device).reshape(-1, CHUNK)
    phonemes = torch.cat((phonemes, torch.zeros(pad, dtype=phonemes.dtype))).to(device).reshape(-1, CHUNK)
    mel = model(notes, phonemes).reshape(-1, MODEL_CONFIG["mel_dim"])
    return mel[:total]


def vocode(generator: Any, mel: Any) -> Any:
    """(T, 80) log-mel -> float waveform in [-1, 1] at 22.05 kHz."""
    import torch

    with torch.no_grad():
        audio = generator(mel.transpose(0, 1).unsqueeze(0).float())
    return audio.squeeze().clamp(-1, 1).float().cpu()
