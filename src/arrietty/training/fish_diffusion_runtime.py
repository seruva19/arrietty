"""Importing the vendored Fish Diffusion v2.0.0 modules and building what they read.

The vendored tree requires these isolated import and runtime adaptations:

* The files import `mmengine.Registry` (the two `builder.py` registries and the pitch extractors' builder) and
  `loguru.logger` (the mel transform's range warning). Neither is a dependency: a minimal `Registry` (register and build
  by `type`) and a `logging` logger stand in while the tree is imported, then leave `sys.modules` again.
* The package `__init__.py` files are not vendored (they import every encoder, extractor and vocoder, with fairseq,
  parselmouth, whisper and Lightning behind them), so the packages are registered as bare module objects pointing at
  the vendored directories, and everything `fish_diffusion.*` introduced is removed from `sys.modules` after import.
* `DiffSinger` (Lightning, wandb, mmengine optimisers) is not vendored: `DiffSVC` below holds the same five children
  under the same names, so the release's `model.*` tensors load into it, and `forward_features` restates
  `DiffSinger.forward_features`. The NSF-HiFiGAN wrapper (Lightning) is restated as `Vocoder`, over the vendored
  `Generator`, and ContentVec's fairseq extractor as `ContentVec`, over the MIT Transformers port.
"""

from __future__ import annotations

import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.fish_diffusion import (
    CONTENT_MIN_SAMPLES,
    CONTENT_SAMPLE_RATE,
    F0_MAX,
    F0_MIN,
    F_MAX,
    F_MIN,
    HIDDEN_SIZE,
    HOP_LENGTH,
    MAX_BETA,
    MEL_CHANNELS,
    N_FFT,
    SAMPLE_RATE,
    SAMPLER_INTERVAL,
    SPEC_MAX,
    SPEC_MIN,
    TIMESTEPS,
    WIN_LENGTH,
)
from arrietty.assets.fish_diffusion import (
    CONTENTVEC_CONFIG,
    CONTENTVEC_SAFETENSORS,
    MODEL_SAFETENSORS,
    VOCODER_SAFETENSORS,
    contentvec_model,
    variant_dir,
)

PACKAGES = ("fish_diffusion", "fish_diffusion.archs", "fish_diffusion.archs.diffsinger", "fish_diffusion.archs.diffsinger.diffusions",
            "fish_diffusion.modules", "fish_diffusion.modules.encoders", "fish_diffusion.modules.pitch_extractors",
            "fish_diffusion.modules.vocoders", "fish_diffusion.modules.vocoders.nsf_hifigan", "fish_diffusion.utils", "fish_diffusion.schedulers")
MODULES = ("fish_diffusion.modules.wavenet", "fish_diffusion.archs.diffsinger.diffusions.builder", "fish_diffusion.archs.diffsinger.diffusions.diffusion",
           "fish_diffusion.modules.encoders.builder", "fish_diffusion.modules.encoders.naive_projection", "fish_diffusion.utils.pitch",
           "fish_diffusion.utils.tensor", "fish_diffusion.utils.pitch_adjustable_mel", "fish_diffusion.modules.pitch_extractors.builder",
           "fish_diffusion.modules.pitch_extractors.world", "fish_diffusion.modules.vocoders.nsf_hifigan.models",
           "fish_diffusion.schedulers.warmup_cosine_scheduler")
_STUBS = ("mmengine", "loguru")
VOCODER_CONFIG = "tools/nsf_hifigan/config_v1.json"
# configs/_base_/archs/diff_svc_v2.py, as the release was built
DENOISER = {"type": "WaveNetDenoiser", "mel_channels": MEL_CHANNELS, "d_encoder": HIDDEN_SIZE, "residual_channels": 512, "residual_layers": 20,
            "dilation_cycle": 4, "use_linear_bias": True}
DIFFUSION = {"mel_channels": MEL_CHANNELS, "noise_schedule": "linear", "timesteps": TIMESTEPS, "max_beta": MAX_BETA, "s": 0.008,
             "noise_loss": "smoothed-l1", "sampler_interval": SAMPLER_INTERVAL, "spec_min": [SPEC_MIN], "spec_max": [SPEC_MAX]}
SPEAKER_TABLE = "speaker_encoder.embedding.weight"
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "fish_diffusion" / "archs" / "diffsinger" / "diffusions" / "diffusion.py").is_file():
        raise ConfigError("Fish Diffusion's vendored source is missing: vendor/FishDiffusion (tag v2.0.0)")
    return Path(vendor)


class _Registry:
    """The part of `mmengine.Registry` the vendored files use: `register_module` and `build` by `type`."""

    def __init__(self, name: str):
        self.name, self.modules = name, {}

    def register_module(self, name=None, module=None, force=False):
        if module is not None:
            self.modules[name or module.__name__] = module
            return module

        def register(cls):
            self.modules[name or cls.__name__] = cls
            return cls

        return register

    def build(self, cfg):
        settings = dict(cfg)
        return self.modules[settings.pop("type")](**settings)


def _tracked(name: str) -> bool:
    return name.split(".")[0] in ("fish_diffusion", *_STUBS)


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    saved = {name: module for name, module in sys.modules.items() if _tracked(name)}
    for name in saved:
        del sys.modules[name]
    mmengine = types.ModuleType("mmengine")
    mmengine.Registry = _Registry
    loguru = types.ModuleType("loguru")
    loguru.logger = logging.getLogger("arrietty.fish_diffusion")
    sys.modules.update({"mmengine": mmengine, "loguru": loguru})
    try:
        for package in PACKAGES:
            module = types.ModuleType(package)
            module.__path__ = [str(Path(key, *package.split(".")))]
            sys.modules[package] = module
        modules = {name: importlib.import_module(name) for name in MODULES}
    finally:
        for name in [name for name in sys.modules if _tracked(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    get = lambda module, name: getattr(modules[module], name)  # noqa: E731
    upstream = SimpleNamespace(
        path=key, modules=modules,
        GaussianDiffusion=get("fish_diffusion.archs.diffsinger.diffusions.diffusion", "GaussianDiffusion"),
        WaveNet=get("fish_diffusion.modules.wavenet", "WaveNet"),
        NaiveProjectionEncoder=get("fish_diffusion.modules.encoders.naive_projection", "NaiveProjectionEncoder"),
        pitch_to_log=get("fish_diffusion.utils.pitch", "pitch_to_log"), pitch_to_scale=get("fish_diffusion.utils.pitch", "pitch_to_scale"),
        repeat_expand=get("fish_diffusion.utils.tensor", "repeat_expand"),
        PitchAdjustableMelSpectrogram=get("fish_diffusion.utils.pitch_adjustable_mel", "PitchAdjustableMelSpectrogram"),
        HarvestPitchExtractor=get("fish_diffusion.modules.pitch_extractors.world", "HarvestPitchExtractor"),
        Generator=get("fish_diffusion.modules.vocoders.nsf_hifigan.models", "Generator"),
        AttrDict=get("fish_diffusion.modules.vocoders.nsf_hifigan.models", "AttrDict"),
        LambdaWarmUpCosineScheduler=get("fish_diffusion.schedulers.warmup_cosine_scheduler", "LambdaWarmUpCosineScheduler"),
    )
    _LOADED[key] = upstream
    return upstream


def build_model(upstream: Any, n_speakers: int) -> Any:
    """`DiffSinger(model_config)` for the release's configuration: five children under upstream's names."""
    import torch
    from torch import nn

    class DiffSVC(nn.Module):
        def __init__(self):
            super().__init__()
            self.text_encoder = upstream.NaiveProjectionEncoder(input_size=HIDDEN_SIZE, output_size=HIDDEN_SIZE)
            self.diffusion = upstream.GaussianDiffusion(denoiser=dict(DENOISER), **DIFFUSION)
            # the attached fine-tune configuration: one embedding per speaker of the fine-tune
            self.speaker_encoder = upstream.NaiveProjectionEncoder(input_size=max(1, n_speakers), output_size=HIDDEN_SIZE, use_embedding=True)
            self.pitch_encoder = upstream.NaiveProjectionEncoder(input_size=1, output_size=HIDDEN_SIZE, preprocessing=upstream.pitch_to_log)
            self.pitch_shift_encoder = upstream.NaiveProjectionEncoder(input_size=1, output_size=HIDDEN_SIZE)

    del torch
    return DiffSVC()


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / MODEL_SAFETENSORS).is_file():
        raise ConfigError(f"Fish Diffusion checkpoints are missing under {root}")
    return root


def load_release(model: Any, root: Path) -> list[str]:
    """The release into `model`: every tensor strict except the speaker table the release does not have."""
    from safetensors.torch import load_file

    missing, unexpected = model.load_state_dict(load_file(str(root / MODEL_SAFETENSORS)), strict=False)
    if unexpected or set(missing) != {SPEAKER_TABLE}:
        raise ConfigError(f"Fish Diffusion release does not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return missing


def forward_features(upstream: Any, model: Any, contents: Any, pitches: Any, key_shift: Any, speakers: Any = None,
                     lengths: Any = None, pitch_preprocessing: str = "log") -> Any:
    """`DiffSinger.forward_features`: content projection + speaker embedding + pitch projection + key-shift projection.
    contents (B, T, 256), pitches (B, T, 1) in Hz, key_shift (B, 1), speakers (B,) or None for no speaker term."""
    features = model.text_encoder(contents, None)
    if speakers is not None:
        features = features + model.speaker_encoder(speakers).unsqueeze(1).expand(-1, contents.shape[1], -1)
    if pitch_preprocessing == "log":
        features = features + model.pitch_encoder(pitches)
    else:  # measurement only: the architecture file's default preprocessing
        features = features + model.pitch_encoder.projection(upstream.pitch_to_scale(pitches.clone()))
    return features + model.pitch_shift_encoder(key_shift)[:, None]


def mask_from_lengths(lengths: Any, max_len: int) -> Any:
    """`DiffSinger.get_mask_from_lengths`: True on padded frames."""
    import torch

    ids = torch.arange(0, max_len, device=lengths.device).unsqueeze(0).expand(lengths.shape[0], -1)
    return ids >= lengths.unsqueeze(1).expand(-1, max_len)


class MelExtractor:
    """`NsfHifiGAN.wav2spec` with `use_natural_log=False`: the pitch-adjustable magnitude mel, log10 of it clamped at 1e-5."""

    def __init__(self, upstream: Any):
        self.transform = upstream.PitchAdjustableMelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH,
                                                                f_min=F_MIN, f_max=F_MAX, n_mels=MEL_CHANNELS)

    def __call__(self, wave: Any, key_shift: float = 0.0) -> Any:
        """(1, T) float at 44.1 kHz -> (128, frames)."""
        import torch

        mel = self.transform(wave, key_shift=key_shift)[0]
        return 0.434294 * torch.log(torch.clamp(mel, min=1e-5))


class ContentVec:
    """`ContentVec._forward`: 16 kHz input, the ninth layer's output through `final_proj`, (256, frames at 20 ms)."""

    def __init__(self, root: Path, device: Any):
        from safetensors.torch import load_file

        model = contentvec_model(json.loads((root / CONTENTVEC_CONFIG).read_text(encoding="utf-8")))
        model.load_state_dict(load_file(str(root / CONTENTVEC_SAFETENSORS)), strict=True)
        self.model = model.to(device).eval()
        self.device = device

    def __call__(self, wave: Any) -> Any:
        import torch
        import torchaudio

        with torch.no_grad():
            audio = torchaudio.functional.resample(wave.float().cpu(), orig_freq=SAMPLE_RATE, new_freq=CONTENT_SAMPLE_RATE)[0]
            if audio.numel() < CONTENT_MIN_SAMPLES:
                raise ConfigError(f"Fish Diffusion clip is too short for ContentVec: {audio.numel()} samples at 16 kHz")
            hidden = self.model(audio[None].to(self.device)).last_hidden_state
            return self.model.final_proj(hidden).transpose(1, 2)[0]


class Vocoder:
    """`NsfHifiGAN.spec2wav` with `use_natural_log=False` over the vendored `Generator` and the release's own vocoder."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        from safetensors.torch import load_file

        settings = json.loads((Path(upstream.path) / VOCODER_CONFIG).read_text(encoding="utf-8"))
        expected = {"sampling_rate": SAMPLE_RATE, "hop_size": HOP_LENGTH, "num_mels": MEL_CHANNELS, "n_fft": N_FFT, "win_size": WIN_LENGTH,
                    "fmin": F_MIN, "fmax": F_MAX}
        wrong = {k: settings[k] for k, v in expected.items() if float(settings[k]) != float(v)}
        if wrong:
            raise ConfigError(f"NSF-HiFiGAN configuration differs from the release's mel: {wrong}")
        generator = upstream.Generator(upstream.AttrDict(settings))
        generator.remove_weight_norm()  # the release stores the vocoder after `remove_weight_norm`
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        self.generator = generator.to(device).eval()
        self.device = device

    def __call__(self, mel: Any, f0: Any) -> Any:
        """mel (frames, 128) log10, f0 (frames,) Hz -> (frames * 512,) samples."""
        import torch

        with torch.no_grad():
            return self.generator(2.30259 * mel.T[None].to(self.device), f0[None].to(self.device, mel.dtype)).view(-1)


def _post_process_pitch(upstream: Any, extractor: Any, x: Any, sampling_rate: int, f0: Any, pad_to: int | None) -> Any:
    """Upstream pitch placement with its nonzero indices kept one-dimensional for the singleton case."""
    import numpy as np
    import torch

    if isinstance(f0, np.ndarray):
        f0 = torch.from_numpy(f0).float().to(x.device)
    if pad_to is None:
        return f0
    f0 = upstream.repeat_expand(f0, pad_to)
    if extractor.keep_zeros:
        return f0
    nzindex = torch.nonzero(f0, as_tuple=True)[0]
    voiced = torch.index_select(f0, dim=0, index=nzindex).cpu().numpy()
    time_org = extractor.hop_length / sampling_rate * nzindex.cpu().numpy()
    time_frame = np.arange(pad_to) * extractor.hop_length / sampling_rate
    if voiced.shape[0] == 0:
        return torch.zeros(time_frame.shape[0]).float().to(x.device)
    interpolated = np.interp(time_frame, time_org, voiced, left=voiced[0], right=voiced[-1])
    return torch.from_numpy(interpolated).to(x.device)


def pitch_extractor(upstream: Any) -> Any:
    """fish-diffusion's Harvest extractor with singleton-safe interpolation of unvoiced frames."""

    class HarvestPitchExtractor(upstream.HarvestPitchExtractor):
        def post_process(self, x: Any, sampling_rate: int, f0: Any, pad_to: int | None) -> Any:
            return _post_process_pitch(upstream, self, x, sampling_rate, f0, pad_to)

    return HarvestPitchExtractor(hop_length=HOP_LENGTH, f0_min=F0_MIN, f0_max=F0_MAX, keep_zeros=False)


def build_runtime(config: Any, device: Any, *, n_speakers: int = 1, contentvec: bool = True, vocoder: bool = False) -> SimpleNamespace:
    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    model = build_model(upstream, n_speakers)
    load_release(model, root)
    return SimpleNamespace(upstream=upstream, root=root, device=device, model=model.to(device), mel=MelExtractor(upstream),
                           pitch=pitch_extractor(upstream), contentvec=ContentVec(root, device) if contentvec else None,
                           vocoder=Vocoder(upstream, root, device) if vocoder else None)


__all__ = ["ContentVec", "MelExtractor", "SPEAKER_TABLE", "Vocoder", "assets_root", "build_model", "build_runtime", "forward_features", "load_release",
           "load_vendor", "mask_from_lengths", "pitch_extractor", "vendor_root"]
