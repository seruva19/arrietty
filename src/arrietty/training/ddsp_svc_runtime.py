"""Importing the vendored DDSP-SVC 5.0 and computing its inputs.

Three import constraints require explicit handling:

* `ddsp/vocoder.py` imports `fairseq` and `parselmouth` at module scope. Neither is installed or used here - ContentVec
  comes from the MIT Transformers port, and the GPL pitch method is not offered - so stand-in modules satisfy the imports.
* `diffusion/`, `encoder/` and `nsf_hifigan/` have no `__init__.py`. A regular package named `diffusion` installed in
  the same environment beats a namespace directory whatever the `sys.path` order, so they are registered as packages.
* the names are generic (`ddsp`, `diffusion`, `encoder`), so everything introduced is removed from `sys.modules` after
  import; the classes stay referenced.
"""

from __future__ import annotations

import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.ddsp_svc import (
    BLOCK_SIZE,
    ENCODER_HOP,
    ENCODER_SAMPLE_RATE,
    F0_MAX,
    F0_MIN,
    K_STEP_MAX,
    MODEL_CONFIG,
    SAMPLE_RATE,
    UNIT_CHANNELS,
)
from arrietty.assets.ddsp_svc import CASCADE_SAFETENSORS, CONTENTVEC_SAFETENSORS, VOCODER_SAFETENSORS, variant_dir

PACKAGES = ("ddsp", "diffusion", "encoder", "nsf_hifigan")
_STUBS = ("fairseq", "parselmouth")
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "diffusion" / "vocoder.py").is_file():
        raise ConfigError("DDSP-SVC's vendored source is missing: vendor/DDSPSVC (release 5.0)")
    return Path(vendor)


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    before = set(sys.modules)
    saved = {name: sys.modules.get(name) for name in (*PACKAGES, *_STUBS)}
    fairseq = types.ModuleType("fairseq")
    fairseq.checkpoint_utils = SimpleNamespace()
    sys.modules["fairseq"] = fairseq
    sys.modules["parselmouth"] = types.ModuleType("parselmouth")
    for package in PACKAGES:
        module = types.ModuleType(package)
        module.__path__ = [str(Path(vendor) / package)]
        sys.modules[package] = module
    try:
        vocoder_module = importlib.import_module("diffusion.vocoder")
        ddsp_module = importlib.import_module("ddsp.vocoder")
        ddsp_core = importlib.import_module("ddsp.core")
        # imported lazily inside GaussianDiffusion's sampling, after the names below would be gone
        importlib.import_module("diffusion.dpm_solver_pytorch")
        importlib.import_module("diffusion.uni_pc")
        introduced = {name: sys.modules[name] for name in set(sys.modules) - before
                      if name.split(".")[0] in {*PACKAGES, *_STUBS}}
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] in {*PACKAGES, *_STUBS}:
                del sys.modules[name]
        for name, module in saved.items():
            if module is not None:
                sys.modules[name] = module
            else:
                sys.modules.pop(name, None)
    _LOADED[key] = SimpleNamespace(
        Unit2WavFast=vocoder_module.Unit2WavFast, NsfHifiGAN=vocoder_module.NsfHifiGAN, STFT=vocoder_module.STFT,
        F0_Extractor=ddsp_module.F0_Extractor, Volume_Extractor=ddsp_module.Volume_Extractor, upsample=ddsp_core.upsample,
        vocoder_module=vocoder_module, modules=introduced,
    )
    return _LOADED[key]


@contextmanager
def activated(upstream: Any):
    """Put the vendored modules back in `sys.modules` for code that imports lazily - the diffusion samplers do."""
    saved = {name: sys.modules.get(name) for name in upstream.modules}
    sys.modules.update(upstream.modules)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class Vocoder:
    """Upstream's `Vocoder` interface (extract / infer / dimension), built from the safetensors weights."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        import torch
        from safetensors.torch import load_file

        settings = json.loads((root / "nsf_hifigan_config.json").read_text(encoding="utf-8"))
        for name, expected in (("sampling_rate", SAMPLE_RATE), ("hop_size", BLOCK_SIZE), ("num_mels", 128)):
            if int(settings[name]) != expected:
                raise ConfigError(f"NSF-HiFiGAN {name} is {settings[name]}; the DDSP-SVC 5.0 cascade uses {expected}")
        models = upstream.vocoder_module.load_model.__globals__
        self.h = models["AttrDict"](settings)
        generator = models["Generator"](self.h)
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        generator.remove_weight_norm()
        self.generator = generator.to(device).eval()
        self.stft = upstream.STFT(self.h.sampling_rate, self.h.num_mels, self.h.n_fft, self.h.win_size, self.h.hop_size,
                                  self.h.fmin, self.h.fmax)
        self.dimension = int(self.h.num_mels)
        self.device = device
        del torch

    def extract(self, audio: Any, sample_rate: int = 0, keyshift: float = 0) -> Any:
        return self.stft.get_mel(audio, keyshift=keyshift).transpose(1, 2)

    def infer(self, mel: Any, f0: Any) -> Any:
        import torch

        f0 = f0[:, : mel.size(1), 0]
        with torch.no_grad():
            return self.generator(mel.transpose(1, 2), f0)


class ContentVec:
    """`Units_Encoder.encode` for `contentvec768l12`, with fairseq's layer-12 features from the Transformers port."""

    def __init__(self, root: Path, device: Any):
        import torch
        from safetensors.torch import load_file
        from torchaudio.transforms import Resample
        from transformers import HubertConfig, HubertModel

        class HubertModelWithFinalProj(HubertModel):
            def __init__(self, config):
                super().__init__(config)
                self.final_proj = torch.nn.Linear(config.hidden_size, config.classifier_proj_size)

        config = HubertConfig(**json.loads((root / "contentvec_config.json").read_text(encoding="utf-8")))
        model = HubertModelWithFinalProj(config)
        missing, unexpected = model.load_state_dict(load_file(str(root / CONTENTVEC_SAFETENSORS)), strict=False)
        # the port's checkpoint has no `masked_spec_embed` use at inference; nothing else may differ
        unexplained = [name for name in missing if name != "masked_spec_embed"]
        if unexplained or unexpected:
            raise ConfigError(f"ContentVec weights do not match the port: missing {unexplained[:4]}, unexpected {unexpected[:4]}")
        self.model = model.to(device).eval()
        self.resample = Resample(SAMPLE_RATE, ENCODER_SAMPLE_RATE, lowpass_filter_width=128).to(device)
        self.device = device

    def encode(self, audio: Any) -> Any:
        """(1, samples) at 44.1 kHz -> (1, samples // 512 + 1, 768), aligned as upstream aligns."""
        import torch

        with torch.no_grad():
            wave = self.resample(audio.to(self.device))
            if wave.size(-1) < 400:
                wave = torch.nn.functional.pad(wave, (0, 400 - wave.size(-1)))
            feats = self.model(wave)["last_hidden_state"]
        n_frames = audio.size(-1) // BLOCK_SIZE + 1
        ratio = (BLOCK_SIZE / SAMPLE_RATE) / (ENCODER_HOP / ENCODER_SAMPLE_RATE)
        index = torch.clamp(torch.round(ratio * torch.arange(n_frames, device=self.device)).long(), max=feats.size(1) - 1)
        return torch.gather(feats, 1, index.unsqueeze(0).unsqueeze(-1).repeat([1, 1, UNIT_CHANNELS]))


def build_cascade(upstream: Any, root: Path, device: Any) -> Any:
    from safetensors.torch import load_file

    model = upstream.Unit2WavFast(SAMPLE_RATE, BLOCK_SIZE, MODEL_CONFIG["win_length"], UNIT_CHANNELS, MODEL_CONFIG["n_spk"], MODEL_CONFIG["use_pitch_aug"],
                                  128, MODEL_CONFIG["n_layers"], MODEL_CONFIG["n_chans"])
    model.load_state_dict(load_file(str(root / CASCADE_SAFETENSORS)), strict=True)
    return model.to(device)


def f0_extractor(upstream: Any, method: str) -> Any:
    return upstream.F0_Extractor(method, SAMPLE_RATE, BLOCK_SIZE, F0_MIN, F0_MAX)


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / CASCADE_SAFETENSORS).is_file():
        raise ConfigError(f"DDSP-SVC checkpoints are missing under {root}")
    return root


__all__ = ["ContentVec", "Vocoder", "K_STEP_MAX", "activated", "assets_root", "build_cascade", "f0_extractor", "load_vendor", "vendor_root"]
