"""Importing the vendored RIFT-SVC v3 and computing what its model reads.

The vendored tree requires these isolated import adaptations:

* `rift_svc/__init__.py` imports the Lightning module, which imports `wandb` and the training metrics. Nothing here needs
  them, so the directory is registered as a package without running that file, and only the model, feature and vocoder
  modules are imported.
* `rift_svc/utils.py` imports `parselmouth` (GPL-3.0, used only by upstream's optional pitch ensemble) and
  `pytorch_lightning` (for a progress bar) at module scope, and `numba` for a filter the ensemble uses. Stand-ins satisfy
  the first two always and `numba` when it is absent; none of those functions is called.
* `slicer.py` calls `logging.basicConfig(level=INFO)` at import; the root logger's handlers and level are restored.
* The vendored modules are removed from `sys.modules` after import and put back only inside `activated()`.

Features follow upstream exactly: 44.1 kHz audio loudness-normalised to -18 LUFS; the log-mel of
`get_mel_spectrogram` (n_fft 2048, hop 512, 128 bins, 40 Hz - 16 kHz); `RMSExtractor` on the same frames; ContentVec's
last hidden state, which training reads at twice its frame rate (the 16 kHz input and the same input advanced by 160
samples, interleaved, as `prepare_cvec.py` stores it) and inference reads once (`infer.py`), both interpolated linearly
onto the mel frames; pitch at 10 ms placed on the mel frames by upstream's `post_process_f0`, unvoiced frames zero.
"""

from __future__ import annotations

import json
import logging
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.rift_svc import (
    CONTENT_SAMPLE_RATE,
    F0_MAX,
    F0_MIN,
    HOP_SIZE,
    MEL_FMAX,
    MEL_FMIN,
    MODEL_CONFIGS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)
from arrietty.assets.rift_svc import (
    CONTENTVEC_CONFIG,
    CONTENTVEC_SAFETENSORS,
    DIT_SAFETENSORS,
    VOCODER_CONFIG,
    VOCODER_SAFETENSORS,
    variant_dir,
)

PACKAGE = "rift_svc"
EAGER = ("rift_svc.utils", "rift_svc.modules", "rift_svc.dit", "rift_svc.rf", "rift_svc.feature_extractors",
         "rift_svc.nsf_hifigan", "rift_svc.nsf_hifigan.models")
# the only key a pre-trained checkpoint lacks: speakers belong to the fine-tune
NEW_SPEAKER_KEYS = ["transformer.spk_embed.weight"]
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "rift_svc" / "rf.py").is_file():
        raise ConfigError("RIFT-SVC's vendored source is missing: vendor/RIFTSVC")
    return Path(vendor)


def _stubs() -> dict[str, types.ModuleType]:
    import importlib.util

    stubs = {"parselmouth": types.ModuleType("parselmouth")}
    lightning = types.ModuleType("pytorch_lightning")
    callbacks = types.ModuleType("pytorch_lightning.callbacks")
    callbacks.TQDMProgressBar = object
    lightning.callbacks = callbacks
    stubs["pytorch_lightning"], stubs["pytorch_lightning.callbacks"] = lightning, callbacks
    if "numba" not in sys.modules and importlib.util.find_spec("numba") is None:
        numba = types.ModuleType("numba")
        numba.njit = lambda function=None, **_: function if function is not None else (lambda f: f)
        stubs["numba"] = numba
    return stubs


def _tracked(name: str, roots: set[str]) -> bool:
    return name.split(".")[0] in roots


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib
    import importlib.util

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    stubs = _stubs()
    roots = {PACKAGE, *(name.split(".")[0] for name in stubs)}
    saved = {name: module for name, module in sys.modules.items() if _tracked(name, roots)}
    for name in saved:
        del sys.modules[name]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(key) / PACKAGE)]
    sys.modules[PACKAGE] = package
    sys.modules.update(stubs)
    root_logger = logging.getLogger()
    handlers, level = list(root_logger.handlers), root_logger.level
    try:
        loaded = {name: importlib.import_module(name) for name in EAGER}
        spec = importlib.util.spec_from_file_location(f"{PACKAGE}.slicer", Path(key) / "slicer.py")
        slicer = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = slicer
        spec.loader.exec_module(slicer)
        introduced = {name: module for name, module in sys.modules.items() if name.split(".")[0] == PACKAGE}
    finally:
        root_logger.handlers[:] = handlers
        root_logger.setLevel(level)
        for name in [name for name in sys.modules if _tracked(name, roots)]:
            del sys.modules[name]
        sys.modules.update(saved)
    features, utils = loaded["rift_svc.feature_extractors"], loaded["rift_svc.utils"]
    upstream = SimpleNamespace(
        path=key, modules=introduced, DiT=loaded["rift_svc.dit"].DiT, RF=loaded["rift_svc.rf"].RF,
        get_mel_spectrogram=features.get_mel_spectrogram, RMSExtractor=features.RMSExtractor,
        HubertModelWithFinalProj=features.HubertModelWithFinalProj,
        post_process_f0=utils.post_process_f0, linear_interpolate_tensor=utils.linear_interpolate_tensor,
        Generator=loaded["rift_svc.nsf_hifigan.models"].Generator, AttrDict=loaded["rift_svc.nsf_hifigan.models"].AttrDict,
        Slicer=slicer.Slicer,
    )
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    saved = {name: module for name, module in sys.modules.items() if name.split(".")[0] == PACKAGE}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    try:
        yield upstream
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] == PACKAGE]:
            del sys.modules[name]
        sys.modules.update(saved)


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / DIT_SAFETENSORS).is_file():
        raise ConfigError(f"RIFT-SVC checkpoints are missing under {root}")
    return root


class ContentVec:
    """ContentVec's last hidden state from the MIT Transformers port, built without `from_pretrained`."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        from safetensors.torch import load_file
        from transformers import HubertConfig

        config = HubertConfig(**json.loads((root / CONTENTVEC_CONFIG).read_text(encoding="utf-8")))
        model = upstream.HubertModelWithFinalProj(config)
        missing, unexpected = model.load_state_dict(load_file(str(root / CONTENTVEC_SAFETENSORS)), strict=False)
        # some Transformers versions add `masked_spec_embed`, unused at inference; nothing else may differ
        unexplained = [name for name in missing if name != "masked_spec_embed"]
        if unexplained or unexpected:
            raise ConfigError(f"ContentVec weights do not match the port: missing {unexplained[:4]}, unexpected {unexpected[:4]}")
        self.model = model.to(device).eval()
        self.upstream = upstream
        self.device = device

    def _hidden(self, wave16: Any) -> Any:
        import torch

        with torch.no_grad():
            return self.model(wave16)["last_hidden_state"].squeeze(0)

    def encode_train(self, wave: Any, frames: int) -> Any:
        """`prepare_cvec.py` then `SVCDataset`: (1, samples) at 44.1 kHz -> (frames, 768)."""
        import torch
        import torchaudio

        wave16 = torchaudio.functional.resample(wave.to(self.device), SAMPLE_RATE, CONTENT_SAMPLE_RATE)
        shifted = torch.roll(wave16, -160, dims=1)
        shifted[:, -160:] = 0
        plain, advanced = self._hidden(wave16), self._hidden(shifted)
        n, d = plain.shape
        interleaved = torch.stack([plain, advanced], dim=1).view(n * 2, d)
        return self.upstream.linear_interpolate_tensor(interleaved, frames)

    def encode_infer(self, audio: Any, frames: int) -> Any:
        """`infer.py`'s `extract_features`: float32 samples at 44.1 kHz -> (frames, 768)."""
        import librosa
        import torch

        wave16 = torch.from_numpy(librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=CONTENT_SAMPLE_RATE)).float()[None]
        return self.upstream.linear_interpolate_tensor(self._hidden(wave16.to(self.device)), frames)


class Vocoder:
    """NSF-HiFiGAN 2024.02 as upstream's `load_model` builds it: strict load, then weight norm removed."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        from safetensors.torch import load_file

        settings = json.loads((root / VOCODER_CONFIG).read_text(encoding="utf-8"))
        for name, expected in (("sampling_rate", SAMPLE_RATE), ("hop_size", HOP_SIZE), ("num_mels", N_MELS), ("n_fft", N_FFT),
                               ("fmin", MEL_FMIN), ("fmax", MEL_FMAX)):
            if int(settings[name]) != expected:
                raise ConfigError(f"NSF-HiFiGAN {name} is {settings[name]}; RIFT-SVC's mel uses {expected}")
        generator = upstream.Generator(upstream.AttrDict(settings))
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        generator.eval()
        generator.remove_weight_norm()
        self.generator = generator.to(device)

    def __call__(self, mel: Any, f0: Any) -> Any:
        """(batch, frames, 128) log-mel and (batch, frames) Hz -> (batch, samples)."""
        import torch

        with torch.no_grad():
            return self.generator(mel.transpose(1, 2), f0).squeeze(1)


def mel_and_rms(upstream: Any, rms_extractor: Any, wave: Any) -> tuple[Any, Any]:
    """(1, samples) at 44.1 kHz -> log-mel (frames, 128) and RMS (frames,), on the same frames."""
    import torch

    with torch.no_grad():
        mel = upstream.get_mel_spectrogram(wave, n_fft=N_FFT, num_mels=N_MELS, sampling_rate=SAMPLE_RATE, hop_size=HOP_SIZE,
                                           win_size=N_FFT, fmin=MEL_FMIN, fmax=MEL_FMAX)
        rms = rms_extractor(wave)
    return mel.squeeze(0).T.float(), rms.squeeze(0).float()


def extract_f0(upstream: Any, method: str, audio: Any, frames: int, device: Any) -> Any:
    """Harvest or CREPE at 10 ms, the grid RMVPE's output has, then upstream's `post_process_f0` onto the mel frames."""
    import numpy as np

    if method == "harvest":
        import pyworld

        f0, _ = pyworld.harvest(audio.astype(np.float64), SAMPLE_RATE, f0_floor=F0_MIN, f0_ceil=F0_MAX, frame_period=10)
    elif method == "crepe":
        import librosa
        import torch
        import torchcrepe

        wave16 = torch.from_numpy(librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=CONTENT_SAMPLE_RATE)).float()[None].to(device)
        with torch.no_grad():
            pitch, periodicity = torchcrepe.predict(wave16, CONTENT_SAMPLE_RATE, 160, F0_MIN, F0_MAX, "full", batch_size=512,
                                                    device=device, return_periodicity=True)
        periodicity = torchcrepe.filter.median(periodicity, 3)
        pitch = torchcrepe.filter.mean(pitch, 3)
        pitch[periodicity < 0.21] = 0
        f0 = pitch.squeeze(0).cpu().numpy()
    else:
        raise ConfigError(f"Unknown RIFT-SVC pitch extractor: {method}")
    placed = upstream.post_process_f0(np.asarray(f0, dtype=np.float32), SAMPLE_RATE, HOP_SIZE, frames, silence_front=0.0, cut_last=False)
    return np.asarray(placed, dtype=np.float32)


def build_model(upstream: Any, root: Path | None, variant: str, num_speakers: int, device: Any, *, time_schedule: str = "lognorm") -> Any:
    """The rectified-flow model with `num_speakers` new speaker rows; `root=None` leaves it untrained."""
    from safetensors.torch import load_file

    model = upstream.RF(transformer=upstream.DiT(num_speaker=max(1, num_speakers), **MODEL_CONFIGS[variant]), time_schedule=time_schedule)
    if root is not None:
        result = model.load_state_dict(load_file(str(root / DIT_SAFETENSORS)), strict=False)
        if list(result.missing_keys) != NEW_SPEAKER_KEYS or result.unexpected_keys:
            raise ConfigError(f"RIFT-SVC {variant} weights do not match: missing {list(result.missing_keys)[:4]}, "
                              f"unexpected {list(result.unexpected_keys)[:4]}")
    return model.to(device)


def use_null_speaker(model: Any) -> None:
    """For the released model, which has no speakers: every speaker row becomes the null-speaker embedding it was trained with."""
    import torch

    with torch.no_grad():
        model.transformer.spk_embed.weight[:] = model.transformer.null_spk_embed.weight[0]


def build_runtime(config: Any, device: Any, *, vocoder: bool = True) -> SimpleNamespace:
    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    return SimpleNamespace(
        upstream=upstream, root=root, device=device, variant=config.trainer.model_variant,
        f0_method=config.rift_svc.f0_extractor, contentvec=ContentVec(upstream, root, device),
        rms=upstream.RMSExtractor(hop_length=HOP_SIZE).to(device), vocoder=Vocoder(upstream, root, device) if vocoder else None,
    )


__all__ = ["ContentVec", "NEW_SPEAKER_KEYS", "Vocoder", "activated", "assets_root", "build_model", "build_runtime", "extract_f0",
           "load_vendor", "mel_and_rms", "use_null_speaker", "vendor_root"]
