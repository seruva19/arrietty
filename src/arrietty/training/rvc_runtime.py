"""Importing the vendored RVC model and building what it reads.

* The vendored tree keeps upstream's layout: the namespace packages `infer` (only `infer/module/`) and `train` (the losses,
  the mel front end and the slicer), imported by upstream with the repository root on `sys.path`. Both names are generic,
  so the tree is imported that way once, removed from `sys.modules` and `sys.path`, and put back only inside `activated()`.
* v2 at 40 kHz: `webui.py` reads `configs/v1/40k.json` for it (there is no `configs/v2/40k.json`) and builds
  `SynthesizerTrnMs768NSFsid` with `MultiPeriodDiscriminatorV2`, `sr=40000`, `is_half=False` for float32.
* ContentVec is `infer/hubert.py`'s `HubertModelWithFinalProj` on Transformers, v2 features = `last_hidden_state`,
  no input normalisation (`do_normalize: false` in RVC's preprocessor config), no attention mask.
* Pitch: upstream's `get_f0` / `compute_f0` post-processing (unvoiced frames linearly interpolated, then the mel-scale
  coarse track of 255 bins) around harvest (pyworld) or CREPE (torchcrepe) instead of RMVPE or Praat.
"""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.rvc import CONTENT_SAMPLE_RATE, F0_MAX, F0_MIN, HOP_LENGTH, N_SPEAKERS, SAMPLE_RATE, SEGMENT_SIZE, WINDOW
from arrietty.assets.rvc import CONTENTVEC_CONFIG, CONTENTVEC_SAFETENSORS, DISCRIMINATOR_SAFETENSORS, GENERATOR_SAFETENSORS, variant_dir

PACKAGES = ("infer", "train")
MODULES = ("infer.module.models", "infer.module.commons", "train.losses", "train.mel_processing", "train.dataset.slicer2")
HPARAMS = "configs/v1/40k.json"
CREPE_PERIODICITY = 0.1
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "infer" / "module" / "models.py").is_file():
        raise ConfigError("RVC's vendored source is missing: vendor/RVC")
    return Path(vendor)


def _tracked(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    saved = {name: module for name, module in sys.modules.items() if _tracked(name)}
    for name in saved:
        del sys.modules[name]
    path_before = list(sys.path)
    try:
        sys.path.insert(0, key)
        importlib.invalidate_caches()
        modules = {name: importlib.import_module(name) for name in MODULES}
        introduced = {name: module for name, module in sys.modules.items() if _tracked(name)}
    finally:
        sys.path[:] = path_before
        for name in [name for name in sys.modules if _tracked(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    models, mel, losses = modules["infer.module.models"], modules["train.mel_processing"], modules["train.losses"]
    upstream = SimpleNamespace(
        path=key, modules=introduced, Synthesizer=models.SynthesizerTrnMs768NSFsid, Discriminator=models.MultiPeriodDiscriminatorV2,
        commons=modules["infer.module.commons"], spectrogram_torch=mel.spectrogram_torch, spec_to_mel_torch=mel.spec_to_mel_torch,
        mel_spectrogram_torch=mel.mel_spectrogram_torch, discriminator_loss=losses.discriminator_loss, generator_loss=losses.generator_loss,
        feature_loss=losses.feature_loss, kl_loss=losses.kl_loss, Slicer=modules["train.dataset.slicer2"].Slicer,
    )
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


def hparams(upstream: Any) -> dict[str, Any]:
    hp = json.loads((Path(upstream.path) / HPARAMS).read_text(encoding="utf-8"))
    data, model = hp["data"], hp["model"]
    if (data["sampling_rate"], data["hop_length"], hp["train"]["segment_size"], model["spk_embed_dim"]) != (SAMPLE_RATE, HOP_LENGTH, SEGMENT_SIZE, N_SPEAKERS):
        raise ConfigError(f"RVC hparams do not describe the 40 kHz release: {data}")
    return hp


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / GENERATOR_SAFETENSORS).is_file():
        raise ConfigError(f"RVC checkpoints are missing under {root}")
    return root


def build_generator(upstream: Any, hp: dict[str, Any], state: dict | None, device: Any) -> Any:
    """`SynthesizerTrnMs768NSFsid` as `train.py` builds it, loaded strictly (float16 release tensors are cast to float32)."""
    with activated(upstream):
        model = upstream.Synthesizer(hp["data"]["filter_length"] // 2 + 1, hp["train"]["segment_size"] // hp["data"]["hop_length"], **hp["model"],
                                     is_half=False, sr=SAMPLE_RATE)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model.to(device)


def build_discriminator(upstream: Any, hp: dict[str, Any], state: dict | None, device: Any) -> Any:
    with activated(upstream):
        model = upstream.Discriminator(hp["model"]["use_spectral_norm"])
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model.to(device)


class ContentVec:
    """`infer/hubert.py` for v2: `HubertModelWithFinalProj(...).last_hidden_state` on raw 16 kHz samples."""

    def __init__(self, root: Path, device: Any):
        import torch
        from safetensors.torch import load_file
        from transformers import HubertConfig, HubertModel

        class HubertModelWithFinalProj(HubertModel):
            def __init__(self, config):
                super().__init__(config)
                self.final_proj = torch.nn.Linear(config.hidden_size, config.classifier_proj_size)

        config = HubertConfig(**json.loads((root / CONTENTVEC_CONFIG).read_text(encoding="utf-8")))
        model = HubertModelWithFinalProj(config)
        missing, unexpected = model.load_state_dict(load_file(str(root / CONTENTVEC_SAFETENSORS)), strict=False)
        if missing or unexpected:
            raise ConfigError(f"ContentVec weights do not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}")
        self.model = model.to(device).eval()
        self.device = device

    def __call__(self, audio16: Any) -> Any:
        """(samples,) float at 16 kHz -> (frames, 768) float32 numpy, 20 ms frames."""
        import torch

        with torch.no_grad():
            wave = torch.from_numpy(audio16).float().view(1, -1).to(self.device)
            return self.model(input_values=wave).last_hidden_state.squeeze(0).float().cpu().numpy()


def interpolate_unvoiced(f0: Any) -> Any | None:
    """`compute_f0`'s tail: zeros replaced by linear interpolation between voiced frames; None when nothing is voiced."""
    import numpy as np

    f0 = np.asarray(f0, dtype=np.float64).copy()
    unvoiced = f0 == 0
    if unvoiced.all():
        return None
    f0[unvoiced] = np.interp(np.where(unvoiced)[0], np.where(~unvoiced)[0], f0[~unvoiced])
    return f0


def coarse_f0(f0: Any) -> Any:
    """`FeatureInput.coarse_f0` / `Pipeline.get_f0`: 1127 ln(1 + f/700) mapped onto bins 1..255 between 50 and 1100 Hz."""
    import numpy as np

    mel_min, mel_max = 1127 * np.log(1 + F0_MIN / 700), 1127 * np.log(1 + F0_MAX / 700)
    mel = 1127 * np.log(1 + np.asarray(f0, dtype=np.float64) / 700)
    mel[mel > 0] = (mel[mel > 0] - mel_min) * 254 / (mel_max - mel_min) + 1
    mel[mel <= 1] = 1
    mel[mel > 255] = 255
    return np.rint(mel).astype(np.int64)


class Pitch:
    """A 10 ms track of `len(audio) // 160` frames at 16 kHz, from harvest or CREPE, voiced frames only (zeros elsewhere)."""

    def __init__(self, method: str, device: Any):
        if method not in ("harvest", "crepe"):
            raise ConfigError(f"Unknown RVC pitch method {method!r}")
        self.method, self.device = method, device

    def raw(self, audio16: Any) -> Any:
        import numpy as np

        frames = audio16.shape[0] // WINDOW
        if self.method == "harvest":
            import pyworld

            f0, _ = pyworld.harvest(audio16.astype(np.float64), CONTENT_SAMPLE_RATE, f0_floor=F0_MIN, f0_ceil=F0_MAX, frame_period=WINDOW / CONTENT_SAMPLE_RATE * 1000)
        else:
            import torch
            import torchcrepe

            pitch, periodicity = torchcrepe.predict(torch.tensor(np.asarray(audio16, dtype=np.float32))[None], CONTENT_SAMPLE_RATE, WINDOW, F0_MIN, F0_MAX,
                                                    "full", batch_size=512, device=self.device, return_periodicity=True)
            periodicity = torchcrepe.filter.median(periodicity, 3)
            pitch = torchcrepe.filter.mean(pitch, 3)
            pitch[periodicity < CREPE_PERIODICITY] = 0
            f0 = pitch[0].cpu().numpy()
        f0 = np.asarray(f0, dtype=np.float64)[:frames]
        return np.pad(f0, (0, frames - len(f0)))

    def track(self, audio16: Any) -> Any | None:
        return interpolate_unvoiced(self.raw(audio16))


def build_runtime(config: Any, device: Any, *, generator: bool = True, discriminator: bool = False) -> SimpleNamespace:
    from safetensors.torch import load_file

    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    hp = hparams(upstream)
    runtime = SimpleNamespace(upstream=upstream, root=root, device=device, hp=hp, contentvec=ContentVec(root, device),
                              pitch=Pitch(config.rvc.f0_method, device), generator=None, discriminator=None)
    if generator:
        runtime.generator = build_generator(upstream, hp, load_file(str(root / GENERATOR_SAFETENSORS)), device)
    if discriminator:
        runtime.discriminator = build_discriminator(upstream, hp, load_file(str(root / DISCRIMINATOR_SAFETENSORS)), device)
    return runtime


__all__ = ["ContentVec", "Pitch", "activated", "assets_root", "build_discriminator", "build_generator", "build_runtime", "coarse_f0",
           "hparams", "interpolate_unvoiced", "load_vendor", "vendor_root"]
