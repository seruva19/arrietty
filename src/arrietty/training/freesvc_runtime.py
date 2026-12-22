"""Importing the vendored FreeSVC model and building what it reads.

The vendored tree requires these isolated import and runtime adaptations:

* The tree is two top-level modules and a package with generic names (`models`, `mel_processing`, `losses`), imported by
  upstream from the repository root. They are imported that way once, then removed from `sys.modules` and `sys.path`
  and put back only inside `activated()`.
* `models/models.py` imports three content extractors and five speaker encoders from `models/content_extractors.py`
  and `models/speaker_encoders.py`, which pull s3prl, PyTorch Lightning, Coqui TTS, RawNet3 and a SPIN training tree.
  Those two modules are not vendored: stand-in modules export the same names, and the two the release uses are pointed
  at `SpinContent` and `ECAPA2Speaker` below. The others raise if built.
* `SpinModelFeatureExtractor` builds SPIN with s3prl (downloading HuBERT base first) and loads `spin.ckpt`;
  `ECAPA2SpeakerEncoder16k` fetches `Jenthe/ECAPA2` unpinned. `SpinContent` is the same encoder on `transformers`'
  `HubertModel` (max |diff| 2.5e-6 against s3prl's on the release's weights) with upstream's resampling and
  `forward_features(...)[1][-1]` output; `ECAPA2Speaker` loads the pinned TorchScript file. Their tensors are the
  release's, loaded strictly with the rest of the synthesiser.

Features are restated from upstream's scripts: `scripts/downsample.py` (24 kHz, trim at 20 dB, int16) and
`data_utils.py` for training, `scripts/inference.py` for conversion. RMVPE is replaced by harvest with upstream's
`HarvestF0Predictor.compute_f0_uv` post-processing (its `compute_f0` passes the hop as the sample rate and reads a
missing `self.fs`, so it cannot run).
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
from arrietty.configs.freesvc import CONTENT_SAMPLE_RATE, F0_MAX, F0_MIN, HOP_LENGTH, SAMPLE_RATE
from arrietty.assets.freesvc import (
    CONTENT_CONFIG,
    CONTENT_SAFETENSORS,
    ECAPA_TORCHSCRIPT,
    SPEAKER_PREFIX,
    SPEAKER_SAFETENSORS,
    SYNTHESIZER_SAFETENSORS,
    variant_dir,
)

PACKAGES = ("models", "mel_processing", "losses")
MODULES = ("models.models", "models.commons", "mel_processing", "losses")
NOT_VENDORED = {
    "models.content_extractors": ("WavLMFeatureExtractor", "HubertFeatureExtractor", "SpinModelFeatureExtractor"),
    "models.speaker_encoders": ("ByolSpeakerEncoder", "CoquiSpeakerEncoder", "DefaultSpeakerEncoder", "ECAPA2SpeakerEncoder16k", "RawNet3SpeakerEncoder44k"),
}
HPARAMS = ("configs/common.yaml", "configs/config.yaml", "configs/config-online-spin-language-emb.yaml")
HYDRA_ONLY_KEYS = ("defaults", "hydra", "path")
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "models" / "models.py").is_file():
        raise ConfigError("FreeSVC's vendored source is missing: vendor/FreeSVC")
    return Path(vendor)


def _tracked(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def _not_vendored(module: str, name: str) -> type:
    class NotVendored:
        def __init__(self, *args, **kwargs):
            raise ConfigError(f"{module}.{name} is not vendored; FreeSVC's release uses SPIN and ECAPA2")

    NotVendored.__name__ = NotVendored.__qualname__ = name
    return NotVendored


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
        for module_name, names in NOT_VENDORED.items():
            stub = types.ModuleType(module_name)
            for name in names:
                setattr(stub, name, _not_vendored(module_name, name))
            sys.modules[module_name] = stub
        modules = {name: importlib.import_module(name) for name in MODULES}
        introduced = {name: module for name, module in sys.modules.items() if _tracked(name)}
    finally:
        sys.path[:] = path_before
        for name in [name for name in sys.modules if _tracked(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    models = modules["models.models"]
    losses = modules["losses"]
    upstream = SimpleNamespace(
        path=key, modules=introduced, models=models, commons=modules["models.commons"], mel=modules["mel_processing"].mel_processing,
        SynthesizerTrn=models.SynthesizerTrn, MultiPeriodDiscriminator=models.MultiPeriodDiscriminator,
        generator_loss=losses.generator_loss, discriminator_loss=losses.discriminator_loss, feature_loss=losses.feature_loss, kl_loss=losses.kl_loss,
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


def _encoder_classes(root: Path) -> tuple[type, type]:
    import torch
    import torchaudio
    from torch import nn

    class SpinContent(nn.Module):
        """`SpinModelFeatureExtractor` on transformers: HuBERT base layout, frozen, last layer, 16 kHz input."""

        def __init__(self, config=None, checkpoint_path=None, freeze=True, svc_model_sr=16000):
            super().__init__()
            from transformers import HubertConfig, HubertModel

            settings = json.loads((Path(root) / CONTENT_CONFIG).read_text(encoding="utf-8"))
            self.hubert = HubertModel(HubertConfig(**settings))
            self.extractor_sr = CONTENT_SAMPLE_RATE
            self.svc_model_sr = svc_model_sr
            self.freeze = freeze
            if freeze:
                for param in self.parameters():
                    param.requires_grad = False
                self.eval()

        def extract_features(self, y, layer=-1):
            if self.svc_model_sr != self.extractor_sr:
                y = torchaudio.functional.resample(y, orig_freq=self.svc_model_sr, new_freq=self.extractor_sr)
            # spin_collate_fn: every channel of every item, zero-padded, no padded positions here
            wavs = torch.nn.utils.rnn.pad_sequence([w for item in y for w in item], batch_first=True)
            if self.freeze:
                with torch.no_grad():
                    c = self.hubert(wavs, output_hidden_states=layer != -1)
            else:
                c = self.hubert(wavs, output_hidden_states=layer != -1)
            hidden = c.last_hidden_state if layer == -1 else c.hidden_states[layer]
            return hidden.transpose(1, 2)

    class ECAPA2Speaker(nn.Module):
        """`ECAPA2SpeakerEncoder16k` on the pinned TorchScript file; its tensors are loaded from the release."""

        def __init__(self, device=None, spk_encoder_ckpt=None, half=False):
            super().__init__()
            self.speaker_encoder = torch.jit.load(str(Path(root) / ECAPA_TORCHSCRIPT), map_location="cpu").eval()
            self.train(False)

        def train(self, mode: bool = True):
            """Keep pretrained speaker statistics and dropout fixed during synthesiser training."""
            super().train(False)
            return self

        @property
        def model(self):
            return self.speaker_encoder

        @property
        def embedding_dim(self):
            return 192

        def forward(self, x):
            return self.speaker_encoder(x)

    return SpinContent, ECAPA2Speaker


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / SYNTHESIZER_SAFETENSORS).is_file():
        raise ConfigError(f"FreeSVC checkpoints are missing under {root}")
    return root


def hparams(upstream: Any) -> Any:
    """hyperparams.yaml as Hydra composes it (common, config, then its own keys), without the Hydra run settings."""
    from omegaconf import OmegaConf

    parts = []
    for name in HPARAMS:
        # unresolved: common.yaml's `path` interpolates Hydra's job name, which only Hydra provides
        data = OmegaConf.to_container(OmegaConf.load(str(Path(upstream.path) / name)), resolve=False)
        for key in HYDRA_ONLY_KEYS:
            data.pop(key, None)
        parts.append(OmegaConf.create(data))
    return OmegaConf.merge(*parts)


def release_state(root: Path) -> dict:
    """The release's synthesiser as `SynthesizerTrn.state_dict()` names it here."""
    from safetensors.torch import load_file

    state = dict(load_file(str(root / SYNTHESIZER_SAFETENSORS)))
    state.update({SPEAKER_PREFIX + name: value for name, value in load_file(str(root / SPEAKER_SAFETENSORS)).items()})
    state.update({"c_model.hubert." + name: value for name, value in load_file(str(root / CONTENT_SAFETENSORS)).items()})
    return state


def build_generator(upstream: Any, hp: Any, root: Path, state: dict | None, device: Any) -> Any:
    """`SynthesizerTrn` as upstream's train.py builds it, loaded strictly from `state` when given."""
    content_cls, speaker_cls = _encoder_classes(root)
    with activated(upstream):
        upstream.models.SpinModelFeatureExtractor = content_cls
        upstream.models.ECAPA2SpeakerEncoder16k = speaker_cls
        model = upstream.SynthesizerTrn(hp.data.filter_length // 2 + 1, hp.train.segment_size // hp.data.hop_length, config=hp, **hp.model)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model.to(device)


def build_discriminator(upstream: Any, hp: Any, device: Any) -> Any:
    """A fresh `MultiPeriodDiscriminator`: what train.py trains when `finetune_from_model.discriminator` is not given."""
    with activated(upstream):
        model = upstream.MultiPeriodDiscriminator(hp.model.use_spectral_norm)
    return model.to(device)


def harvest_f0(audio: Any, sampling_rate: int = SAMPLE_RATE, hop: int = HOP_LENGTH) -> Any:
    """`HarvestF0Predictor.compute_f0_uv(wav)[0]`: harvest + stonemask, resized to `len // hop` frames, unvoiced frames
    linearly interpolated from their voiced neighbours (the continuous track RMVPE's `compute_f0` also returns)."""
    import numpy as np
    import pyworld

    wav = np.asarray(audio, dtype=np.double)
    p_len = wav.shape[0] // hop
    f0, t = pyworld.harvest(wav, fs=sampling_rate, f0_floor=F0_MIN, f0_ceil=F0_MAX, frame_period=1000 * hop / sampling_rate)
    f0 = pyworld.stonemask(wav, f0, t, sampling_rate)
    source = np.array(f0)
    source[source < 0.001] = np.nan
    target = np.interp(np.arange(0, len(source) * p_len, len(source)) / p_len, np.arange(0, len(source)), source)
    f0 = np.nan_to_num(target)
    nonzero = np.nonzero(f0)[0]
    data = f0[nonzero]
    frames = np.arange(f0.shape[0]) * hop / sampling_rate
    if data.shape[0] == 0:
        return np.zeros(f0.shape[0], dtype=np.float32)
    if data.shape[0] == 1:
        return np.ones(f0.shape[0], dtype=np.float32) * data[0]
    return np.interp(frames, hop / sampling_rate * nonzero.astype(np.float32), data, left=data[0], right=data[-1])


def build_runtime(config: Any, device: Any, *, generator: bool = True, discriminator: bool = False) -> SimpleNamespace:
    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    hp = hparams(upstream)
    if (hp.data.sampling_rate, hp.data.hop_length) != (SAMPLE_RATE, HOP_LENGTH):
        raise ConfigError(f"FreeSVC hparams are {hp.data.sampling_rate} Hz / hop {hp.data.hop_length}; expected {SAMPLE_RATE} / {HOP_LENGTH}")
    runtime = SimpleNamespace(upstream=upstream, root=root, device=device, hp=hp, generator=None, discriminator=None,
                              lang2id=dict(hp.data.lang2id))
    if generator:
        runtime.generator = build_generator(upstream, hp, root, release_state(root), device)
    if discriminator:
        runtime.discriminator = build_discriminator(upstream, hp, device)
    return runtime


def spectrogram(runtime: Any, wav: Any) -> Any:
    """`spectrogram_torch(audio_norm, filter_length, sr, hop, win, center=False)`, (1, T) -> (641, frames)."""
    data = runtime.hp.data
    return runtime.upstream.mel.spectrogram_torch(wav, data.filter_length, data.sampling_rate, data.hop_length, data.win_length, center=False).squeeze(0)


def spec_to_mel(runtime: Any, spec: Any) -> Any:
    data = runtime.hp.data
    return runtime.upstream.mel.spec_to_mel_torch(spec, data.filter_length, data.n_mel_channels, data.sampling_rate, data.mel_fmin, data.mel_fmax)


def mel_of(runtime: Any, wave: Any) -> Any:
    data = runtime.hp.data
    return runtime.upstream.mel.mel_spectrogram_torch(wave, data.filter_length, data.n_mel_channels, data.sampling_rate, data.hop_length,
                                                      data.win_length, data.mel_fmin, data.mel_fmax)


__all__ = ["activated", "assets_root", "build_discriminator", "build_generator", "build_runtime", "harvest_f0", "hparams", "load_vendor",
           "mel_of", "release_state", "spec_to_mel", "spectrogram", "vendor_root"]
