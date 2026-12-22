"""Importing the vendored SaMoye-SVC model and building what it reads.

The vendored tree requires these isolated import and loading adaptations:

* The tree is a set of top-level packages with generic names (`vits`, `vits_decoder`, `vits_extend`, `whisper_svc`,
  `hubert`, `speaker`, and the namespace package `prepare`), imported by upstream with the model directory on `sys.path`.
  They are imported that way once, then removed from `sys.modules` and `sys.path` and put back only inside `activated()`.
* `vits/models.py` builds `prepare.preprocess_speaker.SpkEncoderHelper` inside both synthesiser classes, and that
  helper's constructor loads `speaker_pretrain/best_model.pth.tar` from the working directory with a full pickle load.
  The name `SpkEncoderHelper` in the imported `vits.models` module is pointed at `SpeakerEncoderHelper` below: the same
  LSTM encoder, config and audio processor, without that load. Its weights then come from SaMoye's own state dict
  (`spk_encoder_helper.speaker_encoder.*`), which SaMoye trained away from `best_model.pth.tar` (max |diff| 0.21).
* Upstream hands the synthesiser a list of wav paths and re-reads each file every step to compute its speaker mel. The
  helper takes those mels, computed once per file by the same `AudioProcessor` calls.

Features are restated from upstream's scripts with their own calls: `prepare/preprocess_a.py` (peak 0.6, int16),
`preprocess_crepe.py`, `preprocess_ppg.py`, `preprocess_hubert.py`, `preprocess_spec.py` for training;
`whisper_svc/inference.py`, `hubert/inference.py` and `pitch/inference.py` (`compute_f0_sing`) for conversion.
"""

from __future__ import annotations

import ast
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.samoye_svc import CONTENT_SAMPLE_RATE, HOP_LENGTH, SAMPLE_RATE, WHISPER_SECONDS
from arrietty.assets.samoye_svc import (
    DISCRIMINATOR_SAFETENSORS,
    GENERATOR_SAFETENSORS,
    HUBERT_SAFETENSORS,
    WHISPER_DIMS,
    WHISPER_SAFETENSORS,
    crepe_weights,
    variant_dir,
)

PACKAGES = ("vits", "vits_decoder", "vits_extend", "whisper_svc", "hubert", "speaker", "prepare")
MODULES = ("vits.models", "vits.commons", "vits.losses", "vits.utils", "vits.spectrogram", "vits_decoder.discriminator",
           "vits_extend.stft", "vits_extend.stft_loss", "whisper_svc.model", "whisper_svc.audio", "hubert.hubert_model",
           "speaker.models.lstm", "speaker.config", "speaker.infer", "speaker.utils.audio", "prepare.preprocess_speaker")
HPARAMS = "configs/sovits_spk_1700h.yaml"
SPEAKER_CONFIG = "speaker_pretrain/config.json"
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "vits" / "models.py").is_file():
        raise ConfigError("SaMoye-SVC's vendored source is missing: vendor/SaMoyeSVC")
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
        modules = {name: importlib.import_module(name) for name in MODULES}
        introduced = {name: module for name, module in sys.modules.items() if _tracked(name)}
    finally:
        sys.path[:] = path_before
        for name in [name for name in sys.modules if _tracked(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    upstream = SimpleNamespace(
        path=key, modules=introduced, models=modules["vits.models"], commons=modules["vits.commons"], kl_loss=modules["vits.losses"].kl_loss,
        f0_to_coarse=modules["vits.utils"].f0_to_coarse, load_wav_to_torch=modules["vits.utils"].load_wav_to_torch,
        spectrogram_torch=modules["vits.spectrogram"].spectrogram_torch, Discriminator=modules["vits_decoder.discriminator"].Discriminator,
        TacotronSTFT=modules["vits_extend.stft"].TacotronSTFT, MultiResolutionSTFTLoss=modules["vits_extend.stft_loss"].MultiResolutionSTFTLoss,
        AudioEncoder=modules["whisper_svc.model"].AudioEncoder, whisper_audio=modules["whisper_svc.audio"],
        HubertSoft=modules["hubert.hubert_model"].HubertSoft, LSTMSpeakerEncoder=modules["speaker.models.lstm"].LSTMSpeakerEncoder,
        SpeakerEncoderConfig=modules["speaker.config"].SpeakerEncoderConfig, read_json=modules["speaker.infer"].read_json,
        AudioProcessor=modules["speaker.utils.audio"].AudioProcessor, UpstreamSpkEncoderHelper=modules["prepare.preprocess_speaker"].SpkEncoderHelper,
    )
    upstream.SpeakerEncoderHelper = _speaker_helper_class(upstream)
    upstream.models.SpkEncoderHelper = upstream.SpeakerEncoderHelper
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


def _speaker_helper_class(upstream: Any) -> type:
    import torch
    from torch import nn

    class SpeakerEncoderHelper(nn.Module):
        """`SpkEncoderHelper` without its `load_checkpoint` of best_model.pth.tar; forward takes the speaker mels."""

        def __init__(self, root_path=None):
            super().__init__()
            config_dict = upstream.read_json(str(Path(upstream.path) / SPEAKER_CONFIG))
            config = upstream.SpeakerEncoderConfig(config_dict)
            config.from_dict(config_dict)
            self.speaker_encoder = upstream.LSTMSpeakerEncoder(
                config.model_params["input_dim"], config.model_params["proj_dim"], config.model_params["lstm_dim"],
                config.model_params["num_lstm_layers"],
            )
            self.speaker_encoder.eval()
            self.speaker_encoder_ap = upstream.AudioProcessor(**config.audio, verbose=False)
            self.speaker_encoder_ap.do_sound_norm = True
            self.speaker_encoder_ap.do_trim_silence = True

        def mel(self, path: Path) -> Any:
            """`forward`'s per-file preprocessing: 16 kHz, trimmed, peak 0.95, 80-bin normalised mel, (frames, 80)."""
            ap = self.speaker_encoder_ap
            waveform = ap.load_wav(str(path), sr=ap.sample_rate)
            return torch.from_numpy(ap.melspectrogram(waveform).T)

        def forward(self, mels, infer=False):
            embeds = torch.zeros(len(mels), self.speaker_encoder.proj_dim)
            device = next(self.speaker_encoder.parameters()).device
            for i, spec in enumerate(mels):
                embeds[i] = self.speaker_encoder.compute_embedding(spec.to(device).unsqueeze(0), infer=infer)
            return embeds

    return SpeakerEncoderHelper


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / GENERATOR_SAFETENSORS).is_file():
        raise ConfigError(f"SaMoye-SVC checkpoints are missing under {root}")
    return root


def hparams(upstream: Any) -> Any:
    from omegaconf import OmegaConf

    return OmegaConf.load(str(Path(upstream.path) / HPARAMS))


def build_generator(upstream: Any, hp: Any, state: dict | None, device: Any, *, infer: bool = False) -> Any:
    """`SynthesizerTrn` (or `SynthesizerInfer`) as upstream builds it, loaded strictly from `state` when given."""
    cls = upstream.models.SynthesizerInfer if infer else upstream.models.SynthesizerTrn
    with activated(upstream):
        model = cls(hp.data.filter_length // 2 + 1, hp.data.segment_size // hp.data.hop_length, hp)
    if state is not None:
        if infer:  # svc_inference.py's load_svc_model copies the keys SynthesizerInfer has out of `model_g`
            missing = [key for key in model.state_dict() if key not in state]
            if missing:
                raise ConfigError(f"SaMoye-SVC generator lacks {missing[:4]}")
            state = {key: state[key] for key in model.state_dict()}
        model.load_state_dict(state, strict=True)
    return model.to(device)


def build_discriminator(upstream: Any, hp: Any, state: dict | None, device: Any) -> Any:
    with activated(upstream):
        model = upstream.Discriminator(hp)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model.to(device)


class Whisper:
    """`whisper_svc/inference.py`'s `load_model`: the encoder with its last quarter of blocks deleted, half precision on GPU."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        from safetensors.torch import load_file

        dims = json.loads((root / WHISPER_DIMS).read_text(encoding="utf-8"))
        encoder = upstream.AudioEncoder(dims["n_mels"], dims["n_audio_ctx"], dims["n_audio_state"], dims["n_audio_head"], dims["n_audio_layer"])
        cut = -1 * (len(encoder.blocks) // 4)
        del encoder.blocks[cut:]
        encoder.load_state_dict(load_file(str(root / WHISPER_SAFETENSORS)), strict=True)
        encoder.eval()
        self.half = device.type != "cpu"
        self.encoder = (encoder.half() if self.half else encoder).to(device)
        self.audio = upstream.whisper_audio
        self.device = device

    def _encode(self, audio: Any, noise: float) -> Any:
        import torch

        mel = self.audio.log_mel_spectrogram(audio).to(self.device)
        if self.half:
            mel = mel.half()
        with torch.no_grad():
            if noise:
                mel = mel + torch.randn_like(mel) * noise
            return self.encoder(mel.unsqueeze(0)).squeeze().data.cpu().float().numpy()

    def train_features(self, audio: Any) -> Any:
        """`preprocess_ppg.py`: the clip padded or trimmed to Whisper's window, `len // 320` frames, no noise."""
        frames = audio.shape[0] // 320
        return self._encode(self.audio.pad_or_trim(audio), 0.0)[:frames]

    def infer_features(self, audio: Any) -> Any:
        """`whisper_svc/inference.py`'s `pred_ppg`: 15 s pieces, mel noise of 0.1."""
        import numpy as np

        piece = WHISPER_SECONDS // 2 * CONTENT_SAMPLE_RATE
        out, start = [], 0
        while start + piece < audio.shape[0]:
            out.extend(self._encode(audio[start:start + piece], 0.1)[: piece // 320])
            start += piece
        if start < audio.shape[0]:
            out.extend(self._encode(audio[start:], 0.1)[: (audio.shape[0] - start) // 320])
        return np.asarray(out, dtype=np.float32)


class Hubert:
    """`hubert/inference.py`'s `load_model` (HuBERT-Soft, half precision on GPU) and its two extraction loops."""

    def __init__(self, upstream: Any, root: Path, device: Any):
        from safetensors.torch import load_file

        with activated(upstream):
            model = upstream.HubertSoft()
        model.load_state_dict(load_file(str(root / HUBERT_SAFETENSORS)), strict=True)
        model.eval()
        self.half = device.type != "cpu"
        self.model = (model.half() if self.half else model).to(device)
        self.device = device

    def _units(self, audio: Any) -> Any:
        import torch

        feats = torch.from_numpy(audio).to(self.device)[None, None, :]
        if self.half:
            feats = feats.half()
        with torch.no_grad():
            return self.model.units(feats).squeeze(0).data.cpu().float().numpy()

    def train_features(self, audio: Any) -> Any:
        """`preprocess_hubert.py`: the whole clip at once."""
        return self._units(audio)

    def infer_features(self, audio: Any) -> Any:
        """`hubert/inference.py`'s `pred_vec`: 20 s pieces."""
        import numpy as np

        piece, out, start = 20 * CONTENT_SAMPLE_RATE, [], 0
        while start + piece < audio.shape[0]:
            out.extend(self._units(audio[start:start + piece]))
            start += piece
        if start < audio.shape[0]:
            out.extend(self._units(audio[start:]))
        return np.asarray(out, dtype=np.float32)


class Pitch:
    """Upstream's CREPE calls on torchcrepe 0.0.23 (whose `predict` has the same signature and viterbi default)."""

    def __init__(self, device: Any):
        crepe_weights()
        self.device = device

    def _predict(self, audio: Any, hop: int, periodicity: bool) -> Any:
        import numpy as np
        import torch
        import torchcrepe

        wave = torch.tensor(np.copy(audio))[None]
        wave = wave + torch.randn_like(wave) * 0.001
        return torchcrepe.predict(wave, CONTENT_SAMPLE_RATE, hop, 50, 1000, "full", batch_size=512, device=self.device,
                                  return_periodicity=periodicity)

    def train_track(self, audio: Any) -> Any:
        """`preprocess_crepe.py`: 10 ms, periodicity median 7, pitch mean 5, zero where periodicity < 0.5."""
        import torchcrepe

        pitch, periodicity = self._predict(audio, 160, True)
        periodicity = torchcrepe.filter.median(periodicity, 7)
        pitch = torchcrepe.filter.mean(pitch, 5)
        pitch[periodicity < 0.5] = 0
        return pitch.squeeze(0).cpu().numpy()

    def infer_track(self, audio: Any) -> Any:
        """`pitch/inference.py`'s `compute_f0_sing`, then `save_csv_pitch` / `load_csv_pitch`: 20 ms repeated onto 10 ms,
        mean 5, no voicing gate, truncated to whole Hz."""
        import numpy as np
        import torchcrepe

        pitch = self._predict(audio, 320, False)
        pitch = np.repeat(pitch, 2, -1)
        pitch = torchcrepe.filter.mean(pitch, 5)
        return np.asarray([int(value) for value in pitch.squeeze(0).cpu().numpy()], dtype=np.float32)


def build_runtime(config: Any, device: Any, *, generator: bool = True, discriminator: bool = False) -> SimpleNamespace:
    from safetensors.torch import load_file
    import torch

    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    hp = hparams(upstream)
    runtime = SimpleNamespace(
        upstream=upstream, root=root, device=device, hp=hp, whisper=Whisper(upstream, root, device), hubert=Hubert(upstream, root, device),
        pitch=Pitch(device), generator=None, discriminator=None,
        stft=upstream.TacotronSTFT(filter_length=hp.data.filter_length, hop_length=hp.data.hop_length, win_length=hp.data.win_length,
                                   n_mel_channels=hp.data.mel_channels, sampling_rate=hp.data.sampling_rate, mel_fmin=hp.data.mel_fmin,
                                   mel_fmax=hp.data.mel_fmax, center=False, device=device),
        stft_criterion=upstream.MultiResolutionSTFTLoss(device, ast.literal_eval(hp.mrd.resolutions)),
        speaker_criterion=torch.nn.CosineEmbeddingLoss(),
    )
    if (hp.data.sampling_rate, hp.data.hop_length) != (SAMPLE_RATE, HOP_LENGTH):
        raise ConfigError(f"SaMoye-SVC hparams are {hp.data.sampling_rate} Hz / hop {hp.data.hop_length}; expected {SAMPLE_RATE} / {HOP_LENGTH}")
    if generator:
        runtime.generator = build_generator(upstream, hp, load_file(str(root / GENERATOR_SAFETENSORS)), device)
    if discriminator:
        runtime.discriminator = build_discriminator(upstream, hp, load_file(str(root / DISCRIMINATOR_SAFETENSORS)), device)
    runtime.speaker_mel = build_generator(upstream, hp, None, torch.device("cpu"), infer=True).spk_encoder_helper.mel
    return runtime


__all__ = ["Hubert", "Pitch", "Whisper", "activated", "assets_root", "build_discriminator", "build_generator", "build_runtime",
           "hparams", "load_vendor", "vendor_root"]
