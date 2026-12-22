"""Importing the vendored StyleSinger and computing what it reads.

The vendored tree requires these isolated import adaptations:

* The tree's packages are called `utils`, `modules` and `data_gen`, and they import each other by those names - also lazily,
  inside constructors (`StyleSinger.__init__` imports the diffusion decoder). They are imported once, removed from
  `sys.modules`, and put back only inside `activated()`, so no other backend sees them and a lazy import always resolves.
* Hyperparameters live in one module-level dict filled from `egs/stylesinger.yaml`, whose `base_config` chain is written
  relative to the working directory; it is read once with the vendored root as the working directory.
* `modules/parallel_wavegan/layers/pqmf.py` imports `scipy.signal.kaiser`, which current scipy keeps only in
  `scipy.signal.windows`; the name is restored on `scipy.signal` when absent.
* `utils/cwt.py` imports `pycwt` at module scope for continuous-wavelet pitch, which this model does not use; a stand-in
  satisfies the import when the package is absent.
"""

from __future__ import annotations

import json
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.stylesinger import F0_MAX, F0_MIN, GLOBAL_STEP, HOP_SIZE, SAMPLE_RATE
from arrietty.assets.stylesinger import ACOUSTIC_SAFETENSORS, EMOTION_SAFETENSORS, VOCODER_CONFIG, VOCODER_SAFETENSORS, variant_dir

PACKAGES = ("utils", "modules", "data_gen")
PHONE_SET = "ZH_checkpoint_phone_set.json"
EAGER = (
    "utils.hparams", "utils.audios", "utils.pitch_utils", "utils.text.text_encoder",
    "modules.StyleSinger.stylesinger", "modules.diff.shallow_diffusion_tts", "modules.commons.ssim",
    "modules.fastspeech.tts_modules", "modules.hifigan.hifigan_nsf",
    "data_gen.tts.emotion.inference", "data_gen.tts.emotion.audio", "data_gen.tts.emotion.model",
)
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "modules" / "StyleSinger" / "stylesinger.py").is_file():
        raise ConfigError("StyleSinger's vendored source is missing: vendor/StyleSinger")
    return Path(vendor)


def _ours(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib
    import importlib.util

    import scipy.signal
    import scipy.signal.windows

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    if not hasattr(scipy.signal, "kaiser"):
        scipy.signal.kaiser = scipy.signal.windows.kaiser
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    stub_pycwt = "pycwt" not in sys.modules and importlib.util.find_spec("pycwt") is None
    if stub_pycwt:
        sys.modules["pycwt"] = types.ModuleType("pycwt")
        sys.modules["pycwt"].wavelet = SimpleNamespace()
    cwd = os.getcwd()
    sys.path.insert(0, key)
    try:
        os.chdir(key)
        hparams_module = importlib.import_module("utils.hparams")
        hparams_module.set_hparams(config="egs/stylesinger.yaml", exp_name="", print_hparams=False)
        loaded = {name: importlib.import_module(name) for name in EAGER}
        introduced = {name: module for name, module in sys.modules.items() if _ours(name)}
    finally:
        os.chdir(cwd)
        sys.path.remove(key)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
        if stub_pycwt:
            sys.modules.pop("pycwt", None)
    stylesinger = loaded["modules.StyleSinger.stylesinger"]
    upstream = SimpleNamespace(
        path=key, modules=introduced, hparams=hparams_module.hparams,
        StyleSinger=stylesinger.StyleSinger, expand_states=stylesinger.expand_states,
        ssim=loaded["modules.commons.ssim"].ssim, mel2ph_to_dur=loaded["modules.fastspeech.tts_modules"].mel2ph_to_dur,
        librosa_wav2spec=loaded["utils.audios"].librosa_wav2spec, norm_interp_f0=loaded["utils.pitch_utils"].norm_interp_f0,
        build_token_encoder=loaded["utils.text.text_encoder"].build_token_encoder,
        HifiGanGenerator=loaded["modules.hifigan.hifigan_nsf"].HifiGanGenerator,
        emotion_inference=loaded["data_gen.tts.emotion.inference"], emotion_audio=loaded["data_gen.tts.emotion.audio"],
        EmotionEncoder=loaded["data_gen.tts.emotion.model"].EmotionEncoder,
    )
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    sys.path.insert(0, upstream.path)
    try:
        yield upstream
    finally:
        sys.path.remove(upstream.path)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


def phone_set(upstream: Any) -> list[str]:
    return json.loads((Path(upstream.path) / PHONE_SET).read_text(encoding="utf-8"))


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / ACOUSTIC_SAFETENSORS).is_file():
        raise ConfigError(f"StyleSinger checkpoints are missing under {root}")
    return root


def build_runtime(config: Any, device: Any, *, vocoder: bool = True) -> SimpleNamespace:
    import torch
    import yaml
    from resemblyzer import VoiceEncoder
    from safetensors.torch import load_file

    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    with activated(upstream):
        encoder = upstream.build_token_encoder(str(Path(upstream.path) / PHONE_SET))
        model = upstream.StyleSinger(encoder)
    model.load_state_dict(load_file(str(root / ACOUSTIC_SAFETENSORS)), strict=True)
    emotion = upstream.EmotionEncoder(device, torch.device("cpu"))
    emotion.load_state_dict(load_file(str(root / EMOTION_SAFETENSORS)), strict=True)
    emotion.to(device).eval()
    # upstream's `embed_utterance` reads the encoder from module globals that its `load_model` would set
    upstream.emotion_inference._model = emotion
    upstream.emotion_inference._device = device
    generator = None
    if vocoder:
        settings = yaml.safe_load((root / VOCODER_CONFIG).read_text(encoding="utf-8"))
        if int(settings["audio_sample_rate"]) != SAMPLE_RATE or int(settings["hop_size"]) != HOP_SIZE:
            raise ConfigError(f"StyleSinger's vocoder is {settings['audio_sample_rate']} Hz hop {settings['hop_size']}; the model uses {SAMPLE_RATE} and {HOP_SIZE}")
        generator = upstream.HifiGanGenerator(settings)
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        generator.remove_weight_norm()
        generator.to(device).eval()
    return SimpleNamespace(upstream=upstream, hparams=upstream.hparams, encoder=encoder, model=model.to(device),
                           voice=VoiceEncoder(device=device, verbose=False), vocoder=generator, device=device)


def spectrogram(runtime: Any, path: Path) -> tuple[Any, Any]:
    """Upstream's 80-bin log-mel (48 kHz, hop 256, 20 Hz - 24 kHz) and the waveform, float16 as the binarizer keeps it."""
    import numpy as np

    hp = runtime.hparams
    with activated(runtime.upstream):
        spec = runtime.upstream.librosa_wav2spec(
            str(path), fft_size=hp["fft_size"], hop_size=hp["hop_size"], win_length=hp["win_size"], num_mels=hp["audio_num_mel_bins"],
            fmin=hp["fmin"], fmax=hp["fmax"], sample_rate=hp["audio_sample_rate"], loud_norm=hp["loud_norm"])
    return spec["mel"], spec["wav"].astype(np.float16)


def extract_f0(wav: Any, frames: int) -> Any:
    """Harvest with stonemask refinement on the mel's frame grid, 80-800 Hz as upstream's tracker is bounded."""
    import numpy as np
    import pyworld

    x = np.asarray(wav, dtype=np.float64)
    period = HOP_SIZE / SAMPLE_RATE * 1000
    f0, times = pyworld.harvest(x, SAMPLE_RATE, f0_floor=F0_MIN, f0_ceil=F0_MAX, frame_period=period)
    f0 = pyworld.stonemask(x, f0, times, SAMPLE_RATE)
    return np.pad(f0, (0, max(0, frames - len(f0))))[:frames]


def embeddings(runtime: Any, path: Path, wav: Any) -> tuple[Any, Any]:
    """Speaker and emotion embeddings exactly as upstream's binarizer and inference script compute them."""
    import numpy as np

    speaker = runtime.voice.embed_utterance(wav)
    with activated(runtime.upstream):
        emotion_audio = runtime.upstream.emotion_audio.preprocess_wav(str(path))
        emotion = runtime.upstream.emotion_inference.embed_utterance(emotion_audio, using_partials=True)
    return np.asarray(speaker, np.float32), np.asarray(emotion, np.float32)


def encode_phones(runtime: Any, phones: list[str]) -> list[int]:
    with activated(runtime.upstream):
        return list(runtime.encoder.encode(" ".join(phones)))


def acoustic_losses(runtime: Any, batch: dict[str, Any], global_steps: int = GLOBAL_STEP) -> dict[str, Any]:
    """`StyleSingerTask.run_model`'s terms: mel L1 and SSIM, phone and sentence duration, the shallow diffusion, the style
    quantiser's commitment and attention guide, and both pitch diffusions' Gaussian and multinomial losses."""
    import torch.nn.functional as F

    hp, up = runtime.hparams, runtime.upstream
    with activated(up):
        out = runtime.model(batch["txt_tokens"], mel2ph=batch["mel2ph"], spk_embed=batch["spk_embed"], emo_embed=batch["emo_embed"],
                            ref_mels=batch["mels"], ref_f0=batch["f0"], f0=batch["f0"], uv=batch["uv"], tgt_mels=batch["mels"],
                            global_steps=global_steps, infer=False, note=batch["notes"], note_dur=batch["note_durs"],
                            note_type=batch["note_types"])
    target, mel_out = batch["mels"], out["mel_out"]
    weights = target.abs().sum(-1, keepdim=True).ne(0).float().repeat(1, 1, target.size(-1))
    losses: dict[str, Any] = {}
    for part in hp["mel_loss"].split("|"):
        name, _, scale = part.partition(":")
        scale = float(scale or 1.0)
        if name == "l1":
            losses["l1"] = scale * (F.l1_loss(mel_out, target, reduction="none") * weights).sum() / weights.sum()
        elif name == "ssim":
            similarity = up.ssim(mel_out[:, None] + 6.0, target[:, None] + 6.0, size_average=False)
            losses["ssim"] = scale * ((1 - similarity) * weights).sum() / weights.sum()
        else:
            raise ConfigError(f"StyleSinger mel loss {name!r} is not restated here")
    tokens = batch["txt_tokens"]
    nonpadding = (tokens != 0).float()
    with activated(up):
        dur_gt = up.mel2ph_to_dur(batch["mel2ph"], tokens.shape[1]).float() * nonpadding
    losses["pdur"] = hp["lambda_ph_dur"] * (F.mse_loss(out["dur"], (dur_gt + 1).log(), reduction="none") * nonpadding).sum() / nonpadding.sum()
    if hp["lambda_sent_dur"] > 0:
        dur_pred = (out["dur"].exp() - 1).clamp(min=0)
        losses["sdur"] = hp["lambda_sent_dur"] * F.mse_loss((dur_pred.sum(-1) + 1).log(), (dur_gt.sum(-1) + 1).log(), reduction="mean")
    if hp["lambda_word_dur"] > 0:
        raise ConfigError("StyleSinger's configuration enables word durations, which its phone-level data does not carry")
    for name in ("diff", "gloss", "rq_loss", "gdiff1", "mdiff1", "gdiff2", "mdiff2"):
        losses[name] = out[name]
    return losses


def total(losses: dict[str, Any]) -> Any:
    import torch

    return sum(value for value in losses.values() if isinstance(value, torch.Tensor))


def synthesize(runtime: Any, score: dict[str, Any], reference: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """`StyleSingerInfer.forward_model`: durations, pitch and mel predicted from the score and the reference."""
    import torch

    hp, up, device = runtime.hparams, runtime.upstream, runtime.device
    as_tensor = lambda values, dtype: torch.tensor(values, dtype=dtype, device=device)[None]  # noqa: E731
    ref_mel = torch.tensor(reference["mel"], dtype=torch.float, device=device)[None]
    with activated(up):
        ref_f0, _ = up.norm_interp_f0(reference["f0"][: ref_mel.shape[1]], hp)
    with torch.no_grad(), activated(up):
        out = runtime.model(
            as_tensor(score["tokens"], torch.long), spk_embed=as_tensor(reference["spk_embed"], torch.float),
            emo_embed=as_tensor(reference["emo_embed"], torch.float), ref_mels=ref_mel, ref_f0=ref_f0[None].to(device),
            global_steps=GLOBAL_STEP, infer=True, note=as_tensor(score["notes"], torch.long),
            note_dur=as_tensor(score["note_durations"], torch.float), note_type=as_tensor(score["note_types"], torch.long))
        mel = out["mel_out"][0]
        mask = mel.abs().sum(-1) > 0
        mel = mel[mask].clamp(hp["mel_vmin"], hp["mel_vmax"])
        f0 = out["f0_denorm"][0][mask]
        wave = runtime.vocoder(mel.T[None], f0[None]).view(-1).float().cpu().numpy()
    voiced = f0[f0 > 0]
    return wave, {"frames": int(mel.shape[0]), "median_f0": float(voiced.median()) if voiced.numel() else 0.0}


__all__ = ["activated", "acoustic_losses", "assets_root", "build_runtime", "embeddings", "encode_phones", "extract_f0",
           "load_vendor", "phone_set", "spectrogram", "synthesize", "total", "vendor_root"]
