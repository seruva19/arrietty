"""Importing the vendored TCSinger and running its three stages.

The vendored tree requires these isolated import adaptations:

* The tree's packages are called `utils` and `modules` and import each other by those names, also lazily. They are
  imported once, removed from `sys.modules`, and put back only inside `activated()`.
* Hyperparameters are one module-level dict filled from `egs/sdlm.yaml`, whose `base_config` chain (`egs/tcsinger.yaml`,
  `egs/sad.yaml`, then `./base.yaml`-style relative entries) is resolved against the working directory; it is read once with
  the vendored root as the working directory. `FastSpeech.__init__` deep-copies that dict into each model.
* `modules/parallel_wavegan/layers/pqmf.py` imports `scipy.signal.kaiser`, now only in `scipy.signal.windows`; the name is
  restored when absent. `modules/parallel_wavegan/models/__init__.py` imports two unused vocoders, so they are vendored.

Training routes each stage's own loss to its own parameters, as upstream's three sequential trainings do: the acoustic
losses reach the acoustic model; the SAD's diffusion loss is computed on detached acoustic outputs, as `SADTask` runs a
frozen acoustic model; the S&D-LM losses are differentiated only with respect to `sd_lm`, which `SDLMTask` alone trains.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.tcsinger import F0_MAX, F0_MIN, HOP_SIZE, SAMPLE_RATE
from arrietty.assets.tcsinger import SAD_SAFETENSORS, SDLM_SAFETENSORS, VOCODER_CONFIG, VOCODER_SAFETENSORS, variant_dir

PACKAGES = ("utils", "modules")
PHONE_SET = "ZHEN_checkpoint_phone_set.json"
EAGER = (
    "utils.commons.hparams", "utils.audio", "utils.audio.pitch.utils", "utils.text.text_encoder", "utils.metrics.ssim",
    "utils.nn.seq_utils", "modules.tts.commons.align_ops", "modules.TCSinger.tcsinger", "modules.TCSinger.sdlm",
    "modules.TCSinger.style_LM", "modules.TCSinger.style_adapt_decoder", "modules.vocoder.hifigan.hifigan_nsf",
)
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "modules" / "TCSinger" / "sdlm.py").is_file():
        raise ConfigError("TCSinger's vendored source is missing: vendor/TCSinger")
    return Path(vendor)


def _ours(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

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
    cwd = os.getcwd()
    sys.path.insert(0, key)
    try:
        os.chdir(key)
        hparams_module = importlib.import_module("utils.commons.hparams")
        hparams_module.set_hparams(config="egs/sdlm.yaml", exp_name="", print_hparams=False)
        loaded = {name: importlib.import_module(name) for name in EAGER}
        introduced = {name: module for name, module in sys.modules.items() if _ours(name)}
    finally:
        os.chdir(cwd)
        sys.path.remove(key)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    upstream = SimpleNamespace(
        path=key, modules=introduced, hparams=hparams_module.hparams,
        TCSinger=loaded["modules.TCSinger.tcsinger"].TCSinger, SADecoder=loaded["modules.TCSinger.tcsinger"].SADecoder,
        SDLM=loaded["modules.TCSinger.sdlm"].SDLM, HifiGanGenerator=loaded["modules.vocoder.hifigan.hifigan_nsf"].HifiGanGenerator,
        librosa_wav2spec=loaded["utils.audio"].librosa_wav2spec, norm_interp_f0=loaded["utils.audio.pitch.utils"].norm_interp_f0,
        build_token_encoder=loaded["utils.text.text_encoder"].build_token_encoder, ssim=loaded["utils.metrics.ssim"].ssim,
        weights_nonzero_speech=loaded["utils.nn.seq_utils"].weights_nonzero_speech,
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
    import json

    return json.loads((Path(upstream.path) / PHONE_SET).read_text(encoding="utf-8"))


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / SDLM_SAFETENSORS).is_file():
        raise ConfigError(f"TCSinger checkpoints are missing under {root}")
    return root


def build_runtime(config: Any, device: Any, *, vocoder: bool = True) -> SimpleNamespace:
    import yaml
    from safetensors.torch import load_file

    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    hp = upstream.hparams
    with activated(upstream):
        encoder = upstream.build_token_encoder(str(Path(upstream.path) / PHONE_SET))
        sdlm = upstream.SDLM(len(encoder), hp)
        sad = upstream.SADecoder()
    sdlm.load_state_dict(load_file(str(root / SDLM_SAFETENSORS)), strict=True)
    sad.load_state_dict(load_file(str(root / SAD_SAFETENSORS)), strict=True)
    generator = None
    if vocoder:
        settings = yaml.safe_load((root / VOCODER_CONFIG).read_text(encoding="utf-8"))
        if int(settings["audio_sample_rate"]) != SAMPLE_RATE or int(settings["hop_size"]) != HOP_SIZE:
            raise ConfigError(f"TCSinger's vocoder is {settings['audio_sample_rate']} Hz hop {settings['hop_size']}; the model uses {SAMPLE_RATE} and {HOP_SIZE}")
        generator = upstream.HifiGanGenerator(settings)
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        generator.remove_weight_norm()
        generator.to(device).eval()
    return SimpleNamespace(upstream=upstream, hparams=hp, encoder=encoder, sdlm=sdlm.to(device), sad=sad.to(device),
                           vocoder=generator, device=device)


def spectrogram(runtime: Any, path: Path) -> tuple[Any, Any]:
    """Upstream's 80-bin log-mel (48 kHz, hop 256, 20 Hz - 24 kHz) and the waveform."""
    hp = runtime.hparams
    with activated(runtime.upstream):
        spec = runtime.upstream.librosa_wav2spec(
            str(path), fft_size=hp["fft_size"], hop_size=hp["hop_size"], win_length=hp["win_size"], num_mels=hp["audio_num_mel_bins"],
            fmin=hp["fmin"], fmax=hp["fmax"], sample_rate=hp["audio_sample_rate"], loud_norm=hp["loud_norm"])
    return spec["mel"], spec["wav"]


def extract_f0(wav: Any, frames: int) -> Any:
    """Harvest with stonemask refinement on the mel's frame grid, 50-1000 Hz as upstream's tracker is bounded."""
    import numpy as np
    import pyworld

    x = np.asarray(wav, dtype=np.float64)
    f0, times = pyworld.harvest(x, SAMPLE_RATE, f0_floor=F0_MIN, f0_ceil=F0_MAX, frame_period=HOP_SIZE / SAMPLE_RATE * 1000)
    f0 = pyworld.stonemask(x, f0, times, SAMPLE_RATE)
    return np.pad(f0, (0, max(0, frames - len(f0))))[:frames]


def encode_phones(runtime: Any, phones: list[str]) -> list[int]:
    with activated(runtime.upstream):
        return list(runtime.encoder.encode(" ".join(phones)))


def norm_f0(runtime: Any, f0: Any) -> tuple[Any, Any]:
    with activated(runtime.upstream):
        return runtime.upstream.norm_interp_f0(f0)


def mel2ph_to_dur(mel2ph: Any, phones: int) -> Any:
    """`tasks/TCSinger/base_gen_task.py`: frames per phone from the frame-to-phone map."""
    batch = mel2ph.shape[0]
    return mel2ph.new_zeros(batch, phones + 1).scatter_add(1, mel2ph, mel2ph.new_ones(mel2ph.shape))[:, 1:]


def acoustic_losses(runtime: Any, batch: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """`TCSingerTask.run_model`: mel L1 and SSIM, the pitch diffusion's two terms, and the style quantiser's loss."""
    import torch.nn.functional as F

    up = runtime.upstream
    with activated(up):
        out = up.TCSinger.forward(
            runtime.sdlm, batch["txt_tokens"], mel2ph=batch["mel2ph"], spk_embed=None, spk_id=None, target=batch["mels"],
            ph_lengths=batch["txt_lengths"], f0=batch["f0"], uv=batch["uv"], infer=False, note=batch["notes"],
            note_dur=batch["note_durs"], note_type=batch["note_types"], mel_prompt=batch["mel_prompt"])
        target = batch["mels"]
        weights = up.weights_nonzero_speech(target)
        losses: dict[str, Any] = {}
        for part in runtime.hparams["mel_losses"].split("|"):
            name, _, scale = part.partition(":")
            scale = float(scale or 1.0)
            if name == "l1":
                losses["l1"] = scale * (F.l1_loss(out["mel_out"], target, reduction="none") * weights).sum() / weights.sum()
            elif name == "ssim":
                similarity = up.ssim(out["mel_out"][:, None] + 6.0, target[:, None] + 6.0, size_average=False)
                losses["ssim"] = scale * ((1 - similarity) * weights).sum() / weights.sum()
            else:
                raise ConfigError(f"TCSinger mel loss {name!r} is not restated here")
    losses.update(gdiff=out["gdiff"], mdiff=out["mdiff"], vq_loss=out["vq_loss"])
    return losses, out


def sad_loss(runtime: Any, out: dict[str, Any], target: Any) -> Any:
    """`SADTask.run_model`: the style adaptive decoder's diffusion loss on the acoustic model's detached outputs."""
    conditioning = {key: value.detach() for key, value in out.items() if key in ("mel_out", "content", "spk_embed", "style")}
    with activated(runtime.upstream):
        runtime.sad(target, False, conditioning, None)
    return conditioning["diff"]


def sdlm_losses(runtime: Any, batch: dict[str, Any]) -> dict[str, Any]:
    """`SDLMTask.run_model`: phone and sentence duration losses and the style-code cross-entropy, prompt and target concatenated."""
    import torch.nn.functional as F

    hp = runtime.hparams
    tokens, tokens_prompt = batch["txt_tokens"], batch["txt_tokens_prompt"]
    prompt_nonpadding = (tokens_prompt != 0).float()
    ref_dur = (mel2ph_to_dur(batch["mel2ph_prompt"], tokens_prompt.shape[1]).float() * prompt_nonpadding + 1).log()
    nonpadding = (tokens != 0).float()
    dur_gt = mel2ph_to_dur(batch["mel2ph"], tokens.shape[1]).float() * nonpadding
    with activated(runtime.upstream):
        out = runtime.sdlm(
            tokens, tokens_prompt, mel2ph=batch["mel2ph"], mel2ph_prompt=batch["mel2ph_prompt"], infer=False, tgt_mels=batch["mels"],
            ref_dur=ref_dur, tgt_dur=(dur_gt + 1).log(), mel_prompt=batch["mel_prompt"], note=batch["notes"], note_dur=batch["note_durs"],
            note_type=batch["note_types"], f0=batch["f0"], uv=batch["uv"], emotion=batch["emotion"], pace=batch["pace"],
            range_=batch["range"], singing_method=batch["singing_method"], **batch["techniques"])
    losses = {"pdur": hp["lambda_ph_dur"] * (F.mse_loss(out["dur"], (dur_gt + 1).log(), reduction="none") * nonpadding).sum() / nonpadding.sum()}
    if hp["lambda_sent_dur"] > 0:
        dur_pred = (out["dur"].exp() - 1).clamp(min=0)
        losses["sdur"] = hp["lambda_sent_dur"] * F.mse_loss((dur_pred.sum(-1) + 1).log(), (dur_gt.sum(-1) + 1).log(), reduction="mean")
    if hp["lambda_word_dur"] > 0:
        raise ConfigError("TCSinger's configuration enables word durations, which its phone-level data does not carry")
    losses["psd_pred"] = F.cross_entropy(out["vq_codes_pred"].transpose(1, 2), out["vq_codes"], ignore_index=0)
    return losses


def sing(runtime: Any, score: dict[str, Any], reference: dict[str, Any], control: dict[str, Any] | None) -> tuple[Any, dict[str, Any]]:
    """`inference/style_transfer.py` (control=None) or `inference/style_control.py`: S&D-LM, SAD, then NSF-HiFiGAN."""
    import numpy as np
    import torch

    hp, device = runtime.hparams, runtime.device
    as_tensor = lambda values, dtype: torch.tensor(np.asarray(values), dtype=dtype, device=device)[None]  # noqa: E731
    mel_prompt = as_tensor(np.clip(reference["mel"], hp["mel_vmin"], hp["mel_vmax"]), torch.float)
    with torch.no_grad(), activated(runtime.upstream):
        if control is None:
            tokens_prompt = as_tensor(reference["tokens"], torch.long)
            mel2ph_prompt = as_tensor(reference["mel2ph"], torch.long)
            ref_dur = (mel2ph_to_dur(mel2ph_prompt, tokens_prompt.shape[1]).float() * (tokens_prompt != 0).float() + 1).log()
            out = runtime.sdlm.infer(
                as_tensor(reference["tokens"] + score["tokens"], torch.long), tokens_prompt, mel2ph_prompt=mel2ph_prompt, ref_dur=ref_dur,
                mel_prompt=mel_prompt, note=as_tensor(reference["notes"] + score["notes"], torch.long),
                note_dur=as_tensor(reference["note_durations"] + score["note_durations"], torch.float),
                note_type=as_tensor(reference["note_types"] + score["note_types"], torch.long), control=False)
        else:
            out = runtime.sdlm.infer(
                as_tensor(score["tokens"], torch.long), None, mel_prompt=mel_prompt, note=as_tensor(score["notes"], torch.long),
                note_dur=as_tensor(score["note_durations"], torch.float), note_type=as_tensor(score["note_types"], torch.long),
                control=True, emotion=[control["emotion"]], singing_method=[control["singing_method"]], pace=[control["pace"]],
                range_=[control["range"]], **{name: as_tensor(flags, torch.long) for name, flags in control["techniques"].items()})
        runtime.sad(None, True, out, None)
        mel = out["mel_out"][0]
        f0 = out["f0_denorm_pred"][0][: mel.shape[0]]
        wave = runtime.vocoder(mel.T[None], f0[None]).view(-1).float().cpu().numpy()
    voiced = f0[f0 > 0]
    return wave, {"frames": int(mel.shape[0]), "median_f0": float(voiced.median()) if voiced.numel() else 0.0}
