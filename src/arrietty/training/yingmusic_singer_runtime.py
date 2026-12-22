"""Importing the vendored YingMusic-Singer-Plus and computing what it reads.

The vendored tree requires these isolated import and loading adaptations:

* Every module imports the others as `src.YingMusicSinger.*`, so the top-level package is called `src` - a name any
  checkout with a `src/` directory on the path also answers to. The tree is imported once, removed from `sys.modules`,
  and put back only inside `activated()`; nothing else sees a `src` package and a lazy import (`Singer.__init__` imports
  `melody.SmoothMelody`, `CNENTokenizer.__init__` the whole g2p front end, `hydra` resolves the DiT by dotted name) always
  resolves to the vendored tree.
* The g2p front end opens its lexicon, vocabulary and polyphone tables by paths relative to the working directory, builds
  an onnxruntime session for `poly_bert_model.onnx` at import, and six espeak-ng phonemizer backends. Imports and the
  tokenizer's construction run with the vendored root as working directory; the onnx path is redirected to the pinned
  copy under the checkpoints, as DiffRhythm's runtime does for the same file.
* The DiT's attention ignores its padding mask (`attn_mask_enabled: False` in the release config), so batches pad into
  attention. Each clip is run alone, as upstream's sampler runs one sequence, and gradients accumulate over the batch.
"""

from __future__ import annotations

import json
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.yingmusic_singer import (
    AUDIO_DROP_PROB, CONDITION_DROP_PROB, LATENT_RATE, MASK_FRACTION, MAX_LATENT_FRAMES, SAMPLE_RATE,
)
from arrietty.assets.yingmusic_singer import CFM_SAFETENSORS, G2P_FILE, MELODY_SAFETENSORS, VAE_SAFETENSORS, variant_dir

PACKAGE = "src"
MARKER = Path("src/YingMusicSinger/models/model.py")
MODEL_CONFIG = "src/YingMusicSinger/config/YingMusic_Singer.yaml"
VAE_CONFIG = "src/YingMusicSinger/config/stable_audio_2_0_vae_20hz_official.json"
EAGER = (
    "src.YingMusicSinger.infer.YingMusicSinger", "src.YingMusicSinger.models", "src.YingMusicSinger.models.dit",
    "src.YingMusicSinger.models.model", "src.YingMusicSinger.melody.SmoothMelody", "src.YingMusicSinger.utils.common",
    "src.YingMusicSinger.utils.lrc_align", "src.YingMusicSinger.utils.cnen_tokenizer",
    "src.YingMusicSinger.utils.f5_tts.g2p.g2p_generation",
)
ADAPTER_FILE, ADAPTER_CONFIG = "adapter_model.safetensors", "adapter_config.json"
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / MARKER).is_file():
        raise ConfigError("YingMusic-Singer's vendored source is missing: vendor/YingMusicSinger")
    return Path(vendor)


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / CFM_SAFETENSORS).is_file():
        raise ConfigError(f"YingMusic-Singer checkpoints are missing under {root}")
    return root


def _ours(name: str) -> bool:
    return name == PACKAGE or name.startswith(PACKAGE + ".")


@contextmanager
def _onnx_redirect(model_path: Path):
    import onnxruntime

    original = onnxruntime.InferenceSession

    def redirected(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, os.PathLike)) and Path(path).name == G2P_FILE:
            path = str(model_path)
        return original(path, *args, **kwargs)

    onnxruntime.InferenceSession = redirected
    try:
        yield
    finally:
        onnxruntime.InferenceSession = original


def load_vendor(vendor: Path, g2p_onnx: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    if not Path(g2p_onnx).is_file():
        raise ConfigError(f"The lyric front end's polyphone model is missing: {g2p_onnx}")
    from arrietty.yingmusic_singer_dependencies import prepare_yingmusic_singer_espeak

    prepare_yingmusic_singer_espeak()
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    cwd = os.getcwd()
    sys.path.insert(0, key)
    try:
        os.chdir(key)
        with _onnx_redirect(Path(g2p_onnx).resolve()):
            loaded = {name: importlib.import_module(name) for name in EAGER}
        introduced = {name: module for name, module in sys.modules.items() if _ours(name)}
    finally:
        os.chdir(cwd)
        sys.path.remove(key)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    upstream = SimpleNamespace(
        path=key, modules=introduced,
        YingMusicSinger=loaded["src.YingMusicSinger.infer.YingMusicSinger"].YingMusicSinger,
        interpolate=loaded["src.YingMusicSinger.models.model"].interpolation_midi_continuous,
        common=loaded["src.YingMusicSinger.utils.common"], lrc=loaded["src.YingMusicSinger.utils.lrc_align"],
    )
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any, *, cwd: bool = False):
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    sys.path.insert(0, upstream.path)
    previous = os.getcwd()
    if cwd:
        os.chdir(upstream.path)
    try:
        yield upstream
    finally:
        if cwd:
            os.chdir(previous)
        sys.path.remove(upstream.path)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


def build_runtime(config: Any, device: Any) -> SimpleNamespace:
    from safetensors.torch import load_file

    root = assets_root(config)
    upstream = load_vendor(vendor_root(config), root / G2P_FILE)
    with activated(upstream, cwd=True):
        wrapper = upstream.YingMusicSinger(model_cfg_path=MODEL_CONFIG, vae_config_path=VAE_CONFIG, is_distilled=False, use_ema=True)
    wrapper.model.load_state_dict(load_file(str(root / CFM_SAFETENSORS)), strict=True)
    wrapper.vae.load_state_dict(load_file(str(root / VAE_SAFETENSORS)), strict=True)
    melody = load_file(str(root / MELODY_SAFETENSORS))
    for name in ("midi_teacher", "melody_spectrogram_extract"):
        prefix = name + "."
        getattr(wrapper, name).load_state_dict({k[len(prefix):]: v for k, v in melody.items() if k.startswith(prefix)}, strict=True)
    for parameter in wrapper.parameters():
        parameter.requires_grad = False
    wrapper.to(device).eval()
    return SimpleNamespace(upstream=upstream, wrapper=wrapper, singer=wrapper.model, device=device)


# ---------------------------------------------------------------- features, as upstream's `prepare_input` computes them


def load_audio(path: Path) -> tuple[Any, int]:
    import soundfile as sf
    import torch

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), int(rate)


def encode_latent(runtime: Any, wav: Any, rate: int) -> Any:
    """Stable Audio 2 VAE latent, [frames, 64]: resampled to 44.1 kHz stereo, peak-normalised to -6 dBFS, one posterior sample."""
    with activated(runtime.upstream):
        return runtime.wrapper.vae.encode_audio(wav, in_sr=rate).transpose(1, 2)[0].float()


def melody_latent(runtime: Any, wav: Any, rate: int, frames: int) -> Any:
    """SOME's encoder on upstream's 80-bin mel, interpolated to `frames` and passed through `MIDIFuzzDisturb`, [frames, 128]."""
    import torch

    with torch.no_grad(), activated(runtime.upstream):
        mel = runtime.wrapper.melody_spectrogram_extract(audio=wav, sr=rate)
        midi_p, bound_p = runtime.wrapper.midi_teacher(mel.transpose(1, 2))
        midi, _ = runtime.upstream.interpolate(midi_p=midi_p, bound_p=bound_p, total_len=frames)
        return runtime.singer.smoothMelody_MIDIFuzzDisturb(midi)[0].float()


def lyric_tokens(runtime: Any, lines: list[str], starts: list[float], frames: int, where: str) -> Any:
    """`align_lrc_sentence_level`: each line's IPA tokens and a separator, placed at its onset frame (or right after the previous line)."""
    import torch

    try:
        with activated(runtime.upstream, cwd=True):
            tokens, _ = runtime.upstream.lrc.align_lrc_sentence_level(
                tokenizer=runtime.wrapper.cnen_tokenizer, lrc_start_times=starts, lrc_lines=lines, total_lens=frames, vae_frame_rate=LATENT_RATE)
    except AssertionError as exc:
        raise ConfigError(f"{where}: the lyrics need more token frames than the recording has ({frames} at {LATENT_RATE:.2f} Hz)") from exc
    return torch.as_tensor(tokens, dtype=torch.long)


# ---------------------------------------------------------------- the objective


def flow_matching_terms(runtime: Any, clip: dict[str, Any], *, dropout: bool, cka_weight: float, rng: random.Random | None = None,
                        autocast_dtype: Any = None) -> dict[str, Any]:
    """F5-TTS's conditional flow matching as `Singer`'s constructor parameterises it, on one clip.

    A 70-100 % span of latent frames is the target; the rest is the audio prompt. The melody latent is zeroed over the
    prompt, as upstream's sampler zeroes it. The velocity MSE is taken over the span. With `dropout`, the audio prompt is
    dropped with probability 0.3 and every condition (prompt, lyrics, melody) with 0.2. The CKA term compares the
    predicted velocity's and the melody's frame-similarity structure over the span (paper eq. 3).
    """
    import torch
    import torch.nn.functional as F

    device = runtime.device
    x1 = clip["x1"].to(device)[None]
    tokens = clip["tokens"].to(device)[None]
    midi = clip["midi"].to(device)[None]
    frames = x1.shape[1]
    common = runtime.upstream.common
    frac = torch.zeros(1, device=device).uniform_(*MASK_FRACTION)
    span = common.mask_from_frac_lengths(torch.full((1,), frames, device=device), frac)
    x0 = torch.randn_like(x1)
    objective = getattr(runtime, "vocal_flow", None)
    time = objective.time(device) if objective else torch.rand(1, device=device)
    t = time[:, None, None]
    phi = (1 - t) * x0 + t * x1
    flow = x1 - x0
    cond = torch.where(span[..., None], torch.zeros_like(x1), x1)
    midi = torch.where(span[..., None], midi, torch.zeros_like(midi))
    drop_audio = drop_all = False
    if dropout:
        rng = rng or random
        drop_audio = rng.random() < AUDIO_DROP_PROB
        drop_all = rng.random() < CONDITION_DROP_PROB
    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        pred, _ = runtime.singer.transformer(x=phi, cond=cond, text=tokens, time=time, midi=midi, mask=None,
                                             drop_audio_cond=drop_audio or drop_all, drop_text=drop_all, drop_midi=drop_all)
    pred = pred.float()
    terms = {"mse": F.mse_loss(pred, flow, reduction="none")[span].mean()}
    if cka_weight > 0 and not drop_all:
        sim = common.calculate_similarity_matrix_with_mask
        terms["cka"] = common.cka_loss(sim(pred, span), sim(midi.float(), span), span)
    terms["loss"] = terms["mse"] + cka_weight * terms.get("cka", torch.zeros((), device=device))
    if objective:
        terms["loss"] = objective.loss(terms["loss"], time, pred[span], (x0 + pred)[span], x1[span])
    return terms


# ---------------------------------------------------------------- LoRA over the DiT's attention


def inject_lora(runtime: Any, lora: Any) -> Any:
    from peft import LoraConfig, inject_adapter_in_model

    targets = lora.target_modules if isinstance(lora.target_modules, list) else [t.strip() for t in str(lora.target_modules).split(",") if t.strip()]
    peft = LoraConfig(r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout, bias="none", target_modules=targets)
    inject_adapter_in_model(peft, runtime.singer.transformer)
    return peft


def save_adapter(runtime: Any, peft: Any, directory: Path, metadata: dict[str, Any]) -> int:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    from arrietty.training.lora_utils import json_ready

    directory.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().contiguous() for k, v in get_peft_model_state_dict(runtime.singer.transformer).items()}
    save_file(state, str(directory / ADAPTER_FILE), metadata={"format": "arrietty-yingmusic-singer-lora-v1"})
    (directory / ADAPTER_CONFIG).write_text(json.dumps({**metadata, "peft": json_ready(peft.to_dict())}, indent=2), encoding="utf-8")
    return len(state)


def adapter_dir(path: Path) -> Path:
    path = Path(path)
    if path.is_file() and path.name in {ADAPTER_FILE, ADAPTER_CONFIG}:
        path = path.parent
    if (path / ADAPTER_FILE).is_file() and (path / ADAPTER_CONFIG).is_file():
        return path
    candidates = sorted(file for file in path.glob(f"**/{ADAPTER_FILE}")
                        if (file.parent / ADAPTER_CONFIG).is_file())
    if not candidates:
        raise ConfigError(f"No YingMusic-Singer LoRA ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_adapter(runtime: Any, directory: Path, *, variant: str) -> int:
    try:
        payload = json.loads((directory / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        peft = dict(payload["peft"])
        if payload.get("backend") != "yingmusic_singer" or payload.get("variant") != variant:
            raise ValueError("adapter backend or variant")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{directory}: incompatible YingMusic-Singer adapter for {variant}") from exc

    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    peft["target_modules"] = sorted(peft["target_modules"]) if isinstance(peft.get("target_modules"), (list, set)) else peft.get("target_modules")
    inject_adapter_in_model(LoraConfig(**{k: v for k, v in peft.items() if k in LoraConfig.__dataclass_fields__}), runtime.singer.transformer)
    state = load_file(str(directory / ADAPTER_FILE))
    expected = get_peft_model_state_dict(runtime.singer.transformer)
    if set(state) != set(expected) or any(tensor.shape != expected[key].shape for key, tensor in state.items()):
        raise ConfigError(f"{directory}: adapter tensors do not match the YingMusic-Singer DiT")
    result = set_peft_model_state_dict(runtime.singer.transformer, state)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise ConfigError(f"{directory}: {len(unexpected)} adapter tensors match nothing in the DiT (e.g. {unexpected[:2]})")
    runtime.singer.transformer.to(runtime.device)
    return len(state)


def sing(runtime: Any, *, reference: Path, melody: Path, reference_text: str, target_text: str, section: Any, seed: int) -> Any:
    """Upstream's `YingMusicSinger.forward`: prompt and melody encoded, lyrics aligned, 32-step Euler with CFG, VAE decode."""
    import torch

    runtime.singer.transformer.eval()
    torch.manual_seed(seed)
    with activated(runtime.upstream, cwd=True):
        audio, rate = runtime.wrapper(
            ref_audio_path=str(reference), melody_audio_path=str(melody), ref_text=reference_text, target_text=target_text,
            lrc_align_mode=section.lrc_align_mode, sil_len_to_end=section.reference_silence, t_shift=section.t_shift,
            nfe_step=section.nfe_steps, cfg_strength=section.cfg_strength, seed=seed)
    if rate != SAMPLE_RATE:
        raise ConfigError(f"YingMusic-Singer decoded at {rate} Hz; the VAE is {SAMPLE_RATE} Hz")
    return audio


__all__ = ["activated", "adapter_dir", "assets_root", "build_runtime", "encode_latent", "flow_matching_terms", "inject_lora",
           "load_adapter", "load_audio", "load_vendor", "lyric_tokens", "melody_latent", "save_adapter", "sing", "vendor_root",
           "MAX_LATENT_FRAMES"]
