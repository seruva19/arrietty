"""Importing the vendored YingMusic-Singer (V1) and computing what it reads.

The vendored tree requires these isolated import and loading adaptations:

* The tree is a package called `singer`, and its lyric front end imports the declared `langsegment-backup==0.3.5.post1` dependency.
  Both names are generic, so they are imported once, removed from `sys.modules`, and put back only inside `activated()`;
  nothing else sees them, and lazy imports inside upstream code resolve to the same isolated modules.
* Every self-attention call goes to upstream's `flash_attention` helper. The loaded module's helper is replaced by the
  equivalent `scaled_dot_product_attention` computation: q, k and v cast to bfloat16 as upstream casts them, no mask
  (every call passes full lengths, which is asserted), output cast back. The provisioned source is not edited.
* The Chinese g2p opens `poly_bert_model.onnx` inside the vendored tree the first time it phonemizes Chinese; the path is
  redirected to the pinned copy under the checkpoints, as the YingMusic-Singer-Plus runtime does for the same file.
* Upstream marks SOME's voiced frames with RMVPE, whose weights publish no licence. Arrietty does not provision those
  weights: at import time `singer.rmvpe.inference` is replaced by a stub that refuses to build, while the original
  `singer.rmvpe.spec` mel front end remains available. `HarvestVoicing` - pyworld's harvest at RMVPE's 16 kHz, 10 ms grid -
  answers the one call `extract_melody` makes. The vendor notice documents the replacement and its compatibility limits.
* `YingSinger.__init__` downloads a snapshot and unpickles four checkpoints. The same modules are built here from the
  vendored config and loaded strictly from the converted safetensors; every method used afterwards (`extract_melody`,
  `encode_audio`, `sample`, `inference`) is upstream's, unchanged.
"""

from __future__ import annotations

import json
import os
import random
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.yingmusic_singer_v1 import AUDIO_DROP_PROB, MASK_FRACTION, MELODY_DROP_PROB, SAMPLE_RATE, TEXT_DROP_PROB
from arrietty.assets.yingmusic_singer_v1 import DIT_SAFETENSORS, G2P_FILE, MELODY_SAFETENSORS, VAE_CONFIG, VAE_SAFETENSORS, variant_dir

PACKAGES = ("singer", "LangSegment")
MARKER = Path("src/singer/model.py")
MODEL_CONFIG = Path("src/singer/config/singer.yaml")
EAGER = (
    "singer.model", "singer.decoder.dit", "singer.decoder.modules", "singer.decoder.utils", "singer.melody.midi_extractor",
    "singer.vae.autoencoders", "singer.rmvpe.spec",
    "singer.tokenizer.g2p", "singer.tokenizer.g2p.mandarin", "LangSegment",
)
ADAPTER_FILE, ADAPTER_CONFIG = "adapter_model.safetensors", "adapter_config.json"
TASK_TAG = "singing"
_LOADED: dict[str, SimpleNamespace] = {}
HARVEST_RATE, HARVEST_PERIOD_MS, HARVEST_F0_RANGE = 16_000, 10.0, (50.0, 1100.0)


class _NoRMVPE:
    """Stands in for `singer.rmvpe.inference.RMVPE`, whose weights Arrietty does not provision."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise ConfigError("YingMusic-Singer: RMVPE is not provisioned (weight terms are unpublished); voiced frames come from HarvestVoicing")


class HarvestVoicing:
    """`RMVPE.infer_from_audio` for `extract_melody`: an F0 track on the 10 ms grid of 16 kHz audio, 0 where unvoiced, [batch, frames]."""

    def __init__(self, device: Any) -> None:
        self.device = device

    def infer_from_audio(self, audio: Any, sample_rate: int = HARVEST_RATE, thred: float = 0.05, use_viterbi: bool = False) -> Any:
        import numpy as np
        import pyworld
        import torch

        if sample_rate != HARVEST_RATE:
            raise ConfigError(f"HarvestVoicing expects {HARVEST_RATE} Hz audio, as extract_melody passes it; got {sample_rate}")
        rows = []
        for row in audio.reshape(audio.shape[0], -1):
            f0, _ = pyworld.harvest(np.ascontiguousarray(row.detach().cpu().double().numpy()), sample_rate,
                                    f0_floor=HARVEST_F0_RANGE[0], f0_ceil=HARVEST_F0_RANGE[1], frame_period=HARVEST_PERIOD_MS)
            rows.append(torch.from_numpy(f0).float())
        return torch.stack(rows).to(self.device)


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / MARKER).is_file():
        raise ConfigError("YingMusic-Singer V1 source is missing; provision it with `arrietty vendors fetch --backend yingmusic_singer_v1 --root ./vendor` and set trainer.vendor_repo")
    return Path(vendor)


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / DIT_SAFETENSORS).is_file():
        raise ConfigError(f"YingMusic-Singer checkpoints are missing under {root}")
    return root


def _ours(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def _search_paths(vendor: Path) -> list[str]:
    # `singer` comes from the pinned checkout; LangSegment is an explicit environment dependency.
    return [str(vendor / "src"), str(vendor)]


@contextmanager
def onnx_redirect(model_path: Path):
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


def sdpa_attention(q: Any, k: Any, v: Any, q_lens: Any = None, k_lens: Any = None, dropout_p: float = 0.0, softmax_scale: Any = None,
                   q_scale: Any = None, causal: bool = False, window_size: tuple[int, int] = (-1, -1), deterministic: bool = False,
                   dtype: Any = None, version: Any = None) -> Any:
    """`singer.decoder.modules.flash_attention` for one unpadded batch, on PyTorch's attention kernel."""
    import torch
    import torch.nn.functional as F

    dtype = dtype or torch.bfloat16
    if tuple(window_size) != (-1, -1) or q_scale is not None or q_lens is not None:
        raise ConfigError("YingMusic-Singer attention: windowed, scaled or query-length calls are not used by the DiT")
    if k_lens is not None and not bool((k_lens == k.size(1)).all()):
        raise ConfigError("YingMusic-Singer attention: padded key lengths reached an unmasked kernel")
    out_dtype = q.dtype
    half = (torch.float16, torch.bfloat16)
    q, k, v = (x if x.dtype in half else x.to(dtype) for x in (q, k, v))
    q, k = q.to(v.dtype), k.to(v.dtype)
    x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=dropout_p,
                                       is_causal=causal, scale=softmax_scale)
    return x.transpose(1, 2).type(out_dtype)


def load_vendor(vendor: Path, g2p_onnx: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    if not Path(g2p_onnx).is_file():
        raise ConfigError(f"The lyric front end's polyphone model is missing: {g2p_onnx}")
    from arrietty.yingmusic_singer_v1_dependencies import prepare_yingmusic_singer_v1_espeak

    prepare_yingmusic_singer_v1_espeak()
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    paths = _search_paths(Path(key))
    for path in reversed(paths):
        sys.path.insert(0, path)
    stub = types.ModuleType("singer.rmvpe.inference")
    stub.RMVPE = _NoRMVPE
    sys.modules[stub.__name__] = stub  # `singer.model` imports it at module scope; the network code is not vendored
    try:
        with onnx_redirect(Path(g2p_onnx).resolve()):
            loaded = {name: importlib.import_module(name) for name in EAGER}
        introduced = {name: module for name, module in sys.modules.items() if _ours(name)}
    finally:
        for path in paths:
            sys.path.remove(path)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    loaded["singer.decoder.modules"].flash_attention = sdpa_attention
    model = loaded["singer.model"]
    upstream = SimpleNamespace(
        path=key, paths=paths, modules=introduced, model=model, YingSinger=model.YingSinger,
        DiT=loaded["singer.decoder.dit"].DiT, MIDIExtractor=loaded["singer.melody.midi_extractor"].MIDIExtractor,
        create_autoencoder=loaded["singer.vae.autoencoders"].create_autoencoder_from_config,
        MelSpectrogram=loaded["singer.rmvpe.spec"].MelSpectrogram,
        PhonemeBpeTokenizer=loaded["singer.tokenizer.g2p"].PhonemeBpeTokenizer, utils=loaded["singer.decoder.utils"],
    )
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    for path in reversed(upstream.paths):
        sys.path.insert(0, path)
    try:
        yield upstream
    finally:
        for path in upstream.paths:
            sys.path.remove(path)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


def build_runtime(config: Any, device: Any) -> SimpleNamespace:
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from torch import nn

    root = assets_root(config)
    vendor = vendor_root(config)
    upstream = load_vendor(vendor, root / G2P_FILE)
    spec = OmegaConf.to_container(OmegaConf.load(str(vendor / MODEL_CONFIG)), resolve=True)
    with activated(upstream):
        singer = upstream.YingSinger.__new__(upstream.YingSinger)
        nn.Module.__init__(singer)
        singer.cache_dir, singer._device = None, str(device)
        singer.singer = nn.Module()
        singer.singer.decoder = upstream.DiT(**{k: v for k, v in spec["decoder"].items() if k != "_target_"})
        singer.melody_extractor = upstream.MIDIExtractor(**{k: v for k, v in spec["melody_encoder"].items() if k != "_target_"})
        singer.vae = upstream.create_autoencoder(json.loads((root / VAE_CONFIG).read_text(encoding="utf-8")))
        singer.f0_extractor = HarvestVoicing(device)
        singer.tokenizer = upstream.PhonemeBpeTokenizer(g2p_device=str(device))
        singer.mel_spectrogram = upstream.MelSpectrogram(**upstream.model.RMVPE_MEL_CONFIG)
        singer.feat_dim = upstream.model.DEFAULT_FEATURE_DIM
    singer.singer.decoder.load_state_dict(load_file(str(root / DIT_SAFETENSORS)), strict=True)
    singer.vae.load_state_dict(load_file(str(root / VAE_SAFETENSORS)), strict=True)
    singer.melody_extractor.load_state_dict(load_file(str(root / MELODY_SAFETENSORS)), strict=True)
    for parameter in singer.parameters():
        parameter.requires_grad = False
    # upstream moves these three and leaves `mel_spectrogram` on the CPU, where `extract_melody` feeds it CPU audio
    for module in (singer.singer, singer.vae, singer.melody_extractor):
        module.to(device).eval()
    singer.eval()
    return SimpleNamespace(upstream=upstream, singer=singer, decoder=singer.singer.decoder, device=torch.device(device), g2p=root / G2P_FILE)


# ---------------------------------------------------------------- features, as upstream's `inference` computes them


def recording_seconds(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / info.samplerate


def encode_latent(runtime: Any, path: Path) -> Any:
    """`YingSinger.encode_audio`: mono mixed down and duplicated to stereo at 48 kHz, one VAE posterior sample, [frames, 64]."""
    import torch

    with torch.no_grad(), activated(runtime.upstream):
        latent = runtime.singer.encode_audio(str(path), SAMPLE_RATE, runtime.device)
    return latent[0].transpose(0, 1).float()


def frame_notes(runtime: Any, path: Path, frames: int) -> Any:
    """`YingSinger.extract_melody` (SOME notes on harvest-voiced frames, 86.13 Hz) resized to `frames` as `sample` resizes it, [frames]."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad(), activated(runtime.upstream):
        notes = runtime.singer.extract_melody(str(path))
    return F.interpolate(notes.float().unsqueeze(1), size=frames, mode="nearest").squeeze(1).round().long()[0]


def phone_tokens(runtime: Any, text: str) -> Any:
    """Upstream's lyric path: IPA phones of the text with automatic language segmentation, mapped to the DiT's vocabulary."""
    with activated(runtime.upstream), onnx_redirect(runtime.g2p):
        phones = runtime.singer.tokenizer.tokenize(text, "", language="auto")[0].split("|")
        return runtime.upstream.utils.list_str_to_idx([phones], runtime.singer.tokenizer.vocab)[0]


# ---------------------------------------------------------------- the objective


def flow_matching_terms(runtime: Any, clip: dict[str, Any], *, dropout: bool, rng: random.Random | None = None,
                        autocast_dtype: Any = None, drops: tuple[bool, bool, bool] | None = None, time_value: float | None = None) -> dict[str, Any]:
    """F5-TTS's conditional flow matching on one clip, with the tech report's condition dropouts.

    A 70-100 % span of latent frames is the target; the rest is the audio prompt. The velocity MSE is taken over the span.
    Lyrics and notes cover the whole clip, as `sample` feeds them over prompt and target alike. With `dropout`, the audio
    prompt, the lyrics and the melody are each dropped with probability 0.2, independently. `drops` forces (audio, text,
    melody) and `time_value` fixes t, for probes; the noise and span draws are the same either way.
    """
    import torch
    import torch.nn.functional as F

    device = runtime.device
    x1 = clip["x1"].to(device)[None]
    tokens = clip["tokens"].to(device)[None]
    notes = clip["notes"].to(device)[None]
    frames = x1.shape[1]
    frac = torch.zeros(1, device=device).uniform_(*MASK_FRACTION)
    span = runtime.upstream.utils.mask_from_frac_lengths(torch.full((1,), frames, device=device), frac)
    x0 = torch.randn_like(x1)
    objective = getattr(runtime, "vocal_flow", None)
    time = objective.time(device) if objective else torch.rand(1, device=device)
    if time_value is not None:
        time = torch.full_like(time, time_value)
    t = time[:, None, None]
    phi = (1 - t) * x0 + t * x1
    cond = torch.where(span[..., None], torch.zeros_like(x1), x1)
    if drops is None:
        drops = (False, False, False)
        if dropout:
            rng = rng or random
            drops = (rng.random() < AUDIO_DROP_PROB, rng.random() < TEXT_DROP_PROB, rng.random() < MELODY_DROP_PROB)
    with activated(runtime.upstream), torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        pred = runtime.decoder(x=phi, cond=cond, text=tokens, time=time, melody=notes, tags=[clip.get("tag", TASK_TAG)], mask=None,
                               drop_audio_cond=drops[0], drop_text=drops[1], drop_melody=drops[2], cache=False)
    mse = F.mse_loss(pred.float(), x1 - x0, reduction="none")[span].mean()
    terms = {"mse": mse, "loss": mse}
    if objective:
        terms["loss"] = objective.loss(terms["loss"], time, pred[span], (x0 + pred)[span], x1[span])
    return terms


# ---------------------------------------------------------------- LoRA over the DiT's self-attention


def _targets(value: Any) -> list[str]:
    return list(value) if isinstance(value, (list, tuple)) else [t.strip() for t in str(value).split(",") if t.strip()]


def inject_lora(runtime: Any, lora: Any) -> Any:
    from peft import LoraConfig, inject_adapter_in_model

    peft = LoraConfig(r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout, bias="none", target_modules=_targets(lora.target_modules))
    inject_adapter_in_model(peft, runtime.decoder)
    return peft


def save_adapter(runtime: Any, peft: Any, directory: Path, metadata: dict[str, Any]) -> int:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    from arrietty.training.lora_utils import json_ready

    directory.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().contiguous() for k, v in get_peft_model_state_dict(runtime.decoder).items()}
    save_file(state, str(directory / ADAPTER_FILE), metadata={"format": "arrietty-yingmusic-singer-v1-lora-v1"})
    (directory / ADAPTER_CONFIG).write_text(json.dumps({**metadata, "peft": json_ready(peft.to_dict())}, indent=2), encoding="utf-8")
    return len(state)


def adapter_dir(path: Path) -> Path:
    path = Path(path)
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No YingMusic-Singer LoRA ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_adapter(runtime: Any, directory: Path) -> int:
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    payload = json.loads((directory / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if payload.get("backend") != "yingmusic_singer_v1":
        raise ConfigError(f"{directory} is not a YingMusic-Singer (V1) adapter")
    peft = dict(payload["peft"])
    if isinstance(peft.get("target_modules"), (list, set)):
        peft["target_modules"] = sorted(peft["target_modules"])
    inject_adapter_in_model(LoraConfig(**{k: v for k, v in peft.items() if k in LoraConfig.__dataclass_fields__}), runtime.decoder)
    state = load_file(str(directory / ADAPTER_FILE))
    result = set_peft_model_state_dict(runtime.decoder, state)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise ConfigError(f"{directory}: {len(unexpected)} adapter tensors match nothing in the DiT (e.g. {unexpected[:2]})")
    runtime.decoder.to(runtime.device)
    return len(state)


def sing(runtime: Any, *, reference: Path, reference_text: str, melody: Path, target_text: str, section: Any, seed: int) -> Any:
    """Upstream's `YingSinger.inference`: prompt encoded, notes of prompt and melody joined, Euler steps with CFG on the lyrics, VAE decode."""
    runtime.decoder.eval()
    source = {"midi_file": str(melody)} if Path(melody).suffix.lower() in (".mid", ".midi") else {"melody_audio_path": str(melody)}
    with activated(runtime.upstream), onnx_redirect(runtime.g2p):
        return runtime.singer.inference(
            timbre_audio_path=str(reference), timbre_audio_content=reference_text, lyrics=target_text, pitch_shift=section.pitch_shift,
            cfg_strength=section.cfg_strength, nfe_steps=section.nfe_steps, sde_strength=section.sde_strength, seed=seed, **source)


__all__ = ["HarvestVoicing", "activated", "adapter_dir", "assets_root", "build_runtime", "encode_latent", "flow_matching_terms", "frame_notes",
           "inject_lora", "load_adapter", "load_vendor", "onnx_redirect", "phone_tokens", "recording_seconds", "save_adapter",
           "sdpa_attention", "sing", "vendor_root"]
