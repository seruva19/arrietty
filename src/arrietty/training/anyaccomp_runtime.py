"""Importing the vendored AnyAccomp and computing what it reads.

The vendored tree requires these isolated import and runtime adaptations:

* The tree's packages are called `anyaccomp` and `models` and import each other by those names. They are imported once,
  removed from `sys.modules`, and put back only inside `activated()`, so no other backend sees them.
* `anyaccomp/llama_nar.py` is written against transformers 4.47: at import it builds `LlamaConfig(0, 256, 1024, 1, 1)`
  positionally, which transformers 5 refuses, and its decoder layer calls `LlamaAttention` without the rotary
  `position_embeddings` that attention has required since 4.48. `DiffLlamaConcat` is therefore restated below with the
  checkpoint's parameter names, and upstream's `fmt_model.py` (the flow, its loss inputs and its sampler) imports it in
  place of `llama_nar`. Under transformers 4.47.1, installed apart from the shared environment, the upstream decoder and
  this one give the same outputs on the released weights (see the notice).
* The configuration files are JSON5 (comments, trailing commas, `0.`); they are read with those three forms rewritten.
"""

from __future__ import annotations

import json
import math
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.anyaccomp import CHROMA_BINS, HOP_SIZE, N_FFT, SAMPLE_RATE
from arrietty.assets.anyaccomp import FLOW_SAFETENSORS, VOCODER_SAFETENSORS, VQ_SAFETENSORS, variant_dir

PACKAGES = ("anyaccomp", "models")
FLOW_CONFIG = "config/flow_matching.json"
VOCODER_CONFIG = "config/vocoder.json"
EAGER = ("anyaccomp.fmt_model", "models.codec.coco.rep_coco_model", "models.codec.amphion_codec.vocos",
         "models.codec.melvqgan.melspec")
_LOADED: dict[str, SimpleNamespace] = {}


def read_json5(path: Path) -> SimpleNamespace:
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"(\d)\.(\s*[,}\]])", r"\1.0\2", text)
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    return json.loads(text, object_hook=lambda d: SimpleNamespace(**d))


# ---------------------------------------------------------------------------------------------------------------------
# DiffLlamaConcat restated for current transformers (upstream: anyaccomp/llama_nar.py)
# ---------------------------------------------------------------------------------------------------------------------


def _decoder_module() -> ModuleType:
    import torch
    import torch.nn.functional as F
    from torch import nn

    class SinusoidalPosEmb(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            half_dim = self.dim // 2
            emb = math.log(10000) / (half_dim - 1)
            emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
            emb = x[:, None] * emb[None, :] * 1.0  # t in [0, 1], unscaled, as the checkpoint was trained
            return torch.cat((emb.sin(), emb.cos()), dim=-1)

    class LlamaAdaptiveRMSNorm(nn.Module):
        def __init__(self, hidden_size=1024, eps=1e-6, dim_cond=1024):
            super().__init__()
            self.to_weight = nn.Linear(dim_cond, hidden_size)
            nn.init.zeros_(self.to_weight.weight)
            nn.init.ones_(self.to_weight.bias)
            self.variance_epsilon = eps

        def forward(self, hidden_states, cond_embedding):
            input_dtype = hidden_states.dtype
            variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
            weight = self.to_weight(cond_embedding)
            if weight.dim() == 2:
                weight = weight.unsqueeze(1)
            return (weight * hidden_states).to(input_dtype)

    class Attention(nn.Module):
        def __init__(self, hidden_size, num_heads):
            super().__init__()
            self.num_heads, self.head_dim = num_heads, hidden_size // num_heads
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, hidden_states, cos, sin, key_mask):
            b, t, _ = hidden_states.shape
            shape = (b, t, self.num_heads, self.head_dim)
            q = self.q_proj(hidden_states).view(shape).transpose(1, 2)
            k = self.k_proj(hidden_states).view(shape).transpose(1, 2)
            v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            # bidirectional; padded keys are masked, as upstream's expanded additive mask does
            out = F.scaled_dot_product_attention(q, k.to(q.dtype), v, attn_mask=key_mask)
            return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))

    class MLP(nn.Module):
        def __init__(self, hidden_size, intermediate_size):
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class LlamaNARDecoderLayer(nn.Module):
        def __init__(self, hidden_size, num_heads):
            super().__init__()
            self.self_attn = Attention(hidden_size, num_heads)
            self.mlp = MLP(hidden_size, hidden_size * 4)
            self.input_layernorm = LlamaAdaptiveRMSNorm(hidden_size, dim_cond=hidden_size)
            self.post_attention_layernorm = LlamaAdaptiveRMSNorm(hidden_size, dim_cond=hidden_size)

        def forward(self, hidden_states, cond_embedding, cos, sin, key_mask):
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states, cond_embedding=cond_embedding)
            hidden_states = residual + self.self_attn(hidden_states, cos, sin, key_mask)
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states, cond_embedding=cond_embedding)
            return residual + self.mlp(hidden_states)

    def _rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    class DiffLlamaConcat(nn.Module):
        rope_theta = 10000.0

        def __init__(self, mel_dim=100, hidden_size=1024, num_heads=16, num_layers=16, flash_attention=False, **_ignored):
            super().__init__()
            self.hidden_size, self.num_heads = hidden_size, num_heads
            self.layers = nn.ModuleList([LlamaNARDecoderLayer(hidden_size, num_heads) for _ in range(num_layers)])
            self.norm = LlamaAdaptiveRMSNorm(hidden_size, dim_cond=hidden_size)
            self.diff_step_embedding = SinusoidalPosEmb(hidden_size)
            self.diff_step_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 4), nn.SiLU(), nn.Linear(hidden_size * 4, hidden_size))
            self.cond_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 4), nn.SiLU(), nn.Linear(hidden_size * 4, hidden_size))
            self.mel_mlp = nn.Sequential(nn.Linear(mel_dim, hidden_size * 4), nn.SiLU(), nn.Linear(hidden_size * 4, hidden_size))
            self.mel_out_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 4), nn.SiLU(), nn.Linear(hidden_size * 4, mel_dim))
            self.gradient_checkpointing = False

        def _rope(self, length, device, dtype):
            head_dim = self.hidden_size // self.num_heads
            with torch.autocast(device_type=device.type, enabled=False):
                inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
                freqs = torch.arange(length, dtype=torch.float32, device=device)[:, None] * inv_freq[None, :]
                emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype), emb.sin().to(dtype)

        def forward(self, x, diffusion_step, x_mask, cond, output_hidden_states=False, **_ignored):
            cond_embedding = self.cond_mlp(cond)
            x = self.mel_mlp(x)
            step = self.diff_step_mlp(self.diff_step_embedding(diffusion_step).to(x.device))
            hidden_states = x + cond_embedding
            b, t, _ = hidden_states.shape
            if x_mask is None:
                x_mask = torch.ones(b, t, device=hidden_states.device)
            key_mask = x_mask.bool()[:, None, None, :]
            cos, sin = self._rope(t, hidden_states.device, hidden_states.dtype)
            every = ()
            for layer in self.layers:
                if output_hidden_states:
                    every += (hidden_states,)
                if self.gradient_checkpointing and self.training:
                    from torch.utils.checkpoint import checkpoint

                    hidden_states = checkpoint(layer, hidden_states, step, cos, sin, key_mask, use_reentrant=False)
                else:
                    hidden_states = layer(hidden_states, step, cos, sin, key_mask)
            hidden_states = self.norm(hidden_states, cond_embedding=step)
            if output_hidden_states:
                every += (hidden_states,)
            out = self.mel_out_mlp(hidden_states)
            return {"hidden_states": out, "all_hidden_states": every} if output_hidden_states else out

    module = ModuleType("anyaccomp.llama_nar")
    module.DiffLlamaConcat = DiffLlamaConcat
    module.LlamaAdaptiveRMSNorm = LlamaAdaptiveRMSNorm
    module.SinusoidalPosEmb = SinusoidalPosEmb
    return module


# ---------------------------------------------------------------------------------------------------------------------
# vendored tree
# ---------------------------------------------------------------------------------------------------------------------


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "anyaccomp" / "fmt_model.py").is_file():
        raise ConfigError("AnyAccomp's vendored source is missing: vendor/AnyAccomp")
    return Path(vendor)


def _ours(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    saved = {name: module for name, module in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, key)
    try:
        sys.modules["anyaccomp.llama_nar"] = _decoder_module()
        loaded = {name: importlib.import_module(name) for name in EAGER}
        introduced = {name: module for name, module in sys.modules.items() if _ours(name)}
    finally:
        sys.path.remove(key)
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    upstream = SimpleNamespace(
        path=key, modules=introduced,
        flow_config=read_json5(Path(key) / FLOW_CONFIG), vocoder_config=read_json5(Path(key) / VOCODER_CONFIG),
        FlowMatchingTransformerConcat=loaded["anyaccomp.fmt_model"].FlowMatchingTransformerConcat,
        CocoStyle=loaded["models.codec.coco.rep_coco_model"].CocoStyle,
        Vocos=loaded["models.codec.amphion_codec.vocos"].Vocos,
        MelSpectrogram=loaded["models.codec.melvqgan.melspec"].MelSpectrogram,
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


def assets_root(config: Any) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / FLOW_SAFETENSORS).is_file():
        raise ConfigError(f"AnyAccomp checkpoints are missing under {root}")
    return root


def build_runtime(config: Any, device: Any, *, vocoder: bool = True, flow_state: Path | None = None) -> SimpleNamespace:
    from safetensors.torch import load_file

    upstream = load_vendor(vendor_root(config))
    root = assets_root(config)
    cfg = upstream.flow_config
    with activated(upstream):
        flow = upstream.FlowMatchingTransformerConcat(cfg=cfg.model.flow_matching_transformer)
        coco = upstream.CocoStyle(cfg=cfg.model.coco, construct_only_for_quantizer=True)
    flow.load_state_dict(load_file(str(flow_state or (root / FLOW_SAFETENSORS))), strict=True)
    coco.load_state_dict(load_file(str(root / VQ_SAFETENSORS)), strict=True)
    pre = cfg.preprocess
    mel = upstream.MelSpectrogram(n_fft=pre.n_fft, num_mels=pre.num_mels, sampling_rate=pre.sample_rate, hop_size=pre.hop_size,
                                  win_size=pre.win_size, fmin=pre.fmin, fmax=pre.fmax)
    generator = None
    if vocoder:
        with activated(upstream):
            generator = upstream.Vocos(cfg=upstream.vocoder_config.model.vocos)
        generator.load_state_dict(load_file(str(root / VOCODER_SAFETENSORS)), strict=True)
        generator.to(device).eval()
    return SimpleNamespace(upstream=upstream, cfg=cfg, flow=flow.to(device), coco=coco.to(device).eval().requires_grad_(False),
                           mel=mel.to(device), vocoder=generator, device=device)


# ---------------------------------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------------------------------


def load_audio(path: Path) -> Any:
    """Mono at 24 kHz, as upstream's scripts load (`librosa.load(sr=24000, mono=True)`)."""
    import librosa

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio


def chromagram(audio: Any) -> Any:
    """`Sing2SongInferencePipeline._extract_coco_codec`'s chromagram: [frames, 24], frames = 1 + samples // 480."""
    from librosa.feature import chroma_stft

    return chroma_stft(y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_SIZE, win_length=N_FFT, n_chroma=CHROMA_BINS).T


def melodic_codes(runtime: Any, audio: Any, frames: int | None = None) -> Any:
    """The quantised melodic bottleneck: VQ codes of the chromagram, 50 Hz, one per frame (bf16, as upstream encodes)."""
    import torch

    chroma = chromagram(audio)
    if frames is not None:
        chroma = chroma[:frames]
    feats = torch.tensor(chroma, dtype=torch.float32, device=runtime.device)[None]
    with torch.no_grad(), torch.autocast(runtime.device.type, dtype=torch.bfloat16, enabled=runtime.device.type == "cuda"):
        codes, _ = runtime.coco.quantize(feats)
    return codes


def target_mel(runtime: Any, audio: Any) -> Any:
    """Amphion's mel of the accompaniment, normalised by the configuration's mean and variance: [1, frames, 128]."""
    import torch

    pre = runtime.cfg.preprocess
    wav = torch.tensor(audio, dtype=torch.float32, device=runtime.device)[None]
    with torch.no_grad():
        mel = runtime.mel(wav).transpose(1, 2)
    return (mel - pre.mel_mean) / math.sqrt(pre.mel_var)


def flow_loss(runtime: Any, mel: Any, mask: Any, codes: Any, loss: str = "mse") -> Any:
    """Upstream's flow-matching objective on `FlowMatchingTransformerConcat.forward`'s outputs: the velocity
    x - (1 - sigma) * noise regressed on the frames that are neither padding nor in-context prompt."""
    import torch.nn.functional as F

    noise, x, flow_pred, final_mask, _ = runtime.flow(mel, mask, codes)
    target = x - (1 - runtime.flow.sigma) * noise
    frame_mask = final_mask.squeeze(-1).float()
    error = F.mse_loss if loss == "mse" else F.l1_loss
    per_frame = error(flow_pred.float(), target.float(), reduction="none").mean(dim=2) * frame_mask
    return per_frame.sum() / frame_mask.sum().clamp(min=1.0)


def render(runtime: Any, codes: Any, *, steps: int, cfg_scale: float, rescale_cfg: float) -> Any:
    """`reverse_diffusion` under bf16 (as upstream samples), then the vocoder on the float mel."""
    import torch

    with torch.no_grad():
        with torch.autocast(runtime.device.type, dtype=torch.bfloat16, enabled=runtime.device.type == "cuda"):
            mel = runtime.flow.reverse_diffusion(vocal_mel=codes, n_timesteps=steps, cfg=cfg_scale, rescale_cfg=rescale_cfg)
        wave = runtime.vocoder(mel.float().transpose(1, 2))
    return wave.reshape(-1).float().cpu().numpy(), mel.float()


__all__ = ["activated", "assets_root", "build_runtime", "chromagram", "flow_loss", "load_audio", "load_vendor",
           "melodic_codes", "read_json5", "render", "target_mel", "vendor_root"]
