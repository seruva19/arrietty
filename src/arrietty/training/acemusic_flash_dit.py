"""Native ACE Music Flash rectified-flow training and checkpoint merge.

Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0), acemusic/backend/pytorch/
dit_model.py, dit_tower.py, dit.py and lm/conditions.py. Modified for staged
loading, trainable projections, checkpointing and variable refiner layouts.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import sys
import warnings
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch as st
from safetensors import SafetensorError
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from arrietty.assets.acemusic_flash import ensure_training_audio_assets, resolved_acemusic_flash_assets
from arrietty.acemusic_flash_encoder import (
    ACE_SPEC_ENCODER_FRAME_RATE,
    ACE_SPEC_ENCODER_SAMPLES_PER_FRAME,
    load_audio_48k_stereo,
    encode_audio_to_acemusic_latents,
    load_ace_spec_encoder_v2,
)
from arrietty.acemusic_flash_tokenizer import AceMusicFlashAudioTokenizer, resolve_row_music_tokens
from arrietty.config_base import ConfigError
from arrietty.training import acemusic_flash as flash
from arrietty.training import acemusic_flash_losses as losses
from arrietty.training import acemusic_flash_peft as peft
from arrietty.training.lora_utils import LoRALinear, iter_trainable_parameters
from arrietty.training.lora_utils import apply_lora_adapters as apply_lora_adapters

CACHE_SCHEMA = "v3"

ACEMUSIC_FLASH_DIT_DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "out_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_z",
    "prompt_proj",
    "lyric_proj",
    "ace_music_token_proj",
)


@lru_cache(maxsize=1)
def _qwen():
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5
    except ImportError as exc:
        raise flash._dependency_error("transformers>=5.20", exc)
    return modeling_qwen3_5


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self._freqs = None

    def freqs(self, device: torch.device, max_period: int = 10000) -> torch.Tensor:
        """Cached sinusoidal frequencies on ``device`` (same CPU-computed bits as the reference)."""
        cached = self._freqs
        if cached is not None and cached.device == device and max_period == 10000:
            return cached
        half = self.frequency_embedding_size // 2
        computed = torch.exp(
            -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=device)
        if max_period == 10000 and not torch.compiler.is_compiling():
            self._freqs = computed
        return computed

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: int = 10000, freqs: torch.Tensor | None = None
    ) -> torch.Tensor:
        half = dim // 2
        if freqs is None:
            freqs = torch.exp(
                -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
            ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [N] or [N, T] вЂ” values in [0, 1] for GRN signal ratio.
        Returns:
            [..., hidden_dim] embedding.
        """
        # Flatten leading dims so we can run the sinusoid uniformly
        original_shape = t.shape
        t_flat = t.reshape(-1)
        t_freq = self.timestep_embedding(t_flat, self.frequency_embedding_size, freqs=self.freqs(t_flat.device))
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        # Restore leading dims
        return t_emb.reshape(*original_shape, -1)


class FlowText2Music(nn.Module):
    """The in-context timestep, final-norm, patch-one path used by Flash."""

    def __init__(self, hidden, text_width, state):
        super().__init__()
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
            size, width = state[f"embeddings.{name}.weight"].shape
            setattr(self.embeddings, name, nn.Embedding(size, width))
        music_width = self.embeddings.ace_music_token_embed.embedding_dim
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.zeros(1, 1, hidden))

    def prepare_window(self, source, chunk_mask, music_tokens, prompt, lyric, drop_audio=False):
        """Precompute the ODE-invariant projections, embeddings, RoPE and reverse index once per window."""
        dtype = self.proj_in.weight.dtype
        length = len(source)
        device = source.device
        pos = torch.arange(length, device=device)
        # Each call starts at the training silence prefix. Time IDs mark every fifth frame.
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        static_tail = torch.cat([src_emb, mask_emb, time_emb], dim=-1)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))

        if drop_audio:
            music_h = music_h * 0.0
        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        vocal = self.vocal_ref_encoder.null_token.to(prompt_h.dtype)
        prefix_h = torch.cat([prompt_h, lyric_h, vocal], dim=1)
        total_len = prefix_h.shape[1] + 1 + length
        positions = self.transformer.positions(total_len, prefix_h.dtype)
        reverse = torch.arange(total_len - 1, -1, -1, device=device, dtype=torch.long)
        self.t_embed.freqs(device)
        return prefix_h, static_tail, music_h, positions, reverse

    def forward(self, value, source, chunk_mask, music_tokens, time, prompt, lyric, *, prepared=None, return_hidden=False, drop_audio=False):
        """Run the forward at one ODE time on one song, including its padded tail."""
        if prepared is None:
            prepared = self.prepare_window(source, chunk_mask, music_tokens, prompt, lyric, drop_audio)
        prefix_h, static_tail, music_h, positions, reverse = prepared
        dtype = self.proj_in.weight.dtype
        length = value.shape[0]
        target_emb = self.target_proj(value.to(dtype))
        audio_4d_flat = torch.cat([target_emb, static_tail], dim=-1)
        # These are the patch_size == 1 branches of the native patchifier and depatchifier.
        audio_h = F.linear(audio_4d_flat, self.proj_in.weight[:, :, 0], self.proj_in.bias) + music_h
        time_h = self.t_embed(time).unsqueeze(1)
        # Single-sample packing and extraction avoid two .item() GPU-CPU sync stalls per ODE step
        # and are bit-identical to pack_per_sample_flat_audio_optional_t / extract_audio_segments_flat.
        packed = torch.cat([prefix_h, time_h, audio_h.unsqueeze(0)], dim=1)
        options = {}
        if return_hidden and hasattr(self, "ag_projector"):
            if not hasattr(self, "alignment_tap"):
                self.alignment_tap = _alignment_tap(self)
            options["intermediate"] = self.alignment_tap
        hidden = self.transformer(packed, positions, reverse=reverse, audio_start=packed.shape[1] - length, **options)
        if options:
            hidden, middle = hidden
        audio_out = hidden[0, -length:]
        depatched = F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        velocity = self.flow_head(depatched)
        return (velocity, middle[0, -length:] if options else audio_out) if return_hidden else velocity


def _capture_projection(mixer, projection, hidden, **kwargs):
    # Keep the actual differentiable output, including the sampled LoRA dropout mask.
    captured = []
    with projection.register_forward_hook(lambda module, args, output: captured.append(output)):
        result = mixer(hidden, **kwargs)
    projected, = captured
    return result, projected


def _gdn_with_query(mixer, hidden):
    """Return native full-sequence GDN output and recover its post-convolution query."""
    output, projected = _capture_projection(mixer, mixer.in_proj_qkv, hidden)
    width = mixer.key_dim
    projected = projected[..., :width].transpose(1, 2)
    conv = mixer.conv1d
    bias = None if conv.bias is None else conv.bias[:width]
    kernel = getattr(mixer, "causal_conv1d_fn", _qwen().causal_conv1d_fn)
    if kernel is None:
        q = F.conv1d(projected, conv.weight[:width], bias, padding=conv.padding, groups=width)
        q = F.silu(q[..., : hidden.shape[1]])
    else:
        q = kernel(projected, conv.weight[:width, 0], bias, activation=mixer.activation)
    return output, q.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _attention_with_query(mixer, hidden, positions, mask):
    """Keep the native attention dispatch and recover the rotated query for the audio read."""
    (output, _), projected = _capture_projection(
        mixer, mixer.q_proj, hidden, position_embeddings=positions, attention_mask=mask
    )
    projected = projected.reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)
    query = mixer.q_norm(projected[..., : mixer.head_dim]).transpose(1, 2)
    query, _ = _qwen().apply_rotary_pos_emb(query, query, *positions)
    return output, query.transpose(1, 2)


def _refiner_layer(layer, hidden, positions, mask, reverse, audio_start):
    """Read the refiner on audio rows after the mixer, before the first residual."""
    normalized = layer.input_layernorm(hidden)
    if hasattr(layer, "self_attn"):
        mixed, query = _attention_with_query(layer.self_attn, normalized, positions, mask)
    else:
        scan = normalized if reverse is None else normalized[:, reverse]
        mixed, query = _gdn_with_query(layer.linear_attn, scan)
        if reverse is not None:
            mixed, query = mixed[:, reverse], query[:, reverse]

    heads, width = query.shape[-2:]
    keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
    values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
    audio_q = query[:, audio_start:].transpose(1, 2)
    update = F.scaled_dot_product_attention(audio_q.contiguous(), keys[None].contiguous(), values[None].contiguous())
    update = update.transpose(1, 2).flatten(2)
    audio = mixed[:, audio_start:] + (layer.refiner_scale * update).to(mixed.dtype)
    residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


class DiTTower(nn.Module):
    def __init__(self, spec, *, bidirectional, state=None, device="cpu"):
        super().__init__()
        qwen = _qwen()
        config = qwen.Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation="sdpa")
        self.bidirectional = bidirectional
        self.gradient_checkpointing = False
        self.has_refiner = False
        with torch.device("meta" if state is not None else device):
            self.layers = nn.ModuleList(qwen.Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers))
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
            for i, layer in enumerate(self.layers):
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    gdn = layer.linear_attn
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=config.rms_norm_eps)
                prefix = f"layers.{i}.refiner_"
                if state is not None and any(k.startswith(prefix) for k in state):
                    key, value, scale = (state.get(prefix + k) for k in ("key", "value", "scale"))
                    if (
                        not bidirectional
                        or key is None
                        or value is None
                        or scale is None
                        or key.ndim != 2
                        or key.shape[1] != config.hidden_size
                        or value.shape != key.shape
                        or not len(key)
                        or scale.ndim != 0
                    ):
                        raise ConfigError(f"Invalid DiT refiner at layer {i}")
                    for name, tensor in (("key", key), ("value", value), ("scale", scale)):
                        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                            raise ConfigError(f"Invalid DiT refiner {prefix}{name}")
                        layer.register_buffer("refiner_" + name, tensor)
                    layer.forward = partial(_refiner_layer, layer)
                    layer._arrietty_refiner_forward = True
                    self.has_refiner = True
        if state is not None and bidirectional and len(self.layers) == 24 and config.hidden_size == 2048:
            if [i for i, layer in enumerate(self.layers) if hasattr(layer, "refiner_key")] != list(range(18, 24)):
                raise ConfigError("Expected Flash refiner buffers on DiT layers 18 through 23")
        if state is not None:
            self.load_state_dict(state, strict=True, assign=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)

    def positions(self, length, dtype):
        device = self.rotary.inv_freq.device
        ids = torch.arange(length, device=device)[None]
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def _layer(self, index, hidden, positions, mask, reverse, audio_start):
        layer = self.layers[index]
        direction = reverse if self.bidirectional and index % 2 and hasattr(layer, "linear_attn") else None
        if hasattr(layer, "refiner_key"):
            if getattr(layer, "_arrietty_refiner_forward", False):
                return layer(hidden, positions, mask, direction, audio_start)
            return _refiner_layer(layer, hidden, positions, mask, direction, audio_start)
        if hasattr(layer, "self_attn"):
            return layer(hidden, position_embeddings=positions, attention_mask=mask)
        if direction is not None:
            return layer(hidden[:, direction], position_embeddings=positions)[:, direction]
        return layer(hidden, position_embeddings=positions)

    def forward(self, hidden, positions, mask=None, reverse=None, audio_start=None, intermediate=None):
        if self.has_refiner and audio_start is None:
            raise ConfigError("DiT refiner requires audio_start")
        for index in range(len(self.layers)):
            run = partial(self._layer, index)
            if self.gradient_checkpointing and self.training:
                hidden = checkpoint(run, hidden, positions, mask, reverse, audio_start, use_reentrant=False)
            else:
                hidden = run(hidden, positions, mask, reverse, audio_start)
            if index == intermediate:
                middle = hidden
        return (self.norm(hidden), middle) if intermediate is not None else self.norm(hidden)


_header = flash._header


def map_tensors(path, prefixes):
    """Map only selected tensors. Avoid Windows torch storage slicing above 4 GiB."""
    offset, header = _header(path)
    types = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}
    result = {}
    for name, entry in header.items():
        if not name.startswith(prefixes):
            continue
        start, end = entry["data_offsets"]
        dtype = types.get(entry["dtype"])
        if dtype is None:
            raise ConfigError(f"Unsupported DiT tensor dtype: {name}")
        shape = entry["shape"]
        if start < 0 or end - start != math.prod(shape) * dtype.itemsize:
            raise ConfigError(f"Invalid DiT tensor offsets: {name}")
        if end == start:
            result[name] = torch.empty(shape, dtype=dtype)
        else:
            # Windows charges copy-on-write mappings against the commit limit.
            # Only biases may be trained in place on CPU.
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=offset + start, shape=(end - start,))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
                tensor = torch.from_numpy(data).view(dtype).reshape(shape)
            result[name] = tensor.clone() if name.endswith(".bias") else tensor
    return result


def _spec(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config["patch_size"] != 1:
        raise ConfigError("ACE Music Flash requires a patch-size-one DiT")
    return config


def _tower(tensors, name, spec, device, dtype):
    backbone = name == "model"
    prefix = name + ".transformer."
    state = {
        key.removeprefix(prefix): tensors.pop(key).to(
            device=device, dtype=torch.float32 if key.endswith(".refiner_scale") else dtype
        )
        for key in tuple(tensors)
        if key.startswith(prefix)
    }
    norm = name + (".final_norm.weight" if backbone else ".norm.weight")
    state["norm.weight"] = tensors.pop(norm).to(device=device, dtype=dtype)
    return DiTTower(spec, bidirectional=backbone, state=state, device=device).requires_grad_(False).eval()


def load_dit(directory, device, dtype):
    config = _spec(directory)
    tensors = map_tensors(directory / "weights.safetensors", ("model.", "silence_latents"))
    backbone = _tower(tensors, "model", config["tower"], device, dtype)
    silence = tensors.pop("silence_latents")[0].to(device=device, dtype=dtype)
    if silence.ndim != 2 or silence.shape[1] != 128 or not len(silence):
        raise ConfigError("Invalid DiT silence_latents")
    state = {k.removeprefix("model."): v.to(device=device, dtype=dtype) for k, v in tensors.items()}
    with torch.device("meta"):
        model = FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], state)
    model.load_state_dict(state, strict=True, assign=True)
    model.transformer = backbone
    return model.requires_grad_(False).eval(), silence


@lru_cache(maxsize=1)
def _identifier():
    try:
        from py3langid.langid import MODEL_FILE, LanguageIdentifier
    except ImportError:
        return None
    detector = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
    detector.set_languages(
        "en es pt ja fr ru ko de it tr id pl th hi sv vi ar he nl zh nb uk el tl fi hu cs hr da ca ro ms fa sr pa bn af ta az sk sw zu lv te bg lt kk is ur la".split()
    )
    return detector


def format_dit_condition(caption, lyrics, duration_seconds, use_timing_context=False, seconds_start=0, seconds_total=None):
    words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
    language = "zxx"
    if words:
        detector = _identifier()
        language = detector.classify(words)[0] if detector else "en"
    prompt = (
        flash.SYSTEM_PROMPT + f"# Caption\n{caption}\n\n# Metas\n"
        "- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n"
        f"- duration: {math.ceil(duration_seconds)} seconds\n<|endoftext|>\n"
    )
    if use_timing_context:
        timing = f"- seconds_start: {seconds_start:g}\n- seconds_total: {seconds_total or duration_seconds:g}\n"
        prompt = prompt.replace("<|endoftext|>", timing + "<|endoftext|>")
    return prompt, f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"


def _load_text(directory, device, dtype):
    from transformers import AutoTokenizer

    spec = _spec(directory)["text_tower"]
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True)
    tensors = map_tensors(directory / "weights.safetensors", ("prompt_encoder.", "lyrics_encoder."))
    # Qwen3-style text towers can exceed FP16 dynamic range internally while their final
    # conditioning tensors fit safely in FP16; evaluate frozen text towers in FP32 on FP16.
    compute_dtype = torch.float32 if dtype == torch.float16 else dtype
    encoders = []
    for name in ("prompt_encoder", "lyrics_encoder"):
        embedding = nn.Embedding.from_pretrained(tensors.pop(name + ".embed_tokens.weight"))
        encoders.append((embedding, _tower(tensors, name, spec, device, compute_dtype)))

    def encode(caption, lyrics, duration, *timing, texts=None):
        result = []
        cache_dtype = torch.float16 if dtype == torch.float16 else torch.bfloat16
        for text, limit, (embed, tower) in zip(texts or format_dit_condition(caption, lyrics, duration, *timing), (512, 2048), encoders):
            ids = tokenizer(
                text, add_special_tokens=False, truncation=True, max_length=limit, return_tensors="pt"
            ).input_ids
            x = embed(ids).to(device=device, dtype=compute_dtype)
            result.append(tower(x, tower.positions(x.shape[1], compute_dtype)).to(device="cpu", dtype=cache_dtype))
        return result

    encode.encoders = [tower for _, tower in encoders]
    return encode


def _release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _stamp(path):
    if not path or not path.is_file():
        return str(path)
    stat = path.stat()
    return str(path.resolve()), stat.st_mtime_ns, stat.st_size


def _valid_sample(data, width, vocab):
    x, tokens, prompt, lyric = (data.get(k) for k in ("latents", "music_tokens", "prompt_h", "lyric_h"))
    return (
        all(isinstance(v, torch.Tensor) for v in (x, tokens, prompt, lyric))
        and x.ndim == 2
        and x.shape[1] == 128
        and len(x) >= 2
        and tokens.dtype == torch.int32
        and tokens.shape == (len(x),)
        and tokens.min() >= 0
        and tokens.max() < vocab
        and all(
            v.ndim == 3 and v.shape[0] == 1 and 0 < v.shape[1] <= limit and v.shape[2] == width
            for v, limit in ((prompt, 512), (lyric, 2048))
        )
        and all(v.dtype in (torch.float16, torch.bfloat16) and torch.isfinite(v).all() for v in (x, prompt, lyric))
    )


def _cache_info(path, sample):
    return {
        "key": path.stem,
        "frames": len(sample["latents"]),
        "prompt_length": sample["prompt_h"].shape[1],
        "lyric_length": sample["lyric_h"].shape[1],
    }


def _cache_hit(path, width, vocab, *, mask_trailing_silence=False):
    # Release the mapping before replacing an invalid entry on Windows.
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        data = st.load_file(path)
        if not _valid_sample(data, width, vocab) or info != _cache_info(path, data):
            return False
        if mask_trailing_silence:
            frames = data.get("valid_frames")
            return (frames is not None and frames.ndim == 0 and type(frames.item()) is int
                    and 1 <= frames.item() <= len(data["latents"]))
        return True
    except (OSError, ValueError, SafetensorError):
        return False


@torch.no_grad()
def prepare_dit_cache(config, rows, run_dir, device, dtype, log_event):
    paths = resolved_acemusic_flash_assets(config)
    section = config.acemusic_flash
    directory = section.dit_cache_dir or run_dir / "dit_cache"
    directory.mkdir(parents=True, exist_ok=True)
    dit = paths["DiT"]
    width = _spec(dit)["text_tower"]["hidden_size"]
    weights = dit / "weights.safetensors"
    vocab = _header(weights)[1]["model.embeddings.ace_music_token_embed.weight"]["shape"][0]
    duration = config.dataset.max_duration
    decoder_type = None
    if section.use_closed_loop_encoder:
        if (paths["audio decoder"] / "weights.safetensors").is_file():
            try:
                from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

                decoder_type = AceMusicFlashAudioDecoder
            except ImportError:
                pass
        if decoder_type is None:
            log_event("warning", "cache", "ACE Music decoder unavailable. Using one-pass audio encoding.", None)
    common = [
        CACHE_SCHEMA,
        bool(_identifier()),
        str(dtype),
        _stamp(paths["spec encoder"]),
        section.use_closed_loop_encoder,
        duration,
        _stamp(paths["audio decoder"] / "weights.safetensors") if decoder_type else None,
        _stamp(weights),
        _stamp(dit / "config.json"),
        _stamp(dit / "tokenizer" / "tokenizer.json"),
    ]

    if section.mask_trailing_silence:
        common.append("mask_trailing_silence")

    def cache_path(row, closed_loop_used, fallback=None):
        tokens = row.music_tokens_path or paths["audio tokenizer"]
        key = [common, closed_loop_used, _stamp(row.audio_path), _stamp(tokens), row.caption, row.lyrics]
        if section.use_timing_context:
            key.extend(("timing", row.seconds_start, row.seconds_total))
        if section.ag_repa_weight and row.teacher_features_path:
            key.extend((section.ag_repa_teacher, _stamp(row.teacher_features_path)))
        if fallback is not None:
            key.append(fallback)
        return directory / (hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".safetensors")

    files, missing = [], {}
    for row in rows:
        if not row.audio_path:
            raise ConfigError("ACE Music Flash DiT training requires audio_path for every row")
        tokens = row.music_tokens_path or paths["audio tokenizer"]
        if not tokens.is_file():
            raise ConfigError("DiT requires music_tokens_path or a local audio_tokenizer_path")
        path = cache_path(row, decoder_type is not None)
        files.append(path)
        if path.is_file() and _cache_hit(path, width, vocab, mask_trailing_silence=section.mask_trailing_silence):
            continue
        missing[path] = row
    if not missing:
        return files

    decoder = None
    if decoder_type:
        try:
            decoder = decoder_type(paths["audio decoder"], device).model
        except torch.OutOfMemoryError:
            raise
        except (AttributeError, TypeError, ValueError, RuntimeError, OSError, KeyError, SafetensorError) as exc:
            log_event("warning", "cache", f"Incompatible decoder. Using one-pass audio encoding. {exc}", None)
    # Scope fallback hits to the same decoder implementation. A repaired constructor
    # or a different model must get a chance to produce closed-loop latents.
    fallback = None
    if isinstance(decoder, nn.Module):
        cls = type(decoder)
        source = getattr(sys.modules.get(cls.__module__), "__file__", None)
        fallback = [
            cls.__module__, cls.__qualname__,
            _stamp(Path(source)) if source else None,
            _stamp(paths["audio decoder"] / "config.json"),
        ]
    samples, resolved, pending = {}, {}, {}
    encoder = None
    for requested, row in missing.items():
        one_pass = cache_path(row, False, fallback) if decoder_type else requested
        if one_pass != requested and (decoder is None or fallback is not None) and _cache_hit(
            one_pass, width, vocab, mask_trailing_silence=section.mask_trailing_silence
        ):
            resolved[requested] = one_pass
            continue
        if encoder is None:
            encoder = load_ace_spec_encoder_v2(paths["spec encoder"], device=device)
        audio = row.audio_path
        if section.mask_trailing_silence:
            audio = load_audio_48k_stereo(audio, max_seconds=duration)
            # Ignore digital padding only. Quiet fades and interior pauses remain supervised.
            hop = ACE_SPEC_ENCODER_SAMPLES_PER_FRAME
            peaks = F.max_pool1d(audio.abs(), hop, stride=hop, ceil_mode=True)
            active = peaks.amax(0).nonzero()
            if not len(active):
                raise ConfigError(f"No non-silent audio frames in {row.audio_path}")
            valid_frames = int(active[-1, 0]) + 1
        latents, closed_loop_used = encode_audio_to_acemusic_latents(
            encoder, audio, spec_decoder=decoder, device=device, max_seconds=duration,
            return_closed_loop_used=True,
        )
        del audio
        path = requested if closed_loop_used else one_pass
        resolved[requested] = path
        pending[path] = row
        cache_dtype = torch.float16 if dtype == torch.float16 else torch.bfloat16
        samples[path] = {"latents": latents.to(device="cpu", dtype=cache_dtype)}
        if section.mask_trailing_silence:
            samples[path]["valid_frames"] = torch.tensor(min(len(latents), valid_frames))
        del latents
    files = [resolved.get(path, path) for path in files]
    missing = pending
    if section.two_pass_offload:
        peft.offload_encoders(encoder, decoder)
    del encoder, decoder
    _release(device)
    if not missing:
        return files

    tokenizer = None
    groups = {}
    for path, row in missing.items():
        if row.music_tokens_path is None and tokenizer is None:
            tokenizer = AceMusicFlashAudioTokenizer(paths["audio tokenizer"], device=str(device))
        codes = resolve_row_music_tokens(
            music_tokens_path=row.music_tokens_path,
            audio_path=row.audio_path,
            tokenizer=tokenizer,
            max_seconds=duration,
        )
        x = samples[path]["latents"]
        frames = min(len(x), len(codes))
        if frames < 2:
            raise ConfigError("DiT requires at least two audio and music token frames")
        if abs(len(x) - len(codes)) > max(5, int(0.02 * max(len(x), len(codes)))):
            raise ConfigError(f"DiT frame count mismatch for {row.audio_path}: latents={len(x)}, music_tokens={len(codes)}")
        if section.mask_trailing_silence:
            samples[path]["valid_frames"].clamp_max_(frames)
        samples[path].update(latents=x[:frames], music_tokens=torch.from_numpy(codes[:frames]))
        if section.ag_repa_weight and row.teacher_features_path:
            try:
                samples[path]["teacher_features"] = st.load_file(row.teacher_features_path)["teacher_features"]
            except (OSError, KeyError, RuntimeError, SafetensorError) as exc:
                raise ConfigError("Invalid teacher_features_path safetensors") from exc
        timing = (True, row.seconds_start, row.seconds_total) if section.use_timing_context else ()
        groups.setdefault((row.caption, row.lyrics, frames / ACE_SPEC_ENCODER_FRAME_RATE, *timing), []).append(path)
    if section.two_pass_offload:
        peft.offload_encoders(tokenizer)
    del tokenizer
    _release(device)

    encode = _load_text(dit, device, dtype)
    for condition, targets in groups.items():
        prompt, lyric = encode(*condition)
        for path in targets:
            sample = samples.pop(path)
            sample.update(prompt_h=prompt, lyric_h=lyric)
            if not _valid_sample(sample, width, vocab):
                raise ConfigError(f"Invalid DiT training inputs for {missing[path].audio_path}")
            temporary = path.with_suffix(".partial")
            st.save_file(sample, temporary)
            temporary.replace(path)
            path.with_suffix(".json").write_text(json.dumps(_cache_info(path, sample)), encoding="utf-8")
    if section.two_pass_offload:
        peft.offload_encoders(*getattr(encode, "encoders", ()))
    del encode
    _release(device)
    return files


def _training_decoder(directory, device, checkpointing):
    """Use the frozen spectral network directly, bypassing inference-mode chunk decoding."""
    if not directory or not all((Path(directory) / name).is_file() for name in ("config.json", "weights.safetensors")):
        raise ConfigError("Stereo MR-STFT requires a valid decoder_dir or a custom decoder")
    try:
        from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
        from acemusic.backend.pytorch.audio_decoder_model import istft_center_true

        runtime = AceMusicFlashAudioDecoder(directory, device)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError, SafetensorError) as exc:
        raise ConfigError(f"Unable to load stereo MR-STFT decoder_dir {directory}: {exc}") from exc

    model = runtime.model.eval().requires_grad_(False)
    # The folded inference activation uses sin(out=...) and in-place products.
    def snake(module, x):
        alpha = module.alpha.view(module.shape)
        inverse_beta = module.inverse_beta.view(module.shape)
        return x + (x * alpha).sin().square() * inverse_beta

    for module in model.modules():
        if hasattr(module, "inverse_beta"):
            module.forward = partial(snake, module)

    def decode(latent):
        features = latent.T.unsqueeze(0).to(device=device, dtype=torch.float16 if runtime.half else torch.float32)
        left, right = model(features)
        stereo = torch.cat((left, right)).float()
        spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
        spectrum = F.pad(spectrum, (0, 0, 0, 1))
        audio = istft_center_true(spectrum, 4096, 480, 4096, runtime.window, len(latent) * runtime.samples_per_latent)
        return audio.unsqueeze(0).to(latent.device)

    def forward(latent):
        if checkpointing and torch.is_grad_enabled() and latent.requires_grad:
            return checkpoint(decode, latent, use_reentrant=False)
        return decode(latent)

    return forward


def _alignment_tap(model):
    layers = model.transformer.layers
    for name, module in model.named_modules():
        if not isinstance(module, peft.ADAPTER_TYPES) or not any(p.requires_grad for p in module.parameters()):
            continue
        if name.startswith("transformer.layers."):
            return max(len(layers) // 2, int(name.split(".")[2]))
        if name.startswith(("target_proj", "src_proj", "prompt_proj", "lyric_proj", "embeddings.", "t_embed.")):
            return len(layers) // 2
    raise ConfigError("AG-REPA requires a trainable adapter upstream of a transformer alignment tap")


def flow_loss(model, silence, sample, section, *, metrics=None, index=0, pooled=None, pairs=None, teacher_callback=None, decoder=None,
              repa_weight=None, diagnostics=None):
    """Rectified flow as in acemusic/backend/pytorch/dit.py:408-415.

    x_t = (1-t)*x0 + t*eps and target_v = eps - x0, hence
    x_t - t * v_hat == x0 for an exact predictor (dit_sampling.py:40-43).
    """
    device, dtype = silence.device, silence.dtype
    length = int(sample.get("valid_frames", len(sample["latents"])))
    if not 0 < length <= len(sample["latents"]):
        raise ConfigError("Invalid valid_frames in DiT sample")
    frames = min(section.dit_max_audio_frames, length)
    # Cached timing describes the start of the source clip.
    random_crop = length > frames and not getattr(section, "use_timing_context", False)
    start = torch.randint(length - frames + 1, ()).item() if random_crop else 0
    crop = slice(start, start + frames)
    padded = frames + frames % 2
    source = silence.repeat(math.ceil(padded / len(silence)), 1)[:padded]
    x0 = torch.cat((sample["latents"][crop].to(device=device, dtype=torch.float32), source[frames:].float()))
    codes = sample["music_tokens"][crop].to(device=device, dtype=torch.long)
    codes = torch.cat((codes, codes[-1:].expand(padded - frames)))
    mask = torch.arange(padded, device=device) < frames
    if "frame_mask" in sample:
        mask[:frames] &= sample["frame_mask"][crop].to(device=device, dtype=torch.bool)
    t = losses.sample_timestep(section, device, index)
    eps = torch.randn_like(x0, dtype=torch.float32)
    xt = (1 - t) * x0 + t * eps
    model_input = xt
    if gamma := getattr(section, "input_perturbation", 0):
        model_input = xt + gamma * torch.randn_like(xt)
    if probability := getattr(section, "temporal_perturbation_p", 0):
        model_input = model_input.clone()
        model_input[mask] = losses.temporal_perturbation(model_input[mask], probability)
    value = torch.where(mask[:, None], model_input, source.float())

    def drop(key):
        probability = getattr(section, key, 0)
        return bool(probability and torch.rand(()) < probability)

    drop_audio = drop("audio_prompt_dropout")
    # Training uses a clean, known prefix (mask 0). The released sampler
    # instead re-noises its locked reference on each solver step (dit.py:411).
    if not drop_audio and frames > 1 and section.dit_continuation_prob and torch.rand(()) < section.dit_continuation_prob:
        locked = torch.randint(1, max(2, frames // 3), ()).item()
        source[:locked] = x0[:locked]
        value[:locked] = x0[:locked]
        mask[:locked] = False
    prompt = sample["prompt_h"].to(device, dtype)
    lyric = sample["lyric_h"].to(device, dtype)
    if drop("drop_desc_p"):
        prompt = torch.zeros_like(prompt)
    if drop("drop_other_p"):
        lyric = torch.zeros_like(lyric)
    args = (value, source, mask.long(), codes, t, prompt, lyric)
    kwargs = {"drop_audio": True} if drop_audio else {}
    dop, anchor = getattr(section, "dop_weight", 0), getattr(section, "anchor_alpha", 0)
    if dop or anchor:
        with peft.adapters_disabled(model):
            reference = model(*args, **kwargs).float()
    if repa_weight is None:
        repa_weight = getattr(section, "ag_repa_weight", 0)
    align = repa_weight and hasattr(model, "ag_projector")
    if pooled is not None or align:
        pred, hidden = model(*args, return_hidden=True, **kwargs)
        if pooled is not None:
            pooled.append(hidden[mask].float().mean(0))
    else:
        pred = model(*args, **kwargs)
    target = eps - x0
    mse = losses.masked_velocity_loss(pred, target, mask)
    if metrics is not None:
        metrics.add(t, mse)
    loss = losses.masked_velocity_loss(pred, target.lerp(reference, anchor), mask) if anchor else mse
    if gamma := getattr(section, "min_snr_gamma", 0):
        loss = losses.apply_min_snr_weight(loss, t, gamma)
    if dop:
        loss = loss + dop * losses.masked_velocity_loss(pred, reference, mask)
    if pairs is not None:
        pairs.append((pred[mask], target[mask]))
    if align:
        features = losses.teacher_features(sample, section, teacher_callback)
        features = F.interpolate(features.T[None], size=len(sample["latents"]), mode="linear", align_corners=False)[0].T
        alignment = losses.ag_repa_loss(
            model.ag_projector, hidden[:frames][mask[:frames]], features[crop].to(device)[mask[:frames]]
        )
        if diagnostics is not None and "repa_grad_cosine" not in diagnostics:
            diagnostics["repa_grad_cosine"] = losses.compute_repa_grad_cosine(mse, alignment, model.parameters())
        loss = loss + repa_weight * alignment
    if weight := getattr(section, "stereo_mrstft_weight", 0):
        if mask.any() and t < section.stereo_mrstft_t_max:
            if decoder is None:
                raise ConfigError("Stereo MR-STFT requires a decoder_dir or a custom decoder")
            # Never splice disjoint regions or decode padding and locked frames.
            edges = F.pad(mask.to(torch.int8), (1, 1)).diff().nonzero().flatten().view(-1, 2)
            left, right = edges[(edges[:, 1] - edges[:, 0]).argmax()].tolist()
            region = slice(left, min(right, left + 48))
            x0_hat = xt[region] - t * pred[region].float()
            loss = loss + weight * losses.stereo_mrstft_loss(
                x0_hat, x0[region], t, section.stereo_mrstft_t_max, decoder=decoder
            )
    if not torch.isfinite(loss):
        raise ConfigError("Non-finite ACE Music Flash DiT loss")
    return loss


def _dit_targets(lora, section):
    targets = list(lora.target_modules or [])
    # Legacy YAML and Studio both wrote the LM defaults even for DiT runs.
    # Named B-LoRA presets already distinguished supplied and omitted lists.
    use_defaults = section.target_modules_preset == "auto" and (
        section.b_lora_preset == "full" or not section._targets_explicit
    )
    if use_defaults and (not targets or targets == ["q_proj", "k_proj", "v_proj", "o_proj"]):
        targets = list(ACEMUSIC_FLASH_DIT_DEFAULT_TARGET_MODULES)
        if section.b_lora_preset == "timbre":
            targets.append("flow_head")
    return targets


def train_acemusic_flash_dit(config, *, run_dir, log_event, update_metrics, adapter_dir=None, sample_callback=None, teacher_callback=None, decoder=None, preference=None):
    from arrietty.transformers_compat import get_scheduler

    trainer, lora = config.trainer, config.lora
    section = config.acemusic_flash
    effective_quant = section.quantize_base if section.quantize_base != "none" else getattr(trainer, "quantization_mode", "none")
    device = torch.device(trainer.device)
    dtype = flash._dtype(torch, trainer.precision, device=device)
    if trainer.precision == "bf16" and dtype == getattr(torch, "float16", None):
        log_event(
            "warning",
            "precision_fallback",
            "CUDA device does not support BF16; falling back to FP16 with GradScaler.",
            {"requested": "bf16", "effective": "fp16"},
        )
    elif (
        effective_quant == "int8"
        and dtype == getattr(torch, "float16", None)
        and device.type == "cuda"
        and flash._cuda_supports_bf16(torch, device)
    ):
        dtype = torch.bfloat16
        log_event(
            "warning",
            "precision_upgrade",
            "ACE Music Flash DiT with int8 frozen weights overflows in FP16; using BF16.",
            {"requested": trainer.precision, "effective": "bf16", "quantization_mode": "int8"},
        )
    rows = preference.rows if preference else flash.read_acemusic_flash_rows(config)
    paths = ensure_training_audio_assets(config, rows)
    fast = getattr(_qwen(), "is_fast_path_available", None)
    if fast is None:
        from transformers import utils

        fast = getattr(utils, "is_flash_linear_attention_available", False)
    if device.type == "cpu" or not (fast() if callable(fast) else fast):
        log_event("warning", "slow_gdn", "Using the slow pure-PyTorch GDN fallback. "
                  "For faster training use compatible flash-linear-attention kernels.", None)
    files = prepare_dit_cache(config, rows, run_dir, device, dtype, log_event)
    if section.two_pass_offload or trainer.offload_encoder or getattr(trainer, "phase_offload_mode", "none") != "none":
        _release(device)
    grpo = preference and section.dit_preference_algo == "flow_grpo"
    if (section.stereo_mrstft_weight or grpo) and decoder is None:
        decoder = _training_decoder(section.decoder_dir or paths["audio decoder"], device, trainer.gradient_checkpointing)
    load_device = torch.device("cpu") if effective_quant != "none" or peft.swap_requested(config) else device
    model, silence = load_dit(paths["DiT"], load_device, dtype)
    silence = silence.to(device)
    if peft.swap_requested(config):
        # Ensure refiner layers route through physical layer.forward so the swap
        # controller owns recomputation (already bound in DiTTower.__init__).
        for layer in model.transformer.layers:
            if hasattr(layer, "refiner_key") and not getattr(layer, "_arrietty_refiner_forward", False):
                layer.forward = partial(_refiner_layer, layer)
                layer._arrietty_refiner_forward = True
    model.transformer.gradient_checkpointing = trainer.gradient_checkpointing
    targets = _dit_targets(lora, section)
    torch.manual_seed(int(config.eval.seed or 0))
    width = max(1, trainer.batch_size)
    batches = (files[i:i + width] for i in range(0, len(files), width))

    def calibration(net, paths):
        return torch.stack([flow_loss(net, silence.to(load_device), st.load_file(path), section, decoder=decoder)
                            for path in paths]).mean()

    ranks = peft.training_ranks(model, config, targets, batches, calibration, run_dir, "dit")
    replaced = peft.apply_adapters(model, lora, section, targets, ranks)
    if effective_quant in ("nf4_dynamic", "fp8_scaled"):
        peft.quantize_frozen(model, effective_quant, device)
    elif effective_quant in ("int8", "nf4", "convrot8"):
        from arrietty.training.frozen_quantization import quantize_frozen_linears_with_policy

        quantize_frozen_linears_with_policy(
            model,
            mode=effective_quant,
            frozen_only=trainer.quantize_frozen_only,
            fail_if_unsupported=trainer.quantization_fail_if_unsupported,
            device=device,
            log_event=log_event,
        )
    elif effective_quant != "none":
        peft.quantize_frozen(model, effective_quant, device)
    if not replaced:
        raise ConfigError("ACE Music Flash DiT LoRA matched no target modules")
    if section.ag_repa_weight:
        model.alignment_tap = _alignment_tap(model)
        features = losses.teacher_features(st.load_file(files[0]), section, teacher_callback)
        model.ag_projector = losses.AGProjector(model.flow_head.weight.shape[1], features.shape[-1])
    if preference:
        preference_files = preference.group(files)
        files = [paths[0] for _, paths in preference_files]
    with peft.place_model(model, model.transformer, config, device, log_event):
        model.train()
        if grpo:
            model.transformer.gradient_checkpointing = True
            for module in model.modules():
                if isinstance(module, nn.Dropout):
                    module.eval()
        parameters = list(iter_trainable_parameters(model))
        scaler = flash._grad_scaler(torch, device, dtype)
        use_scaler = flash._scaler_enabled(scaler)
        if use_scaler:
            parameters = flash._ensure_fp32_master_params_for_fp16(
                torch, model, parameters, lora_linear_type=LoRALinear
            )
        groups = peft.optimizer_groups(
            model, trainer.learning_rate, section.lora_plus_lr_ratio,
            scope=section.lora_plus_scope, lr_embedding=section.lora_plus_lr_embedding or None,
            fail_if_unsupported=section.lora_plus_fail_if_unsupported,
        )
        optimizer = flash._optimizer(torch, config, groups)
        ema = flash._training_ema(config, model)
        # Songs have variable lengths. Accumulate their gradients individually.
        group = max(1, trainer.batch_size) * max(1, trainer.gradient_accumulation)
        epochs = max(1, trainer.epochs)
        total_steps = max(epochs * math.ceil(len(files) / group), 1)
        repa = losses.RepaSchedule(total_steps, mode=section.ag_repa_schedule, max_weight=section.ag_repa_weight,
                                   stop_fraction=section.ag_repa_stop_fraction, min_weight=section.ag_repa_min_weight)
        effective_warmup = min(max(int(trainer.warmup_steps), 0), max(total_steps - 1, 0))
        scheduler = get_scheduler(
            "cosine_with_restarts" if trainer.scheduler_type == "cosine_restarts" else trainer.scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=effective_warmup,
            num_training_steps=total_steps,
        )
        start_epoch = step = 0
        if trainer.resume_from:
            root = flash._adapter_root(Path(trainer.resume_from))
            meta = flash.validate_acemusic_flash_adapter(config, root)
            if (
                meta["target"] != "dit"
                or any(meta.get(k) != getattr(lora, k) for k in ("rank", "alpha", "bias", "dropout"))
                or list(meta.get("target_modules") or []) != targets
            ):
                raise ConfigError("Incompatible DiT resume adapter")
            flash._check_resume_options(meta, config)
            flash._load_adapter_parameters(torch, st, model, root, lora_linear_type=LoRALinear)
            if use_scaler:
                flash._ensure_fp32_master_params_for_fp16(
                    torch, model, parameters, lora_linear_type=LoRALinear
                )
            state = torch.load(root / "trainer_state.pt", map_location="cpu", weights_only=True)
            if section.ag_repa_weight:
                model.ag_projector.load_state_dict(state["ag_projector"])
            optimizer.load_state_dict(state["optimizer"])
            flash._restore_scheduler(scheduler, state["scheduler"], state["step"])
            if ema and "ema" in state:
                ema.load_state_dict(state["ema"])
            if use_scaler and "scaler" in state:
                scaler.load_state_dict(state["scaler"])
            flash._restore_rng(torch, state, device)
            start_epoch, step = state["epoch"], state["step"]
            del state
            if start_epoch >= epochs:
                raise ConfigError("DiT resume requires trainer.epochs greater than the saved epoch")
            log_event("info", "resume", "DiT training resumed.", {"epoch": start_epoch, "step": step})

        applied_steps = skipped_steps = 0
        last_loss = 0.0
        resume_step = step

        def save(directory, epoch, step, *, intermediate=False):
            meta = flash._metadata(config, epoch=epoch, step=step, target_modules=targets)
            meta["target"] = "dit"
            meta["matched_modules"] = replaced
            state = flash._trainer_state_payload(torch, optimizer, scheduler, epoch=epoch, step=step, device=device, ema=ema, scaler=scaler)
            return flash._save_final_adapter(
                torch, st, run_dir=run_dir, model=model, metadata=meta, trainer_state=state, adapter_dir=directory,
                intermediate=intermediate, resume_step=resume_step,
            )

        log_event("info", "start", "DiT LoRA training started.", {"examples": len(files), "modules": len(replaced)})
        from inspect import signature

        metrics = losses.TimestepMetrics()
        # Older loss callbacks accept only the four positional arguments.
        extended_loss = "metrics" in signature(flow_loss).parameters
        lengths = [_header(path)[1]["latents"]["shape"][0] for path in files] if section.duration_bucketing else []
        for epoch in range(start_epoch + 1, epochs + 1):
            order = losses.duration_bucket_order(lengths, group) if lengths else torch.randperm(len(files)).tolist()
            for start in range(0, len(order), group):
                indices = order[start : start + group]
                diagnostics = {}
                repa_weight = repa.weight_at(step)
                interval = section.ag_repa_grad_cos_every
                optimizer.zero_grad(set_to_none=True)
                last_loss = 0.0
                # Only the pairwise objective needs multiple live song graphs.
                width = max(1, trainer.batch_size) if section.dispersive_weight or section.contrastive_fm_weight else 1
                for offset in range(0, len(indices), width):
                    batch = indices[offset:offset + width]
                    pooled = [] if section.dispersive_weight else None
                    pairs = [] if section.contrastive_fm_weight else None
                    extras = {"pairs": pairs} if pairs is not None else {}
                    if decoder is not None:
                        extras["decoder"] = decoder
                    if section.ag_repa_weight:
                        extras["repa_weight"] = repa_weight
                        if repa_weight and interval and (step + 1) % interval == 0:
                            extras["diagnostics"] = diagnostics
                    if teacher_callback:
                        extras["teacher_callback"] = teacher_callback
                    with peft.activation_context(section, device):
                        terms = [
                            preference.dit_loss(
                                model, silence, preference_files[index], section, decoder, metrics, st.load_file,
                                index=(epoch - 1) * len(order) + start + offset + i,
                            )
                            if preference else flow_loss(model, silence, st.load_file(files[index]), section, metrics=metrics,
                                      index=(epoch - 1) * len(order) + start + offset + i, pooled=pooled, **extras)
                            if extended_loss else flow_loss(model, silence, st.load_file(files[index]), section)
                            for i, index in enumerate(batch)
                        ]
                        loss = sum(terms) / len(indices)
                        if pairs:
                            contrast = losses.contrastive_fm_loss(*zip(*pairs))
                            loss = loss + section.contrastive_fm_weight * contrast * len(batch) / len(indices)
                        if pooled:
                            repulsion = losses.dispersive_loss(torch.stack(pooled))
                            loss = loss + section.dispersive_weight * repulsion * len(batch) / len(indices)
                    (scaler.scale(loss) if use_scaler else loss).backward()
                    last_loss += loss.detach().item()
                scale_before = scaler.get_scale() if use_scaler else None
                if not flash._optimizer_step(torch, optimizer, scheduler, scaler, parameters, trainer.max_grad_norm, strict=True):
                    skipped_steps += 1
                    log_event(
                        "warning", "grad_overflow",
                        "ACE Music Flash DiT FP16 gradient overflow; skipping optimizer step.",
                        {"epoch": epoch, "step": step, "loss": last_loss, "scale_before": float(scale_before),
                         "scale_after": float(scaler.get_scale()), "skipped_steps": skipped_steps},
                    )
                    continue
                applied_steps += 1
                step += 1
                if ema:
                    ema.update()
                payload = {"loss": last_loss, "learning_rate": scheduler.get_last_lr()[0], **metrics.values(), **diagnostics}
                if section.sample_every_n_steps:
                    meta = flash._metadata(config, epoch=epoch, step=step, target_modules=targets)
                    flash.sample_preview(config, run_dir, step, model, {**meta, "target": "dit", "matched_modules": replaced},
                                         log_event, sample_callback, payload)
                if diagnostics or step == 1 or step % max(1, trainer.log_every) == 0:
                    update_metrics(epoch, step, payload)
                    log_event("info", "train_step", "DiT training step complete.", {"epoch": epoch, "step": step, **payload})
            if trainer.save_every > 0 and epoch % trainer.save_every == 0:
                save(run_dir / "checkpoints" / f"step-{step:06d}", epoch, step, intermediate=True)
        if applied_steps == 0:
            raise ConfigError(
                f"ACE Music Flash DiT training completed zero optimizer updates (skipped_steps={skipped_steps}); "
                "gradients overflowed on every step."
            )
        output = save(adapter_dir, epochs, step)
        update_metrics(epochs, step, {"final_loss": last_loss, "adapter_path": str(output), **metrics.values()})
        log_event("info", "complete", "DiT adapter saved.", {"path": str(output), "loss": last_loss})


def merge_acemusic_flash_dit_adapter(
    dit_dir: Path, adapter_path: Path, destination: Path, metadata: dict[str, Any]
) -> None:
    flash._merge_adapter(dit_dir, adapter_path, destination, metadata, target="DiT")
