"""Approximate audio-to-semantic-token encoder for YuE2 (community ``mothersuperior-v4``).

YuE2 ships no encoder from audio to its 32,768 semantic codes. The community release
``Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4`` trained one: MERT-v2-FullSong
layer-20 features at 25 Hz, instance-normalised per track, into an 8-layer, 512-wide
Transformer that classifies every frame of a 512-frame window. Its tokens are a close
dialect, not YuE2's own codes; see ``docs/backends/yue2.md`` for the compatibility limits.

The feature recipe (30-second MERT chunks, sub-second tail dropped, linear resampling to
round(seconds * 25) frames) and the window stitching (half-overlapping windows, each keeping
its centre half) restate the behaviour the head was trained and evaluated with. The
stitching and the safe head load follow ComfyUI-FL-YuE2 (Apache-2.0); see
THIRD_PARTY_NOTICES.md. No code from the tokenizer release (which states no licence) is
copied.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError

ENCODER_NAME = "mothersuperior-v4"
FEATURE_RECIPE = "mert-l20-chunk30s-drop-sub1s-linear25hz-v1"
MERT_LAYER = 20
MERT_RATE = 24_000
CHUNK_SAMPLES = 30 * MERT_RATE
FRAME_RATE = 25
CODEC_SIZE = 32_768
# Encoder tokens and VAE latents are both 25 Hz; a larger frame-count difference
# indicates misaligned inputs.
MAX_TRIM_FRAMES = 2


def _torch_nn():
    from torch import nn

    return nn


def build_token_head(width: int = 512, layers: int = 8, heads: int = 8, window: int = 512,
                     input_dim: int = 1024, vocab: int = CODEC_SIZE):
    """The head's module tree, named as in the released checkpoint."""
    import torch
    nn = _torch_nn()

    class TokenHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(input_dim, width)
            self.pos = nn.Parameter(torch.zeros(1, window, width))
            layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, vocab)

        def forward(self, features):
            return self.head(self.norm(self.enc(self.inp(features) + self.pos[:, :features.shape[1]])))

    return TokenHead()


def _native_token_head(path: Path):
    """Load and validate the release's bare v9 state dict without executing code."""
    import torch
    from safetensors.torch import load_file

    try:
        state = load_file(str(path), device="cpu")
    except Exception as exc:
        raise ConfigError(f"Invalid YuE2 native token-head safetensors file: {path}") from exc
    if "pos" not in state or state["pos"].ndim != 3:
        raise ConfigError(f"YuE2 native token head has no valid pos tensor: {path}")
    window = int(state["pos"].shape[1])
    expected = build_token_head(window=window).state_dict()
    if set(state) != set(expected):
        raise ConfigError(f"YuE2 native token head tensors differ from the head architecture: "
                          f"{sorted(set(state) ^ set(expected))[:4]}")
    for key, value in expected.items():
        tensor = state[key]
        if tuple(tensor.shape) != tuple(value.shape) or not torch.isfinite(tensor).all():
            raise ConfigError(f"YuE2 native token head tensor {key} has an unexpected shape or non-finite values")
    return state, window


def inspect_native_token_head(path: Path) -> dict:
    state, window = _native_token_head(path)
    return {"format": "native-safetensors", "tensors": len(state), "window": window}


def load_token_head(path: Path, device: str):
    """Load a converted v4 or native v9 safetensors head strictly; no pickle is read."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
    except Exception as exc:
        raise ConfigError(f"Invalid YuE2 token-head safetensors file: {path}") from exc
    if metadata.get("format") == "yue2-token-head-v1":
        state = load_file(str(path))
        window = int(metadata["window"])
    elif metadata.get("format") in {None, "pt"}:
        state, window = _native_token_head(path)
        metadata = {**metadata, "format": "yue2-token-head-native-v9", "window": str(window)}
    else:
        raise ConfigError(f"Not a supported YuE2 token head: {path}")
    head = build_token_head(window=window)
    head.load_state_dict(state, strict=True)
    head.requires_grad_(False)
    return head.to(device).eval(), metadata


def instance_normalize(features):
    import numpy as np

    values = np.asarray(features, dtype=np.float32)
    return (values - values.mean(0)) / (values.std(0) + 1e-5)


def predict_tokens(head, features, device: str):
    """Frame-wise argmax over half-overlapping windows; each keeps its centre half."""
    import numpy as np
    import torch

    values = instance_normalize(features)
    total, window = len(values), int(head.pos.shape[1])
    if total < 1:
        raise ConfigError("Semantic encoder received no feature frames")
    output = np.zeros(total, dtype=np.int32)
    starts = list(range(0, max(1, total - window + 1), window // 2))
    if starts[-1] + window < total:
        starts.append(total - window)
    use_cuda = str(device).startswith("cuda")
    for start in starts:
        chunk = values[start:start + window]
        count = len(chunk)
        padded = np.pad(chunk, ((0, window - count), (0, 0)))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits = head(torch.from_numpy(padded[None]).to(device))[0, :count]
        ids = logits.float().argmax(-1).cpu().numpy().astype(np.int32)
        low = start + (0 if start == 0 else window // 4)
        high = start + count - (0 if start + count >= total else window // 4)
        output[low:high] = ids[low - start:high - start]
    return output


def load_mert(directory: Path, device: str):
    """Load MERT-v2-FullSong's reviewed remote code from a verified local snapshot."""
    import torch
    from transformers import AutoModel

    from arrietty.assets.yue2_realaudio import verify_mert_snapshot

    verify_mert_snapshot(directory)
    model = AutoModel.from_pretrained(str(directory), trust_remote_code=True, local_files_only=True,
                                      torch_dtype=torch.float32)
    model.requires_grad_(False)
    model = model.to(device).eval()
    # The rotary frequencies are a non-persistent buffer, so they are not in the checkpoint.
    # Transformers 5 builds remote-code models on the meta device and can leave such
    # buffers uninitialised, which invalidates rotary attention.
    # They are a pure function of the configuration; rebuild them and drop the cached angles.
    rotary = model.embed_positions
    head_dim = rotary.head_dim
    expected = 1.0 / (rotary.base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if not torch.allclose(rotary.inv_freq.detach().float().cpu(), expected):
        rotary.inv_freq = expected.to(rotary.inv_freq.device)
        rotary._cos = rotary._sin = rotary._cache_device = None
        rotary._sequence_length = 0
        model.arrietty_repaired_buffers = ["embed_positions.inv_freq"]
    frontend = model.feature_extractor
    if not (torch.isfinite(frontend.mel_std).all() and bool((frontend.mel_std > 0).all())
            and torch.allclose(frontend.spectrogram.window.float().cpu(), torch.hann_window(frontend.spectrogram.window.numel()))):
        raise ConfigError("MERT front-end buffers did not load from the pinned checkpoint")
    return model


def mert_layer_features(model, mono_24k, device: str):
    """MERT layer-20 states for 30-second chunks, resampled to round(seconds * 25) frames."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    mono = np.asarray(mono_24k, dtype=np.float32)
    chunks = [mono[start:start + CHUNK_SAMPLES] for start in range(0, len(mono), CHUNK_SAMPLES)]
    chunks = [chunk for chunk in chunks if len(chunk) >= MERT_RATE]
    if not chunks:
        raise ConfigError("The semantic encoder needs at least one second of audio")
    use_cuda = str(device).startswith("cuda")
    states = []
    full = [chunk for chunk in chunks if len(chunk) == CHUNK_SAMPLES]
    groups = ([full] if full else []) + [[chunk] for chunk in chunks if len(chunk) < CHUNK_SAMPLES]
    for group in groups:
        batch = torch.from_numpy(np.stack(group)).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            hidden = model(batch, output_hidden_states=True).hidden_states[MERT_LAYER]
        states.append(hidden.float().reshape(-1, hidden.shape[-1]))
    joined = torch.cat(states)
    frames = int(round(len(mono) / MERT_RATE * FRAME_RATE))
    resampled = F.interpolate(joined.T[None], size=frames, mode="linear", align_corners=False)[0].T
    return resampled.half().cpu().numpy()


def read_mono_24k(path: Path):
    import soundfile as sf
    import torch
    import torchaudio

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[0] < 1 or audio.shape[1] > 2:
        raise ConfigError(f"Semantic encoder expects nonempty mono or stereo audio: {path}")
    mono = torch.from_numpy(audio.mean(1).copy())
    if not torch.isfinite(mono).all():
        raise ConfigError(f"Semantic encoder audio contains non-finite samples: {path}")
    if rate != MERT_RATE:
        mono = torchaudio.functional.resample(mono, rate, MERT_RATE)
    return mono.numpy()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def reconcile_frames(tokens: list[int], latents: Any) -> tuple[list[int], Any, int]:
    """Trim encoder tokens and VAE latents to their common 25 Hz length.

    Both streams describe the same audio at 25 frames per second, but they round the
    final partial frame differently. The difference is recorded, and more than
    ``MAX_TRIM_FRAMES`` means the inputs are not the same recording.
    """
    difference = abs(len(tokens) - int(latents.shape[0]))
    if difference > MAX_TRIM_FRAMES:
        raise ConfigError(f"Encoder tokens ({len(tokens)}) and VAE latents ({int(latents.shape[0])}) differ by "
                          f"{difference} frames; more than {MAX_TRIM_FRAMES} means they do not describe the same audio")
    frames = min(len(tokens), int(latents.shape[0]))
    return list(tokens[:frames]), latents[:frames], difference


class SemanticEncoder:
    """Content-addressed audio-to-token cache around MERT and the converted head."""

    def __init__(self, assets: dict[str, Path], cache_root: Path, device: str, log_event=None,
                 name: str = ENCODER_NAME):
        self.assets, self.cache_root, self.device = assets, Path(cache_root), device
        self.log_event = log_event
        self.mert = self.head = None
        provenance_key = "head_v9" if name == "mothersuperior-v9" else "head"
        head_metadata = json.loads((Path(assets["provenance"])).read_text(encoding="utf-8"))[provenance_key]
        self.identity = {
            "name": name, "recipe": FEATURE_RECIPE,
            "head_sha256": file_sha256(assets["head"]),
            "head_source_sha256": head_metadata["sha256"],
            "mert_revision": head_metadata.get("mert_revision"),
            "mert_weights_sha256": head_metadata.get("mert_weights_sha256"),
        }
        self.key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()[:24]
        self.trimmed: list[int] = []

    def cache_path(self, audio_sha256: str) -> Path:
        return self.cache_root / audio_sha256[:2] / f"{audio_sha256}-{self.key}.npy"

    def encode(self, audio_path: Path) -> list[int]:
        import numpy as np

        path = self.cache_path(file_sha256(audio_path))
        if path.is_file():
            tokens = np.load(path, allow_pickle=False)
        else:
            if self.mert is None:
                self.mert = load_mert(Path(self.assets["mert"]), self.device)
                self.head, _ = load_token_head(Path(self.assets["head"]), self.device)
            features = mert_layer_features(self.mert, read_mono_24k(audio_path), self.device)
            tokens = predict_tokens(self.head, features, self.device)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp.npy")
            np.save(temporary, tokens.astype(np.int32), allow_pickle=False)
            temporary.replace(path)
        tokens = np.asarray(tokens)
        if tokens.ndim != 1 or not len(tokens) or tokens.min() < 0 or tokens.max() >= CODEC_SIZE:
            raise ConfigError(f"Cached encoder tokens are invalid: {path}")
        return tokens.astype(np.int64).tolist()

    def close(self):
        import gc

        import torch

        self.mert = self.head = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
