from __future__ import annotations

import json
import random
import hashlib
from pathlib import Path
from typing import Any

import torch
import torchaudio

from arrietty.config import ConfigError
from arrietty.assets.diffrhythm import _valid_g2p_model


def music_vae_target(path, device):
    """Load a trusted TorchScript encoder accepting mono [batch, samples] at 24 kHz."""
    if not Path(path).is_file():
        raise ConfigError(f"Missing DiffRhythm2 music_vae_encoder_path: {path}")
    encoder = torch.jit.load(str(path), map_location=device).eval()

    @torch.no_grad()
    def encode(waveform, *, sample_rate, mel_dim):
        latent = encoder(waveform)
        if (sample_rate != 24000 or not isinstance(latent, torch.Tensor) or latent.ndim != 3
                or latent.shape[0] != 1 or latent.shape[1] < 1 or latent.shape[2] != mel_dim
                or not latent.is_floating_point() or not torch.isfinite(latent).all()):
            raise ConfigError("Expected finite Music VAE latents shaped [1, frames, mel_dim]")
        return latent.float()

    return encode


class CNENTokenizer:
    _COMPANION_SHA256 = {
        "config.json": "a2b972d20ae499edb08652a51f4dcde7be7820fe8058cce3cbd85821cd17a27d",
        "polychar.txt": "cfd27711c17976598414844d0bf0cf9c21d7e35047351e80448b1ddaf7ef6594",
        "polydict.json": "5579f7cf5e31dbf43f6de0f661c2d4b6895a8b64636c25b364d111a14266e368",
        "polydict_r.json": "374f2d3f121dd620cd41958b97b01d6b3ecbc779d189429b8c223dc6982ec26d",
        "vocab.txt": "f7863b040bae29ac474065729355252248c92d41141c1e09fbf21dd3e593a238",
    }

    def __init__(self, vendor_repo: Path, g2p_model: Path) -> None:
        if not _valid_g2p_model(g2p_model):
            raise RuntimeError("DiffRhythm2 G2P model is missing or failed its integrity check")
        vocab_path = vendor_repo / "g2p" / "g2p" / "vocab.json"
        data = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.phone2id = data["vocab"]
        companions = vendor_repo / "g2p" / "sources" / "g2p_chinese_model"
        for name, expected in self._COMPANION_SHA256.items():
            path = companions / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"DiffRhythm2 G2P companion file is missing or invalid: {name}")
        import sys
        if "g2p.g2p_generation" not in sys.modules:
            from arrietty.packaged_espeak import configure_packaged_espeak
            configure_packaged_espeak()
        from g2p.g2p_generation import chn_eng_g2p
        from g2p.g2p.mandarin import configure_polyphone_model

        configure_polyphone_model(g2p_model)

        self._tokenize = chn_eng_g2p

    def encode(self, text: str) -> list[int]:
        _, token = self._tokenize(text)
        return [int(item) + 1 for item in token]


STRUCT_INFO = {
    "[start]": 500,
    "[end]": 501,
    "[intro]": 502,
    "[verse]": 503,
    "[chorus]": 504,
    "[outro]": 505,
    "[inst]": 506,
    "[solo]": 507,
    "[bridge]": 508,
    "[hook]": 509,
    "[break]": 510,
    "[stop]": 511,
}


def _parse_lyrics(tokenizer: CNENTokenizer, lyrics: str) -> torch.Tensor:
    segments: list[int] = []
    for line in lyrics.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower() in STRUCT_INFO:
            segments.extend([STRUCT_INFO[stripped.lower()], STRUCT_INFO["[stop]"]])
            continue
        segments.extend(tokenizer.encode(stripped))
        segments.append(STRUCT_INFO["[stop]"])
    return torch.tensor(segments or [STRUCT_INFO["[stop]"]], dtype=torch.long)


def _style_embedding(mulan: Any, value: str | Path, device: torch.device) -> torch.Tensor:
    # A Path is an explicit audio reference; strings may be legacy paths or text.
    try:
        is_audio = Path(value).is_file()
    except (OSError, ValueError):
        is_audio = False
    if isinstance(value, Path) and not is_audio:
        raise ConfigError(f"DiffRhythm2 reference audio does not exist or is not a file: {value}")
    if is_audio:
        path = Path(value)
        prompt_wav, sr = torchaudio.load(path)
        try:
            mulan_device = next(mulan.parameters()).device
        except (AttributeError, StopIteration):
            mulan_device = device
        prompt_wav = torchaudio.functional.resample(prompt_wav.to(mulan_device), sr, 24000)
        if prompt_wav.shape[-1] > 24000 * 10:
            start = random.randint(0, prompt_wav.shape[-1] - (24000 * 10))
            prompt_wav = prompt_wav[:, start : start + (24000 * 10)]
        prompt_wav = prompt_wav.mean(dim=0, keepdim=True)
        with torch.no_grad():
            return mulan(wavs=prompt_wav).squeeze(0).to(device)
    with torch.no_grad():
        return mulan(texts=[value]).squeeze(0).to(device)
