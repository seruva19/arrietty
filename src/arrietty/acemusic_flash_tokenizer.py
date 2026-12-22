"""Optional community audio tokenizer and standalone 25 Hz music token files."""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from arrietty.assets.acemusic_flash import ACEMUSIC_FLASH_AUDIO_TOKENIZER_FILENAME, download_acemusic_flash_file
from arrietty.config_base import ConfigError
from arrietty.training.acemusic_flash import MissingDependencyError

ACEMUSIC_FLASH_AUDIO_TOKENIZER_REPO = "HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer"
ACEMUSIC_FLASH_AUDIO_TOKENIZER_LICENSE = (
    "ace-music-v1-flash-community-license (research, learning, and personal use only; non-commercial)"
)
ACEMUSIC_FLASH_MUSIC_TOKEN_VOCAB_SIZE = 32768
ACEMUSIC_FLASH_AUDIO_TOKENIZER_NOTICE = (
    "HoppouAI supplies an independent community tokenizer unaffiliated with ACE Music. "
    f"Use is restricted by the {ACEMUSIC_FLASH_AUDIO_TOKENIZER_LICENSE}."
)
_INSTALL = (
    "Install the optional tokenizer with GIT_LFS_SKIP_SMUDGE=1 git clone "
    "https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer && pip install ./Yue2-WannabeTokenizer "
    "or supply .npy files in the manifest music_tokens_path column."
)


def _token_ids(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    try:
        ids = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError("Invalid music tokens") from exc
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu":
        raise ConfigError("Music tokens must be a non-empty 1D integer array")
    if ids.min() < 0 or ids.max() >= ACEMUSIC_FLASH_MUSIC_TOKEN_VOCAB_SIZE:
        raise ConfigError("Music token IDs must be in [0, 32767]")
    return np.ascontiguousarray(ids, dtype=np.int32)


def load_music_tokens_npy(path: Path) -> np.ndarray:
    try:
        ids = np.load(path, allow_pickle=False)
    except (OSError, EOFError, ValueError, TypeError) as exc:
        raise ConfigError(f"Cannot read music tokens from {path}") from exc
    if not isinstance(ids, np.ndarray):
        ids.close()
        raise ConfigError(f"Expected a single .npy array in {path}")
    return _token_ids(ids)


def format_music_tokens_text(token_ids: Sequence[int] | np.ndarray) -> str:
    return "".join(f"<|{int(i):05d}|>" for i in _token_ids(token_ids))


def download_acemusic_flash_audio_tokenizer(
    destination_dir: Path, *, allow_non_commercial_download: bool = False
) -> Path:
    if allow_non_commercial_download is not True:
        raise ConfigError(
            f"{ACEMUSIC_FLASH_AUDIO_TOKENIZER_NOTICE} Set "
            "acemusic_flash.allow_non_commercial_tokenizer_download: true to opt in "
            "or provide .npy files via music_tokens_path."
        )
    return download_acemusic_flash_file(
        ACEMUSIC_FLASH_AUDIO_TOKENIZER_REPO, ACEMUSIC_FLASH_AUDIO_TOKENIZER_FILENAME, destination_dir,
    )


class AceMusicFlashAudioTokenizer:
    """Load an explicitly supplied community checkpoint using the external runtime."""

    def __init__(self, checkpoint_path: Path, *, device: str = "cpu"):
        try:
            from wannabe_tokenizer import WannabeTokenizer
        except ImportError as exc:
            raise MissingDependencyError(_INSTALL) from exc
        logging.getLogger(__name__).warning(ACEMUSIC_FLASH_AUDIO_TOKENIZER_NOTICE)
        self._tokenizer = WannabeTokenizer(str(checkpoint_path), device=device)

    def tokenize_waveform(self, wave: Any) -> np.ndarray:
        return _token_ids(self._tokenizer.tokenize(wave))

    def tokenize_file(
        self, audio_path: Path, *, max_seconds: float | None = None, return_truncated: bool = False
    ) -> np.ndarray | tuple[np.ndarray, bool]:
        try:
            from wannabe_tokenizer.audio import SAMPLE_RATE, load_audio
        except ImportError as exc:
            raise MissingDependencyError(_INSTALL) from exc
        wave = load_audio(str(audio_path))
        if wave.ndim == 1:
            wave = wave[None, :]
        truncated = False
        if max_seconds is not None:
            if not math.isfinite(max_seconds) or max_seconds <= 0:
                raise ConfigError("max_seconds must be finite and positive")
            sample_limit = int(max_seconds * SAMPLE_RATE)
            if wave.shape[1] > sample_limit:
                truncated = True
                wave = wave[:, :sample_limit]
        ids = self.tokenize_waveform(wave)
        return (ids, truncated) if return_truncated else ids


def resolve_row_music_tokens(
    *,
    music_tokens_path: Path | None,
    audio_path: Path | None,
    tokenizer: Any | None = None,
    max_seconds: float | None = None,
    required: bool = True,
    return_truncated: bool = False,
) -> np.ndarray | tuple[np.ndarray | None, bool] | None:
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ConfigError("max_seconds must be finite and positive")
    truncated = False
    if music_tokens_path is not None:
        ids = load_music_tokens_npy(music_tokens_path)
    elif tokenizer is not None and audio_path is not None:
        tokenize_file = tokenizer.tokenize_file
        supports_flag = "return_truncated" in inspect.signature(tokenize_file).parameters
        if supports_flag:
            raw_ids, truncated = tokenize_file(audio_path, max_seconds=max_seconds, return_truncated=True)
            ids = _token_ids(raw_ids)
            truncated = bool(truncated)
        else:
            ids = _token_ids(tokenize_file(audio_path, max_seconds=max_seconds))
    elif required:
        raise ConfigError("Supply music_tokens_path (.npy) or audio_path with a configured audio tokenizer")
    else:
        return (None, False) if return_truncated else None
    if max_seconds is not None:
        limit = int(round(max_seconds * 25))
        if not limit:
            raise ConfigError("max_seconds must allow at least one 25 Hz music token")
        if len(ids) > limit:
            truncated = True
            ids = ids[:limit]
    return (ids, truncated) if return_truncated else ids
