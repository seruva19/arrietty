from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig

OPENMUSIC_MODEL_DURATION = 10.24


def _audio_path(row: dict[str, str], manifest: Path) -> Path:
    raw = str(row.get("audio_path") or row.get("path") or row.get("file") or "").strip()
    if not raw:
        raise ConfigError("OpenMusic manifest row is missing audio_path")
    path = Path(raw)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def read_openmusic_rows(config: RunConfig) -> list[dict[str, Any]]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("OpenMusic requires an existing dataset.manifest_csv")
    rows: list[dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), 1):
            caption = str(row.get(config.openmusic.caption_column) or "").strip()
            if not caption:
                raise ConfigError(f"OpenMusic manifest row {index} has no caption")
            audio = _audio_path(row, manifest)
            if not audio.is_file():
                raise ConfigError(f"OpenMusic audio does not exist: {audio}")
            raw_mos = str(row.get(config.openmusic.mos_column) or config.openmusic.default_mos)
            mos = max(1, min(5, int(round(float(raw_mos)))))
            rows.append({"audio": audio, "caption": caption, "mos": mos})
    if not rows:
        raise ConfigError("OpenMusic manifest is empty")
    return rows


class OpenMusicDataset:
    def __init__(self, config: RunConfig) -> None:
        self.rows = read_openmusic_rows(config)
        # QA-MDT has a learned 1024-token positional embedding for 10.24 s
        # mel inputs. Requested inference duration is applied after decoding.
        self.duration = OPENMUSIC_MODEL_DURATION
        self.cache = config.trainer.precompute_cache_dir / "openmusic"
        self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.rows)

    def _cache_path(self, row: dict[str, Any]) -> Path:
        audio: Path = row["audio"]
        digest = hashlib.sha256()
        with audio.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        # The feature cache is derived from file contents, not mutable filesystem
        # timestamps. Bump the format when the extraction contract changes.
        token = f"openmusic-features-v2:{audio.resolve()}:{digest.hexdigest()}:{audio.stat().st_size}:{self.duration}"
        return self.cache / f"{hashlib.sha256(token.encode()).hexdigest()[:20]}.pt"

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        row = self.rows[index]
        cached = self._cache_path(row)
        if cached.is_file():
            features = torch.load(cached, map_location="cpu", weights_only=True)
        else:
            features = extract_openmusic_features(row["audio"], duration=self.duration)
            torch.save(features, cached)
        return {
            "fname": row["audio"].stem,
            "text": row["caption"],
            "label_vector": torch.empty(0),
            "waveform": features["waveform"],
            "stft": features["stft"],
            "log_mel_spec": features["fbank"],
            "mos": torch.tensor(row["mos"] - 1, dtype=torch.long),
        }


def extract_openmusic_features(path: Path, *, duration: float) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    import torch

    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = waveform.mean(axis=1)
    if sample_rate != 16000:
        source = torch.from_numpy(np.asarray(mono, dtype=np.float32))[None, None]
        length = int(round(source.shape[-1] * 16000 / sample_rate))
        mono = torch.nn.functional.interpolate(source, size=length, mode="linear", align_corners=False)[0, 0].numpy()
    target = int(round(duration * 16000))
    mono = mono[:target]
    if mono.size < target:
        mono = np.pad(mono, (0, target - mono.size))
    mono = mono - mono.mean()
    peak = float(np.max(np.abs(mono)))
    if peak > 0:
        mono = mono / peak * 0.5
    audio = torch.from_numpy(np.asarray(mono, dtype=np.float32))
    padded = torch.nn.functional.pad(audio[None, None], (432, 432), mode="reflect")[0, 0]
    window = torch.hann_window(1024)
    spectrum = torch.stft(padded, 1024, hop_length=160, win_length=1024, window=window, center=False, return_complex=True).abs()
    mel_basis = torch.from_numpy(_mel_filter_bank(sample_rate=16000, n_fft=1024, n_mels=64)).float()
    mel = torch.log(torch.clamp(mel_basis @ spectrum, min=1e-5)).transpose(0, 1)
    stft = spectrum.transpose(0, 1)
    frames = int(duration * 16000 / 160)
    mel = _fit_frames(mel, frames)
    stft = _fit_frames(stft, frames)
    return {"waveform": audio.unsqueeze(0), "fbank": mel, "stft": stft}


def _mel_filter_bank(*, sample_rate: int, n_fft: int, n_mels: int) -> Any:
    import numpy as np

    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mel_points) / sample_rate).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for index in range(n_mels):
        left, center, right = bins[index:index + 3]
        if center > left:
            bank[index, left:center] = np.arange(left, center) / (center - left)
        if right > center:
            bank[index, center:right] = (right - np.arange(center, right)) / (right - center)
    return bank


def _fit_frames(value: Any, frames: int) -> Any:
    import torch

    if value.shape[0] >= frames:
        return value[:frames]
    return torch.nn.functional.pad(value, (0, 0, 0, frames - value.shape[0]))


def openmusic_prompt_batch(prompt: str, *, mos: int = 5, duration: float = 10.24) -> dict[str, Any]:
    import torch

    frames = int(duration * 100)
    return {
        "fname": ["openmusic"], "text": [prompt], "label_vector": torch.empty((1, 0)),
        "waveform": torch.zeros((1, 1, int(duration * 16000))),
        "stft": torch.zeros((1, frames, 513)), "log_mel_spec": torch.zeros((1, frames, 64)),
        "mos": torch.tensor([max(1, min(5, mos)) - 1], dtype=torch.long),
    }
