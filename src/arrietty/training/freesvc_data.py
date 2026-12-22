"""Clips for FreeSVC.

Per file, once, upstream's preparation: `scripts/downsample.py` (librosa at 24 kHz, trimmed at 20 dB, scaled to 0.98
only when the peak exceeds 1, written as int16), then `data_utils.FeatureAudioSpeakerLoader`: the waveform divided by
32768, its linear spectrogram, the pitch track (harvest in place of RMVPE) stretched to `int(len / hop)` frames and
clipped to [0, 800] Hz as it is when read back from `pitch_features_dir`, and the language id. Content and the speaker
embedding are computed by the model from the waveform at every step, as the release's configuration does.

Batches restate `FeatureAudioSpeakerCollate`: sorted by length, zero-padded, one random window of
`min(shortest, max_frames + 1)` frames per item, its last frame (and hop of samples) dropped. Items are drawn by
upstream's weighted sampler (half per-speaker, half per-language inverse frequency, L2-normalised, with replacement).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.freesvc import F0_CLIP, HOP_LENGTH, LANGUAGES, MIN_FRAMES, SAMPLE_RATE

DEFAULT_SPEAKER = "voice"
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg")
MAX_WAV_VALUE = 32768.0
TRIM_DB = 20


def read_clips(config: Any) -> list[tuple[Path, str, str]]:
    section = config.freesvc
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"FreeSVC manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"FreeSVC row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        language = (row.get(section.language_column) or "").strip().lower() or section.language
        if language not in LANGUAGES:
            raise ConfigError(f"FreeSVC row {index}: language {language!r} is not one of {', '.join(LANGUAGES)}")
        clips.append((path, (row.get(section.speaker_column) or "").strip() or DEFAULT_SPEAKER, language))
    return clips


def reference_files(path: Path, limit: int) -> list[Path]:
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        raise ConfigError(f"No reference audio under {path}")
    return files[:limit]


def downsampled_int16(path: Path) -> Any:
    """`scripts/downsample.py`'s `process` without the file round trip: int16 samples at 24 kHz."""
    import librosa
    import numpy as np

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE)
    audio, _ = librosa.effects.trim(audio, top_db=TRIM_DB)
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak == 0.0:
        raise ConfigError(f"FreeSVC clip is silent: {path}")
    if peak > 1.0:
        audio = 0.98 * audio / peak
    return (audio * np.iinfo(np.int16).max).astype(np.int16)


def pitch_frames(track: Any, samples: int, hop: int = HOP_LENGTH) -> Any:
    """`_load_pitch`'s tail: clipped to [0, 800] Hz, nearest-interpolated to `int(samples / hop)` frames, shape (1, frames)."""
    import numpy as np
    import torch

    track = np.clip(np.asarray(track, dtype=np.float64), 0, F0_CLIP)
    return torch.nn.functional.interpolate(torch.tensor(track).unsqueeze(0).unsqueeze(0), size=int(samples / hop)).squeeze().unsqueeze(0).float()


def prepare_clip(runtime: Any, path: Path, speaker: str, language: str, index: int, f0: Any) -> dict[str, Any] | None:
    """One manifest row through upstream's preparation. None for a clip too short to hold a decoder slice."""
    import torch

    from arrietty.training.freesvc_runtime import spectrogram

    samples = downsampled_int16(path)
    wav = (torch.FloatTensor(samples.astype("float32")) / MAX_WAV_VALUE).unsqueeze(0)
    spec = spectrogram(runtime, wav)
    if spec.size(1) < MIN_FRAMES + 1:
        return None
    pitch = pitch_frames(f0(samples.astype("float64")), wav.shape[1])
    return {"name": f"{index:05d}_{path.stem}", "speaker": speaker, "language": language, "lang_id": runtime.lang2id[language],
            "spec": spec, "wav": wav, "pitch": pitch, "frames": spec.size(1), "seconds": wav.shape[1] / SAMPLE_RATE}


def sampling_weights(clips: list[dict[str, Any]], speaker_weight: float = 0.5, language_weight: float = 0.5) -> Any:
    """`Trainer.get_dataset_samples_weight` for speakers and for languages, mixed 0.5 / 0.5 as config.yaml sets them."""
    import numpy as np
    import torch

    def weights(names: list[str]) -> Any:
        names_array = np.array(names)
        unique = np.unique(names_array).tolist()
        counts = np.array([len(np.where(names_array == name)[0]) for name in unique])
        per_item = np.array([1.0 / counts[unique.index(name)] for name in names])
        return torch.from_numpy(per_item / np.linalg.norm(per_item)).float()

    return weights([c["speaker"] for c in clips]) * speaker_weight + weights([c["language"] for c in clips]) * language_weight


def collate(upstream: Any, items: list[dict[str, Any]], max_frames: int, device: Any) -> dict[str, Any]:
    """`FeatureAudioSpeakerCollate.__call__` for content computed on the fly (`c` is None), with language ids."""
    import torch

    order = torch.sort(torch.LongTensor([item["spec"].size(1) for item in items]), dim=0, descending=True)[1]
    count = len(items)
    max_spec = max(item["spec"].size(1) for item in items)
    max_wav = max(item["wav"].size(1) for item in items)
    spec_lengths = torch.LongTensor(count)
    spec_padded = torch.zeros(count, items[0]["spec"].size(0), max_spec)
    wav_padded = torch.zeros(count, 1, max_wav)
    pitch_padded = torch.zeros(count, items[0]["pitch"].size(0), max_spec)
    lang_ids = torch.LongTensor(count)
    for i, index in enumerate(order.tolist()):
        item = items[index]
        spec_padded[i, :, : item["spec"].size(1)] = item["spec"]
        spec_lengths[i] = item["spec"].size(1)
        wav_padded[i, :, : item["wav"].size(1)] = item["wav"]
        pitch_padded[i, :, : item["pitch"].size(1)] = item["pitch"]
        lang_ids[i] = item["lang_id"]
    spec_seglen = spec_lengths[-1] if spec_lengths[-1] < max_frames + 1 else max_frames + 1
    spec_padded, ids_slice = upstream.commons.rand_spec_segments(spec_padded, spec_lengths, spec_seglen)
    wav_padded = upstream.commons.slice_segments(wav_padded, ids_slice * HOP_LENGTH, spec_seglen * HOP_LENGTH)
    pitch_padded = upstream.commons.slice_segments(pitch_padded, ids_slice, spec_seglen)[:, :, :-1]
    spec_padded = spec_padded[:, :, :-1]
    wav_padded = wav_padded[:, :, :-HOP_LENGTH]
    to = lambda tensor: tensor.to(device)  # noqa: E731
    return {"spec": to(spec_padded), "y": to(wav_padded), "pitch": to(pitch_padded), "lang_id": to(lang_ids)}


def fixed_crops(clips: list[dict[str, Any]], count: int, frames: int) -> list[dict[str, Any]]:
    """Deterministic `frames + 1`-frame windows spread over clips for fixed-loss evaluation."""
    crops = []
    for i in range(count):
        clip = clips[i % len(clips)]
        room = clip["frames"] - (frames + 1)
        start = 0 if room <= 0 else (room * (i // len(clips) + 1)) // (count // len(clips) + 2)
        end = start + frames + 1
        crops.append({**clip, "spec": clip["spec"][:, start:end], "wav": clip["wav"][:, start * HOP_LENGTH:end * HOP_LENGTH],
                      "pitch": clip["pitch"][:, start:end]})
    return crops
