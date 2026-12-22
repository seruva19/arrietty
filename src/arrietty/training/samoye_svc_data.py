"""Clips for SaMoye-SVC.

Per file, once, upstream's `svc_preprocessing.py` chain: `preprocess_a.py` writes a 16 kHz and a 32 kHz copy peak-normalised
to 0.6 as int16; CREPE pitch, Whisper and HuBERT features are read from the 16 kHz copy; the linear spectrogram and the
speaker mel from the 32 kHz copy (upstream passes that path to the speaker encoder). The copies are written under the run
directory so every extractor reads exactly the file upstream's would.

Each training example is `vits/data_utils.py`'s `TextAudioSpeakerSet` item: features trimmed to their shortest stream
(Whisper and HuBERT repeated twice onto the 10 ms grid, two frames kept back from each), then a random window of
`min(len(pitch) - 1, max_frames)` frames. Batches are `DistributedBucketSampler` batches on one replica (boundaries 150,
300, 450: a clip of 150 frames or fewer never trains) collated by `TextAudioSpeakerCollate`.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.samoye_svc import BUCKETS, CONTENT_SAMPLE_RATE, HOP_LENGTH, MIN_FRAMES, SAMPLE_RATE, WHISPER_SECONDS

DEFAULT_SPEAKER = "voice"
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg")
MAX_WAV_VALUE = 32768.0


def read_clips(config: Any) -> list[tuple[Path, str]]:
    section = config.samoye_svc
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"SaMoye-SVC manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"SaMoye-SVC row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        clips.append((path, (row.get(section.speaker_column) or "").strip() or DEFAULT_SPEAKER))
    return clips


def speaker_index(clips: list[tuple[Path, str]]) -> dict[str, int]:
    return {speaker: index for index, speaker in enumerate(sorted({speaker for _, speaker in clips}))}


def reference_files(path: Path, limit: int) -> list[Path]:
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        raise ConfigError(f"No reference audio under {path}")
    return files[:limit]


def normalised_int16(audio: Any) -> Any:
    """`preprocess_a.py`'s `resample_wave` after loading: peak 0.6, then rescaled to int16 with a peak of 0.6 of full scale."""
    import numpy as np

    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak == 0.0:
        raise ConfigError("SaMoye-SVC clip is silent")
    wav = audio / peak * 0.6
    wav = wav / max(0.01, np.max(np.abs(wav))) * 32767 * 0.6
    return wav.astype(np.int16)


def write_copies(path: Path, cache: Path, name: str) -> tuple[Path, Path]:
    import librosa
    from scipy.io import wavfile

    out = []
    for rate in (CONTENT_SAMPLE_RATE, SAMPLE_RATE):
        target = cache / f"waves-{rate // 1000}k" / f"{name}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        audio, _ = librosa.load(str(path), sr=rate)
        wavfile.write(str(target), rate, normalised_int16(audio[: WHISPER_SECONDS * rate]))
        out.append(target)
    return out[0], out[1]


def align(pit: Any, vec: Any, ppg: Any, spec: Any, wav: Any, hop: int = HOP_LENGTH) -> dict[str, Any]:
    """`my_getitem` before the window: Whisper and HuBERT repeated twice, every stream cut to the shortest (minus 2)."""
    import numpy as np
    import torch

    vec = torch.FloatTensor(np.repeat(vec, 2, 0))
    ppg = torch.FloatTensor(np.repeat(ppg, 2, 0))
    pit = torch.FloatTensor(pit)
    length = min(pit.size(0), vec.size(0) - 2, ppg.size(0) - 2)
    return {"pit": pit[:length], "vec": vec[:length], "ppg": ppg[:length], "spec": spec[:, :length], "wav": wav[:, : length * hop],
            "frames": length}


def prepare_clip(runtime: Any, path: Path, speaker: str, cache: Path, index: int, max_frames: int) -> dict[str, Any] | None:
    """One manifest row through upstream's preprocessing. None when `TextAudioSpeakerSet._filter` would drop it."""
    import librosa

    upstream = runtime.upstream
    name = f"{index:05d}_{path.stem}"
    path16, path32 = write_copies(path, cache, name)
    audio16, _ = librosa.load(str(path16), sr=CONTENT_SAMPLE_RATE)
    pit = runtime.pitch.train_track(audio16)
    usable = int(pit.shape[0] - 1)
    if usable < MIN_FRAMES:
        return None
    ppg = runtime.whisper.train_features(audio16)
    vec = runtime.hubert.train_features(audio16)
    audio, rate = upstream.load_wav_to_torch(str(path32))
    if rate != SAMPLE_RATE:
        raise ConfigError(f"SaMoye-SVC copy {path32} is {rate} Hz")
    wav = (audio / MAX_WAV_VALUE).unsqueeze(0)
    spec = upstream.spectrogram_torch(wav, runtime.hp.data.filter_length, SAMPLE_RATE, HOP_LENGTH, runtime.hp.data.win_length, center=False).squeeze(0)
    return {"name": name, "speaker": speaker, "use": min(usable, max_frames), "seconds": wav.shape[1] / SAMPLE_RATE,
            "mel": runtime.speaker_mel(path32), **align(pit, vec, ppg, spec, wav)}


def sample_item(clip: dict[str, Any], rng: random.Random, hop: int = HOP_LENGTH) -> dict[str, Any]:
    """`my_getitem`'s window: `use` frames at a random start when the clip is longer, else the whole clip."""
    use, length = clip["use"], clip["frames"]
    if length > use:
        start = rng.randint(0, length - use - 1)
        frames, samples = slice(start, start + use), slice(start * hop, (start + use) * hop)
    else:
        frames, samples = slice(0, length), slice(0, length * hop)
    return {"spec": clip["spec"][:, frames], "wav": clip["wav"][:, samples], "ppg": clip["ppg"][frames], "vec": clip["vec"][frames],
            "pit": clip["pit"][frames], "mel": clip["mel"], "speaker": clip["speaker"]}


def collate(items: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    """`TextAudioSpeakerCollate`: sorted by spectrogram length, zero-padded, lengths kept (the ppg lengths as floats)."""
    import torch

    order = torch.sort(torch.LongTensor([item["spec"].size(1) for item in items]), dim=0, descending=True)[1]
    count = len(items)
    max_spec = max(item["spec"].size(1) for item in items)
    max_wav = max(item["wav"].size(1) for item in items)
    max_ppg = max(item["ppg"].size(0) for item in items)
    spec = torch.zeros(count, items[0]["spec"].size(0), max_spec)
    wav = torch.zeros(count, 1, max_wav)
    ppg = torch.zeros(count, max_ppg, items[0]["ppg"].size(1))
    vec = torch.zeros(count, max_ppg, items[0]["vec"].size(1))
    pit = torch.zeros(count, max_ppg)
    spec_l, wav_l, ppg_l = torch.LongTensor(count), torch.LongTensor(count), torch.FloatTensor(count)
    mels, speakers = [], []
    for i, index in enumerate(order.tolist()):
        item = items[index]
        spec[i, :, : item["spec"].size(1)] = item["spec"]
        spec_l[i] = item["spec"].size(1)
        wav[i, :, : item["wav"].size(1)] = item["wav"]
        wav_l[i] = item["wav"].size(1)
        ppg[i, : item["ppg"].size(0)] = item["ppg"]
        ppg_l[i] = item["ppg"].size(0)
        vec[i, : item["vec"].size(0)] = item["vec"]
        pit[i, : item["pit"].size(0)] = item["pit"]
        mels.append(item["mel"])
        speakers.append(item["speaker"])
    to = lambda tensor: tensor.to(device)  # noqa: E731
    return {"ppg": to(ppg), "ppg_l": to(ppg_l), "vec": to(vec), "pit": to(pit), "mels": mels, "spec": to(spec), "spec_l": to(spec_l),
            "audio": to(wav), "audio_l": to(wav_l), "speakers": speakers}


def _bisect(boundaries: list[int], x: int, lo: int = 0, hi: int | None = None) -> int:
    if hi is None:
        hi = len(boundaries) - 1
    if hi > lo:
        mid = (hi + lo) // 2
        if boundaries[mid] < x <= boundaries[mid + 1]:
            return mid
        if x <= boundaries[mid]:
            return _bisect(boundaries, x, lo, mid)
        return _bisect(boundaries, x, mid + 1, hi)
    return -1


def bucket_batches(lengths: list[int], batch_size: int, epoch: int, boundaries: tuple[int, ...] = BUCKETS) -> list[list[int]]:
    """`DistributedBucketSampler` with one replica: its buckets, its padding by repetition and its epoch-seeded shuffles."""
    import torch

    bounds = list(boundaries)
    buckets: list[list[int]] = [[] for _ in range(len(bounds) - 1)]
    for index, length in enumerate(lengths):
        bucket = _bisect(bounds, length)
        if bucket != -1:
            buckets[bucket].append(index)
    for i in range(len(buckets) - 1, 0, -1):
        if not buckets[i]:
            buckets.pop(i)
            bounds.pop(i + 1)
    per_bucket = [len(bucket) + (batch_size - len(bucket) % batch_size) % batch_size for bucket in buckets]

    generator = torch.Generator()
    generator.manual_seed(epoch)
    indices = [torch.randperm(len(bucket), generator=generator).tolist() for bucket in buckets]
    batches = []
    for bucket, ids, total in zip(buckets, indices, per_bucket):
        if not bucket:
            continue
        rem = total - len(bucket)
        ids = ids + ids * (rem // len(bucket)) + ids[: rem % len(bucket)]
        batches += [[bucket[idx] for idx in ids[j * batch_size:(j + 1) * batch_size]] for j in range(len(ids) // batch_size)]
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[i] for i in order]
