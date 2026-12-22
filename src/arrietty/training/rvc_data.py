"""Clips for RVC.

Per manifest row, once, upstream's `train/preprocess.py`: the file at 40 kHz, a 5th-order 48 Hz Butterworth high-pass
(`lfilter`), `Slicer` (-42 dB, 1.5 s minimum, 400 ms minimum silence, 15 ms hop, 500 ms kept), pieces of 3.7 s with
0.3 s overlap, each normalised as `x / peak * 0.675 + 0.25 * x` and written as float32 at 40 kHz and (resampled) 16 kHz
under the run directory. Upstream's loop at the pinned commit writes the short remainder only after the last silence
slice (`norm_write` sits outside the `for`), dropping every other slice's remainder; here each slice's remainder is kept.

Then `extract_f0.py` (pitch from the 16 kHz piece, unvoiced frames interpolated, coarse bins) and
`extract_hubert_feature.py` (ContentVec on the 16 kHz piece). Each item is `TextAudioLoaderMultiNSFsid`'s: features
repeated twice onto 10 ms and capped at 900 frames, the linear spectrogram of the float wav, every stream cut to the
shortest. `webui.py` adds two silent entries per speaker (`mute.zip`: 3 s of zeros, their ContentVec features, coarse
pitch 1, pitch 0); they are generated here with the same extractor. Batches are `DistributedBucketSampler`'s on one
replica (boundaries 100..900 over `file size // (3 * hop)`), collated by `TextAudioCollateMultiNSFsid`.
"""

from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.rvc import BUCKETS, CONTENT_SAMPLE_RATE, HOP_LENGTH, N_SPEAKERS, SAMPLE_RATE, SLICE_OVERLAP

DEFAULT_SPEAKER = "voice"
MAX_FRAMES = 900
MUTE_SECONDS = 3


def read_clips(config: Any) -> list[tuple[Path, str]]:
    section = config.rvc
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"RVC manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"RVC row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        clips.append((path, (row.get(section.speaker_column) or "").strip() or DEFAULT_SPEAKER))
    return clips


def speaker_index(clips: list[tuple[Path, str]]) -> dict[str, int]:
    names = sorted({speaker for _, speaker in clips})
    if len(names) > N_SPEAKERS:
        raise ConfigError(f"RVC's speaker embedding has {N_SPEAKERS} rows; the manifest names {len(names)} speakers")
    return {speaker: index for index, speaker in enumerate(names)}


def piece_bounds(length: int, rate: int, seconds: float, overlap: float = SLICE_OVERLAP) -> list[tuple[int, int]]:
    """`PreProcess.pipeline`'s pieces of one slice: full pieces while more than `seconds + overlap` remains, then the rest."""
    bounds, i = [], 0
    while True:
        start = int(rate * (seconds - overlap) * i)
        i += 1
        if length - start > (seconds + overlap) * rate:
            bounds.append((start, start + int(seconds * rate)))
        else:
            bounds.append((start, length))
            return bounds


def normalise_piece(piece: Any) -> Any | None:
    """`norm_write`: None for a silent, non-finite or over-2.5 peak; else `x / peak * 0.9 * 0.75 + 0.25 * x`."""
    import numpy as np

    peak = float(np.abs(piece).max()) if len(piece) else 0.0
    if not np.isfinite(peak) or peak <= 0 or peak > 2.5:
        return None
    return (piece / peak * (0.9 * 0.75) + 0.25 * piece).astype(np.float32)


def slice_file(upstream: Any, path: Path, seconds: float) -> list[Any]:
    import librosa
    from scipy import signal

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    b, a = signal.butter(N=5, Wn=48, btype="high", fs=SAMPLE_RATE)
    audio = signal.lfilter(b, a, audio)
    slicer = upstream.Slicer(sr=SAMPLE_RATE, threshold=-42, min_length=1500, min_interval=400, hop_size=15, max_sil_kept=500)
    pieces = []
    for chunk in slicer.slice(audio):
        for start, end in piece_bounds(len(chunk), SAMPLE_RATE, seconds):
            piece = normalise_piece(chunk[start:end])
            if piece is not None:
                pieces.append(piece)
    return pieces


def bucket_length(path: Path) -> int:
    """`TextAudioLoaderMultiNSFsid._filter`: the file size over three hops (a float32 wav, so about 1.33 x its frames)."""
    return os.path.getsize(path) // (3 * HOP_LENGTH)


def build_item(runtime: Any, wav40: Any, wav16: Any, speaker_id: int, *, silent: bool = False) -> dict[str, Any] | None:
    """One `get_audio_text_pair`: None when the pitch track has no voiced frame (`extract_f0.py` skips such pieces)."""
    import numpy as np
    import torch

    from arrietty.training.rvc_runtime import coarse_f0

    if silent:
        pitchf = np.zeros(len(wav16) // 160, dtype=np.float64)
    else:
        pitchf = runtime.pitch.track(wav16)
        if pitchf is None:
            return None
    features = runtime.contentvec(wav16)
    phone = np.repeat(features, 2, axis=0)[:MAX_FRAMES]
    pitch = coarse_f0(pitchf)[:MAX_FRAMES]
    pitchf = pitchf[:MAX_FRAMES]
    wav = torch.from_numpy(np.asarray(wav40, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        spec = runtime.upstream.spectrogram_torch(wav, runtime.hp["data"]["filter_length"], SAMPLE_RATE, HOP_LENGTH,
                                                  runtime.hp["data"]["win_length"], center=False).squeeze(0)
    length = min(phone.shape[0], spec.shape[-1])
    return {"phone": torch.FloatTensor(phone[:length]), "pitch": torch.LongTensor(pitch[:length]), "pitchf": torch.FloatTensor(pitchf[:length]),
            "spec": spec[:, :length], "wav": wav[:, : length * HOP_LENGTH], "sid": speaker_id, "features": None if silent else features,
            "frames": length}


def prepare_items(runtime: Any, clips: list[tuple[Path, str]], speakers: dict[str, int], cache: Path, seconds: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every piece of every clip, then two silent entries per speaker; items whose bucket length is out of range are dropped."""
    import librosa
    import numpy as np
    from scipy.io import wavfile

    gt, low = cache / "0_gt_wavs", cache / "1_16k_wavs"
    gt.mkdir(parents=True, exist_ok=True)
    low.mkdir(parents=True, exist_ok=True)
    items, stats = [], {"pieces": 0, "unvoiced": 0, "out_of_bucket": 0, "seconds": 0.0}
    for index, (path, speaker) in enumerate(clips):
        for number, piece in enumerate(slice_file(runtime.upstream, path, seconds)):
            name = f"{index:05d}_{number}"
            wavfile.write(str(gt / f"{name}.wav"), SAMPLE_RATE, piece)
            piece16 = librosa.resample(piece, orig_sr=SAMPLE_RATE, target_sr=CONTENT_SAMPLE_RATE).astype(np.float32)
            wavfile.write(str(low / f"{name}.wav"), CONTENT_SAMPLE_RATE, piece16)
            stats["pieces"] += 1
            if not BUCKETS[0] < bucket_length(gt / f"{name}.wav") <= BUCKETS[-1]:
                stats["out_of_bucket"] += 1
                continue
            item = build_item(runtime, piece, piece16, speakers[speaker])
            if item is None:
                stats["unvoiced"] += 1
                continue
            item.update(name=name, speaker=speaker, bucket=bucket_length(gt / f"{name}.wav"))
            stats["seconds"] += len(piece) / SAMPLE_RATE
            items.append(item)
    mute40 = np.zeros(MUTE_SECONDS * SAMPLE_RATE, dtype=np.float32)
    wavfile.write(str(gt / "mute.wav"), SAMPLE_RATE, mute40)
    mute = build_item(runtime, mute40, np.zeros(MUTE_SECONDS * CONTENT_SAMPLE_RATE, dtype=np.float32), 0, silent=True)
    for speaker, speaker_id in speakers.items():
        for _ in range(2):
            items.append(dict(mute, sid=speaker_id, name="mute", speaker=speaker, bucket=bucket_length(gt / "mute.wav")))
    return items, stats


def collate(items: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    """`TextAudioCollateMultiNSFsid`: sorted by spectrogram length, zero-padded, lengths kept."""
    import torch

    order = torch.sort(torch.LongTensor([item["spec"].size(1) for item in items]), dim=0, descending=True)[1]
    count = len(items)
    max_spec = max(item["spec"].size(1) for item in items)
    max_wav = max(item["wav"].size(1) for item in items)
    max_phone = max(item["phone"].size(0) for item in items)
    spec = torch.zeros(count, items[0]["spec"].size(0), max_spec)
    wav = torch.zeros(count, 1, max_wav)
    phone = torch.zeros(count, max_phone, items[0]["phone"].shape[1])
    pitch = torch.zeros(count, max_phone, dtype=torch.long)
    pitchf = torch.zeros(count, max_phone)
    spec_l, wav_l, phone_l, sid = (torch.LongTensor(count) for _ in range(4))
    for i, index in enumerate(order.tolist()):
        item = items[index]
        spec[i, :, : item["spec"].size(1)] = item["spec"]
        spec_l[i] = item["spec"].size(1)
        wav[i, :, : item["wav"].size(1)] = item["wav"]
        wav_l[i] = item["wav"].size(1)
        phone[i, : item["phone"].size(0)] = item["phone"]
        phone_l[i] = item["phone"].size(0)
        pitch[i, : item["pitch"].size(0)] = item["pitch"]
        pitchf[i, : item["pitchf"].size(0)] = item["pitchf"]
        sid[i] = item["sid"]
    to = lambda tensor: tensor.to(device)  # noqa: E731
    return {"phone": to(phone), "phone_l": to(phone_l), "pitch": to(pitch), "pitchf": to(pitchf), "spec": to(spec), "spec_l": to(spec_l),
            "wav": to(wav), "wav_l": wav_l, "sid": to(sid)}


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
    """`DistributedBucketSampler` with one replica: its buckets (empty ones removed), padding by repetition, epoch-seeded shuffles."""
    import torch

    bounds = list(boundaries)
    buckets: list[list[int]] = [[] for _ in range(len(bounds) - 1)]
    for index, length in enumerate(lengths):
        bucket = _bisect(bounds, length)
        if bucket != -1:
            buckets[bucket].append(index)
    for i in range(len(buckets) - 1, -1, -1):
        if not buckets[i]:
            buckets.pop(i)
            bounds.pop(i + 1)
    per_bucket = [len(bucket) + (batch_size - len(bucket) % batch_size) % batch_size for bucket in buckets]
    generator = torch.Generator()
    generator.manual_seed(epoch)
    indices = [torch.randperm(len(bucket), generator=generator).tolist() for bucket in buckets]
    batches = []
    for bucket, ids, total in zip(buckets, indices, per_bucket):
        rem = total - len(bucket)
        ids = ids + ids * (rem // len(bucket)) + ids[: rem % len(bucket)]
        batches += [[bucket[idx] for idx in ids[j * batch_size:(j + 1) * batch_size]] for j in range(len(ids) // batch_size)]
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[i] for i in order]


def fixed_crops(items: list[dict[str, Any]], count: int = 8, seed: int = 0) -> list[dict[str, Any]]:
    """Choose up to `count` voiced items deterministically and crop to a common length."""
    voiced = [item for item in items if item.get("features") is not None]
    chosen = random.Random(seed).sample(voiced, min(count, len(voiced)))
    frames = min(item["frames"] for item in chosen)
    return [{**item, "phone": item["phone"][:frames], "pitch": item["pitch"][:frames], "pitchf": item["pitchf"][:frames],
             "spec": item["spec"][:, :frames], "wav": item["wav"][:, : frames * HOP_LENGTH], "frames": frames} for item in chosen]
