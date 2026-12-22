"""Clips for Fish Diffusion.

Per file, once, upstream's `tools/preprocessing/extract_features.py` `process`: the audio at 44.1 kHz mono through
`librosa.effects.time_stretch(rate=1.0)` (a phase-vocoder pass upstream applies unconditionally), its log10 mel from the
vocoder's transform, ContentVec units stretched to the mel's frames (nearest), and the harvest pitch padded to the same
frames with unvoiced frames interpolated. Then `safe_process`'s augmentation: with `RandomPitchShifting` at probability
p, a second item is written when the first draw passes (always for upstream's 1.5), with one key shift drawn from
U(-range, range): its mel from the pitch-adjusted transform, its pitch multiplied by 2^(key/12), its units unchanged.

Batches restate `NaiveSVCDataset`'s pipeline: mel (T, 128), units (T, 256) and pitch (T) zero-padded to the longest item,
their lengths kept for the mask, the key shift as (B, 1) and the speaker id as (B,).
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.fish_diffusion import CONTENT_MIN_SAMPLES, CONTENT_SAMPLE_RATE, HOP_LENGTH, SAMPLE_RATE

DEFAULT_SPEAKER = "voice"


def read_clips(config: Any) -> list[tuple[Path, str]]:
    section = config.fish_diffusion
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"Fish Diffusion manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"Fish Diffusion row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        clips.append((path, (row.get(section.speaker_column) or "").strip() or DEFAULT_SPEAKER))
    return clips


def speaker_ids(clips: list[tuple[Path, str]]) -> dict[str, int]:
    """`speaker_mapping`: one id per speaker name, in sorted order."""
    return {name: index for index, name in enumerate(sorted({speaker for _, speaker in clips}))}


def load_audio(path: Path) -> Any:
    """`librosa.load(sr=44100, mono=True)` then `time_stretch(rate=1.0)`, as `process` reads every clip."""
    import librosa

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return librosa.effects.time_stretch(audio, rate=1.0)


def long_enough(samples: int) -> bool:
    return samples * CONTENT_SAMPLE_RATE // SAMPLE_RATE >= CONTENT_MIN_SAMPLES and samples >= 2 * HOP_LENGTH


def augmentation_plan(count: int, probability: float, key_range: float, rng: random.Random) -> list[float | None]:
    """Per clip, `safe_process`'s draw for one `RandomPitchShifting`: a key shift, or None when no copy is written."""
    plan: list[float | None] = []
    for _ in range(count):
        # `while probability > 0: if random.random() > probability: break` - only the first draw decides whether a copy
        # exists; the count it builds only names the file
        plan.append(rng.uniform(-key_range, key_range) if probability > 0 and rng.random() <= probability else None)
    return plan


def clip_items(runtime: Any, audio: Any, speaker: int, key_shift: float | None, name: str) -> list[dict[str, Any]]:
    """The item as recorded and, when `key_shift` is given, its shifted copy."""
    import torch

    wave = torch.from_numpy(audio).float().unsqueeze(0)
    mel = runtime.mel(wave)
    frames = mel.shape[-1]
    units = runtime.upstream.repeat_expand(runtime.contentvec(wave).cpu(), frames)
    pitch = runtime.pitch(wave, SAMPLE_RATE, pad_to=frames).float().cpu()
    base = {"name": name, "speaker": speaker, "contents": units.T.contiguous(), "seconds": len(audio) / SAMPLE_RATE}
    items = [{**base, "mel": mel.T.contiguous(), "pitches": pitch, "key_shift": 0.0}]
    if key_shift is not None:
        shifted = runtime.mel(wave, key_shift=key_shift)
        items.append({**base, "name": f"{name}.shift", "mel": shifted.T.contiguous(), "pitches": pitch * 2 ** (key_shift / 12),
                      "key_shift": float(key_shift)})
    return items


def collate(items: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    """`ListToDict`, `PadStack` (mel, contents, pitches), `ToTensor` and `UnSqueeze`, on `device`."""
    import torch

    lengths = torch.LongTensor([item["mel"].shape[0] for item in items])
    frames = int(lengths.max())

    def pad(key: str) -> Any:
        return torch.stack([torch.nn.functional.pad(item[key], (0, 0, 0, frames - item[key].shape[0])) for item in items])

    pitches = torch.stack([torch.nn.functional.pad(item["pitches"], (0, frames - item["pitches"].shape[0])) for item in items])
    return {"mel": pad("mel").to(device), "contents": pad("contents").to(device), "pitches": pitches.unsqueeze(-1).to(device),
            "lengths": lengths.to(device), "key_shift": torch.tensor([[item["key_shift"]] for item in items], dtype=torch.float32, device=device),
            "speaker": torch.tensor([item["speaker"] for item in items], dtype=torch.int64, device=device)}


def fixed_crops(items: list[dict[str, Any]], count: int, frames: int) -> list[dict[str, Any]]:
    """Deterministic `frames`-long windows spread over unshifted items for fixed-loss evaluation."""
    recorded = [item for item in items if item["key_shift"] == 0.0 and item["mel"].shape[0] >= frames]
    if not recorded:
        raise ConfigError(f"No Fish Diffusion clip holds {frames} frames for the fixed crops")
    crops = []
    for i in range(count):
        item = recorded[i % len(recorded)]
        room = item["mel"].shape[0] - frames
        start = (room * (i % 3)) // 2
        crops.append({**item, "mel": item["mel"][start:start + frames], "contents": item["contents"][start:start + frames],
                      "pitches": item["pitches"][start:start + frames]})
    return crops
