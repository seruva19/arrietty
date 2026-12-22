"""Clips, scores and prompts for Prompt-Singer, prepared as upstream's data scripts and `T2ASingT5Dataset` prepare them.

A manifest row is a recording with its phones and phone durations in seconds (space-separated, one entry per phone), the
singer's gender, and optionally a vocal-range label (high / low), a volume label (low / medium / high) and a written
prompt. GTSinger's `_zh` suffixes and `<AP>` / `<SP>` are accepted.

Per clip, once (`data_scripts/duplicate_phone.py`, `extract_f0.py`, `rescale_average_f0.py`): the recording at 16 kHz;
every phone repeated over its frames at 50 frames a second, boundaries at `int(seconds * 50 + 0.5)`, the last phone
running to the end; harvest f0 at 20 ms, rounded, clipped to 850, voiced values below 45 raised to 45, the voiced mean
rounded as the average-pitch token and the contour rescaled to a voiced mean of 222.

Per step (`__getitem__`): a volume - the row's label, or a random one - sets the recording's RMS to a uniform draw from
that volume's range before the codec encodes it; the prompt is the row's own, or one of upstream's templates filled with
the row's gender, volume and range words (with no volume label, upstream drops one or two attributes with probability
0.05 each); the three streams are cut to their shortest and to 650 frames at a random start.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.prompt_singer import (
    CODEC_RATE, F0_MAX, F0_RESCALED_MEAN, FRAME_RATE, GENDERS, MAX_FRAMES, PITCHES, VOLUME_RMS, VOLUMES,
)


def checkpoint_phone(phone: str) -> str:
    phone = phone[:-3] if phone.endswith("_zh") else phone
    return {"<AP>": "AP", "<SP>": "SP"}.get(phone, phone)


def parse_score(phones: Any, durations: Any, known: set[str], where: str, notes: Any = None) -> dict[str, list]:
    score: dict[str, list] = {"phones": [checkpoint_phone(p) for p in str(phones or "").split()]}
    try:
        score["durations"] = [float(v) for v in str(durations or "").split()]
        if notes is not None:
            score["notes"] = [float(v) for v in str(notes or "").split()]
    except ValueError as exc:
        raise ConfigError(f"{where}: durations and notes must be space-separated numbers ({exc})") from exc
    lengths = {name: len(values) for name, values in score.items()}
    if not score["phones"] or len(set(lengths.values())) != 1:
        raise ConfigError(f"{where}: phones, durations (and notes) need one entry per phone; got {lengths}")
    unknown = sorted({p for p in score["phones"] if p not in known})
    if unknown:
        raise ConfigError(f"{where}: phones outside the checkpoint's Mandarin pinyin set: {unknown[:8]}")
    if any(d < 0 for d in score["durations"]) or any(n < 0 for n in score.get("notes", [])):
        raise ConfigError(f"{where}: durations and notes cannot be negative")
    return score


def phone_frames(durations: list[float], frames: int | None = None) -> list[int]:
    """Index of the phone sounding at each 20 ms frame (`get_mel2ph_sing`): the first phone starts at 0, the last runs on."""
    starts, elapsed = [], 0.0
    for duration in durations:
        starts.append(int(elapsed * FRAME_RATE + 0.5))
        elapsed += duration
    total = frames if frames is not None else int(elapsed * FRAME_RATE + 0.5)
    starts[0] = 0
    out = [0] * total
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else total
        for frame in range(start, min(end, total)):
            out[frame] = index
    return out


def harvest_f0(wav: Any) -> Any:
    """`extract_f0.py`: pyworld harvest at 16 kHz with a 20 ms frame period and its default 71-800 Hz bounds."""
    import numpy as np
    import pyworld

    f0, _ = pyworld.harvest(np.asarray(wav, dtype=np.float64), CODEC_RATE, frame_period=1000 / FRAME_RATE)
    return f0


def rescale_f0(f0: Any) -> tuple[list[int], int]:
    """`rescale_average_f0.py`, then the dataset's own clip: the contour at a voiced mean of 222, and the voiced mean."""
    import numpy as np

    pitch = np.where(np.round(f0).astype(int) > F0_MAX, F0_MAX, np.round(f0).astype(int))
    pitch = np.where((pitch > 0) & (pitch < 45), 45, pitch)
    voiced = pitch[pitch != 0]
    if voiced.size == 0:
        raise ConfigError("the pitch contour has no voiced frame")
    average = int(np.round(np.mean(voiced)))
    rescaled = np.clip(np.round(pitch * F0_RESCALED_MEAN / average).astype(int), 0, F0_MAX)
    return rescaled.tolist(), average


def score_f0(score: dict[str, list], frames: int, pitch_shift: int = 0) -> Any:
    """Arrietty's contour for a written score: each phone's MIDI note in Hz over its frames, 0 for AP, SP and note 0."""
    import numpy as np

    index = phone_frames(score["durations"], frames)
    hz = [0.0 if score["phones"][i] in ("AP", "SP") or score["notes"][i] <= 0
          else 440.0 * 2 ** ((score["notes"][i] + pitch_shift - 69) / 12) for i in index]
    return np.asarray(hz, dtype=np.float64)


def load_wav(path: Path) -> Any:
    import librosa

    wav, _ = librosa.load(str(path), sr=CODEC_RATE, mono=True)
    return wav


def read_items(config: Any, known: set[str]) -> list[dict[str, Any]]:
    section = config.prompt_singer
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = (section.audio_column, section.phones_column, section.phone_durations_column, section.gender_column)
    missing = [name for name in required if not rows or name not in rows[0]]
    if missing:
        raise ConfigError(f"Prompt-Singer manifest {manifest} lacks the columns {missing}")
    items = []
    for number, row in enumerate(rows, start=1):
        where = f"Prompt-Singer row {number}"
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"{where}: {section.audio_column} is missing or not a file: {raw!r}")
        labels = {name: (row.get(getattr(section, f"{name}_column")) or "").strip().lower() or None for name in ("gender", "pitch", "volume")}
        for name, allowed in (("gender", GENDERS), ("pitch", PITCHES), ("volume", VOLUMES)):
            if labels[name] is not None and labels[name] not in allowed:
                raise ConfigError(f"{where}: {name} must be one of {', '.join(allowed)}; got {labels[name]!r}")
        if labels["gender"] is None:
            raise ConfigError(f"{where}: gender is required - upstream's prompt templates always name it")
        items.append({"path": path, "where": where, **labels, "prompt": (row.get(section.prompt_column) or "").strip() or None,
                      **parse_score(row[section.phones_column], row[section.phone_durations_column], known, where)})
    return items


def prepare_item(runtime: Any, item: dict[str, Any]) -> dict[str, Any]:
    import torch

    wav = load_wav(item["path"])
    contour, average = rescale_f0(harvest_f0(wav))
    codec_frames = -(-len(wav) // (CODEC_RATE // FRAME_RATE))
    frames = min(codec_frames, len(contour))
    d = runtime.dictionary
    index = phone_frames(item["durations"], frames)
    return {
        **item, "wav": torch.tensor(wav, dtype=torch.float32), "seconds": len(wav) / CODEC_RATE,
        "phones_ids": torch.tensor([d.index(item["phones"][i]) for i in index], dtype=torch.long),
        "f0_ids": torch.tensor([d.f0_token(v) for v in contour[:frames]], dtype=torch.long),
        "f0_bias": d.f0_token(average), "f0_average": average,
    }


def choose_prompt(words: dict, sentences: dict, gender: str | None, volume: str | None, pitch: str | None, p1: float, p2: float,
                  rng: random.Random) -> str:
    """`T2ASingT5Dataset.choose`, restated with an explicit random generator (same branches and draws)."""
    def three(p1: float, p2: float) -> Any:
        draw = rng.random()
        if draw < p2:
            return rng.choice([["gender", "volume"], ["gender", "pitch"]])
        if draw < p1 + p2:
            return rng.choice(["gender", "volume"])
        return None

    gender_word = rng.choice(words[f"{gender}_gender"]) if gender is not None else ""
    volume_word = rng.choice(words[f"{volume}_volume"]) if volume is not None else ""
    pitch_word = rng.choice(words[f"{pitch}_pitch"]) if pitch is not None else ""
    given = sum(1 for value in (gender, volume, pitch) if value is not None)
    options: list[str] = []
    if given == 0:
        return ""
    if given == 1:
        if gender is not None:
            options = sentences["gender"]
        elif volume is not None:
            options = sentences["volume_g"] + sentences[f"volume_{volume}"]
    elif given == 2:
        if volume is None:
            if p1 != 0 and rng.random() < p1:
                options = sentences["gender"]
            if not options:
                options = sentences["gender_pitch"]
        elif pitch is None:
            if p1 != 0:
                picked = rng.choice(["volume", "gender"]) if rng.random() < p1 else None
                if picked == "gender":
                    options = sentences["gender"]
                elif picked == "volume":
                    options = sentences["volume_g"] + sentences[f"volume_{volume}"]
            if not options:
                options = sentences["gender_volume_g"] + sentences[f"gender_volume_{volume}"]
    else:
        if p1 != 0 or p2 != 0:
            picked = three(p1, p2)
            if picked is not None:
                if "gender" in picked:
                    if "pitch" in picked:
                        options = sentences["gender_pitch"]
                    elif "volume" in picked:
                        options = sentences["gender_volume_g"] + sentences[f"gender_volume_{volume}"]
                    else:
                        options = sentences["gender"]
                elif "volume" in picked:
                    options = sentences["volume_g"] + sentences[f"volume_{volume}"]
        if not options:
            options = sentences["gender_volume_pitch_g"] + sentences[f"gender_volume_pitch_{volume}"]
    if not options:
        raise ConfigError(f"no prompt template for gender={gender} volume={volume} pitch={pitch}")
    sentence = rng.choice(options)
    return sentence.replace("[gender]", gender_word).replace("[volume]", volume_word).replace("[pitch]", pitch_word)


def training_example(runtime: Any, clip: dict[str, Any], rng: random.Random, attribute_drop: float, *,
                     crop: bool = True) -> dict[str, Any]:
    """One `__getitem__` + `collator_token`: volume, prompt, codec codes and the token sequence."""
    import torch

    from arrietty.training.prompt_singer_runtime import build_sequence, encode_prompt

    volume = clip["volume"] or rng.choice(list(VOLUMES))
    prompt = clip["prompt"]
    if prompt is None:
        drop = 0.0 if clip["volume"] else attribute_drop
        prompt = choose_prompt(runtime.words, runtime.sentences, clip["gender"], volume, clip["pitch"], drop, drop, rng)
    wav = clip["wav"]
    rms = float(torch.sqrt(torch.mean(wav ** 2)))
    low, high = VOLUME_RMS[volume]
    wav = torch.clamp(wav / max(rms, 1e-8) * rng.uniform(low, high), -0.99, 0.99)
    codes = runtime.codec(wav[None].to(runtime.device))[0].cpu()
    frames = min(int(clip["phones_ids"].shape[0]), int(clip["f0_ids"].shape[0]), int(codes.shape[0]))
    start = 0
    if frames > MAX_FRAMES:
        start = rng.randint(0, frames - MAX_FRAMES) if crop else 0
        frames = MAX_FRAMES
    phones = clip["phones_ids"][start:start + frames]
    f0 = clip["f0_ids"][start:start + frames]
    sequence, mask, _ = build_sequence(runtime.dictionary, phones, f0, clip["f0_bias"], codes[start:start + frames])
    return {"sequence": sequence, "mask": mask, "prompt": encode_prompt(runtime, prompt), "prompt_text": prompt, "volume": volume,
            "frames": frames}
