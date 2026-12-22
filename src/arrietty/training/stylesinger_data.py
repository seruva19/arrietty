"""Scores and clips for StyleSinger, prepared as upstream's `StyleSingingBinarizer` and `StyleSinger_dataset` prepare them.

A manifest row is a recording and its annotation, each list space-separated with one entry per phone: phones, phone
durations in seconds, the note (MIDI number, 0 for a rest) sung on each phone, that note's duration, and its type
(1 rest, 2 lyric, 3 slur). GTSinger's phone spelling (`a_zh`, `<AP>`, `<SP>`) is accepted and mapped to the checkpoint's.

Per clip, once: the 80-bin mel (at most 3,000 frames), the phone of every frame from the phone durations, harvest pitch on
the same frames, and the speaker and emotion embeddings. Frames are cut to the shortest of mel, aligned frames and pitch;
pitch is log2-normalised with unvoiced frames interpolated. Batches pad everything with zeros, as upstream's collater does.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.stylesinger import HOP_SIZE, MAX_FRAMES, NOTE_TYPES, NOTE_VOCAB, SAMPLE_RATE

GTSINGER_SILENCES = {"<AP>": "breathe", "<SP>": "_NONE"}


def checkpoint_phone(phone: str) -> str:
    phone = GTSINGER_SILENCES.get(phone, phone)
    return phone[:-3] if phone.endswith("_zh") else phone


def _numbers(value: Any, cast: type, label: str, where: str) -> list:
    try:
        return [cast(float(part)) if cast is int else cast(part) for part in str(value or "").split()]
    except ValueError as exc:
        raise ConfigError(f"{where}: {label} must be space-separated numbers ({exc})") from exc


def parse_score(phones: Any, notes: Any, note_durations: Any, note_types: Any, known: list[str], where: str,
                phone_durations: Any = None, pitch_shift: int = 0) -> dict[str, list]:
    score = {
        "phones": [checkpoint_phone(p) for p in str(phones or "").split()],
        "notes": _numbers(notes, int, "notes", where),
        "note_durations": _numbers(note_durations, float, "note durations", where),
        "note_types": _numbers(note_types, int, "note types", where),
    }
    if phone_durations is not None:
        score["phone_durations"] = _numbers(phone_durations, float, "phone durations", where)
    lengths = {name: len(values) for name, values in score.items()}
    if not score["phones"] or len(set(lengths.values())) != 1:
        raise ConfigError(f"{where}: every score list needs one entry per phone; got {lengths}")
    unknown = sorted({p for p in score["phones"] if p not in known})
    if unknown:
        raise ConfigError(f"{where}: phones outside the checkpoint's Chinese phone set: {unknown[:8]}")
    if any(t not in NOTE_TYPES for t in score["note_types"]):
        raise ConfigError(f"{where}: note types are 1 (rest), 2 (lyric) or 3 (slur)")
    if pitch_shift:
        score["notes"] = [n + pitch_shift if n > 0 else 0 for n in score["notes"]]
    if any(not 0 <= n < NOTE_VOCAB for n in score["notes"]):
        raise ConfigError(f"{where}: notes are MIDI numbers below {NOTE_VOCAB} (0 for a rest)")
    if any(d < 0 for d in score["note_durations"] + score.get("phone_durations", [])):
        raise ConfigError(f"{where}: durations cannot be negative")
    return score


def read_items(config: Any, known: list[str]) -> list[dict[str, Any]]:
    section = config.stylesinger
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = (section.audio_column, section.phones_column, section.phone_durations_column, section.notes_column,
               section.note_durations_column, section.note_types_column)
    missing = [name for name in columns if not rows or name not in rows[0]]
    if missing:
        raise ConfigError(f"StyleSinger manifest {manifest} lacks the columns {missing}")
    items = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        where = f"StyleSinger row {index}"
        if not raw or not path.is_file():
            raise ConfigError(f"{where}: {section.audio_column} is missing or not a file: {raw!r}")
        score = parse_score(row[section.phones_column], row[section.notes_column], row[section.note_durations_column],
                            row[section.note_types_column], known, where, phone_durations=row[section.phone_durations_column])
        items.append({"path": path, "where": where, **score})
    return items


def frame_phones(phone_durations: list[float], frames: int) -> Any:
    """`StyleSingingBinarizer.process_align`: phone i+1 on every frame its duration covers, 0 elsewhere."""
    import numpy as np

    mel2ph = np.zeros([frames], int)
    start = 0.0
    for index, duration in enumerate(phone_durations):
        first = int(start * SAMPLE_RATE / HOP_SIZE + 0.5)
        last = int((start + duration) * SAMPLE_RATE / HOP_SIZE + 0.5)
        mel2ph[first:last] = index + 1
        start += duration
    return mel2ph


def prepare_reference(runtime: Any, path: Path) -> dict[str, Any]:
    from arrietty.training.stylesinger_runtime import embeddings, extract_f0, spectrogram

    mel, wav = spectrogram(runtime, path)
    speaker, emotion = embeddings(runtime, path, wav)
    return {"mel": mel[:MAX_FRAMES], "f0": extract_f0(wav.astype("float32"), len(mel))[:MAX_FRAMES],
            "spk_embed": speaker, "emo_embed": emotion, "seconds": len(wav) / SAMPLE_RATE}


def prepare_item(runtime: Any, item: dict[str, Any]) -> dict[str, Any]:
    import torch

    from arrietty.training.stylesinger_runtime import activated, embeddings, encode_phones, extract_f0, spectrogram

    mel, wav = spectrogram(runtime, item["path"])
    f0 = extract_f0(wav.astype("float32"), len(mel))
    mel2ph = frame_phones(item["phone_durations"], len(mel))
    aligned = int((mel2ph > 0).sum())
    if aligned < 0.8 * len(mel):
        raise ConfigError(f"{item['where']}: the phone durations cover {aligned * HOP_SIZE / SAMPLE_RATE:.2f} s of a "
                          f"{len(wav) / SAMPLE_RATE:.2f} s recording")
    frames = min(len(mel), MAX_FRAMES, aligned, len(f0))
    with activated(runtime.upstream):
        norm_f0, uv = runtime.upstream.norm_interp_f0(f0[:frames], runtime.hparams)
    speaker, emotion = embeddings(runtime, item["path"], wav)
    return {
        "tokens": torch.tensor(encode_phones(runtime, item["phones"]), dtype=torch.long),
        "mel": torch.tensor(mel[:frames], dtype=torch.float), "mel2ph": torch.tensor(mel2ph[:frames], dtype=torch.long),
        "f0": norm_f0.float(), "uv": uv.float(),
        "notes": torch.tensor(item["notes"], dtype=torch.long), "note_durs": torch.tensor(item["note_durations"], dtype=torch.float),
        "note_types": torch.tensor(item["note_types"], dtype=torch.long),
        "spk_embed": torch.tensor(speaker), "emo_embed": torch.tensor(emotion), "seconds": len(wav) / SAMPLE_RATE,
    }


def _pad(values: list[Any], dtype: Any) -> Any:
    import torch

    longest = max(v.shape[0] for v in values)
    out = torch.zeros((len(values), longest, *values[0].shape[1:]), dtype=dtype)
    for index, value in enumerate(values):
        out[index, : value.shape[0]] = value
    return out


def collate(prepared: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    import torch

    batch = {
        "txt_tokens": _pad([p["tokens"] for p in prepared], torch.long), "mels": _pad([p["mel"] for p in prepared], torch.float),
        "mel2ph": _pad([p["mel2ph"] for p in prepared], torch.long), "f0": _pad([p["f0"] for p in prepared], torch.float),
        "uv": _pad([p["uv"] for p in prepared], torch.float), "notes": _pad([p["notes"] for p in prepared], torch.long),
        "note_durs": _pad([p["note_durs"] for p in prepared], torch.float), "note_types": _pad([p["note_types"] for p in prepared], torch.long),
        "spk_embed": torch.stack([p["spk_embed"] for p in prepared]), "emo_embed": torch.stack([p["emo_embed"] for p in prepared]),
    }
    return {key: value.to(device) for key, value in batch.items()}
