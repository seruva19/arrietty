"""Clips, prompts and style labels for TCSinger, prepared as upstream's `TCBinarizer`, `TCDataset` and `SDLMDataset` prepare them.

A manifest row is a recording and its annotation, each list space-separated with one entry per phone: phones, phone
durations, notes (MIDI, 0 for a rest), note durations and note types (1 rest, 2 lyric, 3 slur). GTSinger's `_zh` / `_en`
phone suffixes are accepted. Optional columns: the singer (prompts come from the same singer), and the style labels
upstream's control mode learns - emotion, singing method, pace, range, and per phone a comma-separated list of technique
numbers (1 mix, 2 falsetto, 3 breathy, 4 pharyngeal, 5 vibrato, 6 glissando; 0 or empty for none).

Per clip, once: the mel (at most 3,000 frames), the phone of every frame, harvest pitch, log-normalised with unvoiced
frames interpolated. Per batch:

* the acoustic and SAD stages pair every clip with a random clip of the same singer as its mel prompt, cut to 1,875 frames
  (`TCDataset`);
* the S&D-LM stage concatenates a same-singer prompt clip and the target - tokens, notes, mels, pitch, and the target's
  frame map shifted past the prompt's phones (`SDLMDataset.collater`); labels are kept with probability 0.9, otherwise the
  clip trains as unlabelled data: "no" labels and technique flag 2 on every phone.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.tcsinger import (
    EMOTIONS,
    HOP_SIZE,
    MAX_FRAMES,
    MAX_PROMPT_FRAMES,
    NOTE_TYPES,
    NOTE_VOCAB,
    PACES,
    RANGES,
    SAMPLE_RATE,
    SINGING_METHODS,
    TECHNIQUES,
)

LABEL_DROP = 0.1
UNLABELLED_TECHNIQUE = 2


def checkpoint_phone(phone: str) -> str:
    return phone[:-3] if phone.endswith(("_zh", "_en")) else phone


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
        raise ConfigError(f"{where}: phones outside the checkpoint's Chinese and English phone set: {unknown[:8]}")
    if any(t not in NOTE_TYPES for t in score["note_types"]):
        raise ConfigError(f"{where}: note types are 1 (rest), 2 (lyric) or 3 (slur)")
    if pitch_shift:
        score["notes"] = [n + pitch_shift if n > 0 else 0 for n in score["notes"]]
    if any(not 0 <= n < NOTE_VOCAB for n in score["notes"]):
        raise ConfigError(f"{where}: notes are MIDI numbers below {NOTE_VOCAB} (0 for a rest)")
    if any(d < 0 for d in score["note_durations"] + score.get("phone_durations", [])):
        raise ConfigError(f"{where}: durations cannot be negative")
    return score


def technique_flags(techniques: Any, phones: int, where: str) -> dict[str, list[int]] | None:
    """Per technique, 1 on the phones that use it and 0 elsewhere; None when no techniques are given."""
    entries = str(techniques or "").split()
    if not entries:
        return None
    if len(entries) != phones:
        raise ConfigError(f"{where}: techniques need one entry per phone ({len(entries)} for {phones} phones)")
    flags = {name: [0] * phones for name in TECHNIQUES.values()}
    for index, entry in enumerate(entries):
        for number in (part for part in entry.split(",") if part not in ("", "0")):
            if number not in TECHNIQUES:
                raise ConfigError(f"{where}: technique {number!r} is not one of {', '.join(TECHNIQUES)}")
            flags[TECHNIQUES[number]][index] = 1
    return flags


def labels(emotion: Any, singing_method: Any, pace: Any, range_: Any, where: str) -> dict[str, str] | None:
    values = {"emotion": str(emotion or "").strip(), "singing_method": str(singing_method or "").strip(),
              "pace": str(pace or "").strip(), "range": str(range_ or "").strip()}
    if not any(values.values()):
        return None
    for name, allowed in (("emotion", EMOTIONS), ("singing_method", SINGING_METHODS), ("pace", PACES), ("range", RANGES)):
        if values[name] not in allowed:
            raise ConfigError(f"{where}: {name} must be one of {', '.join(allowed)}; got {values[name]!r}")
    return values


def read_items(config: Any, known: list[str]) -> list[dict[str, Any]]:
    section = config.tcsinger
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = (section.audio_column, section.phones_column, section.phone_durations_column, section.notes_column,
                section.note_durations_column, section.note_types_column)
    missing = [name for name in required if not rows or name not in rows[0]]
    if missing:
        raise ConfigError(f"TCSinger manifest {manifest} lacks the columns {missing}")
    items = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        where = f"TCSinger row {index}"
        if not raw or not path.is_file():
            raise ConfigError(f"{where}: {section.audio_column} is missing or not a file: {raw!r}")
        score = parse_score(row[section.phones_column], row[section.notes_column], row[section.note_durations_column],
                            row[section.note_types_column], known, where, phone_durations=row[section.phone_durations_column])
        style = labels(row.get(section.emotion_column), row.get(section.singing_method_column), row.get(section.pace_column),
                       row.get(section.range_column), where)
        flags = technique_flags(row.get(section.techniques_column), len(score["phones"]), where)
        if style is None or flags is None:
            style, flags = None, None  # upstream uses labels only when a clip carries both kinds
        items.append({"path": path, "where": where, "singer": (row.get(section.singer_column) or "").strip() or "default",
                      "labels": style, "techniques": flags, **score})
    return items


def frame_phones(phone_durations: list[float], frames: int) -> Any:
    import numpy as np

    mel2ph = np.zeros([frames], int)
    start = 0.0
    for index, duration in enumerate(phone_durations):
        first = int(start * SAMPLE_RATE / HOP_SIZE + 0.5)
        last = int((start + duration) * SAMPLE_RATE / HOP_SIZE + 0.5)
        mel2ph[first:last] = index + 1
        start += duration
    return mel2ph


def prepare_item(runtime: Any, item: dict[str, Any]) -> dict[str, Any]:
    import torch

    from arrietty.training.tcsinger_runtime import encode_phones, extract_f0, norm_f0, spectrogram

    mel, wav = spectrogram(runtime, item["path"])
    f0 = extract_f0(wav, len(mel))
    mel2ph = frame_phones(item["phone_durations"], len(mel))
    aligned = int((mel2ph > 0).sum())
    if aligned < 0.8 * len(mel):
        raise ConfigError(f"{item['where']}: the phone durations cover {aligned * HOP_SIZE / SAMPLE_RATE:.2f} s of a "
                          f"{len(wav) / SAMPLE_RATE:.2f} s recording")
    frames = min(len(mel), MAX_FRAMES, aligned, len(f0))
    f0_norm, uv = norm_f0(runtime, f0[:frames])
    return {
        "tokens": torch.tensor(encode_phones(runtime, item["phones"]), dtype=torch.long),
        "mel": torch.tensor(mel[:frames], dtype=torch.float), "mel2ph": torch.tensor(mel2ph[:frames], dtype=torch.long),
        "f0": torch.tensor(f0_norm, dtype=torch.float), "uv": torch.tensor(uv, dtype=torch.float),
        "notes": torch.tensor(item["notes"], dtype=torch.long), "note_durs": torch.tensor(item["note_durations"], dtype=torch.float),
        "note_types": torch.tensor(item["note_types"], dtype=torch.long), "singer": item["singer"], "labels": item["labels"],
        "techniques": item["techniques"], "seconds": len(wav) / SAMPLE_RATE,
    }


def prompt_for(index: int, prepared: list[dict[str, Any]], rng: random.Random) -> int:
    """A random clip of the same singer, which may be the clip itself, as `TCDataset.get_spk_prompt` draws it."""
    same = [i for i, clip in enumerate(prepared) if clip["singer"] == prepared[index]["singer"]]
    return rng.choice(same)


def _pad(values: list[Any], dtype: Any) -> Any:
    import torch

    longest = max(v.shape[0] for v in values)
    out = torch.zeros((len(values), longest, *values[0].shape[1:]), dtype=dtype)
    for index, value in enumerate(values):
        out[index, : value.shape[0]] = value
    return out


def collate_acoustic(targets: list[dict[str, Any]], prompts: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    import torch

    batch = {
        "txt_tokens": _pad([t["tokens"] for t in targets], torch.long), "mels": _pad([t["mel"] for t in targets], torch.float),
        "mel2ph": _pad([t["mel2ph"] for t in targets], torch.long), "f0": _pad([t["f0"] for t in targets], torch.float),
        "uv": _pad([t["uv"] for t in targets], torch.float), "notes": _pad([t["notes"] for t in targets], torch.long),
        "note_durs": _pad([t["note_durs"] for t in targets], torch.float), "note_types": _pad([t["note_types"] for t in targets], torch.long),
        "txt_lengths": torch.tensor([t["tokens"].shape[0] for t in targets]),
        "mel_prompt": _pad([p["mel"][:MAX_PROMPT_FRAMES] for p in prompts], torch.float),
    }
    return {key: value.to(device) for key, value in batch.items()}


def collate_sdlm(targets: list[dict[str, Any]], prompts: list[dict[str, Any]], device: Any, rng: random.Random) -> dict[str, Any]:
    import torch

    rows: dict[str, list] = {key: [] for key in ("tokens", "notes", "note_durs", "note_types", "mel", "f0", "uv", "mel2ph")}
    techniques: dict[str, list] = {name: [] for name in TECHNIQUES.values()}
    style: dict[str, list] = {"emotion": [], "singing_method": [], "pace": [], "range": []}
    for target, prompt in zip(targets, prompts):
        for key in ("tokens", "notes", "note_durs", "note_types", "mel", "f0", "uv"):
            rows[key].append(torch.cat([prompt[key], target[key]], 0))
        shift = prompt["tokens"].shape[0] - int(prompt["mel2ph"].max())
        rows["mel2ph"].append(torch.cat([prompt["mel2ph"], int(prompt["mel2ph"].max()) + target["mel2ph"] + shift]))
        labelled = target["labels"] is not None and prompt["techniques"] is not None and rng.random() > LABEL_DROP
        for name in techniques:
            if labelled:
                flags = prompt["techniques"][name] + target["techniques"][name]
            else:
                flags = [UNLABELLED_TECHNIQUE] * (prompt["tokens"].shape[0] + target["tokens"].shape[0])
            techniques[name].append(torch.tensor(flags, dtype=torch.long))
        for name in style:
            style[name].append(target["labels"][name] if labelled else "no")
    batch = {
        "txt_tokens": _pad(rows["tokens"], torch.long), "notes": _pad(rows["notes"], torch.long), "note_durs": _pad(rows["note_durs"], torch.float),
        "note_types": _pad(rows["note_types"], torch.long), "mels": _pad(rows["mel"], torch.float), "f0": _pad(rows["f0"], torch.float),
        "uv": _pad(rows["uv"], torch.float), "mel2ph": _pad(rows["mel2ph"], torch.long),
        "txt_tokens_prompt": _pad([p["tokens"] for p in prompts], torch.long), "mel_prompt": _pad([p["mel"] for p in prompts], torch.float),
        "mel2ph_prompt": _pad([p["mel2ph"] for p in prompts], torch.long),
    }
    batch = {key: value.to(device) for key, value in batch.items()}
    batch["techniques"] = {name: _pad(values, torch.long).to(device) for name, values in techniques.items()}
    batch.update(style)
    return batch


def prepare_reference(runtime: Any, path: Path, annotation: dict[str, Any] | None) -> dict[str, Any]:
    """The reference recording's mel, and for transfer its tokens, notes and frame map."""
    from arrietty.training.tcsinger_runtime import encode_phones, spectrogram

    mel, wav = spectrogram(runtime, path)
    reference: dict[str, Any] = {"mel": mel[:MAX_FRAMES], "seconds": len(wav) / SAMPLE_RATE}
    if annotation is not None:
        mel2ph = frame_phones(annotation["phone_durations"], len(mel))
        frames = min(len(mel), MAX_FRAMES, int((mel2ph > 0).sum()))
        reference.update(mel=mel[:frames], mel2ph=mel2ph[:frames], tokens=encode_phones(runtime, annotation["phones"]),
                         notes=annotation["notes"], note_durations=annotation["note_durations"], note_types=annotation["note_types"])
    return reference
