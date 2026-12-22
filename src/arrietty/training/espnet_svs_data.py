"""Scores, clips and batches for ESPnet SVS, prepared as ESPnet's `SVSPreprocessor` and `CommonCollateFn` prepare them.

A score is note by note: MIDI numbers (0 for a rest), note durations in seconds, the phones each note carries joined by
`_`, and optionally slurs (1 on a note that continues the previous syllable's vowel). Phones and their durations, when
given, fix the timing. From these, per phone (`SVSPreprocessor.__call__`, restated and checked equal to ESPnet's arrays):

* `label` - the phone's id in the checkpoint's token list;
* `midi` - its note; `slur` - 1 when its note is a slur;
* `duration_phn` - its own length in frames (from the phone durations; absent for a bare score);
* `duration_ruled_phn` - the note's length split among its phones by ESPnet's fixed ratios;
* `duration_syb` - its note's length in frames; and per note `phn_cnt`, the number of phones.

Frames are hop 512 at 44.1 kHz; a length rounds as `int(seconds / shift + 0.5)`, as ESPnet rounds it.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.espnet_svs import HOP_LENGTH, NOTE_VOCAB, SAMPLE_RATE, SLUR_LYRIC

PHN_SEG = {1: [1], 2: [0.25, 1], 3: [0.1, 0.5, 1], 4: [0.05, 0.1, 0.5, 1]}
TEMPO = 120  # carried in ESPnet's score tuple; the model does not read it


def _numbers(value: Any, cast: type, label: str, where: str) -> list:
    try:
        return [cast(float(part)) if cast is int else cast(part) for part in str(value or "").split()]
    except ValueError as exc:
        raise ConfigError(f"{where}: {label} must be space-separated numbers ({exc})") from exc


def parse_score(notes: Any, note_durations: Any, note_phones: Any, note_slurs: Any, phones: Any, phone_durations: Any,
                token_list: list[str], where: str, pitch_shift: int = 0) -> dict[str, Any]:
    """ESPnet's `(tempo, [(start, end, lyric, midi, phones)])` score and, with phone durations, its `(times, phones)` label."""
    midi = _numbers(notes, int, "notes", where)
    seconds = _numbers(note_durations, float, "note durations", where)
    carried = str(note_phones or "").split()
    slurs = _numbers(note_slurs, int, "note slurs", where) if str(note_slurs or "").strip() else [0] * len(carried)
    if not carried or len({len(midi), len(seconds), len(carried), len(slurs)}) != 1:
        raise ConfigError(f"{where}: notes, note durations, note phones and slurs need one entry per note; got "
                          f"{len(midi)}, {len(seconds)}, {len(carried)}, {len(slurs)}")
    if any(d <= 0 for d in seconds):
        raise ConfigError(f"{where}: note durations must be positive")
    if pitch_shift:
        midi = [m + pitch_shift if m > 0 else 0 for m in midi]
    if any(not 0 <= m < NOTE_VOCAB for m in midi):
        raise ConfigError(f"{where}: notes are MIDI numbers below {NOTE_VOCAB} (0 for a rest)")
    sequence = [p for entry in carried for p in entry.split("_")]
    if any(len(entry.split("_")) not in PHN_SEG for entry in carried):
        raise ConfigError(f"{where}: a note carries one to four phones")
    known = set(token_list)
    unknown = sorted({p for p in sequence if p not in known})
    if unknown:
        raise ConfigError(f"{where}: phones outside the checkpoint's token list: {unknown[:8]}")
    given = str(phones or "").split()
    if given and given != sequence:
        raise ConfigError(f"{where}: phones must be the note phones in order ({len(given)} given, {len(sequence)} carried)")
    start, syllables = 0.0, []
    for m, d, entry, slur in zip(midi, seconds, carried, slurs):
        syllables.append((start, start + d, SLUR_LYRIC if slur else entry, float(m), entry))
        start += d
    parsed: dict[str, Any] = {"score": (TEMPO, syllables), "phones": sequence, "label": None, "seconds": start}
    durations = _numbers(phone_durations, float, "phone durations", where)
    if durations:
        if len(durations) != len(sequence):
            raise ConfigError(f"{where}: {len(durations)} phone durations for {len(sequence)} phones")
        if any(d < 0 for d in durations):
            raise ConfigError(f"{where}: phone durations cannot be negative")
        times, t = [], 0.0
        for d in durations:
            times.append([t, t + d])
            t += d
        parsed["label"] = (times, sequence)
    return parsed


def score_arrays(parsed: dict[str, Any], token_list: list[str]) -> dict[str, Any]:
    """`SVSPreprocessor.__call__`, label-and-score and score-only branches."""
    import numpy as np

    ids = {token: index for index, token in enumerate(token_list)}
    time_shift = HOP_LENGTH / SAMPLE_RATE
    label = parsed["label"]
    text = list(label[1]) if label is not None else list(parsed["phones"])
    out: dict[str, list] = {k: [] for k in ("midi", "duration_phn", "duration_ruled_phn", "duration_syb", "slur")}
    phn_cnt, index = [], 0
    for st, et, syb, note, phns in parsed["score"][1]:
        dur = et - st
        duration_syb = int(dur / time_shift + 0.5)
        phone = phns.split("_")
        phn_cnt.append(len(phone))
        pre_seg = 0
        for k in range(len(phone)):
            out["duration_ruled_phn"].append(int((PHN_SEG[len(phone)][k] - pre_seg) * dur / time_shift + 0.5))
            pre_seg = PHN_SEG[len(phone)][k]
            if label is not None:
                if text[index] != phone[k]:
                    raise ConfigError(f"phone {index} is {text[index]!r} in the label but {phone[k]!r} in the score")
                out["duration_phn"].append(int((label[0][index][1] - label[0][index][0]) / time_shift + 0.5))
            out["midi"].append(note)
            out["duration_syb"].append(duration_syb)
            out["slur"].append(1 if syb == "—" else 0)
            index += 1
    arrays: dict[str, Any] = {"label": np.array([ids.get(t, ids["<unk>"]) for t in text], dtype=np.int64)}
    for key, values in out.items():
        arrays[key] = np.array(values, dtype=np.float64).astype(np.int64)
    arrays["phn_cnt"] = np.array(phn_cnt, dtype=np.int64)
    if label is None:
        arrays["duration_phn"] = None
    return arrays


def read_items(config: Any, token_list: list[str], singers: dict[str, int]) -> list[dict[str, Any]]:
    section = config.espnet_svs
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = (section.audio_column, section.phones_column, section.phone_durations_column, section.notes_column,
                section.note_durations_column, section.note_phones_column)
    missing = [name for name in required if not rows or name not in rows[0]]
    if missing:
        raise ConfigError(f"ESPnet SVS manifest {manifest} lacks the columns {missing}")
    items = []
    for index, row in enumerate(rows, start=1):
        where = f"ESPnet SVS row {index}"
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"{where}: {section.audio_column} is missing or not a file: {raw!r}")
        singer = (row.get(section.singer_column) or "").strip() or section.singer
        if singer not in singers:
            raise ConfigError(f"{where}: singer {singer!r} is not in the checkpoint's singer table (1-30)")
        if not (row.get(section.phone_durations_column) or "").strip():
            raise ConfigError(f"{where}: training needs phone durations")
        parsed = parse_score(row[section.notes_column], row[section.note_durations_column], row[section.note_phones_column],
                             row.get(section.note_slurs_column), row[section.phones_column], row[section.phone_durations_column],
                             token_list, where)
        items.append({"path": path, "where": where, "singer": singer, "sid": singers[singer], **parsed})
    return items


def load_audio(path: Path) -> Any:
    """Mono float32 at 44.1 kHz; other rates are resampled (librosa's soxr_hq), as the recipe's dump resamples."""
    import librosa
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(1)
    if rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def prepare_item(item: dict[str, Any], token_list: list[str]) -> dict[str, Any]:
    audio = load_audio(item["path"])
    arrays = score_arrays(item, token_list)
    covered = int(arrays["duration_phn"].sum()) * HOP_LENGTH
    if covered < 0.8 * len(audio):
        raise ConfigError(f"{item['where']}: the phone durations cover {covered / SAMPLE_RATE:.2f} s of a {len(audio) / SAMPLE_RATE:.2f} s recording")
    return {"arrays": arrays, "singing": audio, "sid": item["sid"], "seconds": len(audio) / SAMPLE_RATE, "where": item["where"]}


def collate(clips: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    """`CommonCollateFn(float_pad_value=0.0, int_pad_value=0, not_sequence=["spembs", "sids", "lids"])`, keyed as `ESPnetGANSVSModel.forward` reads."""
    import numpy as np
    import torch

    def pad(values: list[Any]) -> tuple[Any, Any]:
        longest = max(len(v) for v in values)
        out = np.zeros((len(values), longest), dtype=values[0].dtype)
        for index, value in enumerate(values):
            out[index, : len(value)] = value
        return torch.from_numpy(out).to(device), torch.tensor([len(v) for v in values], dtype=torch.long, device=device)

    batch: dict[str, Any] = {}
    label, label_lengths = pad([c["arrays"]["label"] for c in clips])
    batch.update(text=label, text_lengths=label_lengths, label=label, label_lengths=label_lengths)
    batch["singing"], batch["singing_lengths"] = pad([c["singing"] for c in clips])
    for key in ("midi", "duration_phn", "duration_ruled_phn", "duration_syb"):
        batch[key], batch[f"{key}_lengths"] = pad([c["arrays"][key] for c in clips])
    batch["phn_cnt"], _ = pad([c["arrays"]["phn_cnt"] for c in clips])
    batch["slur"], _ = pad([c["arrays"]["slur"] for c in clips])
    batch["sids"] = torch.tensor([[c["sid"]] for c in clips], dtype=torch.long, device=device)
    return batch
