"""Songs for NNSVS: a recording and its phone-aligned HTS full-context labels per row, through upstream's own feature code.

Input features are `MusicalLinguisticSource` (context questions of `jp_etk_002.hed`, coarse-coded frame positions, the
three note-pitch columns turned into interpolated log-F0); targets are `WORLDAcousticSource` with ETK's settings. Both
are the vendored classes, called directly. Upstream then trims both to the shorter length (the labels decide the frame
count), normalises with the release's scalers, and cuts each sequence to a multiple of the model's reduction factor.

Batching restates `nnsvs.train_util.get_data_loaders` with `batch_max_frames`: indices permuted, stably sorted by length,
grouped so that `len(batch) * longest <= batch_max_frames`, and the batches shuffled each epoch; segments over 20,000
frames are dropped (`filter_long_segments`).

Scores for synthesis are MusicXML (turned into labels by Sinsy) or full-context `.lab`. `transpose_musicxml` shifts
every `<pitch>` by whole semitones; `score_musicxml` writes a simple one-voice score.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.nnsvs import REDUCTION_FACTOR, WORLD_FEATURES

BATCH_MAX_FRAMES = 80_000  # the release's acoustic data config
FILTER_NUM_FRAMES = 20_000
STEPS = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
ALTERS = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def read_rows(config: Any) -> list[dict[str, Path]]:
    section = config.nnsvs
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError(f"NNSVS manifest is empty: {manifest}")
    columns = (("audio", section.audio_column), ("label", section.label_column))
    absent = [column for _, column in columns if column not in rows[0]]
    if absent:
        raise ConfigError(f"NNSVS manifest lacks {', '.join(absent)}; found {', '.join(sorted(rows[0]))}")
    items = []
    for index, row in enumerate(rows, start=1):
        item = {}
        for key, column in columns:
            raw = (row.get(column) or "").strip()
            path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            if not raw or not path.is_file():
                raise ConfigError(f"NNSVS row {index}: {column} is missing or not a file: {raw!r}")
            item[key] = path
        items.append(item)
    return items


def sources(upstream: Any, questions: Path) -> tuple[Any, Any]:
    """Upstream's input and target feature sources, configured as the release's recipe configured them."""
    linguistic = upstream.MusicalLinguisticSource(None, None, str(questions), add_frame_features=True,
                                                  subphone_features="coarse_coding", log_f0_conditioning=True,
                                                  frame_period=WORLD_FEATURES["frame_period"])
    acoustic = upstream.WORLDAcousticSource(None, None, None, str(questions), **WORLD_FEATURES)
    return linguistic, acoustic


def raw_features(linguistic: Any, acoustic: Any, row: dict[str, Path]) -> tuple[Any, Any]:
    """(input features (T, 282), WORLD targets (T, 67)) before normalisation, trimmed to a common multiple of 4."""
    import soundfile as sf

    info = sf.info(str(row["audio"]))
    if info.subtype not in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
        raise ConfigError(f"{row['audio'].name}: NNSVS reads PCM or float WAV, found {info.subtype}")
    x = linguistic.collect_features(str(row["label"]))
    try:
        y, _, _ = acoustic.collect_features(str(row["audio"]), str(row["label"]))
    except (AssertionError, RuntimeError) as error:
        raise ConfigError(f"{row['audio'].name} and {row['label'].name} do not align, or the labels carry no notes ({error})") from error
    if y is None:
        raise ConfigError(f"{row['audio'].name} is shorter than its labels {row['label'].name}")
    frames = min(len(x), len(y))
    frames -= frames % REDUCTION_FACTOR
    if frames <= 0:
        raise ConfigError(f"{row['label'].name} yields no frames")
    return x[:frames], y[:frames]


def normalise(x: Any, y: Any, in_scaler: Any, out_scaler: Any) -> tuple[Any, Any]:
    import numpy as np

    return in_scaler.transform(x).astype(np.float32), ((y - out_scaler.mean_) / out_scaler.scale_).astype(np.float32)


def prepare_corpus(upstream: Any, questions: Path, rows: list[dict[str, Path]], in_scaler: Any, out_scaler: Any) -> list[dict[str, Any]]:
    linguistic, acoustic = sources(upstream, questions)
    corpus = []
    for row in rows:
        x, y = raw_features(linguistic, acoustic, row)
        if len(x) > FILTER_NUM_FRAMES:
            continue
        xn, yn = normalise(x, y, in_scaler, out_scaler)
        corpus.append({"x": xn, "y": yn, "frames": len(xn), "name": row["audio"].stem})
    if not corpus:
        raise ConfigError(f"No NNSVS row is at most {FILTER_NUM_FRAMES} frames ({FILTER_NUM_FRAMES * 0.005:.0f} s); cut the songs into segments")
    return corpus


def batch_by_frames(lengths: list[int], max_frames: int, rng: random.Random) -> list[list[int]]:
    """`Dataset.ordered_indices` (permute, stable sort by length) then `batch_by_size(max_tokens=max_frames)`."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    order.sort(key=lambda index: lengths[index])  # list.sort is stable, as mergesort is
    batches, batch, longest = [], [], 0
    for index in order:
        if lengths[index] > max_frames:
            raise ConfigError(f"a segment of {lengths[index]} frames exceeds batch_max_frames {max_frames}")
        candidate = max(longest, lengths[index])
        if batch and (len(batch) + 1) * candidate > max_frames:
            batches.append(batch)
            batch, candidate = [], lengths[index]
        batch.append(index)
        longest = candidate
    if batch:
        batches.append(batch)
    return batches


def collate(items: list[dict[str, Any]], device: Any) -> tuple[Any, Any, Any]:
    """`collate_fn_default`: zero-padded (B, T, D) inputs and targets, sorted by length as `train_loop` sorts them."""
    import torch

    items = sorted(items, key=lambda item: item["frames"], reverse=True)
    longest = items[0]["frames"]
    x = torch.zeros(len(items), longest, items[0]["x"].shape[1])
    y = torch.zeros(len(items), longest, items[0]["y"].shape[1])
    for row, item in enumerate(items):
        x[row, : item["frames"]] = torch.from_numpy(item["x"])
        y[row, : item["frames"]] = torch.from_numpy(item["y"])
    lengths = torch.tensor([item["frames"] for item in items])
    return x.to(device), y.to(device), lengths


def transpose_musicxml(text: str, semitones: int) -> str:
    """Every `<pitch>` moved by `semitones`, spelt with sharps; rests, lyrics and timing untouched."""
    if semitones == 0:
        return text

    def move(match: re.Match) -> str:
        block = match.group(0)
        step = re.search(r"<step>\s*([A-G])\s*</step>", block)
        octave = re.search(r"<octave>\s*(-?\d+)\s*</octave>", block)
        if step is None or octave is None:
            raise ConfigError("a MusicXML <pitch> lacks <step> or <octave>")
        alter = re.search(r"<alter>\s*(-?\d+(?:\.0+)?)\s*</alter>", block)
        midi = 12 * (int(octave.group(1)) + 1) + STEP_SEMITONES[step.group(1)] + (int(float(alter.group(1))) if alter else 0) + semitones
        spelt = f"<step>{STEPS[midi % 12]}</step>" + (f"<alter>{ALTERS[midi % 12]}</alter>" if ALTERS[midi % 12] else "")
        return f"<pitch>{spelt}<octave>{midi // 12 - 1}</octave></pitch>"

    return re.sub(r"<pitch>.*?</pitch>", move, text, flags=re.S)


def score_musicxml(notes: list[tuple[int | None, int, str]], tempo: int = 100) -> str:
    """A 4/4 one-voice MusicXML score; `notes` are (MIDI or None for a rest, length in sixteenths, kana lyric)."""
    kinds = {2: "eighth", 4: "quarter", 8: "half", 12: "half", 16: "whole"}
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<score-partwise>",
             '<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>', '<part id="P1">',
             '<measure number="1"><attributes><divisions>4</divisions><key><fifths>0</fifths></key>'
             "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>",
             f'<direction placement="above"><sound tempo="{tempo}"/></direction>']
    position, measure = 0, 1
    for midi, length, lyric in notes:
        if length not in kinds:
            raise ConfigError(f"note length {length} sixteenths is not one of {sorted(kinds)}")
        if position == 16:  # the bar is full: this note opens the next one
            measure, position = measure + 1, 0
            lines.append(f'</measure><measure number="{measure}">')
        if position + length > 16:
            raise ConfigError("a note crosses a bar line; split it into tied notes")
        dot = "<dot/>" if length == 12 else ""
        if midi is None:
            lines.append(f"<note><rest/><duration>{length}</duration><type>{kinds[length]}</type>{dot}</note>")
        else:
            alter = f"<alter>{ALTERS[midi % 12]}</alter>" if ALTERS[midi % 12] else ""
            lines.append(f"<note><pitch><step>{STEPS[midi % 12]}</step>{alter}<octave>{midi // 12 - 1}</octave></pitch>"
                         f"<duration>{length}</duration><type>{kinds[length]}</type>{dot}<lyric><text>{lyric}</text></lyric></note>")
        position += length
    lines.append("</measure></part></score-partwise>")
    return "\n".join(lines)


def note_spans(labels: Any) -> list[tuple[int, int, int]]:
    """(start, end in 100 ns, MIDI) per sung note of full-context labels, from the /E: absolute pitch (e.g. `A4`, `C#5`)."""
    spans: list[list] = []
    for start, end, context in labels:
        field = context.split("/E:")[1] if "/E:" in context else "xx"
        name = field.split("]")[0]
        if name == "xx":
            continue
        match = re.fullmatch(r"([A-G])([#b]?)(-?\d+)", name)
        if match is None:
            continue
        midi = 12 * (int(match.group(3)) + 1) + STEP_SEMITONES[match.group(1)] + {"#": 1, "b": -1, "": 0}[match.group(2)]
        if spans and spans[-1][3] == field and spans[-1][1] == start:
            spans[-1][1] = end
        else:
            spans.append([start, end, midi, field])
    return [(s, e, m) for s, e, m, _ in spans]
