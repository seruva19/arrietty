"""Data for MIDI-DDSP: training windows from recordings with aligned MIDI, note sequences, and URMP records.

Upstream trains on URMP's `*_batched` TFRecords (`ddsp.training.data.UrmpMidi`): 4 s of 16 kHz audio and 1000 frames
of f0, loudness and a 128-way piano roll per example, from which it derives `midi` (argmax of the roll), `onsets` and
`offsets` (frames where a note starts or ends), `instrument_id` (URMP abbreviation order). An onset marks the first
frame of a note and an offset its last frame; a note held over from the previous window has no onset. Upstream's
preparation script is not published; here the same arrays are built from a recording and a MIDI
file: f0 by CREPE (Viterbi, 'center' padding, frame i at i x 4 ms), loudness by `urmp_loudness` (ddsp 1.x's
`compute_loudness`), and notes rasterised at 250 frames/s.

Note sequences follow `midi_synthesis_utils.note_list_to_sequence` (a rest before the first note and between notes,
one second of rest at the end, Python's `round` on frame times) and `inference_utils.conditioning_df_to_dict` /
`conditioning_df_to_midi_features` for turning per-note controls back into frames. The Expression Generator's training
notes follow `create_expression_generator_dataset_utils.get_piece_note_features` and `segment_data` (64 notes, hop 1).
"""

from __future__ import annotations

import csv
import struct
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError

SAMPLE_RATE, FRAME_RATE, HOP = 16_000, 250, 64
EXAMPLE_FRAMES = 1000
URMP_ABBREVIATIONS = ("vn", "va", "vc", "db", "fl", "ob", "cl", "sax", "bn", "tpt", "hn", "tbn", "tba")


# ------------------------------------------------------------------------------------------------ TFRecord without TF

def _proto(data: bytes) -> list[tuple[int, Any]]:
    from arrietty.assets.ddsp_timbre import _proto_fields

    return _proto_fields(data)


def read_tfrecord(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """`tf.train.Example` records of a (possibly truncated) TFRecord file as {feature: float32 array | bytes list}."""
    import numpy as np

    data = Path(path).read_bytes()
    records, offset = [], 0
    while offset + 12 <= len(data) and (limit is None or len(records) < limit):
        length = struct.unpack("<Q", data[offset:offset + 8])[0]
        if offset + 12 + length + 4 > len(data):
            break  # a truncated trailing record
        example = data[offset + 12:offset + 12 + length]
        offset += 12 + length + 4
        features = {}
        for _, entry in _proto(dict(_proto(example))[1]):
            fields = dict(_proto(entry))
            kind, body = _proto(fields[2])[0]
            if kind == 2:  # FloatList (packed)
                features[fields[1].decode()] = np.frombuffer(dict(_proto(body))[1], dtype="<f4").copy()
            elif kind == 1:  # BytesList
                features[fields[1].decode()] = [value for _, value in _proto(body)]
        records.append(features)
    return records


def urmp_example(record: dict[str, Any]) -> dict[str, Any]:
    """`UrmpMidi.get_dataset._reshape_tensors` for one record."""
    import numpy as np

    roll = record["note_active_frame_indices"].reshape(-1, 128)
    return {
        "audio": record["audio"].astype(np.float32),
        "f0_hz": record["f0_hz"].astype(np.float32),
        "loudness_db": record["loudness_db"].astype(np.float32),
        "midi": np.argmax(roll, axis=-1).astype(np.int64),
        "onsets": (record["note_onsets"].reshape(-1, 128).sum(-1) > 0).astype(np.int64),
        "offsets": (record["note_offsets"].reshape(-1, 128).sum(-1) > 0).astype(np.int64),
        "instrument_id": URMP_ABBREVIATIONS.index(record["instrument_id"][0].decode()),
        "recording_id": record["recording_id"][0].decode(),
    }


# ------------------------------------------------------------------------------------------------ MIDI

def read_notes(path: Path, track: int = -1) -> tuple[list[tuple[float, float, int]], int | None]:
    """(sorted (start, end, pitch) of one non-drum track, its zero-based program). track -1: the first non-drum."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(path))
    parts = [inst for inst in midi.instruments if not inst.is_drum and inst.notes]
    if not parts:
        raise ConfigError(f"No pitched notes in {path}")
    part = parts[0] if track < 0 else parts[min(track, len(parts) - 1)]
    return sorted((n.start, n.end, n.pitch) for n in part.notes), part.program


def notes_to_frames(notes: list[tuple[float, float, int]], n_frames: int) -> dict[str, Any]:
    """Frame-level `midi`, `onsets` (first frame of a note), `offsets` (last frame), URMP's convention."""
    import numpy as np

    midi, onsets, offsets = (np.zeros(n_frames, dtype=np.int64) for _ in range(3))
    for start, end, pitch in notes:
        on, off = int(round(start * FRAME_RATE)), int(round(end * FRAME_RATE))
        if on >= n_frames or off <= on:
            continue
        off = min(off, n_frames)
        midi[on:off] = pitch
        onsets[on], offsets[off - 1] = 1, 1
    return {"midi": midi, "onsets": onsets, "offsets": offsets}


def notes_to_sequence(notes: list[tuple[float, float, int]], pitch_offset: int = 0, speed_rate: float = 1.0) -> tuple[list[int], list[int]]:
    """`note_list_to_sequence`: (note pitches, note lengths in frames) with rests, for the Expression Generator."""
    def frame(seconds):
        return int(round(seconds * FRAME_RATE))

    pitches, lengths, previous_off = [], [], 1_000_000
    for start, end, pitch in notes:
        on, off = frame(start / speed_rate), frame(end / speed_rate)
        if on - previous_off > 0:
            pitches.append(0)
            lengths.append(on - previous_off)
        pitches.append(pitch + pitch_offset)
        lengths.append(off - on)
        previous_off = off
    pitches.insert(0, 0)
    lengths.insert(0, frame(notes[0][0] / speed_rate))
    pitches.append(0)
    lengths.append(FRAME_RATE)
    return pitches, lengths


def sequence_to_frames(pitches: list[int], lengths: list[int], controls: Any) -> dict[str, Any]:
    """`conditioning_df_to_dict` + `conditioning_df_to_midi_features`: numpy's slicing and negative indices included."""
    import numpy as np

    onsets_at = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    total = int(onsets_at[-1] + lengths[-1])
    conditioning = np.zeros((total, controls.shape[-1]), dtype=np.float32)
    q_pitch = np.zeros(total, dtype=np.float32)
    onsets, offsets = np.zeros(total, dtype=np.int64), np.zeros(total, dtype=np.int64)
    for i, (pitch, length) in enumerate(zip(pitches, lengths)):
        on, off = int(onsets_at[i]), int(onsets_at[i] + length)
        conditioning[on:off + 1] = controls[i]
        q_pitch[on:off + 1] = pitch
        onsets[on] = 1
        offsets[off - 1] = 1
    return {"conditioning": conditioning, "q_pitch": q_pitch, "onsets": onsets, "offsets": offsets, "frames": total}


# ------------------------------------------------------------------------------------------------ training data

def read_manifest(config: Any) -> list[dict[str, Any]]:
    section = config.midi_ddsp
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    needed = (section.audio_column, section.midi_column)
    if not rows or any(column not in rows[0] for column in needed):
        raise ConfigError(f"MIDI-DDSP manifest needs {', '.join(needed)} columns: {manifest}")
    out = []
    for index, row in enumerate(rows, start=1):
        item = {}
        for column in needed:
            raw = (row.get(column) or "").strip()
            path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            if not raw or not path.is_file():
                raise ConfigError(f"MIDI-DDSP row {index}: {column} is missing or not a file: {raw!r}")
            item[column] = path
        name = (row.get(section.instrument_column) or section.instrument).strip()
        from arrietty.configs.midi_ddsp import INSTRUMENTS

        if name not in INSTRUMENTS:
            raise ConfigError(f"MIDI-DDSP row {index}: instrument {name!r} is not one of the 13 URMP instruments")
        out.append({"audio": item[section.audio_column], "midi": item[section.midi_column], "instrument_id": INSTRUMENTS.index(name)})
    return out


def urmp_loudness(audio: Any, n_fft: int = 2048, ref_db: float = 20.7, range_db: float = 120.0) -> Any:
    """ddsp 1.x `spectral_ops.compute_loudness` for [batch, samples] -> [batch, int(seconds x 250)] frames: pad_end STFT,
    20 log10 of each bin's magnitude (floor 1e-20) plus librosa's A-weighting, minus 20.7, floored at -120, averaged
    over bins (a mean of decibels, not the decibels of a mean)."""
    import librosa
    import torch

    from arrietty.training.ddsp_timbre_runtime import stft_magnitude

    weights = torch.from_numpy(librosa.A_weighting(librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=n_fft))).to(audio.device, audio.dtype)
    db = 20.0 * torch.log10(torch.clamp(stft_magnitude(audio, n_fft, overlap=1.0 - HOP / n_fft), min=1e-20))
    loudness = torch.clamp(db + weights - ref_db, min=-range_db).mean(dim=-1)
    expected = int(audio.shape[-1] / SAMPLE_RATE * FRAME_RATE)
    if loudness.shape[-1] < expected:
        loudness = torch.nn.functional.pad(loudness, (0, expected - loudness.shape[-1]), value=-range_db)
    return loudness[..., :expected]


def load_audio(path: Path) -> Any:
    import librosa
    import numpy as np

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def piece_features(crepe: Any, audio: Any, notes: list, instrument_id: int, device: Any) -> dict[str, Any]:
    """One recording as whole-piece frame arrays (audio cut to whole frames)."""
    import numpy as np
    import torch

    frames = len(audio) // HOP
    audio = audio[:frames * HOP]
    f0, confidence = crepe.f0(audio, "center")
    with torch.no_grad():
        loudness = urmp_loudness(torch.from_numpy(audio)[None].to(device))[0].float().cpu().numpy()
    return {"audio": audio, "f0_hz": f0[:frames].astype(np.float32), "f0_confidence": confidence[:frames],
            "loudness_db": loudness[:frames].astype(np.float32), **notes_to_frames(notes, frames), "instrument_id": instrument_id}


def windows(piece: dict[str, Any], hop_frames: int) -> list[dict[str, Any]]:
    """4 s windows (1000 frames) every `hop_frames`, as many as fit; onsets of held notes are not invented."""
    count = (len(piece["f0_hz"]) - EXAMPLE_FRAMES) // hop_frames + 1 if len(piece["f0_hz"]) >= EXAMPLE_FRAMES else 0
    out = []
    for i in range(count):
        a, b = i * hop_frames, i * hop_frames + EXAMPLE_FRAMES
        out.append({"audio": piece["audio"][a * HOP:b * HOP], "f0_hz": piece["f0_hz"][a:b], "loudness_db": piece["loudness_db"][a:b],
                    "midi": piece["midi"][a:b], "onsets": piece["onsets"][a:b], "offsets": piece["offsets"][a:b],
                    "instrument_id": piece["instrument_id"]})
    return out


def stack_examples(rows: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    return {k: np.stack([r[k] for r in rows]) if k != "instrument_id" else np.array([r[k] for r in rows], dtype=np.int64)
            for k in ("audio", "f0_hz", "loudness_db", "midi", "onsets", "offsets", "instrument_id")}


def to_batch(arrays: dict[str, Any], ids: Any, device: Any) -> dict[str, Any]:
    import torch

    out = {k: torch.from_numpy(arrays[k][ids]).to(device) for k in arrays}
    out["f0_hz"], out["loudness_db"] = out["f0_hz"][..., None], out["loudness_db"][..., None]
    return out


def batch_order(count: int, batch_size: int, steps: int, rng: Any) -> list[list[int]]:
    from arrietty.training.ddsp_timbre_data import batch_order as shuffled

    return shuffled(count, batch_size, steps, rng)


# ------------------------------------------------------------------------------------------------ Expression Generator data

def piece_note_features(conditioning: dict[str, Any], midi: Any, onsets: Any, offsets: Any, instrument_id: int) -> list[dict[str, Any]]:
    """`get_piece_note_features`: per-note controls from frame-level (amplitude dB, brightness, noise level, pitch
    deviation) arrays [frames, 1] of one piece, with rests; note lengths sum to the piece's frames."""
    import numpy as np
    import torch

    from arrietty.training.midi_ddsp_runtime import amplitudes_max_position, vibrato_feature

    def padded(x):
        out = torch.zeros(1, EXAMPLE_FRAMES, 1)
        out[0, :len(x)] = torch.as_tensor(x[:EXAMPLE_FRAMES])
        return out

    # Upstream zips onsets with offsets in order (whole URMP pieces start at a rest, so they pair up). Pairing each onset
    # with the first offset at or after it is the same on such pieces and survives a piece that starts mid-note.
    on_index, all_offsets = np.where(onsets == 1)[0], np.where(offsets == 1)[0]
    off_index = [int(all_offsets[np.searchsorted(all_offsets, on)]) for on in on_index if np.searchsorted(all_offsets, on) < len(all_offsets)]
    on_index = on_index[:len(off_index)]
    total = conditioning["amplitude"].shape[0]
    notes, last_off, template = [], -1, None
    for on, off in zip(on_index, off_index):
        if on == off:
            continue
        amp = conditioning["amplitude"][on:off + 1]
        mask = padded(np.ones((off + 1 - on, 1), dtype=np.float32))
        vibrato = float(vibrato_feature(padded(conditioning["pitch_deviation"][on:off + 1]), mask)[0, 0, 0])
        peak = float(amplitudes_max_position(padded(amp), mask)[0, 0, 0])
        amp_mean, attack = float(np.mean(amp)), float(np.mean(conditioning["noise_level"][on:min(off + 1, on + 10)]))
        note = {"volume": 0.0 if amp_mean == 0.0 else amp_mean / 60 + 1.5, "vol_fluc": float(np.std(amp)) * (2.5 / 60),
                "vibrato": vibrato * 10, "brightness": float(np.mean(conditioning["brightness"][on:off + 1])) * 5,
                "attack": 0.0 if attack == 0.0 else attack / 40 + 2.625, "vol_peak_pos": peak,
                "note_length": int(off - on + 1), "note_pitch": int(midi[on]), "instrument_id": instrument_id}
        template = note
        if on - last_off == 0:
            note["note_length"] -= 1
        elif on - last_off > 1:
            notes.append({**{k: 0 for k in note}, "note_length": int(on - last_off - 1), "note_pitch": 0, "instrument_id": instrument_id})
        last_off = off
        if note["note_length"] != 0:
            notes.append(note)
    if template is not None and last_off < total - 1:
        notes.append({**{k: 0 for k in template}, "note_length": int(total - last_off - 1), "note_pitch": 0, "instrument_id": instrument_id})
    return notes


def segment_notes(notes: list[dict[str, Any]], window: int = 64, hop: int = 1) -> list[list[dict[str, Any]]]:
    """`segment_single`: windows of `window` notes; shorter pieces stay whole; the last window is right-aligned."""
    if len(notes) < window:
        return [notes]
    out = [notes[i:i + window] for i in range(0, len(notes) - window + hop, hop)]
    if len(out[-1]) < window:
        out[-1] = notes[len(notes) - window:]
    return out
