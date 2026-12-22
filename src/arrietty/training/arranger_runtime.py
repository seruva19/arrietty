"""Arranger's BiLSTM, restated in PyTorch, and the note sequences it reads.

Upstream (`arranger/lstm/model.py`, TensorFlow 2.3 / Keras 2.4) is a stack of three bidirectional Keras LSTMs over one
feature vector per note. The released `bidirectional_embedding` checkpoints were run with `-bi -pe -bp -be -fi`, which
the kernel shape confirms (49 = 16 + 16 + 16 + 1):

* pitch embedding (129 x 16, index = MIDI pitch + 1, 0 = padding), trainable;
* position in the beat, `time % 24` (24 x 16), trainable;
* beat index, `clip(time // 24, 0, 4096)`, a frozen sinusoidal table (4097 x 16);
* normalised frequency of the pitch, a frozen 129 x 1 table.

Each layer is `Bidirectional(LSTM(64, return_sequences=True))` -> `LayerNormalization()` (Keras default epsilon 1e-3) ->
`Dropout(0.2)`; the head is `Dense(n_tracks + 1)` whose column 0 is the padding class. Keras' LSTM gates are ordered
i, f, c, o like PyTorch's; the recurrent bias lives in the input bias, so `bias_hh` is zero. With a padding mask, Keras
returns zeros at masked positions of a `return_sequences` Bidirectional LSTM, which a packed sequence reproduces.

Inference follows `infer.py`: the prediction is `argmax(logits[..., 1:])`, i.e. the padding class is never chosen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESOLUTION = 24
MAX_BEAT = 4096
MAX_LEN = 2000  # infer.py's --max_len: at most this many notes are read
SEQ_LEN = 500  # train.py's --seq_len
EMBED = 16
N_UNITS, N_LAYERS = 128, 3
PITCH_SHIFT = (-5, 6)  # train.py's augmentation range, randint(-5, 6) inclusive

# arranger/config.yaml: track order is the label order; the program is what the output track plays
TRACKS = {
    "lmd": (("Piano", 0), ("Guitar", 24), ("Bass", 32), ("Strings", 48), ("Brass", 61)),
    "bach": (("Soprano", 73), ("Alto", 68), ("Tenor", 70), ("Bass", 71)),
}


def lmd_instrument(program: int) -> int | None:
    """`collect_lmd.get_instrument` as a label index (Piano, Guitar, Bass, Strings, Brass), None for other programs."""
    if 0 <= program < 8:
        return 0
    if 24 <= program < 32:
        return 1
    if 32 <= program < 40:
        return 2
    if 40 <= program < 46 or 48 <= program < 52:
        return 3
    if 56 <= program < 64:
        return 4
    return None


BACH_NAMES = {"soprano": 0, "alto": 1, "tenor": 2, "bass": 3}


def _sinusoid(position: int, d_model: int):
    """`positional_encoding` of model.py, as float32 numpy."""
    import numpy as np

    pos = np.arange(position)[:, None]
    i = np.arange(d_model)[None, :]
    angles = pos / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return angles.astype("float32")


def _frequency_table():
    import numpy as np

    freq = 440.0 * 2 ** ((np.arange(128) - 69) / 12)
    freq = np.pad(freq, (1, 0))
    return (freq / freq.max()).astype("float32")[:, None]


def build_model(n_tracks: int):
    import torch
    from torch import nn

    class ArrangerBiLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_tracks = n_tracks
            self.pitch_embedding = nn.Embedding(129, EMBED)
            self.position_embedding = nn.Embedding(RESOLUTION, EMBED)
            self.beat_embedding = nn.Embedding(MAX_BEAT + 1, EMBED)
            self.frequency = nn.Embedding(129, 1)
            with torch.no_grad():
                self.beat_embedding.weight.copy_(torch.from_numpy(_sinusoid(MAX_BEAT + 1, EMBED)))
                self.frequency.weight.copy_(torch.from_numpy(_frequency_table()))
            self.beat_embedding.weight.requires_grad_(False)  # trainable=False upstream
            self.frequency.weight.requires_grad_(False)
            sizes = [3 * EMBED + 1] + [N_UNITS] * (N_LAYERS - 1)
            self.lstms = nn.ModuleList(nn.LSTM(size, N_UNITS // 2, batch_first=True, bidirectional=True) for size in sizes)
            for lstm in self.lstms:
                # Keras has one bias per gate; PyTorch's second (recurrent) bias stays zero and frozen, or it would
                # be a redundant copy trained alongside the real one
                for name, parameter in lstm.named_parameters():
                    if name.startswith("bias_hh"):
                        with torch.no_grad():
                            parameter.zero_()
                        parameter.requires_grad_(False)
            self.norms = nn.ModuleList(nn.LayerNorm(N_UNITS, eps=1e-3) for _ in sizes)
            self.dropout = nn.Dropout(0.2)
            self.dense = nn.Linear(N_UNITS, n_tracks + 1)

        def features(self, time, pitch):
            beat = torch.clamp(torch.div(time, RESOLUTION, rounding_mode="floor"), 0, MAX_BEAT)
            return torch.cat([self.pitch_embedding(pitch), self.position_embedding(time % RESOLUTION),
                              self.beat_embedding(beat), self.frequency(pitch)], dim=-1)

        def forward(self, time, pitch):
            """(batch, notes) int64 time (ticks at 24 per beat) and pitch + 1 (0 = padding) -> (batch, notes, n_tracks + 1)."""
            mask = pitch != 0
            lengths = mask.sum(dim=1)
            if bool((lengths == 0).any()):
                raise ValueError("every sequence needs at least one note")
            positions = torch.arange(pitch.size(1), device=pitch.device)[None, :]
            if not bool(torch.equal(mask, positions < lengths[:, None])):
                raise ValueError("padding must be at the end of each sequence")
            x = self.features(time, pitch)
            packed_lengths = lengths.cpu()
            for lstm, norm in zip(self.lstms, self.norms):
                packed = nn.utils.rnn.pack_padded_sequence(x, packed_lengths, batch_first=True, enforce_sorted=False)
                out, _ = lstm(packed)
                x, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=pitch.size(1))
                x = self.dropout(norm(x))
            return self.dense(x)

    return ArrangerBiLSTM()


_LSTM_NAME = re.compile(r"lstm/bidirectional(?:_(\d+))?/(forward|backward)_lstm_\d+/lstm_cell_\d+/(kernel|recurrent_kernel|bias):0$")
_NORM_NAME = re.compile(r"lstm/layer_normalization(?:_(\d+))?/(gamma|beta):0$")


def keras_to_torch(weights: dict[str, Any]) -> dict[str, Any]:
    """Keras weight names (as stored in the HDF5 `weight_names`) -> this module's state dict (numpy arrays)."""
    import numpy as np

    state: dict[str, Any] = {}
    simple = {
        "input_layer/pitch_embedding/embeddings:0": "pitch_embedding.weight",
        "input_layer/time_embedding_position/embeddings:0": "position_embedding.weight",
        "input_layer/time_embedding_beat/embeddings:0": "beat_embedding.weight",
        "input_layer/frequency_mapping/embeddings:0": "frequency.weight",
        "dense/kernel:0": "dense.weight",
        "dense/bias:0": "dense.bias",
    }
    for name, value in weights.items():
        value = np.asarray(value, dtype=np.float32)
        # `weight_names` say "lstm_arranger/..."; the HDF5 dataset paths repeat the layer group ("lstm_arranger/lstm_arranger/...")
        tail = re.sub(r"^(?:lstm_arranger/)+", "", name)
        if tail in simple:
            key = simple[tail]
            state[key] = value.T.copy() if key == "dense.weight" else value
            continue
        match = _LSTM_NAME.search(tail)
        if match:
            layer, direction, kind = int(match.group(1) or 0), match.group(2), match.group(3)
            suffix = "_reverse" if direction == "backward" else ""
            if kind == "bias":
                state[f"lstms.{layer}.bias_ih_l0{suffix}"] = value
                state[f"lstms.{layer}.bias_hh_l0{suffix}"] = np.zeros_like(value)
            else:
                state[f"lstms.{layer}.weight_{'ih' if kind == 'kernel' else 'hh'}_l0{suffix}"] = value.T.copy()
            continue
        match = _NORM_NAME.search(tail)
        if match:
            state[f"norms.{int(match.group(1) or 0)}.{'weight' if match.group(2) == 'gamma' else 'bias'}"] = value
            continue
        raise KeyError(f"unexpected Keras weight {name}")
    return state


def read_hdf5(path: Path) -> dict[str, Any]:
    """Every weight of a Keras `save_weights` HDF5 file, by the names in its `weight_names` attribute."""
    import h5py

    out = {}
    with h5py.File(str(path), "r") as handle:
        for layer in handle.attrs["layer_names"]:
            group = handle[layer.decode()]
            for name in group.attrs["weight_names"]:
                name = name.decode()
                out[name] = group[name][()]
    return out


def load_state(model: Any, state: dict[str, Any]) -> None:
    import torch

    tensors = {k: torch.as_tensor(v) for k, v in state.items()}
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if missing or unexpected:
        raise KeyError(f"Arranger weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")


@dataclass(slots=True)
class Song:
    """Notes sorted as upstream sorts them (by (time, pitch, duration, velocity)); label = track index, -1 = unknown."""

    time: list[int]
    pitch: list[int]
    duration: list[int]
    velocity: list[int]
    label: list[int]
    ticks_per_beat: int = RESOLUTION
    tempo: float = 120.0
    drums: list[tuple[int, int, int, int]] | None = None


def _collect(notes: list[tuple[int, int, int, int, int]]) -> list[tuple[int, int, int, int, int]]:
    """`collect_*.py`: drop zero-length notes and duplicates of (time, pitch, duration) within a track (last one kept)."""
    by_track: dict[int, dict[tuple[int, int, int], tuple[int, int, int, int, int]]] = {}
    for note in notes:
        if note[2] > 0:
            by_track.setdefault(note[4], {})[(note[0], note[1], note[2])] = note
    return [n for track in by_track.values() for n in track.values()]


def song_from_midi(path: Path, dataset: str) -> Song:
    """A MIDI file as upstream's `collect_<dataset>.py` + `preprocess.py` read it, quantised to 24 ticks per beat.

    lmd: labels by General MIDI program family (`get_instrument`), notes of other programs dropped, drums kept aside.
    bach: labels by track name (soprano/alto/tenor/bass); a file without those names is labelled by track order.
    Times and ends are rounded to the 24-per-beat grid, as MusPy's `adjust_resolution` rounds them.
    """
    import miditoolkit

    midi = miditoolkit.MidiFile(str(path))
    scale = RESOLUTION / midi.ticks_per_beat
    notes, drums = [], []
    pitched = [inst for inst in midi.instruments if not inst.is_drum and inst.notes]
    by_name = dataset == "bach" and all(inst.name.strip().lower() in BACH_NAMES for inst in pitched)
    for order, inst in enumerate(pitched if dataset == "bach" else midi.instruments):
        if inst.is_drum:
            drums += [(round(n.start * scale), n.pitch, max(1, round(n.end * scale) - round(n.start * scale)), n.velocity) for n in inst.notes]
            continue
        if dataset == "lmd":
            label = lmd_instrument(inst.program)
            if label is None:
                continue
        else:
            label = BACH_NAMES[inst.name.strip().lower()] if by_name else (order if order < 4 else None)
            if label is None:
                continue
        for n in inst.notes:
            start = round(n.start * scale)
            notes.append((start, n.pitch, round(n.end * scale) - start, n.velocity, label))
    notes = sorted(_collect(notes), key=lambda n: n[:4])
    tempo = midi.tempo_changes[0].tempo if midi.tempo_changes else 120.0
    return Song([n[0] for n in notes], [n[1] for n in notes], [n[2] for n in notes], [n[3] for n in notes],
                [n[4] for n in notes], RESOLUTION, float(tempo), drums)


def mixture_from_midi(path: Path) -> Song:
    """Any MIDI file as one mixture: every pitched note, unlabelled (what the model is asked to arrange)."""
    import miditoolkit

    midi = miditoolkit.MidiFile(str(path))
    scale = RESOLUTION / midi.ticks_per_beat
    notes, drums = [], []
    for track, inst in enumerate(midi.instruments):
        for n in inst.notes:
            start = round(n.start * scale)
            item = (start, n.pitch, max(0, round(n.end * scale) - start), n.velocity, track)
            (drums if inst.is_drum else notes).append(item)
    notes = sorted(_collect(notes), key=lambda n: n[:4])
    tempo = midi.tempo_changes[0].tempo if midi.tempo_changes else 120.0
    return Song([n[0] for n in notes], [n[1] for n in notes], [n[2] for n in notes], [n[3] for n in notes],
                [-1] * len(notes), RESOLUTION, float(tempo), [d[:4] for d in drums if d[2] > 0])


def predict(model: Any, song: Song, device: Any, max_len: int = MAX_LEN) -> list[int]:
    """`infer.py`'s non-autoregressive path over the first `max_len` notes: argmax over the track columns."""
    import torch

    n = min(len(song.time), max_len)
    time = torch.tensor([song.time[:n]], dtype=torch.long, device=device)
    pitch = torch.tensor([[p + 1 for p in song.pitch[:n]]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(time, pitch)
    return (logits[0, :, 1:].argmax(dim=-1)).tolist()


def write_arrangement(song: Song, labels: list[int], dataset: str, path: Path) -> dict[str, int]:
    """`reconstruct_tracks`: one track per instrument with its configured program, the notes in their own times."""
    import miditoolkit

    midi = miditoolkit.MidiFile(ticks_per_beat=RESOLUTION)
    midi.tempo_changes = [miditoolkit.TempoChange(tempo=song.tempo, time=0)]
    tracks = [miditoolkit.Instrument(program=program, is_drum=False, name=name) for name, program in TRACKS[dataset]]
    for i, label in enumerate(labels):
        tracks[label].notes.append(miditoolkit.Note(velocity=song.velocity[i], pitch=song.pitch[i], start=song.time[i],
                                                    end=song.time[i] + max(1, song.duration[i])))
    midi.instruments = [t for t in tracks if t.notes]
    if song.drums:
        drums = miditoolkit.Instrument(program=0, is_drum=True, name="Drums")
        drums.notes = [miditoolkit.Note(velocity=v, pitch=p, start=t, end=t + d) for t, p, d, v in song.drums]
        midi.instruments.append(drums)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.dump(str(path))
    return {name: len(t.notes) for (name, _), t in zip(TRACKS[dataset], tracks)}
