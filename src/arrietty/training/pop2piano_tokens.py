"""Turning a piano-cover MIDI into Pop2Piano training labels.

This exists because the released forward tokenizer cannot be used for it.
`Pop2PianoTokenizer.encode_plus` writes TOKEN_TIME
as an *absolute* index into its event table:

    tokens.append(self._convert_token_to_id(i, "TOKEN_TIME"))   # i is absolute

while the decoder that inference actually runs accumulates the same token as a *delta*:

    def token_time_to_note(number, cutoff_time_idx, current_idx):
        current_idx += number                                    # number is a delta

The two are not inverses. This module writes delta-encoded labels to match the decoder.

The chunk geometry is read off the decoder rather than the paper. Chunk `index` starts
at absolute beat `index * bars_per_batch * 4` and its notes may run `cutoff_time_idx`
beats past that start, so consecutive chunks overlap.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# `relative_batch_tokens_ids_to_midi` defaults, which are what `batch_decode` passes.
BARS_PER_BATCH = 2
BEATS_PER_BAR = 4
CUTOFF_TIME_IDX = 12

BEATS_PER_CHUNK = BARS_PER_BATCH * BEATS_PER_BAR

TOKEN_TIME = "TOKEN_TIME"
TOKEN_NOTE = "TOKEN_NOTE"
TOKEN_VELOCITY = "TOKEN_VELOCITY"


def beat_indices(times: np.ndarray, beatstep: np.ndarray) -> np.ndarray:
    """Seconds -> the nearest index into the beat grid the decoder reads back with.

    `notes_to_midi` converts a beat index to seconds as `beatstep[idx]`, so the
    encoder's job is exactly that lookup run backwards.
    """
    positions = np.searchsorted(beatstep, times)
    positions = np.clip(positions, 1, len(beatstep) - 1)
    left, right = beatstep[positions - 1], beatstep[positions]
    nearer_left = np.abs(times - left) <= np.abs(right - times)
    return np.where(nearer_left, positions - 1, positions).astype(np.int64)


def notes_to_chunks(
    notes: list[Any], beatstep: np.ndarray, chunks: int
) -> list[list[tuple[int, int, int]]]:
    """Split notes into per-chunk (onset, offset, pitch) triples in relative beats.

    A note belongs to the chunk its ONSET falls in; its offset is clamped to the
    cutoff, which is how the decoder bounds a note that outlives its chunk.
    """
    if not notes:
        return [[] for _ in range(chunks)]

    starts = beat_indices(np.array([note.start for note in notes], dtype=np.float64), beatstep)
    ends = beat_indices(np.array([note.end for note in notes], dtype=np.float64), beatstep)

    grouped: list[list[tuple[int, int, int]]] = [[] for _ in range(chunks)]
    for note, onset, offset in zip(notes, starts, ends):
        index = int(onset) // BEATS_PER_CHUNK
        if not 0 <= index < chunks:
            continue
        base = index * BEATS_PER_CHUNK
        relative_onset = int(onset) - base
        # A zero-length note would emit an onset the decoder never closes.
        relative_offset = min(max(int(offset) - base, relative_onset + 1), CUTOFF_TIME_IDX)
        grouped[index].append((relative_onset, relative_offset, int(note.pitch)))
    return grouped


def encode_chunk(triples: list[tuple[int, int, int]], tokenizer: Any) -> list[int]:
    """(onset, offset, pitch) in relative beats -> token ids, with TOKEN_TIME as deltas.

    The velocity token is binary here, as in the released encoder: 1 opens a note and
    0 closes it, and the decoder restores the fixed `default_velocity`.
    """
    events: dict[int, list[tuple[int, int]]] = {}
    for onset, offset, pitch in triples:
        events.setdefault(onset, []).append((pitch, 1))
        events.setdefault(offset, []).append((pitch, 0))

    tokens: list[int] = []
    current_time = 0
    current_velocity = 0
    for time in sorted(events):
        tokens.append(tokenizer._convert_token_to_id(time - current_time, TOKEN_TIME))
        current_time = time
        for pitch, velocity in events[time]:
            if velocity != current_velocity:
                current_velocity = velocity
                tokens.append(tokenizer._convert_token_to_id(velocity, TOKEN_VELOCITY))
            tokens.append(tokenizer._convert_token_to_id(pitch, TOKEN_NOTE))
    tokens.append(int(tokenizer.eos_token))
    return tokens


def encode_labels(
    notes: list[Any], beatstep: np.ndarray, chunks: int, tokenizer: Any
) -> list[list[int]]:
    """One label sequence per audio chunk."""
    return [
        encode_chunk(triples, tokenizer)
        for triples in notes_to_chunks(notes, beatstep, chunks)
    ]
