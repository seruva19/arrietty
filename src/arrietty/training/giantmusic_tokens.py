"""MIDI to Giant Music Transformer tokens and back, as the author's package encodes it.

Three tokens per note - onset delta, duration-and-velocity, patch-and-pitch - in that order
for `medium` and with the last two swapped for `medium-swapped`. A piece opens with the intro
sequence `[19461, drums flag, 19332 + first patch]`. The decoder emits a note when the
*second* of the pair arrives, whichever that is, which is why the order has to match.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.giantmusic import (
    AUX_RANGE,
    DELTA_RANGE,
    DRUMS_ABSENT,
    DRUMS_PRESENT,
    DURATION_VELOCITY_RANGE,
    FIRST_PATCH_BASE,
    INTRO_TOKEN,
    PATCH_PITCH_RANGE,
)


def encode_midi(TMIDIX: Any, midi_path: Path, *, swapped: bool = False) -> list[int]:
    raw_score = TMIDIX.midi2single_track_ms_score(str(midi_path))
    escore = TMIDIX.advanced_score_processor(raw_score, return_enhanced_score_notes=True)
    if not escore or not escore[0]:
        return [INTRO_TOKEN]
    notes = TMIDIX.augment_enhanced_score_notes(escore[0], timings_divider=16)

    instruments = {note[6] for note in notes}
    tokens = [INTRO_TOKEN, DRUMS_PRESENT if 128 in instruments else DRUMS_ABSENT, FIRST_PATCH_BASE + notes[0][6]]

    previous = notes[0]
    for note in notes:
        delta = max(0, min(255, note[1] - previous[1]))
        duration = max(0, min(255, note[2]))
        channel = max(0, min(15, note[3]))
        patch = 128 if channel == 9 else note[6]
        pitch = max(1, min(127, note[4]))
        velocity = round(max(8, min(127, note[5])) / 15) - 1
        duration_velocity = 8 * duration + velocity + 256
        patch_pitch = 129 * patch + pitch + 2304
        tokens.extend([delta, patch_pitch, duration_velocity] if swapped else [delta, duration_velocity, patch_pitch])
        previous = note
    return tokens


def decode_tokens(tokens: list[int], *, swapped: bool = False) -> tuple[list[list[Any]], list[int]]:
    """Tokens to notes and the patch per channel, as the package's `tokens_to_midi` does."""
    time, duration, velocity, pitch, channel, patch = 0, 0, 90, 0, 0, 0
    patches = [-1] * 16
    patches[9] = 9
    channels = [0] * 16
    channels[9] = 1
    notes: list[list[Any]] = []

    for token in tokens:
        if DELTA_RANGE[0] <= token < DELTA_RANGE[1]:
            time += token * 16
        elif DURATION_VELOCITY_RANGE[0] <= token < DURATION_VELOCITY_RANGE[1]:
            duration = ((token - 256) // 8) * 16
            velocity = (((token - 256) % 8) + 1) * 15
            if swapped:
                notes.append(["note", time, duration, channel, pitch, velocity, patch])
        elif PATCH_PITCH_RANGE[0] <= token < PATCH_PITCH_RANGE[1]:
            patch = (token - 2304) // 129
            if patch < 128:
                if patch not in patches:
                    free = channels.index(0) if 0 in channels else 15
                    channels[free] = 1
                    patches[free] = patch
                channel = patches.index(patch)
            else:
                channel = 9
            pitch = (token - 2304) % 129
            if not swapped:
                notes.append(["note", time, duration, channel, pitch, velocity, patch])
    return notes, [0 if value == -1 else value for value in patches]


def strip_aux(tokens: list[int]) -> list[int]:
    """Drop the outro/aux tokens, as upstream's app does when no outro was asked for."""
    return [token for token in tokens if not AUX_RANGE[0] <= token < AUX_RANGE[1]]


def write_midi(TMIDIX: Any, notes: list[list[Any]], patches: list[int], stem: Path) -> Path:
    TMIDIX.Tegridy_ms_SONG_to_MIDI_Converter(
        notes,
        output_signature="Giant Music Transformer",
        output_file_name=str(stem),
        track_name="Arrietty",
        list_of_MIDI_patches=patches,
        verbose=False,
    )
    return stem.with_suffix(".mid")
