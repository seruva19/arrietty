"""MIDI to Orpheus tokens and back, exactly as upstream's dataset maker encodes it.

A piece is a list of chords. Each chord is one onset delta followed by its notes, each note
two tokens - `128 * patch + pitch + 256` then `8 * duration + velocity + 16768` - so the
instrument and pitch come first and the duration and velocity last. Drums are patch 128.

The encoder is upstream's `TMIDIX_MIDI_Processor` without its corpus quality filters
(minimum note count, chord-quality and duration-distribution checks), which decide what
enters a training set rather than how a piece is tokenised. The velocity normalisation it
applies to quiet pieces *is* kept, because it changes the tokens.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.orpheus import (
    DELTA_RANGE,
    DURATION_VELOCITY_RANGE,
    END_TOKEN,
    OUTRO_TOKEN,
    PATCH_PITCH_RANGE,
    SEQ_LEN,
    START_TOKEN,
)

# Upstream places the outro token this many chords before the end, and only for pieces
# with more than OUTRO_MIN_CHORDS chords.
OUTRO_CHORDS_BEFORE_END = 64
OUTRO_MIN_CHORDS = 191


def encode_midi(TMIDIX: Any, midi_path: Path, *, with_outro: bool = True, with_end: bool = True) -> list[int]:
    """One MIDI file to one token sequence, starting with the start token."""
    raw_score = TMIDIX.midi2single_track_ms_score(str(midi_path))
    escore = TMIDIX.advanced_score_processor(
        raw_score, return_enhanced_score_notes=True, apply_sustain=True
    )
    if not escore or not escore[0]:
        return [START_TOKEN]
    notes = TMIDIX.augment_enhanced_score_notes(escore[0], sort_drums_last=True)

    velocities = [note[5] for note in notes]
    if velocities and sum(velocities) / len(velocities) < 64:
        TMIDIX.adjust_score_velocities(notes, 124)

    delta = TMIDIX.delta_score_notes(notes)
    chords = TMIDIX.chordify_score([note[1:] for note in delta])

    tokens = [START_TOKEN]
    for index, chord in enumerate(chords):
        if with_outro and len(chords) - index == OUTRO_CHORDS_BEFORE_END and len(chords) > OUTRO_MIN_CHORDS:
            tokens.append(OUTRO_TOKEN)
        tokens.append(chord[0][0])
        for note in chord:
            duration = max(1, min(255, note[1]))
            patch = max(0, min(128, note[5]))
            pitch = max(1, min(127, note[3]))
            velocity = round(max(8, min(127, note[4])) / 15) - 1
            tokens.extend([128 * patch + pitch + 256, 8 * duration + velocity + 16768])
        if len(tokens) > SEQ_LEN:
            # Upstream stops here and STILL appends the end token below, so a long piece
            # teaches "the music ends" at an arbitrary bar. Kept, because it is what the
            # released weights saw.
            break
    if with_end:
        tokens.append(END_TOKEN)
    return tokens


def decode_tokens(tokens: list[int]) -> list[list[Any]]:
    """Tokens to `['note', start_ms, duration_ms, channel, pitch, velocity, patch]`."""
    time, duration, channel, pitch, velocity, patch = 0, 1, 0, 60, 90, 0
    patches = [-1] * 16
    channels = [0] * 16
    channels[9] = 1
    notes: list[list[Any]] = []

    for token in tokens:
        if DELTA_RANGE[0] <= token < DELTA_RANGE[1]:
            time += token * 16
        elif PATCH_PITCH_RANGE[0] <= token < PATCH_PITCH_RANGE[1]:
            patch = (token - 256) // 128
            if patch < 128:
                if patch not in patches:
                    free = channels.index(0) if 0 in channels else 15
                    channels[free] = 1
                    patches[free] = patch
                channel = patches.index(patch)
            else:
                channel = 9
            pitch = (token - 256) % 128
        elif DURATION_VELOCITY_RANGE[0] <= token < DURATION_VELOCITY_RANGE[1]:
            duration = ((token - 16768) // 8) * 16
            velocity = (((token - 16768) % 8) + 1) * 15
            notes.append(["note", time, duration, channel, pitch, velocity, patch])
    return notes


def sanitize_tokens(tokens: list[int]) -> list[int]:
    """Upstream's post-generation clean-up: one note per pitch per chord, pairs intact.

    A sampled stream can repeat a pitch inside a chord or leave a patch/pitch token
    without its duration/velocity partner. Both render, as doubled notes or notes that
    never end, so upstream drops them before writing a file.
    """
    chords: list[list[int]] = []
    current: list[int] = []
    for token in tokens:
        if token < DELTA_RANGE[1]:
            if current:
                chords.append(current)
            current = [token]
        else:
            current.append(token)
    if current:
        chords.append(current)

    cleaned: list[int] = []
    for chord in chords:
        prefix: list[int] = []
        for token in chord:
            if PATCH_PITCH_RANGE[0] <= token < PATCH_PITCH_RANGE[1]:
                break
            prefix.append(token)
        cleaned.extend(prefix)

        pending = None
        seen: set[int] = set()
        for token in chord:
            if PATCH_PITCH_RANGE[0] <= token < PATCH_PITCH_RANGE[1]:
                pending = token
            elif DURATION_VELOCITY_RANGE[0] <= token < DURATION_VELOCITY_RANGE[1]:
                if pending is not None and pending not in seen:
                    cleaned.extend([pending, token])
                    seen.add(pending)
                pending = None
            elif token >= DURATION_VELOCITY_RANGE[1]:
                cleaned.append(token)
    return cleaned


def write_midi(TMIDIX: Any, notes: list[list[Any]], stem: Path) -> Path:
    """Notes to a `.mid`, with patch changes assigned the way upstream does."""
    notes = TMIDIX.remove_duplicate_pitches_from_escore_notes(notes)
    notes = TMIDIX.fix_escore_notes_durations(notes, min_notes_gap=0)
    score, patches, _overflow = TMIDIX.patch_enhanced_score_notes(notes)
    TMIDIX.Tegridy_ms_SONG_to_MIDI_Converter(
        score,
        output_signature="Orpheus Music Transformer",
        output_file_name=str(stem),
        track_name="Arrietty",
        list_of_MIDI_patches=patches,
        verbose=False,
    )
    return stem.with_suffix(".mid")
