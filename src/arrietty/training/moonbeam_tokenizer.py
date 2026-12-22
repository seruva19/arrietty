"""Moonbeam's six-field absolute-event MIDI representation.

This is a small native restatement of the Apache-covered tokenizer behavior at
the pinned Moonbeam revision.  It intentionally does not import the repository's
mixed-license ``llama_recipes`` package.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


class MoonbeamTokenizer:
    def __init__(self, config: dict[str, Any]) -> None:
        self.onset_vocab_size = int(config["onset_vocab_size"])
        self.dur_vocab_size = int(config["dur_vocab_size"])
        self.octave_vocab_size = int(config["octave_vocab_size"])
        self.pitch_class_vocab_size = int(config["pitch_class_vocab_size"])
        self.instrument_vocab_size = int(config["instrument_vocab_size"])
        self.velocity_vocab_size = int(config["velocity_vocab_size"])
        self.sos_token, self.eos_token, self.pad_token = -1, -2, -3
        self.sos_compound = [self.sos_token] * 6
        self.eos_compound = [self.eos_token] * 6
        self.pad_compound = [self.pad_token] * 6
        sizes = self.attribute_sizes
        offsets: list[int] = []
        cursor = 1  # language-token id zero is the GRU's per-event SOS token
        for size in sizes:
            offsets.append(cursor)
            cursor += size
        self.attribute_offsets = tuple(offsets)
        self.decode_vocab_size = cursor

    @property
    def attribute_sizes(self) -> tuple[int, int, int, int, int, int]:
        return (
            self.onset_vocab_size,
            self.dur_vocab_size,
            self.octave_vocab_size,
            self.pitch_class_vocab_size,
            self.instrument_vocab_size,
            self.velocity_vocab_size,
        )

    @property
    def sos_label(self) -> list[int]:
        return [0, *(offset + size - 2 for offset, size in zip(self.attribute_offsets, self.attribute_sizes))]

    @property
    def eos_label(self) -> list[int]:
        return [0, *(offset + size - 1 for offset, size in zip(self.attribute_offsets, self.attribute_sizes))]

    @property
    def eos_values(self) -> tuple[int, int, int, int, int, int]:
        return tuple(size - 1 for size in self.attribute_sizes)

    def encode_compounds(self, events: Iterable[Iterable[int]], *, add_sos: bool, add_eos: bool) -> list[list[int]]:
        result = [[int(value) for value in event] for event in events]
        if any(len(event) != 6 for event in result):
            raise ValueError("Moonbeam compound events must contain exactly six integers")
        if add_sos:
            result.insert(0, self.sos_compound.copy())
        if add_eos:
            result.append(self.eos_compound.copy())
        return result

    def labels_for_compounds(self, compounds: list[list[int]]) -> list[list[int]]:
        """Return upstream's seven-token label row for every compound event."""
        labels: list[list[int]] = []
        previous_onset = 0
        for event in compounds:
            if event == self.sos_compound:
                labels.append(self.sos_label)
                continue
            if event == self.eos_compound:
                labels.append(self.eos_label)
                continue
            if event == self.pad_compound:
                labels.append([-100] * 7)
                continue
            onset, duration, octave, pitch, instrument, velocity = event
            values = (onset - previous_onset, duration, octave, pitch, instrument, velocity)
            previous_onset = onset
            encoded = [0]
            for value, offset, size in zip(values, self.attribute_offsets, self.attribute_sizes):
                if not 0 <= value < size - 2:
                    raise ValueError(f"Moonbeam event attribute {value} is outside [0, {size - 3}]")
                encoded.append(offset + value)
            labels.append(encoded)
        return labels

    def decode_language_tokens(self, tokens: Iterable[int]) -> tuple[int, int, int, int, int, int]:
        values = []
        for token, offset, size in zip(tokens, self.attribute_offsets, self.attribute_sizes):
            value = int(token) - offset
            if not 0 <= value < size:
                raise ValueError(f"Language token {token} is outside its Moonbeam attribute range")
            values.append(value)
        return tuple(values)  # type: ignore[return-value]

    @staticmethod
    def midi_to_compounds(source: str | Path | Any, *, time_resolution: int = 100) -> list[list[int]]:
        try:
            import mido
        except ImportError as exc:  # pragma: no cover - dependency error path
            raise RuntimeError('Moonbeam MIDI tooling is missing; install the "moonbeam" extra') from exc

        midi = mido.MidiFile(str(source)) if isinstance(source, (str, Path)) else source
        events: list[list[int]] = []
        open_notes: defaultdict[tuple[int, int, int], list[tuple[int, float]]] = defaultdict(list)
        programs: defaultdict[int, int] = defaultdict(int)
        elapsed = 0.0
        for message in midi:
            if message.time < 0:
                raise ValueError("MIDI contains negative delta time")
            elapsed += float(message.time)
            if message.type == "program_change":
                programs[message.channel] = int(message.program)
            elif message.type in {"note_on", "note_off"}:
                instrument = 128 if message.channel == 9 else programs[message.channel]
                key = (instrument, int(message.note), int(message.channel))
                if message.type == "note_on" and message.velocity > 0:
                    onset = round(time_resolution * elapsed)
                    pitch = int(message.note)
                    events.append([onset, -1, pitch // 12, pitch % 12, instrument, int(message.velocity)])
                    open_notes[key].append((len(events) - 1, elapsed))
                elif open_notes[key]:
                    index, began = open_notes[key].pop(0)
                    events[index][1] = max(1, round(time_resolution * (elapsed - began)))
        for waiting in open_notes.values():
            for index, _began in waiting:
                events[index][1] = max(1, time_resolution // 4)
        return events

    @staticmethod
    def compounds_to_midi(events: Iterable[Iterable[int]], *, time_resolution: int = 100) -> Any:
        try:
            import mido
        except ImportError as exc:  # pragma: no cover - dependency error path
            raise RuntimeError('Moonbeam MIDI tooling is missing; install the "moonbeam" extra') from exc

        midi = mido.MidiFile()
        midi.ticks_per_beat = time_resolution // 2
        timeline: defaultdict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for raw in events:
            onset, duration, octave, pitch_class, instrument, velocity = (int(value) for value in raw)
            note = octave * 12 + pitch_class
            if not (0 <= note <= 127 and 0 <= instrument <= 128 and 0 <= velocity <= 127):
                continue
            timeline[(onset, 0)].append((note, instrument, velocity))
            timeline[(onset + max(1, duration), 1)].append((note, instrument, velocity))
        tracks: dict[int, tuple[Any, int, int]] = {}
        next_channel = 0
        for (tick, kind), messages in sorted(timeline.items()):
            for note, instrument, velocity in messages:
                if instrument not in tracks:
                    channel = 9 if instrument == 128 else next_channel
                    if instrument != 128:
                        next_channel += 1
                        if next_channel == 9:
                            next_channel += 1
                        if next_channel > 15:
                            next_channel = 0
                    track = mido.MidiTrack()
                    midi.tracks.append(track)
                    track.append(mido.Message("program_change", channel=channel,
                                              program=0 if instrument == 128 else instrument, time=0))
                    tracks[instrument] = (track, 0, channel)
                track, previous, channel = tracks[instrument]
                if kind == 0:
                    track.append(mido.Message("note_on", note=note, channel=channel,
                                              velocity=velocity, time=max(0, tick - previous)))
                else:
                    track.append(mido.Message("note_off", note=note, channel=channel,
                                              velocity=0, time=max(0, tick - previous)))
                tracks[instrument] = (track, tick, channel)
        return midi
