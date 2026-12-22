"""Score converters: Standard MIDI File (write and read), ABC 2.1, YuE2's native two-voice ABC, and MusicXML.

Standard library only, so a score can be materialised for any backend without its environment. Each writer is exact
for what its format can hold and refuses, with the bar and beat, what it cannot (a YuE2 note finer than a 32nd, two
notes at once in a monophonic voice).

Polyphony is laid out the way engravers do: notes starting and ending together are one chord; a note that overlaps
another without matching it goes to the next voice ("lane"). Notes crossing a bar line are split and tied.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, replace
from fractions import Fraction
from xml.sax.saxutils import escape

from arrietty.score_model import (
    CHORD_PATTERN,
    DEFAULT_PPQ,
    DRUM_CHANNEL,
    Chord,
    Note,
    Score,
    ScoreError,
    Track,
    key_fifths,
    key_name,
    note_sort_key,
)

SHARP_NAMES = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
SHARP_ALTERS = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)
FLAT_NAMES = ("C", "D", "D", "E", "E", "F", "G", "G", "A", "A", "B", "B")
FLAT_ALTERS = (0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0)
SHARP_ORDER, FLAT_ORDER = "FCGDAEB", "BEADGCF"


# ---------------------------------------------------------------------------------------------------------------------
# Shared layout


def spell(pitch: int, fifths: int) -> tuple[str, int, int]:
    """(letter, alter, octave) of a MIDI pitch, with flats in flat keys and sharps otherwise."""
    pc = pitch % 12
    if fifths < 0:
        return FLAT_NAMES[pc], FLAT_ALTERS[pc], pitch // 12 - 1
    return SHARP_NAMES[pc], SHARP_ALTERS[pc], pitch // 12 - 1


def signature_alters(fifths: int) -> dict[str, int]:
    alters = {letter: 0 for letter in "CDEFGAB"}
    for letter in (SHARP_ORDER if fifths > 0 else FLAT_ORDER)[: abs(fifths)]:
        alters[letter] = 1 if fifths > 0 else -1
    return alters


@dataclass(frozen=True, slots=True)
class Group:
    """Notes of one lane that start and end together (a chord, or one note)."""

    start: int
    duration: int
    notes: tuple[Note, ...]

    @property
    def end(self) -> int:
        return self.start + self.duration

    @property
    def lyric(self) -> str:
        return next((note.lyric for note in self.notes if note.lyric), "")


@dataclass(frozen=True, slots=True)
class Segment:
    """A stretch of one lane inside one bar: a rest (group None) or part of a group, tied on either side."""

    start: int
    duration: int
    group: Group | None
    tie_in: bool = False
    tie_out: bool = False


def lanes(track: Track) -> list[list[Group]]:
    grouped: dict[tuple[int, int], list[Note]] = {}
    for note in sorted(track.notes, key=note_sort_key):
        grouped.setdefault((note.start, note.duration), []).append(note)
    result: list[list[Group]] = []
    for (start, duration), notes in sorted(grouped.items()):
        group = Group(start, duration, tuple(sorted(notes, key=lambda n: n.pitch)))
        for lane in result:
            if lane[-1].end <= start:
                lane.append(group)
                break
        else:
            result.append([group])
    return result


def lane_bars(score: Score, lane: list[Group], splits: set[int] | None = None) -> list[list[Segment]]:
    """Per bar, the lane's segments filling the bar exactly; groups are split at bar lines and at `splits`."""
    bar = score.bar_ticks
    cuts = sorted(set(splits or ()) | {index * bar for index in range(score.bars + 1)})
    points: list[Segment] = []
    cursor = 0
    events = list(lane)
    for group in events:
        if group.start > cursor:
            points.append(Segment(cursor, group.start - cursor, None))
        points.append(Segment(group.start, group.duration, group))
        cursor = group.end
    if cursor < score.total_ticks:
        points.append(Segment(cursor, score.total_ticks - cursor, None))
    pieces: list[Segment] = []
    for segment in points:
        edges = [segment.start] + [cut for cut in cuts if segment.start < cut < segment.start + segment.duration]
        edges.append(segment.start + segment.duration)
        for index in range(len(edges) - 1):
            pieces.append(Segment(edges[index], edges[index + 1] - edges[index], segment.group,
                                  tie_in=segment.group is not None and index > 0,
                                  tie_out=segment.group is not None and index < len(edges) - 2))
    bars: list[list[Segment]] = [[] for _ in range(score.bars)]
    for piece in pieces:
        bars[min(piece.start // bar, score.bars - 1)].append(piece)
    return bars


def chord_ticks(score: Score, chord: Chord) -> int:
    return chord.bar * score.bar_ticks + chord.beat * score.beat_ticks


def where(score: Score, tick: int) -> str:
    bar, rest = divmod(tick, score.bar_ticks)
    beat = Fraction(rest, score.beat_ticks) + 1
    return f"bar {bar + 1} beat {beat if beat.denominator > 1 else beat.numerator}"


# ---------------------------------------------------------------------------------------------------------------------
# Standard MIDI File


def _vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _chunk(kind: bytes, events: list[tuple[int, int, bytes]], end_tick: int) -> bytes:
    body = bytearray()
    last = 0
    for tick, _order, payload in sorted(events, key=lambda item: (item[0], item[1])):
        body += _vlq(tick - last) + payload
        last = tick
    body += _vlq(max(0, end_tick - last)) + b"\xff\x2f\x00"
    return kind + struct.pack(">I", len(body)) + bytes(body)


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def track_channels(score: Score) -> list[int]:
    free = [channel for channel in range(16) if channel != DRUM_CHANNEL]
    channels, used = [], 0
    for track in score.tracks:
        if track.drum:
            channels.append(DRUM_CHANNEL)
        else:
            channels.append(free[used % len(free)])
            used += 1
    return channels


def score_to_midi(score: Score) -> bytes:
    """A format-1 SMF: a conductor track (tempo, meter, key, chord markers) and one track per score track."""
    fifths, minor = key_fifths(score.key)
    conductor: list[tuple[int, int, bytes]] = []
    if score.title:
        conductor.append((0, 0, _meta(0x03, score.title.encode("utf-8"))))
    micros = max(1, min(0xFFFFFF, round(60_000_000 / score.tempo)))
    conductor.append((0, 1, _meta(0x51, micros.to_bytes(3, "big"))))
    conductor.append((0, 2, _meta(0x58, bytes([score.meter[0], int(math.log2(score.meter[1])), 24, 8]))))
    conductor.append((0, 3, _meta(0x59, struct.pack(">bB", fifths, 1 if minor else 0))))
    for chord in score.chords:
        conductor.append((chord_ticks(score, chord), 4, _meta(0x06, chord.symbol.encode("utf-8"))))
    chunks = [_chunk(b"MTrk", conductor, score.total_ticks)]
    for track, channel in zip(score.tracks, track_channels(score)):
        events: list[tuple[int, int, bytes]] = [(0, 0, _meta(0x03, track.name.encode("utf-8")))]
        if not track.drum:
            events.append((0, 1, bytes([0xC0 | channel, track.program])))
        lyric_ticks: set[int] = set()
        for note in track.notes:
            if note.lyric and note.start not in lyric_ticks:
                lyric_ticks.add(note.start)
                events.append((note.start, 3, _meta(0x05, note.lyric.encode("utf-8"))))
            events.append((note.start, 4, bytes([0x90 | channel, note.pitch, note.velocity])))
            # Offs sort before ons at the same tick, so a repeated pitch is released before it strikes again.
            events.append((note.end, 2, bytes([0x80 | channel, note.pitch, 0])))
        end = max([score.total_ticks] + [note.end for note in track.notes])
        chunks.append(_chunk(b"MTrk", events, end))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), score.ppq)
    return header + b"".join(chunks)


def score_from_midi(data: bytes, *, bars: int | None = None) -> tuple[Score, list[str]]:
    """Read a Standard MIDI File; returns the score and notes about what it could not keep (tempo changes, ...)."""
    warnings: list[str] = []
    if data[:4] != b"MThd" or len(data) < 14:
        raise ScoreError("Not a Standard MIDI File (no MThd header)")
    length, fmt, count, division = struct.unpack(">IHHH", data[4:14])
    if division & 0x8000:
        raise ScoreError("SMPTE-timed MIDI files are not supported; re-export with ticks per quarter note")
    if fmt > 2:
        raise ScoreError(f"Unknown MIDI format {fmt}")
    scale = Fraction(DEFAULT_PPQ, division)
    offset = 8 + length
    tempo: float | None = None
    meter: tuple[int, int] | None = None
    key: str | None = None
    title = ""
    markers: list[tuple[int, str]] = []
    collected: dict[tuple[int, int], dict] = {}
    names: dict[int, str] = {}
    lyrics: dict[int, list[tuple[int, str]]] = {}
    longest = 0  # the latest end-of-track: keeps trailing empty bars
    for track_index in range(count):
        if data[offset:offset + 4] != b"MTrk":
            raise ScoreError(f"MIDI track {track_index + 1} is missing its MTrk header")
        size = struct.unpack(">I", data[offset + 4:offset + 8])[0]
        body = data[offset + 8:offset + 8 + size]
        offset += 8 + size
        position, tick, status = 0, 0, 0
        programs: dict[int, int] = {}
        open_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}

        def lane(channel: int) -> dict:
            return collected.setdefault((track_index, channel), {"notes": [], "program": None})

        def read_vlq() -> int:
            nonlocal position
            value = 0
            while True:
                if position >= len(body):
                    raise ScoreError(f"MIDI track {track_index + 1} ends inside an event")
                byte = body[position]
                position += 1
                value = (value << 7) | (byte & 0x7F)
                if not byte & 0x80:
                    return value

        while position < len(body):
            tick += read_vlq()
            byte = body[position]
            if byte & 0x80:
                position += 1
                if byte < 0xF0:
                    status = byte
            elif not status:
                raise ScoreError(f"MIDI track {track_index + 1} uses running status before any status byte")
            else:
                byte = status
            at = int(Fraction(tick) * scale)
            if byte == 0xFF:
                kind = body[position]
                position += 1
                size = read_vlq()
                payload = body[position:position + size]
                position += size
                if kind == 0x2F:
                    break
                if kind == 0x51 and size == 3:
                    value = 60_000_000 / int.from_bytes(payload, "big")
                    if tempo is None:
                        tempo = value
                    elif abs(value - tempo) > 0.01:
                        warnings.append("tempo changes after the first were dropped")
                elif kind == 0x58 and size >= 2:
                    value = (payload[0], 2 ** payload[1])
                    if meter is None:
                        meter = value
                    elif value != meter:
                        warnings.append("meter changes after the first were dropped")
                elif kind == 0x59 and size == 2:
                    fifths, minor = struct.unpack(">bB", payload)
                    if key is None:
                        key = key_name(max(-7, min(7, fifths)), bool(minor))
                elif kind == 0x03:
                    text = payload.decode("utf-8", "replace").strip()
                    if track_index == 0 and fmt == 1 and not title:
                        title = text
                    names.setdefault(track_index, text)
                elif kind == 0x05:
                    lyrics.setdefault(track_index, []).append((at, payload.decode("utf-8", "replace").strip()))
                elif kind in (0x06, 0x01):
                    text = payload.decode("utf-8", "replace").strip()
                    if CHORD_PATTERN.match(text):
                        markers.append((at, text))
                continue
            if byte in (0xF0, 0xF7):
                position += read_vlq()
                continue
            kind, channel = byte & 0xF0, byte & 0x0F
            size = 1 if kind in (0xC0, 0xD0) else 2
            payload = body[position:position + size]
            position += size
            if kind == 0x90 and payload[1] > 0:
                open_notes.setdefault((channel, payload[0]), []).append((at, payload[1]))
                if lane(channel)["program"] is None:
                    lane(channel)["program"] = programs.get(channel, 0)
            elif kind == 0x80 or (kind == 0x90 and payload[1] == 0):
                pending = open_notes.get((channel, payload[0]))
                if pending:
                    start, velocity = pending.pop(0)
                    lane(channel)["notes"].append(Note(payload[0], start, max(1, at - start), velocity))
            elif kind == 0xC0:
                programs[channel] = payload[0]
        end = int(Fraction(tick) * scale)
        longest = max(longest, end)
        for (channel, pitch), pending in open_notes.items():
            for start, velocity in pending:
                lane(channel)["notes"].append(Note(pitch, start, max(1, end - start), velocity))
                warnings.append("notes left sounding at the end of a track were closed there")
    tracks: list[Track] = []
    per_track_channels: dict[int, int] = {}
    for track_index, _channel in collected:
        per_track_channels[track_index] = per_track_channels.get(track_index, 0) + 1
    for (track_index, channel), item in sorted(collected.items()):
        if not item["notes"]:
            continue
        notes = sorted(item["notes"], key=note_sort_key)
        pending_lyrics = dict(lyrics.get(track_index, []))
        with_lyrics = []
        for note in notes:
            lyric = pending_lyrics.pop(note.start, "")
            with_lyrics.append(replace(note, lyric=lyric[:32]) if lyric else note)
        name = names.get(track_index) or f"Track {len(tracks) + 1}"
        if per_track_channels[track_index] > 1:
            name = f"{name} (channel {channel + 1})"
        tracks.append(Track(name=name[:64], program=int(item["program"] or 0), drum=channel == DRUM_CHANNEL,
                            notes=tuple(with_lyrics)))
    if len(tracks) > 16:
        warnings.append(f"only the first 16 of {len(tracks)} tracks were kept")
        tracks = tracks[:16]
    base = Score(tempo=round(tempo or 120.0, 3), meter=meter or (4, 4), key=key or "C", bars=1, title=title[:120],
                 tracks=tuple(tracks) or (Track(name="Melody"),))
    if base.meter[1] not in (1, 2, 4, 8, 16, 32) or not 1 <= base.meter[0] <= 32:
        warnings.append(f"meter {base.meter[0]}/{base.meter[1]} replaced with 4/4")
        base = replace(base, meter=(4, 4))
    if not 20 <= base.tempo <= 400:
        warnings.append(f"tempo {base.tempo:g} clamped")
        base = replace(base, tempo=float(min(400, max(20, base.tempo))))
    last = max([note.end for track in base.tracks for note in track.notes] + [1, longest])
    chords = []
    for at, symbol in markers:
        bar, rest = divmod(at, base.bar_ticks)
        if rest % base.beat_ticks == 0:
            chords.append(Chord(bar=bar, beat=rest // base.beat_ticks, symbol=symbol))
    needed = -(-last // base.bar_ticks)
    total_bars = max(needed, bars or 0, max((c.bar + 1 for c in chords), default=1))
    if total_bars > 512:
        raise ScoreError("the MIDI file is longer than 512 bars")
    return replace(base, bars=total_bars, chords=tuple(chords)), sorted(set(warnings))


# ---------------------------------------------------------------------------------------------------------------------
# ABC 2.1


def _abc_length(ticks: int, unit: int) -> str:
    value = Fraction(ticks, unit)
    if value == 1:
        return ""
    if value.denominator == 1:
        return str(value.numerator)
    if value.numerator == 1:
        return f"/{value.denominator}"
    return f"{value.numerator}/{value.denominator}"


def _abc_pitch(pitch: int, fifths: int, state: dict[tuple[str, int], int], key_alters: dict[str, int]) -> str:
    letter, alter, octave = spell(pitch, fifths)
    expected = state.get((letter, octave), key_alters[letter])
    mark = ""
    if alter != expected:
        mark = {1: "^", -1: "_", 0: "=", 2: "^^", -2: "__"}[alter]
        state[(letter, octave)] = alter
    if octave >= 5:
        return mark + letter.lower() + "'" * (octave - 5)
    return mark + letter + "," * (4 - octave)


def _abc_key(key: str) -> str:
    fifths, minor = key_fifths(key)
    return key_name(fifths, minor)


def score_to_abc(score: Score) -> str:
    """Standard ABC 2.1: one voice per lane of each track, four bars a line, lyrics in `w:` lines, chords quoted."""
    fifths, _minor = key_fifths(score.key)
    key_alters = signature_alters(fifths)
    unit = score.ppq // 4  # L:1/16
    head = ["X:1", f"T:{score.title}", f"M:{score.meter[0]}/{score.meter[1]}", "L:1/16",
            f"Q:1/4={_number_text(score.tempo)}", f"K:{_abc_key(score.key)}"]
    bodies: list[str] = []
    chord_at = {chord_ticks(score, chord): chord.symbol for chord in score.chords}
    first_voice = True
    for track_index, track in enumerate(score.tracks):
        track_lanes = lanes(track) or [[]]
        for lane_index, lane in enumerate(track_lanes):
            voice = f"T{track_index + 1}" + (chr(ord("a") + lane_index) if len(track_lanes) > 1 else "")
            # Every lane keeps the track's name; readers regroup voices T2a, T2b ... into track 2.
            name = track.name.replace('"', "'")
            lines = [f'V:{voice} name="{name}"' + (" clef=perc" if track.drum else "")]
            lines.append("%%MIDI channel 10" if track.drum else f"%%MIDI program {track.program}")
            bars = lane_bars(score, lane, set(chord_at) if first_voice else None)
            for line_start in range(0, len(bars), 4):
                music, words = [], []
                for bar in bars[line_start:line_start + 4]:
                    state: dict[tuple[str, int], int] = {}
                    tokens = []
                    for segment in bar:
                        prefix = f'"{chord_at[segment.start]}"' if first_voice and segment.start in chord_at else ""
                        length = _abc_length(segment.duration, unit)
                        if segment.group is None:
                            tokens.append(f"{prefix}z{length}")
                            continue
                        pitches = [_abc_pitch(note.pitch, fifths, state, key_alters) for note in segment.group.notes]
                        body = pitches[0] if len(pitches) == 1 else "[" + "".join(pitches) + "]"
                        tokens.append(f"{prefix}{body}{length}{'-' if segment.tie_out else ''}")
                        if not segment.tie_in:
                            words.append(_abc_word(segment.group.lyric))
                    music.append(" ".join(tokens))
                end = " |]" if line_start + 4 >= len(bars) else " |"
                lines.append(" | ".join(music) + end)
                if any(word != "*" for word in words):
                    lines.append("w: " + " ".join(words))
            bodies.append("\n".join(lines))
            first_voice = False
    return "\n".join(head) + "\n" + "\n".join(bodies) + "\n"


def _abc_word(lyric: str) -> str:
    if not lyric:
        return "*"
    return re.sub(r"[\s\-_*~|]", "~", lyric)


def _number_text(value: float) -> str:
    rounded = round(value, 3)
    return str(int(rounded)) if float(rounded).is_integer() else str(rounded)


# ---------------------------------------------------------------------------------------------------------------------
# YuE2's native two-voice ABC


YUE2_UNIT_DENOMINATOR = 32
YUE2_DURATIONS = (48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
YUE2_VOICE_HEADERS = ('V: Vocal clef=treble name="Vocal Melody" snm="Vocal"', 'V: Ins clef=treble name="Ins Melody" snm="Inst."')
YUE2_BARS_PER_LINE = 4


def yue2_voice_tracks(score: Score) -> tuple[Track | None, Track | None]:
    """The sung melody (a track with lyrics, else one named like a voice, else the first pitched track) and the
    instrumental melody (the next pitched track)."""
    pitched = [track for track in score.tracks if not track.drum and track.notes]
    if not pitched:
        return None, None
    vocal = next((track for track in pitched if any(note.lyric for note in track.notes)), None)
    vocal = vocal or next((track for track in pitched if re.search(r"vocal|voice|sing|lead", track.name, re.I)), None)
    vocal = vocal or pitched[0]
    instrument = next((track for track in pitched if track is not vocal), None)
    return vocal, instrument


def _yue2_split(units: int) -> list[int]:
    parts = []
    for size in YUE2_DURATIONS:
        while units >= size:
            parts.append(size)
            units -= size
    return parts


def score_to_yue2_abc(score: Score) -> str:
    """The two-voice dialect YuE2 plans in (`V: Vocal` and `V: Ins`, L:1/32, at most four bars a line, chord symbols
    in Vocal). Both voices must be monophonic and on a 32nd-note grid."""
    fifths, _minor = key_fifths(score.key)
    key_alters = signature_alters(fifths)
    unit = score.ppq * 4 // YUE2_UNIT_DENOMINATOR
    if score.ppq * 4 % YUE2_UNIT_DENOMINATOR:
        raise ScoreError("YuE2 scores need a tick grid that divides into 32nd notes")
    vocal, instrument = yue2_voice_tracks(score)
    if vocal is None:
        raise ScoreError("YuE2 needs at least one pitched track with notes")
    chord_at = {chord_ticks(score, chord): chord.symbol for chord in score.chords}
    for tick in chord_at:
        if tick % unit:
            raise ScoreError(f"the chord at {where(score, tick)} is off the 32nd-note grid")
    voices = []
    for label, track in (("Vocal", vocal), ("Ins", instrument)):
        groups: list[Group] = []
        if track is not None:
            for note in sorted(track.notes, key=note_sort_key):
                if note.start % unit or note.duration % unit:
                    raise ScoreError(f"{track.name}: the note at {where(score, note.start)} is finer than a 32nd note")
                if groups and groups[-1].end > note.start:
                    raise ScoreError(f"{track.name}: YuE2's {label} voice is monophonic, but two notes sound at "
                                     f"{where(score, note.start)}")
                groups.append(Group(note.start, note.duration, (note,)))
        bars = lane_bars(score, groups, set(chord_at) if label == "Vocal" else None)
        rendered = []
        for bar in bars:
            if all(segment.group is None for segment in bar) and not (label == "Vocal" and any(s.start in chord_at for s in bar)):
                rendered.append("Z")
                continue
            state: dict[tuple[str, int], int] = {}
            tokens = []
            for segment in bar:
                prefix = f'"{chord_at[segment.start]}"' if label == "Vocal" and segment.start in chord_at else ""
                pieces = _yue2_split(segment.duration // unit)
                for index, size in enumerate(pieces):
                    lead = prefix if index == 0 else ""
                    if segment.group is None:
                        tokens.append(f"{lead}z{size}")
                        continue
                    pitch = _abc_pitch(segment.group.notes[0].pitch, fifths, state, key_alters)
                    tied = segment.tie_out or index < len(pieces) - 1
                    tokens.append(f"{lead}{pitch}{size}{'-' if tied else ''}")
            rendered.append("".join(tokens))
        voices.append(rendered)
    tempo = round(score.tempo)
    lines = ["X:1", "T:", f"M:{score.meter[0]}/{score.meter[1]}", f"L:1/{YUE2_UNIT_DENOMINATOR}", f"Q:1/4={tempo}",
             *YUE2_VOICE_HEADERS, f"K:{_abc_key(score.key)}"]
    for start in range(0, score.bars, YUE2_BARS_PER_LINE):
        for label, rendered in zip(("Vocal", "Ins"), voices):
            lines.append(f"V: {label}")
            lines.append("|".join(rendered[start:start + YUE2_BARS_PER_LINE]) + "|")
    return "\n".join(lines)


_YUE2_TOKEN = re.compile(r'"(?P<chord>[^"]*)"|(?P<acc>\^\^|__|\^|_|=)?(?P<letter>[A-Ga-gz])(?P<octave>[,\']*)(?P<units>\d*)(?P<tie>-?)')
_YUE2_KEYS = {"Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#",
              "Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m"}


def check_yue2_abc(text: str) -> dict[str, int]:
    """Structural check of the native two-voice dialect: header, voice order, bar lengths, durations, ties.

    Raises ScoreError naming the line; returns counts (bars, notes per voice) when the text holds together.
    """
    lines = text.split("\n")
    if len(lines) < 10:
        raise ScoreError("YuE2 ABC needs its eight header lines and at least one Vocal/Ins pair")
    if lines[0] != "X:1" or lines[1] != "T:":
        raise ScoreError("YuE2 ABC starts with X:1 and an empty T:")
    meter = re.fullmatch(r"M:(\d+)/(\d+)", lines[2])
    unit = re.fullmatch(r"L:1/(\d+)", lines[3])
    tempo = re.fullmatch(r"Q:1/4=(\d+)", lines[4])
    if not meter or not unit or not tempo:
        raise ScoreError("YuE2 ABC needs M:<n>/<d>, L:1/<d> and Q:1/4=<bpm> on lines 3-5")
    if tuple(lines[5:7]) != YUE2_VOICE_HEADERS:
        raise ScoreError("YuE2 ABC declares the Vocal and Ins voices on lines 6-7")
    if not lines[7].startswith("K:") or lines[7][2:] not in _YUE2_KEYS:
        raise ScoreError(f"line 8: {lines[7]!r} is not a major or minor key YuE2 names")
    bar_units = Fraction(int(meter.group(1)), int(meter.group(2))) * int(unit.group(1))
    if bar_units.denominator != 1:
        raise ScoreError("the meter does not fill a whole number of L: units")
    counts = {"Vocal": 0, "Ins": 0}
    bars = {"Vocal": 0, "Ins": 0}
    ties: dict[str, str | None] = {"Vocal": None, "Ins": None}  # a tie may cross bar lines and music lines
    cursor = 8
    while cursor < len(lines):
        for label in ("Vocal", "Ins"):
            if cursor + 1 >= len(lines) or lines[cursor] != f"V: {label}":
                raise ScoreError(f"line {cursor + 1}: expected 'V: {label}'")
            music = lines[cursor + 1]
            if not music.endswith("|"):
                raise ScoreError(f"line {cursor + 2}: a music line ends with a bar line")
            measures = music[:-1].split("|")
            if not 1 <= len(measures) <= YUE2_BARS_PER_LINE:
                raise ScoreError(f"line {cursor + 2}: 1-{YUE2_BARS_PER_LINE} bars per line")
            for number, measure in enumerate(measures, start=1):
                if measure == "Z":
                    if ties[label] is not None:
                        raise ScoreError(f"line {cursor + 2} bar {number}: a tie does not reach the same pitch")
                    bars[label] += 1
                    continue
                position, total = 0, 0
                for match in _YUE2_TOKEN.finditer(measure):
                    if match.start() != position:
                        raise ScoreError(f"line {cursor + 2} bar {number}: unreadable {measure[position:match.start()]!r}")
                    position = match.end()
                    if match.group("chord") is not None:
                        if label != "Vocal":
                            raise ScoreError(f"line {cursor + 2}: chord symbols belong to the Vocal voice")
                        continue
                    units = int(match.group("units") or 1)
                    if units not in YUE2_DURATIONS:
                        raise ScoreError(f"line {cursor + 2} bar {number}: duration {units} is not a native length")
                    total += units
                    is_rest = match.group("letter") == "z"
                    token = match.group("letter") + match.group("octave")
                    if ties[label] is not None and (is_rest or token != ties[label]):
                        raise ScoreError(f"line {cursor + 2} bar {number}: a tie does not reach the same pitch")
                    ties[label] = token if match.group("tie") and not is_rest else None
                    if not is_rest:
                        counts[label] += 1
                if position != len(measure):
                    raise ScoreError(f"line {cursor + 2} bar {number}: unreadable {measure[position:]!r}")
                if total != bar_units:
                    raise ScoreError(f"line {cursor + 2} bar {number}: holds {total} units, the meter needs {bar_units}")
                bars[label] += 1
            cursor += 2
    if bars["Vocal"] != bars["Ins"]:
        raise ScoreError("the Vocal and Ins voices have different bar counts")
    if any(tie is not None for tie in ties.values()):
        raise ScoreError("a tie at the end of the score reaches no note")
    return {"bars": bars["Vocal"], "vocal_notes": counts["Vocal"], "ins_notes": counts["Ins"]}


# ---------------------------------------------------------------------------------------------------------------------
# MusicXML


_TYPES = {Fraction(16): "maxima", Fraction(8): "breve", Fraction(4): "whole", Fraction(2): "half", Fraction(1): "quarter",
          Fraction(1, 2): "eighth", Fraction(1, 4): "16th", Fraction(1, 8): "32nd", Fraction(1, 16): "64th"}
_KINDS = {"": "major", "maj": "major", "M": "major", "m": "minor", "min": "minor", "7": "dominant", "maj7": "major-seventh",
          "M7": "major-seventh", "m7": "minor-seventh", "dim": "diminished", "aug": "augmented", "+": "augmented",
          "dim7": "diminished-seventh", "m7b5": "half-diminished", "sus4": "suspended-fourth", "sus2": "suspended-second",
          "6": "major-sixth", "m6": "minor-sixth", "9": "dominant-ninth", "maj9": "major-ninth", "m9": "minor-ninth",
          "m(maj7)": "major-minor", "7sus4": "suspended-fourth"}
_ACCIDENTALS = {1: "sharp", -1: "flat", 0: "natural", 2: "double-sharp", -2: "flat-flat"}


def _type_of(ticks: int, ppq: int) -> str:
    quarters = Fraction(ticks, ppq)
    if quarters in _TYPES:
        return f"<type>{_TYPES[quarters]}</type>"
    if quarters * Fraction(2, 3) in _TYPES:
        return f"<type>{_TYPES[quarters * Fraction(2, 3)]}</type><dot/>"
    return ""


def _harmony(symbol: str) -> str:
    match = re.fullmatch(r"([A-G])(#|b)?(.*?)(?:/([A-G])(#|b)?)?", symbol)
    if not match:
        return ""
    root, root_alter, quality, bass, bass_alter = match.groups()
    kind = _KINDS.get(quality, "other")
    alter = {"#": 1, "b": -1}.get(root_alter or "", 0)
    xml = f"<harmony><root><root-step>{root}</root-step>" + (f"<root-alter>{alter}</root-alter>" if alter else "") + "</root>"
    xml += f'<kind text="{escape(quality, {chr(34): "&quot;"})}">{kind}</kind>'
    if bass:
        bass_value = {"#": 1, "b": -1}.get(bass_alter or "", 0)
        xml += f"<bass><bass-step>{bass}</bass-step>" + (f"<bass-alter>{bass_value}</bass-alter>" if bass_value else "") + "</bass>"
    return xml + "</harmony>"


def score_to_musicxml(score: Score, *, tracks: list[int] | None = None, include_chords: bool = True) -> str:
    """Partwise MusicXML 3.1: one part per track, lanes as voices, bar-crossing notes tied, lyrics on the first note of a tie."""
    fifths, minor = key_fifths(score.key)
    chosen = [score.tracks[index] for index in (tracks if tracks is not None else range(len(score.tracks)))]
    chord_at = {chord_ticks(score, chord): chord.symbol for chord in score.chords} if include_chords else {}
    layouts = []
    grid = score.ppq
    for part_index, track in enumerate(chosen):
        track_lanes = lanes(track) or [[]]
        per_lane = [lane_bars(score, lane, set(chord_at) if part_index == 0 and lane_index == 0 else None)
                    for lane_index, lane in enumerate(track_lanes)]
        for bars in per_lane:
            for bar in bars:
                for segment in bar:
                    grid = math.gcd(grid, segment.start, segment.duration)
        layouts.append((track, per_lane))
    divisions = score.ppq // grid
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<score-partwise version="3.1">']
    if score.title:
        out.append(f"<work><work-title>{escape(score.title)}</work-title></work>")
    out.append("<part-list>")
    channels = track_channels(score)
    for part_index, (track, _) in enumerate(layouts):
        pid = f"P{part_index + 1}"
        channel = channels[score.tracks.index(track)] + 1
        out.append(f'<score-part id="{pid}"><part-name>{escape(track.name)}</part-name>'
                   f'<score-instrument id="{pid}-I1"><instrument-name>{escape(track.name)}</instrument-name></score-instrument>'
                   f'<midi-instrument id="{pid}-I1"><midi-channel>{channel}</midi-channel>'
                   f"<midi-program>{track.program + 1}</midi-program></midi-instrument></score-part>")
    out.append("</part-list>")
    bar_divisions = score.bar_ticks // grid
    for part_index, (track, per_lane) in enumerate(layouts):
        out.append(f'<part id="P{part_index + 1}">')
        for bar_index in range(score.bars):
            out.append(f'<measure number="{bar_index + 1}">')
            if bar_index == 0:
                clef = "<clef><sign>percussion</sign></clef>" if track.drum else ("<clef><sign>F</sign><line>4</line></clef>"
                       if track.notes and sum(n.pitch for n in track.notes) / len(track.notes) < 55 else "<clef><sign>G</sign><line>2</line></clef>")
                out.append(f"<attributes><divisions>{divisions}</divisions><key><fifths>{fifths}</fifths>"
                           f"<mode>{'minor' if minor else 'major'}</mode></key><time><beats>{score.meter[0]}</beats>"
                           f"<beat-type>{score.meter[1]}</beat-type></time>{clef}</attributes>")
                if part_index == 0:
                    tempo = _number_text(score.tempo)
                    out.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                               f'<per-minute>{tempo}</per-minute></metronome></direction-type><sound tempo="{tempo}"/></direction>')
            for lane_index, bars in enumerate(per_lane):
                bar = bars[bar_index]
                if lane_index > 0:
                    if all(segment.group is None for segment in bar):
                        continue
                    out.append(f"<backup><duration>{bar_divisions}</duration></backup>")
                state: dict[tuple[str, int], int] = {}
                key_alters = signature_alters(fifths)
                voice = lane_index + 1
                if all(segment.group is None for segment in bar) and not (part_index == 0 and lane_index == 0 and any(s.start in chord_at for s in bar)):
                    out.append(f'<note><rest measure="yes"/><duration>{bar_divisions}</duration><voice>{voice}</voice></note>')
                    continue
                for segment in bar:
                    if part_index == 0 and lane_index == 0 and segment.start in chord_at:
                        out.append(_harmony(chord_at[segment.start]))
                    duration = segment.duration // grid
                    kind = _type_of(segment.duration, score.ppq)
                    if segment.group is None:
                        out.append(f"<note><rest/><duration>{duration}</duration><voice>{voice}</voice>{kind}</note>")
                        continue
                    for index, note in enumerate(segment.group.notes):
                        letter, alter, octave = spell(note.pitch, fifths)
                        expected = state.get((letter, octave), key_alters[letter])
                        accidental = ""
                        if alter != expected:
                            accidental = f"<accidental>{_ACCIDENTALS[alter]}</accidental>"
                            state[(letter, octave)] = alter
                        if track.drum:
                            pitch = f"<unpitched><display-step>{letter}</display-step><display-octave>{octave}</display-octave></unpitched>"
                        else:
                            pitch = (f"<pitch><step>{letter}</step>" + (f"<alter>{alter}</alter>" if alter else "")
                                     + f"<octave>{octave}</octave></pitch>")
                        ties = ('<tie type="stop"/>' if segment.tie_in else "") + ('<tie type="start"/>' if segment.tie_out else "")
                        tied = ('<tied type="stop"/>' if segment.tie_in else "") + ('<tied type="start"/>' if segment.tie_out else "")
                        notations = f"<notations>{tied}</notations>" if tied else ""
                        lyric = ""
                        if index == 0 and note.lyric and not segment.tie_in:
                            lyric = f'<lyric number="1"><syllabic>single</syllabic><text>{escape(note.lyric)}</text></lyric>'
                        elif index == 0 and not segment.tie_in and segment.group.lyric:
                            lyric = f'<lyric number="1"><syllabic>single</syllabic><text>{escape(segment.group.lyric)}</text></lyric>'
                        velocity = f' dynamics="{round(note.velocity * 100 / 90, 2):g}"'
                        out.append(f"<note{velocity}>{'<chord/>' if index else ''}{pitch}<duration>{duration}</duration>{ties}"
                                   f"<voice>{voice}</voice>{kind}{accidental}{notations}{lyric}</note>")
            out.append("</measure>")
        out.append("</part>")
    out.append("</score-partwise>")
    return "\n".join(out) + "\n"


def sung_track_index(score: Score) -> int | None:
    """The track a singing synthesiser sings: the first with lyrics, else one named like a voice, else the first pitched."""
    pitched = [index for index, track in enumerate(score.tracks) if not track.drum and track.notes]
    for index in pitched:
        if any(note.lyric for note in score.tracks[index].notes):
            return index
    for index in pitched:
        if re.search(r"vocal|voice|sing|lead", score.tracks[index].name, re.I):
            return index
    return pitched[0] if pitched else None
