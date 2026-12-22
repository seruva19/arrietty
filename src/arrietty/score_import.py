"""Reading scores from files: Standard MIDI, ABC (a documented subset of 2.1), MusicXML (partwise, plain or .mxl).

What a score cannot hold is dropped with a warning rather than guessed at: tempo and meter changes after the first,
repeats (read straight through), grace notes, chord symbols that fall between beats, a second tune in an ABC file.

ABC subset: header fields X T M L Q K V; notes with accidentals, octave marks and lengths (`2`, `/`, `//`, `3/2`);
rests `z x` and bar rests `Z X`; chords `[CEG]`; ties `-`; broken rhythm `>` `<`; tuplets `(3` and `(p:q:r`; bar lines
of any kind; chord symbols in quotes; `w:` lyrics (`-`, `_`, `*`, `~`, `|`); inline fields `[K:]` `[L:]` `[V:]`;
`%%MIDI program` and `%%MIDI channel 10`. Decorations, slurs and grace notes are skipped.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from arrietty.score_formats import score_from_midi, signature_alters
from arrietty.score_model import (
    CHORD_PATTERN,
    DEFAULT_PPQ,
    KEY_ALIASES,
    KEY_FIFTHS,
    MAX_BARS,
    MAX_TRACKS,
    Score,
    ScoreError,
    key_name,
    score_from_dict,
)

IMPORT_SUFFIXES = (".mid", ".midi", ".abc", ".musicxml", ".xml", ".mxl")
PPQ = DEFAULT_PPQ


def import_score(filename: str, data: bytes) -> tuple[Score, list[str], str]:
    """(score, warnings, format) of a file's bytes; the format is chosen by content, then by extension."""
    name = filename.lower()
    if data[:4] == b"MThd" or name.endswith((".mid", ".midi")):
        score, warnings = score_from_midi(data)
        return score, warnings, "midi"
    if data[:2] == b"PK" or name.endswith(".mxl"):
        score, warnings = score_from_musicxml(_mxl_root(data))
        return score, warnings, "musicxml"
    head = data[:4096]
    if b"<score-partwise" in head or b"<score-timewise" in head or name.endswith((".musicxml", ".xml")):
        score, warnings = score_from_musicxml(data)
        return score, warnings, "musicxml"
    text = _decode(data)
    if name.endswith(".abc") or re.search(r"^K:", text, re.M):
        score, warnings = score_from_abc(text)
        return score, warnings, "abc"
    raise ScoreError("Unrecognised score file: expected MIDI (.mid), MusicXML (.musicxml, .xml, .mxl) or ABC (.abc)")


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _mxl_root(data: bytes) -> bytes:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ScoreError("The .mxl file is not a readable zip archive") from exc
    with archive:
        names = archive.namelist()
        target = None
        if "META-INF/container.xml" in names:
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            rootfile = next((el for el in container.iter() if _local(el.tag) == "rootfile"), None)
            target = rootfile.get("full-path") if rootfile is not None else None
        if target is None:
            target = next((n for n in names if n.lower().endswith((".musicxml", ".xml")) and not n.startswith("META-INF")), None)
        if target is None or target not in names:
            raise ScoreError("The .mxl archive holds no MusicXML score")
        info = archive.getinfo(target)
        if info.file_size > 32 * 1024 * 1024:
            raise ScoreError("The MusicXML inside the .mxl archive is too large")
        return archive.read(target)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


# ---------------------------------------------------------------------------------------------------------------------
# Shared assembly


@dataclass
class _Track:
    name: str
    program: int = 0
    drum: bool = False
    notes: list[dict[str, Any]] = field(default_factory=list)


def _assemble(*, title: str, tempo: float, meter: tuple[int, int], key: str, tracks: list[_Track],
              chords: list[tuple[int, str]], warnings: list[str], length: int = 0) -> Score:
    """`length` is how far the music runs in ticks, rests included, so trailing empty bars survive."""
    if not 20 <= tempo <= 400:
        warnings.append(f"tempo {tempo:g} was clamped to 20-400")
        tempo = min(400.0, max(20.0, tempo))
    if meter[1] not in (1, 2, 4, 8, 16, 32) or not 1 <= meter[0] <= 32:
        warnings.append(f"meter {meter[0]}/{meter[1]} was replaced with 4/4")
        meter = (4, 4)
    kept = [track for track in tracks if track.notes]
    if len(kept) > MAX_TRACKS:
        warnings.append(f"only the first {MAX_TRACKS} of {len(kept)} tracks were kept")
        kept = kept[:MAX_TRACKS]
    bar = meter[0] * PPQ * 4 // meter[1]
    beat = PPQ * 4 // meter[1]
    chord_items = []
    dropped = 0
    for tick, symbol in sorted(chords):
        if tick % beat:
            dropped += 1
            continue
        chord_items.append({"bar": tick // bar, "beat": (tick % bar) // beat, "symbol": symbol})
    if dropped:
        warnings.append(f"{dropped} chord symbols between beats were dropped")
    for track in kept:
        valid = [note for note in track.notes if 0 <= note["pitch"] <= 127 and note["duration"] >= 1 and note["start"] >= 0]
        if len(valid) != len(track.notes):
            warnings.append(f"{track.name}: {len(track.notes) - len(valid)} notes outside the MIDI range were dropped")
        track.notes = valid
    last = max([note["start"] + note["duration"] for track in kept for note in track.notes] + [1, length])
    if -(-last // bar) > MAX_BARS:
        raise ScoreError(f"The score is longer than {MAX_BARS} bars")
    document = {
        "title": title[:120], "tempo": round(tempo, 3), "meter": list(meter), "key": key, "bars": max(1, -(-last // bar)),
        "tracks": [{"name": (track.name or f"Track {i + 1}")[:64], "program": max(0, min(127, track.program)), "drum": track.drum,
                    "notes": track.notes} for i, track in enumerate(kept)] or [{"name": "Melody", "notes": []}],
        "chords": chord_items,
    }
    return score_from_dict(document)


def _major_fifths(tonic: str) -> int | None:
    name = KEY_ALIASES.get(tonic, tonic)
    return KEY_FIFTHS.get(name)


def _key_from_fifths(fifths: int, minor: bool, warnings: list[str]) -> str:
    if not -7 <= fifths <= 7:
        warnings.append("a key signature beyond seven accidentals was read as C")
        return "Am" if minor else "C"
    return key_name(fifths, minor)


# ---------------------------------------------------------------------------------------------------------------------
# ABC

_MODES = {"": 0, "maj": 0, "major": 0, "ion": 0, "m": -3, "min": -3, "minor": -3, "aeo": -3, "mix": -1, "dor": -2,
          "phr": -4, "lyd": 1, "loc": -5}
_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _abc_key(value: str, warnings: list[str]) -> tuple[str, int]:
    text = value.strip()
    token = text.split()[0] if text else ""
    if not token or token.lower() in {"none", "hp"}:
        return "C", 0
    match = re.match(r"^([A-G][#b]?)([A-Za-z]*)", token)
    if not match:
        warnings.append(f"unreadable key {value!r} was read as C")
        return "C", 0
    tonic, mode = match.group(1), match.group(2).lower()
    if mode not in _MODES and len(token) == len(match.group(0)) and len(text.split()) > 1:
        mode = text.split()[1].lower()
    mode = mode[:3] if mode[:3] in _MODES else mode
    if mode not in _MODES:
        warnings.append(f"key mode {mode!r} was read as major")
        mode = ""
    base = _major_fifths(tonic)
    if base is None:
        warnings.append(f"key {tonic} was read as C")
        return "C", 0
    fifths = base + _MODES[mode]
    minor = _MODES[mode] == -3
    if minor:
        return _key_from_fifths(fifths, True, warnings), fifths
    return _key_from_fifths(fifths, False, warnings), fifths


def _abc_meter(value: str) -> tuple[int, int] | None:
    text = value.strip()
    if text == "C":
        return (4, 4)
    if text == "C|":
        return (2, 2)
    match = re.match(r"^(\d+(?:\+\d+)*)/(\d+)", text)
    if not match:
        return None
    return (sum(int(part) for part in match.group(1).split("+")), int(match.group(2)))


def _abc_tempo(value: str, unit: Fraction) -> float | None:
    match = re.search(r"((?:\d+/\d+\s*)+)=\s*(\d+(?:\.\d+)?)", value)
    if match:
        beat = sum((Fraction(part) for part in match.group(1).split()), Fraction(0))
        return float(match.group(2)) * float(beat / Fraction(1, 4))
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", value)
    if match:
        return float(match.group(1)) * float(unit / Fraction(1, 4))
    return None


@dataclass
class _Voice:
    id: str
    name: str = ""
    program: int = 0
    drum: bool = False
    time: Fraction = Fraction(0)
    bar: int = 0
    accidentals: dict[tuple[str, int], int] = field(default_factory=dict)
    key_alters: dict[str, int] = field(default_factory=dict)
    notes: list[dict[str, Any]] = field(default_factory=list)
    events: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    ties: dict[int, dict[str, Any]] = field(default_factory=dict)
    lyric_from: int = 0
    lyric_used: bool = False
    chords: list[tuple[int, str]] = field(default_factory=list)
    tuplet_left: int = 0
    tuplet_ratio: Fraction = Fraction(1)
    broken_next: Fraction = Fraction(1)
    last_group: list[dict[str, Any]] = field(default_factory=list)
    last_rest: bool = False


def _length(text: str, index: int) -> tuple[Fraction, int]:
    match = re.compile(r"(\d*)(/*)(\d*)").match(text, index)
    num, slashes, den = match.group(1), match.group(2), match.group(3)
    value = Fraction(int(num)) if num else Fraction(1)
    if slashes:
        if den:
            value /= int(den) * (2 ** (len(slashes) - 1))
        else:
            value /= 2 ** len(slashes)
    return value, match.end()


_NOTE = re.compile(r"(\^\^|\^|__|_|=)?([A-Ga-g])([',]*)")


def score_from_abc(text: str) -> tuple[Score, list[str]]:
    warnings: list[str] = []
    title, meter, unit, tempo_text = "", (4, 4), None, None
    key, fifths = "C", 0
    voices: dict[str, _Voice] = {}
    current: _Voice | None = None
    in_body, seen_tune = False, False
    notes_seen: set[str] = set()

    def voice(identifier: str, attributes: str = "") -> _Voice:
        if identifier not in voices:
            voices[identifier] = _Voice(identifier, key_alters=signature_alters(fifths))
        item = voices[identifier]
        name = re.search(r'(?:^|\s)(?:name|nm)="([^"]*)"', attributes) or re.search(r'(?:^|\s)(?:subname|snm)="([^"]*)"', attributes)
        if name and not item.name:
            item.name = name.group(1)
        if re.search(r"clef=(perc|drum)", attributes):
            item.drum = True
        return item

    def warn_once(message: str) -> None:
        if message not in notes_seen:
            notes_seen.add(message)
            warnings.append(message)

    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.rstrip()
        midi = re.match(r"^%%MIDI\s+(program|channel)\s+(\d+)(?:\s+(\d+))?", line)
        if midi:
            target = current if current is not None else (list(voices.values())[-1] if voices else voice("1"))
            if midi.group(1) == "program":
                target.program = int(midi.group(3) or midi.group(2)) if midi.group(3) else int(midi.group(2))
            elif int(midi.group(2)) == 10:
                target.drum = True
            continue
        if line.startswith("%"):
            continue
        line = _strip_comment(line)
        field_match = re.match(r"^([A-Za-z]):(.*)$", line)
        if field_match and (not in_body or field_match.group(1) in "KLMQVwWTPIrX"):
            name, value = field_match.group(1), field_match.group(2)
            if name == "X":
                if seen_tune:
                    warnings.append("only the first tune of the file was read")
                    break
                seen_tune = True
            elif name == "T" and not in_body and not title:
                title = value.strip()
            elif name == "M":
                parsed = _abc_meter(value)
                if parsed is None:
                    warn_once(f"meter {value.strip()!r} was read as 4/4" if value.strip().lower() != "none" else "free meter was read as 4/4")
                elif in_body and parsed != meter:
                    warn_once("meter changes after the first were dropped")
                elif not in_body:
                    meter = parsed
            elif name == "L":
                length = re.match(r"\s*(\d+)/(\d+)", value)
                if length:
                    unit = Fraction(int(length.group(1)), int(length.group(2)))
            elif name == "Q" and not in_body:
                tempo_text = value
            elif name == "K":
                new_key, new_fifths = _abc_key(value, warnings)
                if not in_body:
                    key, fifths = new_key, new_fifths
                    for item in voices.values():
                        item.key_alters = signature_alters(fifths)
                    in_body = True
                else:
                    warn_once("key changes keep their accidentals but the score keeps the first key")
                    if current is not None:
                        current.key_alters = signature_alters(max(-7, min(7, new_fifths)))
                if "clef=perc" in value and current is not None:
                    current.drum = True
            elif name == "V":
                parts = value.strip().split(None, 1)
                if parts:
                    item = voice(parts[0], parts[1] if len(parts) > 1 else "")
                    if in_body:
                        current = item
            elif name == "w" and in_body and current is not None:
                _abc_lyrics(current, value)
            continue
        if not in_body or not line.strip():
            continue
        if current is None:
            current = voice(next(iter(voices)) if voices else "1")
        if unit is None:
            unit = Fraction(1, 16) if Fraction(meter[0], meter[1]) < Fraction(3, 4) else Fraction(1, 8)
        current = _abc_music(line, current, voice, unit, meter, warn_once)
    if not seen_tune and not in_body:
        raise ScoreError("No ABC tune found (expected an X: header and a K: line)")
    unit = unit or Fraction(1, 8)
    tempo = _abc_tempo(tempo_text, unit) if tempo_text else None
    groups: dict[str, _Track] = {}
    chords: list[tuple[int, str]] = []
    for item in voices.values():
        match = re.match(r"^(T\d+)[a-z]$", item.id)
        group = match.group(1) if match else item.id
        track = groups.setdefault(group, _Track(name=item.name or item.id, program=item.program, drum=item.drum))
        track.notes.extend(item.notes)
        if item.chords and not chords:
            chords = item.chords
    length = max((round(item.time) for item in voices.values()), default=0)
    return _assemble(title=title, tempo=tempo or 120.0, meter=meter, key=key, tracks=list(groups.values()),
                     chords=chords, warnings=warnings, length=length), warnings


def _strip_comment(line: str) -> str:
    quoted = False
    for index, char in enumerate(line):
        if char == '"':
            quoted = not quoted
        elif char == "%" and not quoted and (index == 0 or line[index - 1] != "\\"):
            return line[:index].rstrip()
    return line


def _abc_lyrics(item: _Voice, text: str) -> None:
    if item.lyric_used:
        return  # a second w: line under the same music is another verse
    item.lyric_used = True
    tokens: list[str | None] = []  # None skips a note; "|" skips to the next bar
    buffer, previous_hyphen, index = "", False, 0
    while index < len(text):
        char = text[index]
        if char == "\\" and text[index + 1:index + 2] == "-":
            buffer += "-"
            index += 2
            continue
        if char in " \t":
            if buffer:
                tokens.append(buffer)
                buffer = ""
            previous_hyphen = False
        elif char == "-":
            if buffer:
                tokens.append(buffer)
                buffer = ""
            elif previous_hyphen:
                tokens.append(None)
            previous_hyphen = True
        elif char in "_*":
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append(None)
            previous_hyphen = False
        elif char == "|":
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append("|")
            previous_hyphen = False
        elif char == "~":
            buffer += " "
        else:
            buffer += char
            previous_hyphen = False
        index += 1
    if buffer:
        tokens.append(buffer)
    cursor = item.lyric_from
    for token in tokens:
        if cursor >= len(item.events):
            break
        if token == "|":
            bar = item.events[cursor][0]
            while cursor < len(item.events) and item.events[cursor][0] == bar:
                cursor += 1
            continue
        if token is not None:
            item.events[cursor][1]["lyric"] = token[:32]
        cursor += 1


def _abc_music(line: str, item: _Voice, voice, unit: Fraction, meter: tuple[int, int], warn_once) -> _Voice:
    item.lyric_from = len(item.events)
    item.lyric_used = False
    whole = PPQ * 4
    index = 0
    while index < len(line):
        char = line[index]
        if char in " \t`\\y":
            index += 1
        elif char == '"':
            end = line.find('"', index + 1)
            end = len(line) if end < 0 else end
            symbol = line[index + 1:end].strip()
            if symbol and symbol[0] not in "^_<>@" and CHORD_PATTERN.match(symbol):
                item.chords.append((round(item.time), symbol))
            index = end + 1
        elif char in "!+":
            end = line.find(char, index + 1)
            index = len(line) if end < 0 else end + 1
        elif char == "{":
            end = line.find("}", index + 1)
            index = len(line) if end < 0 else end + 1
            warn_once("grace notes were skipped")
        elif char == "[" and re.match(r"\[[A-Za-z]:", line[index:]):
            end = line.find("]", index)
            end = len(line) if end < 0 else end
            name, value = line[index + 1], line[index + 3:end]
            if name == "V":
                parts = value.strip().split(None, 1)
                if parts:
                    item = voice(parts[0], parts[1] if len(parts) > 1 else "")
                    item.lyric_from = len(item.events)
                    item.lyric_used = False
            elif name == "L":
                length = re.match(r"\s*(\d+)/(\d+)", value)
                if length:
                    unit = Fraction(int(length.group(1)), int(length.group(2)))
            elif name == "K":
                warn_once("key changes keep their accidentals but the score keeps the first key")
                item.key_alters = signature_alters(max(-7, min(7, _abc_key(value, [])[1])))
            elif name == "M":
                warn_once("meter changes after the first were dropped")
            index = end + 1
        elif char == "[" and index + 1 < len(line) and line[index + 1].isdigit():
            index += 2
        elif char in "|:" or (char == "[" and line[index + 1:index + 2] == "|"):
            match = re.compile(r"[\[|:\]]+\d*").match(line, index)
            token = match.group(0)
            if ":" in token:
                warn_once("repeats were read straight through, once")
            item.bar += 1
            item.accidentals = {}
            index = match.end()
        elif char == "(":
            match = re.compile(r"\((\d)(?::(\d*))?(?::(\d*))?").match(line, index)
            if match:
                p = int(match.group(1))
                q = int(match.group(2)) if match.group(2) else {2: 3, 3: 2, 4: 3, 6: 2, 8: 3}.get(p, 3 if meter[1] == 8 and meter[0] % 3 == 0 else 2)
                r = int(match.group(3)) if match.group(3) else p
                item.tuplet_ratio, item.tuplet_left = Fraction(q, p), r
                index = match.end()
            else:
                index += 1
        elif char in ")-.~HLMOPSTuvJR":
            index += 1
        elif char in "<>":
            match = re.compile(r"[<>]+").match(line, index)
            count = len(match.group(0))
            longer, shorter = 2 - Fraction(1, 2 ** count), Fraction(1, 2 ** count)
            first, second = (longer, shorter) if char == ">" else (shorter, longer)
            if item.last_group or item.last_rest:
                previous = item.last_group[0]["duration"] if item.last_group else None
                if previous is not None:
                    new = round(previous * first)
                    delta = new - previous
                    for note in item.last_group:
                        note["duration"] = new
                    item.time += delta
            item.broken_next = second
            index = match.end()
        elif char in "zxZX":
            length, end = _length(line, index + 1)
            if char in "ZX":
                ticks = Fraction(meter[0] * whole, meter[1]) * (int(length) if length >= 1 else 1)
                item.bar += max(0, int(length) - 1) if length >= 1 else 0
            else:
                ticks = unit * length * whole * _take_ratio(item)
            item.time += ticks
            item.last_group, item.last_rest = [], True
            index = end
        elif char == "[" or _NOTE.match(line, index):
            group: list[tuple[int, Fraction]] = []
            if char == "[":
                end = line.find("]", index)
                end = len(line) if end < 0 else end
                inner = index + 1
                while inner < end:
                    match = _NOTE.match(line, inner)
                    if not match:
                        inner += 1
                        continue
                    inner_length, inner = _length(line, match.end())
                    group.append((_abc_pitch(match, item), inner_length))
                    if inner < end and line[inner] == "-":
                        inner += 1
                outer, index = _length(line, end + 1)
                durations = [length * outer for _pitch, length in group]
            else:
                match = _NOTE.match(line, index)
                length, index = _length(line, match.end())
                group.append((_abc_pitch(match, item), length))
                durations = [length]
            tie = index < len(line) and line[index] == "-"
            if tie:
                index += 1
            if not group:
                continue
            ratio = _take_ratio(item)
            ticks = unit * durations[0] * whole * ratio
            start = round(item.time)
            made: list[dict[str, Any]] = []
            continued: dict[int, dict[str, Any]] = {}
            new_notes = False
            for pitch, _length_value in group:
                open_note = item.ties.get(pitch)
                if open_note is not None and open_note["start"] + open_note["duration"] == start:
                    open_note["duration"] += round(ticks)
                    continued[pitch] = open_note
                    made.append(open_note)
                else:
                    note = {"pitch": pitch, "start": start, "duration": max(1, round(item.time + ticks) - start), "velocity": 96}
                    item.notes.append(note)
                    made.append(note)
                    new_notes = True
            if new_notes:
                item.events.append((item.bar, next(note for note in made if note not in continued.values())))
            item.ties = {note["pitch"]: note for note in made} if tie else {}
            item.time += ticks
            item.last_group, item.last_rest = made, False
        else:
            warn_once(f"unsupported ABC notation {char!r} was skipped")
            index += 1
    return item


def _take_ratio(item: _Voice) -> Fraction:
    ratio = item.broken_next
    item.broken_next = Fraction(1)
    if item.tuplet_left > 0:
        ratio *= item.tuplet_ratio
        item.tuplet_left -= 1
    return ratio


def _abc_pitch(match: re.Match, item: _Voice) -> int:
    accidental, letter, marks = match.group(1), match.group(2), match.group(3)
    natural = 60 + _STEP[letter.upper()] + (12 if letter.islower() else 0) + 12 * marks.count("'") - 12 * marks.count(",")
    slot = (letter.upper(), natural // 12)
    if accidental:
        alter = {"^": 1, "^^": 2, "_": -1, "__": -2, "=": 0}[accidental]
        item.accidentals[slot] = alter
    else:
        alter = item.accidentals.get(slot, item.key_alters.get(letter.upper(), 0))
    return natural + alter


# ---------------------------------------------------------------------------------------------------------------------
# MusicXML

_QUALITY_OF_KIND = {"major": "", "minor": "m", "dominant": "7", "major-seventh": "maj7", "minor-seventh": "m7", "diminished": "dim",
                    "augmented": "aug", "diminished-seventh": "dim7", "half-diminished": "m7b5", "suspended-fourth": "sus4",
                    "suspended-second": "sus2", "major-sixth": "6", "minor-sixth": "m6", "dominant-ninth": "9",
                    "major-ninth": "maj9", "minor-ninth": "m9", "major-minor": "m(maj7)", "power": "5"}


def score_from_musicxml(data: bytes | str) -> tuple[Score, list[str]]:
    warnings: list[str] = []
    try:
        root = ET.fromstring(data if isinstance(data, bytes) else data.encode("utf-8"))
    except ET.ParseError as exc:
        raise ScoreError(f"The MusicXML is not well-formed: {exc}") from exc
    for element in root.iter():
        element.tag = _local(element.tag)
    if root.tag == "score-timewise":
        raise ScoreError("Timewise MusicXML is not supported; export the score as partwise MusicXML")
    if root.tag != "score-partwise":
        raise ScoreError("Not a MusicXML score (no score-partwise root)")
    title = (root.findtext("work/work-title") or root.findtext("movement-title") or "").strip()
    info: dict[str, dict[str, Any]] = {}
    for part in root.findall("part-list/score-part"):
        program = part.findtext("midi-instrument/midi-program")
        channel = part.findtext("midi-instrument/midi-channel")
        info[part.get("id", "")] = {"name": (part.findtext("part-name") or "").strip(),
                                    "program": int(program) - 1 if program and program.strip().isdigit() else 0,
                                    "drum": channel is not None and channel.strip() == "10"}
    tempo: float | None = None
    meter: tuple[int, int] | None = None
    key: str | None = None
    tracks: list[_Track] = []
    chords: list[tuple[int, str]] = []
    chords_part = -1
    length = 0
    rounded = False
    for part_index, part in enumerate(root.findall("part")):
        meta = info.get(part.get("id", ""), {"name": "", "program": 0, "drum": False})
        track = _Track(name=meta["name"] or f"Part {part_index + 1}", program=max(0, meta["program"]), drum=meta["drum"])
        divisions = 1
        measure_start = Fraction(0)
        open_ties: dict[tuple[str, int], dict[str, Any]] = {}
        for measure in part.findall("measure"):
            position = measure_start
            furthest = measure_start
            last_start = measure_start
            for element in measure:
                tag = element.tag
                if tag == "attributes":
                    if element.findtext("divisions"):
                        divisions = int(element.findtext("divisions"))
                    fifths = element.findtext("key/fifths")
                    if fifths is not None:
                        found = _key_from_fifths(int(fifths), (element.findtext("key/mode") or "").strip() == "minor", warnings)
                        if key is None:
                            key = found
                        elif found != key and part_index == 0:
                            warnings.append("key changes after the first were dropped")
                    beats, beat_type = element.findtext("time/beats"), element.findtext("time/beat-type")
                    if beats and beat_type:
                        value = (sum(int(b) for b in beats.split("+")), int(beat_type))
                        if meter is None:
                            meter = value
                        elif value != meter and part_index == 0:
                            warnings.append("meter changes after the first were dropped")
                    if element.findtext("clef/sign") == "percussion":
                        track.drum = True
                elif tag in ("direction", "sound"):
                    sound = element if tag == "sound" else element.find("sound")
                    if sound is not None and sound.get("tempo"):
                        value = float(sound.get("tempo"))
                        if tempo is None:
                            tempo = value
                        elif abs(value - tempo) > 0.01 and "tempo changes after the first were dropped" not in warnings:
                            warnings.append("tempo changes after the first were dropped")
                elif tag == "harmony":
                    # Chord symbols come from the first part that carries any.
                    symbol = _harmony_symbol(element)
                    offset = Fraction(int(element.findtext("offset") or 0), divisions)
                    if symbol and (not chords or chords_part == part_index):
                        chords_part = part_index
                        chords.append((round((position + offset) * PPQ), symbol))
                elif tag == "backup":
                    position -= Fraction(int(element.findtext("duration") or 0), divisions)
                elif tag == "forward":
                    position += Fraction(int(element.findtext("duration") or 0), divisions)
                elif tag == "note":
                    if element.find("grace") is not None or element.find("cue") is not None:
                        continue
                    duration = Fraction(int(element.findtext("duration") or 0), divisions)
                    start = last_start if element.find("chord") is not None else position
                    if element.find("chord") is None:
                        last_start = position
                        position += duration
                    furthest = max(furthest, position)
                    if element.find("rest") is not None:
                        continue
                    pitch = _xml_pitch(element)
                    if element.find("unpitched") is not None:
                        track.drum = True
                    if pitch is None:
                        continue
                    ticks_start, ticks_end = start * PPQ, (start + duration) * PPQ
                    rounded = rounded or ticks_start.denominator != 1 or ticks_end.denominator != 1
                    begin, end = round(ticks_start), round(ticks_end)
                    ties = {tie.get("type") for tie in element.findall("tie")} | {tie.get("type") for tie in element.findall("notations/tied")}
                    voice = element.findtext("voice") or "1"
                    slot = (voice, pitch)
                    held = open_ties.get(slot)
                    if "stop" in ties and held is not None and held["start"] + held["duration"] == begin:
                        held["duration"] = end - held["start"]
                        note = held
                    else:
                        dynamics = element.get("dynamics")
                        velocity = round(float(dynamics) * 90 / 100) if dynamics else 96
                        note = {"pitch": pitch, "start": begin, "duration": max(1, end - begin),
                                "velocity": max(1, min(127, velocity))}
                        lyric = element.findtext("lyric/text")
                        if lyric and lyric.strip():
                            note["lyric"] = lyric.strip()[:32]
                        track.notes.append(note)
                    if "start" in ties:
                        open_ties[slot] = note
                    else:
                        open_ties.pop(slot, None)
            measure_start = max(furthest, position)
        tracks.append(track)
        length = max(length, round(measure_start * PPQ))
    if rounded:
        warnings.append(f"note times finer than 1/{PPQ} of a quarter were rounded")
    return _assemble(title=title, tempo=tempo or 120.0, meter=meter or (4, 4), key=key or "C", tracks=tracks,
                     chords=chords, warnings=warnings, length=length), warnings


def _xml_pitch(element: ET.Element) -> int | None:
    pitch = element.find("pitch")
    if pitch is not None:
        step, octave = pitch.findtext("step"), pitch.findtext("octave")
        if step not in _STEP or octave is None:
            return None
        alter = round(float(pitch.findtext("alter") or 0))
        return 12 * (int(octave) + 1) + _STEP[step] + alter
    unpitched = element.find("unpitched")
    if unpitched is not None:
        step, octave = unpitched.findtext("display-step"), unpitched.findtext("display-octave")
        if step in _STEP and octave is not None:
            return 12 * (int(octave) + 1) + _STEP[step]
    return None


def _harmony_symbol(element: ET.Element) -> str | None:
    step = element.findtext("root/root-step")
    if step not in _STEP:
        return None
    alter = round(float(element.findtext("root/root-alter") or 0))
    kind = element.find("kind")
    quality = ""
    if kind is not None:
        quality = kind.get("text") if kind.get("text") is not None else _QUALITY_OF_KIND.get((kind.text or "").strip(), "")
    symbol = step + {1: "#", -1: "b"}.get(alter, "") + quality
    bass = element.findtext("bass/bass-step")
    if bass in _STEP:
        symbol += "/" + bass + {1: "#", -1: "b"}.get(round(float(element.findtext("bass/bass-alter") or 0)), "")
    return symbol if CHORD_PATTERN.match(symbol) else None
