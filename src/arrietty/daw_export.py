"""DAW Project Exporter (.dawproject v1.0 & REAPER .rpp) with Zip-Slip & path containment checks."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import soundfile as sf

from arrietty.config_base import ConfigError
from arrietty.upstream_prepare import validate_project_contained_path

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_UNSAFE_XML_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class DawAudioClip:
    name: str
    audio_path: Path
    start_sec: float = 0.0
    offset_sec: float = 0.0
    duration_sec: float | None = None
    fade_in_sec: float = 0.0
    fade_out_sec: float = 0.0
    gain_db: float = 0.0


@dataclass(frozen=True, slots=True)
class DawStemTrack:
    name: str
    audio_path: Path
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    start_sec: float = 0.0
    clips: tuple[DawAudioClip, ...] = ()
    volume_automation: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class DawMidiTrack:
    name: str
    midi_path: Path
    start_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class DawMarker:
    name: str
    time_sec: float
    color: str = "#38bdf8"


@dataclass(frozen=True, slots=True)
class DawProjectSpec:
    title: str
    bpm: float = 120.0
    time_sig_num: int = 4
    time_sig_den: int = 4
    artist: str = ""
    audio_tracks: tuple[DawStemTrack, ...] = ()
    midi_tracks: tuple[DawMidiTrack, ...] = ()
    markers: tuple[DawMarker, ...] = ()


_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        *(f"COM{sup}" for sup in ("\u00b9", "\u00b2", "\u00b3")),
        *(f"LPT{sup}" for sup in ("\u00b9", "\u00b2", "\u00b3")),
    }
)


def _sanitize_filename(name: str, default_ext: str = "") -> str:
    base = Path(name).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = f"media{default_ext}"
    stem, ext = os.path.splitext(cleaned)
    first_component = cleaned.split(".", 1)[0].rstrip(" .").upper()
    if first_component in _WINDOWS_RESERVED_STEMS:
        cleaned = f"media_{cleaned}"
        stem, ext = os.path.splitext(cleaned)
    if default_ext and not cleaned.lower().endswith(default_ext.lower()):
        if not ext:
            cleaned = f"{stem}{default_ext}"
    return cleaned


def _disambiguate_filename(path: Path, used: set[str], default_ext: str = "") -> str:
    candidate = _sanitize_filename(path.name, default_ext=default_ext)
    if candidate.lower() not in used:
        used.add(candidate.lower())
        return candidate
    stem, ext = os.path.splitext(candidate)
    idx = 2
    while True:
        alt = f"{stem}_{idx}{ext}"
        if alt.lower() not in used:
            used.add(alt.lower())
            return alt
        idx += 1


def _read_vlq(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        if offset >= len(data):
            raise ValueError("Truncated MIDI VLQ")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            return value, offset
    raise ValueError("MIDI VLQ exceeded 4 bytes")


def midi_duration_seconds(midi_path: Path, *, fallback_bpm: float = 120.0) -> float:
    """Parse a Standard MIDI File (Format 0/1) and return its exact duration in seconds."""
    raw = Path(midi_path).read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ConfigError(f"Not a valid Standard MIDI File: {midi_path}")
    header_len, _fmt, n_tracks, division = struct.unpack(">IHHH", raw[4:14])
    if header_len < 6:
        raise ConfigError(f"Invalid MIDI header length: {header_len}")
    if division & 0x8000:
        # SMPTE timecode division
        fps = -(struct.unpack("b", bytes([(division >> 8) & 0xFF]))[0])
        ticks_per_frame = division & 0xFF
        ticks_per_sec = float(fps * ticks_per_frame) if (fps > 0 and ticks_per_frame > 0) else 480.0
    else:
        ticks_per_sec = 0.0
    tpq = max(1, division & 0x7FFF)

    offset = 8 + header_len
    tempo_events: list[tuple[int, int]] = [(0, int(round(60_000_000.0 / max(1.0, fallback_bpm))))]
    max_tick = 0

    for _ in range(n_tracks):
        if offset + 8 > len(raw):
            break
        chunk_id = raw[offset : offset + 4]
        chunk_len = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
        offset += 8
        track_end = min(len(raw), offset + chunk_len)
        if chunk_id != b"MTrk":
            offset = track_end
            continue

        pos = offset
        tick = 0
        running_status = 0
        while pos < track_end:
            delta, pos = _read_vlq(raw, pos)
            tick += delta
            if pos >= track_end:
                break
            status = raw[pos]
            if status < 0x80:
                if running_status == 0:
                    raise ConfigError("MIDI running status used before status byte")
                status = running_status
            else:
                pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if pos >= track_end:
                    break
                meta_type = raw[pos]
                pos += 1
                meta_len, pos = _read_vlq(raw, pos)
                meta_data = raw[pos : pos + meta_len]
                pos += meta_len
                if meta_type == 0x51 and len(meta_data) == 3:
                    us_per_beat = (meta_data[0] << 16) | (meta_data[1] << 8) | meta_data[2]
                    if us_per_beat > 0:
                        tempo_events.append((tick, us_per_beat))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                sysex_len, pos = _read_vlq(raw, pos)
                pos += sysex_len
            else:
                msg_type = status & 0xF0
                data_bytes = 1 if msg_type in (0xC0, 0xD0) else 2
                pos += data_bytes
        if tick > max_tick:
            max_tick = tick
        offset = track_end

    if max_tick <= 0:
        return 0.0
    if ticks_per_sec > 0.0:
        return float(max_tick) / ticks_per_sec

    # Integrate piecewise tempo segments
    # Keep the latest tempo at tick 0 if file explicitly declared one at tick 0
    explicit_zero = [us for t, us in tempo_events[1:] if t == 0]
    initial_us = explicit_zero[-1] if explicit_zero else tempo_events[0][1]
    ordered = sorted([(t, us) for t, us in tempo_events[1:] if t > 0], key=lambda item: item[0])

    total_sec = 0.0
    prev_tick = 0
    cur_us = initial_us
    for t_tick, new_us in ordered:
        if t_tick >= max_tick:
            break
        total_sec += ((t_tick - prev_tick) / float(tpq)) * (cur_us / 1_000_000.0)
        prev_tick = t_tick
        cur_us = new_us
    total_sec += ((max_tick - prev_tick) / float(tpq)) * (cur_us / 1_000_000.0)
    return float(total_sec)


def _audio_duration_seconds(audio_path: Path) -> tuple[float, int, int]:
    info = sf.info(str(audio_path))
    dur = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
    return dur, int(info.samplerate), int(info.channels)


def _validate_spec_paths(spec: DawProjectSpec, project_root: Path | None) -> None:
    if spec.bpm <= 0 or not math.isfinite(spec.bpm):
        raise ConfigError(f"Invalid BPM: {spec.bpm!r}")
    if spec.time_sig_num <= 0 or spec.time_sig_den <= 0:
        raise ConfigError(f"Invalid time signature: {spec.time_sig_num}/{spec.time_sig_den}")
    for track in spec.audio_tracks:
        p = Path(track.audio_path)
        if project_root is not None:
            p = validate_project_contained_path(p, project_root, label=f"Audio track {track.name!r}")
        if not p.is_file():
            raise ConfigError(f"Audio track file not found: {p}")
        for c_idx, clip in enumerate(track.clips):
            cp = Path(clip.audio_path)
            if project_root is not None:
                cp = validate_project_contained_path(
                    cp, project_root, label=f"Audio clip {track.name!r}[{c_idx}]"
                )
            if not cp.is_file():
                raise ConfigError(f"Audio clip file not found: {cp}")
    for track in spec.midi_tracks:
        p = Path(track.midi_path)
        if project_root is not None:
            p = validate_project_contained_path(p, project_root, label=f"MIDI track {track.name!r}")
        if not p.is_file():
            raise ConfigError(f"MIDI track file not found: {p}")


def _check_safe_zip_member(member_name: str) -> None:
    if not member_name or "\x00" in member_name:
        raise ValueError(f"Invalid zip entry name: {member_name!r}")
    if member_name.startswith("/") or member_name.startswith("\\"):
        raise ValueError(f"Absolute path in zip entry rejected: {member_name!r}")
    normalized = member_name.replace("\\", "/")
    parts = normalized.split("/")
    if any(part == ".." for part in parts):
        raise ValueError(f"Zip-Slip path traversal entry rejected: {member_name!r}")
    if ":" in parts[0]:
        raise ValueError(f"Drive-letter zip entry rejected: {member_name!r}")


def _parse_xml_safe(raw_bytes: bytes, *, label: str) -> ET.Element:
    if _UNSAFE_XML_DECL_RE.search(raw_bytes):
        raise ValueError(f"Disallowed XML DOCTYPE/ENTITY declaration in {label}")
    try:
        return ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed XML in {label}: {exc}") from exc


def export_dawproject(spec: DawProjectSpec, output_path: Path, *, project_root: Path | None = None) -> Path:
    """Export ``spec`` to a self-contained `.dawproject` v1.0 ZIP archive."""
    _validate_spec_paths(spec, project_root)
    out = (
        validate_project_contained_path(output_path, project_root, label="DAW project output")
        if project_root is not None
        else Path(output_path).resolve()
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    # Build metadata.xml
    meta_root = ET.Element("MetaData")
    ET.SubElement(meta_root, "Title").text = spec.title or "Untitled"
    if spec.artist:
        ET.SubElement(meta_root, "Artist").text = spec.artist
    ET.SubElement(meta_root, "Comment").text = "Exported by Arrietty Studio"

    # Build project.xml
    from arrietty import __version__

    app_version = __version__ if __version__ != "0.0.0+unknown" else "unknown"
    proj_root = ET.Element("Project", {"version": "1.0"})
    ET.SubElement(proj_root, "Application", {"name": "Arrietty", "version": app_version})
    transport = ET.SubElement(proj_root, "Transport")
    ET.SubElement(
        transport,
        "Tempo",
        {"id": "tempo", "unit": "bpm", "value": f"{float(spec.bpm):.6g}"},
    )
    ET.SubElement(
        transport,
        "TimeSignature",
        {
            "id": "timesig",
            "numerator": str(int(spec.time_sig_num)),
            "denominator": str(int(spec.time_sig_den)),
        },
    )

    structure = ET.SubElement(proj_root, "Structure")
    arrangement = ET.SubElement(proj_root, "Arrangement", {"id": "arr1"})
    lanes = ET.SubElement(arrangement, "Lanes", {"timeUnit": "seconds"})

    used_names: set[str] = set()
    embedded_files: list[tuple[str, Path]] = []
    embedded_by_src: dict[Path, str] = {}

    def _register_media(src_path: Path, folder: str, default_ext: str) -> str:
        key = src_path.resolve()
        if key in embedded_by_src:
            return embedded_by_src[key]
        arc_filename = _disambiguate_filename(src_path, used_names, default_ext=default_ext)
        arc_rel = f"{folder}/{arc_filename}"
        embedded_files.append((arc_rel, src_path))
        embedded_by_src[key] = arc_rel
        return arc_rel

    def _db_to_lin_muted(db: float) -> float:
        val = float(db)
        return 0.0 if val <= -59.5 else float(10.0 ** (val / 20.0))

    for idx, track in enumerate(spec.audio_tracks, start=1):
        src_path = (
            validate_project_contained_path(track.audio_path, project_root, label=f"Audio track {track.name!r}")
            if project_root is not None
            else Path(track.audio_path).resolve()
        )
        dur_sec, sr, channels = _audio_duration_seconds(src_path)

        track_id = f"audio_track_{idx}"
        vol_param_id = f"vol_t{idx}"
        t_el = ET.SubElement(
            structure,
            "Track",
            {"id": track_id, "name": track.name, "contentType": "audio", "loaded": "true"},
        )
        ch_el = ET.SubElement(t_el, "Channel", {"id": f"ch_{track_id}", "audioChannels": str(channels)})
        linear_gain = _db_to_lin_muted(track.gain_db)
        ET.SubElement(ch_el, "Volume", {"id": vol_param_id, "unit": "linear", "value": f"{linear_gain:.6f}"})
        ET.SubElement(ch_el, "Pan", {"unit": "normalized", "value": f"{max(-1.0, min(1.0, float(track.pan))):.4f}"})
        ET.SubElement(ch_el, "Mute", {"value": "true" if track.mute else "false"})

        lane_el = ET.SubElement(lanes, "Lanes", {"track": track_id})
        clips_el = ET.SubElement(lane_el, "Clips")
        if track.clips:
            for clip in track.clips:
                c_src = (
                    validate_project_contained_path(clip.audio_path, project_root, label=f"Audio clip {clip.name!r}")
                    if project_root is not None
                    else Path(clip.audio_path).resolve()
                )
                c_file_dur, c_sr, c_ch = _audio_duration_seconds(c_src)
                c_dur = float(clip.duration_sec) if clip.duration_sec is not None else max(0.0, c_file_dur - float(clip.offset_sec))
                c_arc_rel = _register_media(c_src, "audio", ".wav")
                clip_attrs: dict[str, str] = {
                    "name": clip.name,
                    "time": f"{float(clip.start_sec):.6g}",
                    "duration": f"{c_dur:.6g}",
                    "playStart": f"{float(clip.offset_sec):.6g}",
                    "fadeInTime": f"{float(clip.fade_in_sec):.6g}",
                    "fadeOutTime": f"{float(clip.fade_out_sec):.6g}",
                }
                clip_el = ET.SubElement(clips_el, "Clip", clip_attrs)
                audio_el = ET.SubElement(
                    clip_el,
                    "Audio",
                    {
                        "sampleRate": str(c_sr),
                        "channels": str(c_ch),
                        "duration": f"{c_file_dur:.6f}",
                    },
                )
                ET.SubElement(audio_el, "File", {"path": c_arc_rel, "external": "false"})
        else:
            arc_rel = _register_media(src_path, "audio", ".wav")
            clip_el = ET.SubElement(
                clips_el,
                "Clip",
                {
                    "name": track.name,
                    "time": f"{float(track.start_sec):.6f}",
                    "duration": f"{dur_sec:.6f}",
                },
            )
            audio_el = ET.SubElement(
                clip_el,
                "Audio",
                {
                    "sampleRate": str(sr),
                    "channels": str(channels),
                    "duration": f"{dur_sec:.6f}",
                },
            )
            ET.SubElement(audio_el, "File", {"path": arc_rel, "external": "false"})

        if track.volume_automation:
            pts_el = ET.SubElement(lane_el, "Points", {"unit": "linear"})
            ET.SubElement(pts_el, "Target", {"parameter": vol_param_id})
            for t_sec, db_val in track.volume_automation:
                ET.SubElement(
                    pts_el,
                    "RealPoint",
                    {
                        "time": f"{float(t_sec):.6g}",
                        "value": f"{_db_to_lin_muted(db_val):.6f}",
                    },
                )

    for idx, mtrack in enumerate(spec.midi_tracks, start=1):
        src_path = (
            validate_project_contained_path(mtrack.midi_path, project_root, label=f"MIDI track {mtrack.name!r}")
            if project_root is not None
            else Path(mtrack.midi_path).resolve()
        )
        dur_sec = midi_duration_seconds(src_path, fallback_bpm=spec.bpm)
        arc_filename = _disambiguate_filename(src_path, used_names, default_ext=".mid")
        arc_rel = f"midi/{arc_filename}"
        embedded_files.append((arc_rel, src_path))

        track_id = f"midi_track_{idx}"
        ET.SubElement(
            structure,
            "Track",
            {"id": track_id, "name": mtrack.name, "contentType": "notes", "loaded": "true"},
        )
        lane_el = ET.SubElement(lanes, "Lanes", {"track": track_id})
        clips_el = ET.SubElement(lane_el, "Clips")
        clip_el = ET.SubElement(
            clips_el,
            "Clip",
            {
                "name": mtrack.name,
                "time": f"{float(mtrack.start_sec):.6f}",
                "duration": f"{dur_sec:.6f}",
            },
        )
        notes_el = ET.SubElement(clip_el, "Notes")
        ET.SubElement(notes_el, "File", {"path": arc_rel, "external": "false"})

    if spec.markers:
        markers_el = ET.SubElement(arrangement, "Markers")
        for idx, marker in enumerate(spec.markers, start=1):
            ET.SubElement(
                markers_el,
                "Marker",
                {
                    "id": f"marker_{idx}",
                    "name": marker.name,
                    "time": f"{float(marker.time_sec):.6f}",
                    "color": marker.color,
                },
            )

    meta_bytes = ET.tostring(meta_root, encoding="utf-8", xml_declaration=True)
    proj_bytes = ET.tostring(proj_root, encoding="utf-8", xml_declaration=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".dawproj-", suffix=".tmp", dir=str(out.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("metadata.xml", meta_bytes)
            zf.writestr("project.xml", proj_bytes)
            for arc_rel, src_path in embedded_files:
                zf.write(src_path, arcname=arc_rel)
        os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return out


def validate_dawproject(zip_path: Path) -> dict[str, Any]:
    """Validate a `.dawproject` archive for Zip-Slip safety, XML structure, and media integrity."""
    path = Path(zip_path)
    if not path.is_file():
        raise ConfigError(f".dawproject file not found: {path}")

    with zipfile.ZipFile(path, "r") as zf:
        entries = zf.namelist()
        for entry in entries:
            _check_safe_zip_member(entry)
        entry_set = set(entries)
        if "project.xml" not in entry_set:
            raise ValueError("Missing required project.xml in .dawproject archive")
        if "metadata.xml" not in entry_set:
            raise ValueError("Missing required metadata.xml in .dawproject archive")

        _parse_xml_safe(zf.read("metadata.xml"), label="metadata.xml")
        proj = _parse_xml_safe(zf.read("project.xml"), label="project.xml")
        if proj.tag != "Project":
            raise ValueError(f"Expected <Project> root in project.xml, got <{proj.tag}>")

        audio_tracks = 0
        midi_tracks = 0
        for track in proj.findall("./Structure/Track"):
            ctype = track.attrib.get("contentType", "")
            if ctype == "audio":
                audio_tracks += 1
            elif ctype == "notes":
                midi_tracks += 1

        markers = proj.findall("./Arrangement/Markers/Marker")
        referenced_media: list[str] = []
        for file_el in proj.findall(".//File"):
            rel = file_el.attrib.get("path", "")
            _check_safe_zip_member(rel)
            if rel not in entry_set:
                raise ValueError(f"Referenced media file missing from archive: {rel!r}")
            referenced_media.append(rel)

    return {
        "valid": True,
        "format": "dawproject",
        "version": proj.attrib.get("version", "1.0"),
        "audio_track_count": audio_tracks,
        "midi_track_count": midi_tracks,
        "marker_count": len(markers),
        "referenced_media": referenced_media,
        "entries": entries,
    }


def _rpp_escape(text: str) -> str:
    return str(text).replace('"', "'").replace("\r", " ").replace("\n", " ")


def export_reaper_rpp(
    spec: DawProjectSpec,
    output_path: Path,
    *,
    bundle_zip: bool = False,
    project_root: Path | None = None,
) -> Path:
    """Export ``spec`` to a REAPER `.rpp` project + sibling `media/` directory (or optional bundle zip)."""
    _validate_spec_paths(spec, project_root)
    out = (
        validate_project_contained_path(output_path, project_root, label="REAPER RPP output")
        if project_root is not None
        else Path(output_path).resolve()
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    media_dir = out.parent / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    lines: list[str] = [
        '<REAPER_PROJECT 0.1 "7.0/Arrietty" 0',
        f'  TITLE "{_rpp_escape(spec.title or "Untitled")}"',
        f"  TEMPO {float(spec.bpm):.6g} {int(spec.time_sig_num)} {int(spec.time_sig_den)}",
    ]

    for idx, marker in enumerate(spec.markers, start=1):
        lines.append(f'  MARKER {idx} {float(marker.time_sec):.6f} "{_rpp_escape(marker.name)}" 0 0 1 R')

    copied_media: list[tuple[str, Path]] = []
    copied_by_src: dict[Path, str] = {}

    def _copy_media(src_path: Path, default_ext: str) -> str:
        key = src_path.resolve()
        if key in copied_by_src:
            return copied_by_src[key]
        fname = _disambiguate_filename(src_path, used_names, default_ext=default_ext)
        dest_media = media_dir / fname
        shutil.copy2(src_path, dest_media)
        rel_media = f"media/{fname}"
        copied_media.append((rel_media, dest_media))
        copied_by_src[key] = rel_media
        return rel_media

    def _db_to_lin_muted_rpp(db: float) -> float:
        val = float(db)
        return 0.0 if val <= -59.5 else float(10.0 ** (val / 20.0))

    for track in spec.audio_tracks:
        src_path = (
            validate_project_contained_path(track.audio_path, project_root, label=f"Audio track {track.name!r}")
            if project_root is not None
            else Path(track.audio_path).resolve()
        )
        linear_gain = _db_to_lin_muted_rpp(track.gain_db)
        pan = max(-1.0, min(1.0, float(track.pan)))
        mute_int = 1 if track.mute else 0
        lines.extend(
            [
                "  <TRACK",
                f'    NAME "{_rpp_escape(track.name)}"',
                f"    VOLPAN {linear_gain:.6f} {pan:.4f} -1 -1 1",
                f"    MUTESOLO {mute_int} 0 0",
            ]
        )
        if track.volume_automation:
            lines.append("    <VOLENV2>")
            lines.append("      ACT 1 -1")
            lines.append("      VIS 1 1 1")
            for t_sec, db_val in track.volume_automation:
                lines.append(f"      PT {float(t_sec):.6g} {_db_to_lin_muted_rpp(db_val):.6f} 0")
            lines.append("    >")

        if track.clips:
            for clip in track.clips:
                c_src = (
                    validate_project_contained_path(clip.audio_path, project_root, label=f"Audio clip {clip.name!r}")
                    if project_root is not None
                    else Path(clip.audio_path).resolve()
                )
                c_file_dur, _sr, _ch = _audio_duration_seconds(c_src)
                c_dur = float(clip.duration_sec) if clip.duration_sec is not None else max(0.0, c_file_dur - float(clip.offset_sec))
                rel_media = _copy_media(c_src, ".wav")
                clip_lin = _db_to_lin_muted_rpp(clip.gain_db)
                lines.extend(
                    [
                        "    <ITEM",
                        f"      POSITION {float(clip.start_sec):.6f}",
                        f"      LENGTH {c_dur:.6f}",
                        f"      SOFFS {float(clip.offset_sec):.6g}",
                        f"      FADEIN 1 {float(clip.fade_in_sec):.6f} 0 1 0 0 0",
                        f"      FADEOUT 1 {float(clip.fade_out_sec):.6f} 0 1 0 0 0",
                        f"      VOLPAN {clip_lin:.6f} 0 1 -1",
                        f'      NAME "{_rpp_escape(clip.name)}"',
                        "      <SOURCE WAVE",
                        f'        FILE "{rel_media}"',
                        "      >",
                        "    >",
                    ]
                )
        else:
            dur_sec, _sr, _ch = _audio_duration_seconds(src_path)
            rel_media = _copy_media(src_path, ".wav")
            lines.extend(
                [
                    "    <ITEM",
                    f"      POSITION {float(track.start_sec):.6f}",
                    f"      LENGTH {dur_sec:.6f}",
                    f'      NAME "{_rpp_escape(track.name)}"',
                    "      <SOURCE WAVE",
                    f'        FILE "{rel_media}"',
                    "      >",
                    "    >",
                ]
            )
        lines.append("  >")

    for mtrack in spec.midi_tracks:
        src_path = (
            validate_project_contained_path(mtrack.midi_path, project_root, label=f"MIDI track {mtrack.name!r}")
            if project_root is not None
            else Path(mtrack.midi_path).resolve()
        )
        dur_sec = midi_duration_seconds(src_path, fallback_bpm=spec.bpm)
        fname = _disambiguate_filename(src_path, used_names, default_ext=".mid")
        dest_media = media_dir / fname
        shutil.copy2(src_path, dest_media)
        rel_media = f"media/{fname}"
        copied_media.append((rel_media, dest_media))

        lines.extend(
            [
                "  <TRACK",
                f'    NAME "{_rpp_escape(mtrack.name)}"',
                "    VOLPAN 1.000000 0.0000 -1 -1 1",
                "    MUTESOLO 0 0 0",
                "    <ITEM",
                f"      POSITION {float(mtrack.start_sec):.6f}",
                f"      LENGTH {dur_sec:.6f}",
                f'      NAME "{_rpp_escape(mtrack.name)}"',
                "      <SOURCE MIDI",
                f'        FILE "{rel_media}"',
                "      >",
                "    >",
                "  >",
            ]
        )

    lines.append(">")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if bundle_zip:
        zip_out = out.with_suffix(".rpp.zip")
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out, arcname=out.name)
            for rel_media, media_file in copied_media:
                zf.write(media_file, arcname=rel_media)
        return zip_out

    return out


def validate_rpp(rpp_path: Path) -> dict[str, Any]:
    """Validate REAPER `.rpp` block balance, track/marker counts, and referenced media files."""
    path = Path(rpp_path)
    if not path.is_file():
        raise ConfigError(f".rpp file not found: {path}")

    text = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or not lines[0].startswith("<REAPER_PROJECT"):
        raise ValueError("Invalid .rpp file: missing <REAPER_PROJECT header")

    depth = 0
    track_count = 0
    marker_count = 0
    media_files: list[str] = []
    file_re = re.compile(r'^FILE\s+"([^"]+)"$')

    base_dir = path.parent.resolve()
    for line in lines:
        if line.startswith("<"):
            depth += 1
            if line == "<TRACK" or line.startswith("<TRACK "):
                track_count += 1
        elif line == ">":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced closing '>' in .rpp file")
        elif line.startswith("MARKER "):
            marker_count += 1
        else:
            m = file_re.match(line)
            if m:
                rel = m.group(1)
                _check_safe_zip_member(rel)
                resolved_media = (base_dir / rel).resolve()
                if not resolved_media.is_relative_to(base_dir) or not resolved_media.is_file():
                    raise ValueError(f"Referenced REAPER media file missing or outside project dir: {rel!r}")
                media_files.append(rel)

    if depth != 0:
        raise ValueError(f"Unbalanced blocks in .rpp file (remaining depth={depth})")

    return {
        "valid": True,
        "format": "rpp",
        "track_count": track_count,
        "marker_count": marker_count,
        "media_files": media_files,
    }


def daw_document_to_export_spec(
    doc: Any,
    project_root: Path,
) -> tuple[DawProjectSpec, tuple[str, ...]]:
    """Convert an ``arrietty.daw.v1`` ``DawProjectDocument`` to ``DawProjectSpec`` + lossy notes."""
    from arrietty.daw_project import DawProjectDocument, resolve_project_read_path

    if not isinstance(doc, DawProjectDocument):
        raise ConfigError("Expected a DawProjectDocument")

    audio_tracks: list[DawStemTrack] = []
    midi_tracks: list[DawMidiTrack] = []
    notes: list[str] = []

    for trk in doc.tracks:
        if trk.kind == "send_return":
            notes.append(f"Excluded send_return bus track {trk.name!r} ({trk.send_bus}) from DAW export.")
            continue

        strip = trk.channel_strip
        if (
            abs(strip.eq_low_db) > 1e-4
            or abs(strip.eq_mid_db) > 1e-4
            or abs(strip.eq_high_db) > 1e-4
            or strip.comp_ratio > 1.0
        ):
            notes.append(f"Channel EQ/Compressor on track {trk.name!r} excluded from DAW export.")
        if trk.sends.reverb_db > -59.5 or trk.sends.delay_db > -59.5:
            notes.append(f"Reverb/Delay sends on track {trk.name!r} excluded from DAW export.")

        vol_auto: tuple[tuple[float, float], ...] = ()
        for lane in trk.automation_lanes:
            if lane.param_id == "volume":
                vol_auto = lane.points
            else:
                notes.append(f"Automation lane {lane.param_id!r} on track {trk.name!r} excluded from DAW export.")

        if trk.kind == "audio":
            export_clips: list[DawAudioClip] = []
            for clip in trk.clips:
                if len(clip.takes) > 1:
                    notes.append(
                        f"Inactive takes on clip {clip.name!r} ({len(clip.takes) - 1} inactive) excluded from DAW export."
                    )
                active = clip.active_take
                if active is None or not active.audio_path:
                    notes.append(f"Empty audio clip {clip.name!r} on track {trk.name!r} skipped in DAW export.")
                    continue
                resolved = resolve_project_read_path(project_root, doc.slug, active.audio_path)
                export_clips.append(
                    DawAudioClip(
                        name=clip.name,
                        audio_path=resolved,
                        start_sec=clip.start_sec,
                        offset_sec=clip.offset_sec,
                        duration_sec=clip.duration_sec,
                        fade_in_sec=clip.fade_in_sec,
                        fade_out_sec=clip.fade_out_sec,
                        gain_db=clip.gain_db,
                    )
                )
            if export_clips:
                audio_tracks.append(
                    DawStemTrack(
                        name=trk.name,
                        audio_path=export_clips[0].audio_path,
                        gain_db=trk.gain_db,
                        pan=trk.pan,
                        mute=trk.mute,
                        start_sec=export_clips[0].start_sec,
                        clips=tuple(export_clips),
                        volume_automation=vol_auto,
                    )
                )
        elif trk.kind == "midi":
            for clip in trk.clips:
                if len(clip.takes) > 1:
                    notes.append(
                        f"Inactive takes on MIDI clip {clip.name!r} excluded from DAW export."
                    )
                active = clip.active_take
                if active is not None and active.midi_path:
                    resolved = resolve_project_read_path(project_root, doc.slug, active.midi_path)
                    midi_tracks.append(DawMidiTrack(name=clip.name, midi_path=resolved, start_sec=clip.start_sec))
                elif active is not None and active.notes:
                    notes.append(
                        f"Inline MIDI notes on clip {clip.name!r} without .mid file excluded from DAW export."
                    )

    markers = tuple(
        DawMarker(name=m.name, time_sec=m.time_sec, color=m.color)
        for m in doc.markers
    )
    spec = DawProjectSpec(
        title=doc.title,
        bpm=doc.bpm,
        time_sig_num=doc.time_sig_num,
        time_sig_den=doc.time_sig_den,
        audio_tracks=tuple(audio_tracks),
        midi_tracks=tuple(midi_tracks),
        markers=markers,
    )
    return spec, tuple(notes)
