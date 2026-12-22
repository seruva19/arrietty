from __future__ import annotations

import csv
import errno
import hashlib
import io
import json
import os
import re
import stat
import struct
import uuid
import wave
from collections import Counter
from pathlib import Path
from typing import Any


AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a"}
TRAILING_INDEX_RE = re.compile(r"^(?P<name>.+?)(?:_(?P<index>\d+))?$")
MANIFEST_FIELDS = [
    "id", "audio_path", "lyrics_path", "caption", "title", "artist",
    "language", "duration_sec", "task", "split",
]
_MAX_ENTRIES = 4096
_MAX_DEPTH = 16
_MAX_AUDIO_BYTES = 512 * 1024 * 1024
_MAX_TEXT_BYTES = 1024 * 1024
_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024


def _parse_artist_title(stem: str) -> tuple[str | None, str]:
    normalized = stem.replace("_-_", " - ").replace("_", " ")
    match = TRAILING_INDEX_RE.match(normalized)
    base = (match.group("name") if match else normalized).strip()
    if " - " in base:
        artist, title = base.split(" - ", 1)
        return artist.strip() or None, title.strip()
    if "-" in base:
        artist, title = base.split("-", 1)
        return artist.strip() or None, title.strip()
    return None, base


def _caption_json_value(raw: str) -> str | None:
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("Caption JSON must be an object.")
    text = str(payload.get("text", "")).strip()
    return text or None


def _read_caption_json(path: Path) -> str | None:
    if not path.is_file():
        return None
    return _caption_json_value(path.read_text(encoding="utf-8"))


def _read_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text or None


def _choose_caption(
    audio_path: Path, *, instrumental: bool, json_caption: str | None,
    text_caption: str | None, plain_text: str | None, has_plain: bool,
) -> tuple[str, Path | None]:
    artist, title = _parse_artist_title(audio_path.stem)
    fallback = f"{title} by {artist}" if artist else title
    caption = json_caption or text_caption or (plain_text if instrumental else None) or fallback
    lyrics_path = audio_path.with_suffix(".txt") if has_plain and not instrumental else None
    return caption, lyrics_path


def _resolve_caption(audio_path: Path, *, instrumental: bool) -> tuple[str, Path | None]:
    plain_path = audio_path.with_suffix(".txt")
    return _choose_caption(
        audio_path, instrumental=instrumental,
        json_caption=_read_caption_json(audio_path.with_suffix(".caption.json")),
        text_caption=_read_text(audio_path.with_suffix(".caption.txt")),
        plain_text=_read_text(plain_path), has_plain=plain_path.is_file(),
    )


class _ProbeError(ValueError):
    pass


_MPEG_SAMPLE_RATES = {
    3: (44100, 48000, 32000),  # MPEG 1
    2: (22050, 24000, 16000),  # MPEG 2
    0: (11025, 12000, 8000),   # MPEG 2.5
}
_MPEG_BITRATES = {
    (3, 3): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    (3, 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    (3, 1): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    (2, 3): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    (2, 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    (2, 1): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
}


def _parse_mpeg_header(header: bytes) -> tuple[int, int, int, int, int, int, int] | None:
    if len(header) < 4 or header[0] != 0xFF or (header[1] & 0xE0) != 0xE0:
        return None
    version = (header[1] >> 3) & 0x03
    layer = (header[1] >> 1) & 0x03
    bitrate_idx = (header[2] >> 4) & 0x0F
    rate_idx = (header[2] >> 2) & 0x03
    padding = (header[2] >> 1) & 0x01
    channel_mode = (header[3] >> 6) & 0x03
    if version == 1 or layer == 0 or bitrate_idx in (0, 15) or rate_idx == 3:
        return None
    sample_rate = _MPEG_SAMPLE_RATES[version][rate_idx]
    bitrate_key = (3 if version == 3 else 2, layer)
    bitrate_kbps = _MPEG_BITRATES[bitrate_key][bitrate_idx]
    if layer == 3:  # Layer I
        samples_per_frame = 384
        frame_size = ((12 * bitrate_kbps * 1000) // sample_rate + padding) * 4
    elif layer == 2:  # Layer II
        samples_per_frame = 1152
        frame_size = (144 * bitrate_kbps * 1000) // sample_rate + padding
    else:  # Layer III
        samples_per_frame = 1152 if version == 3 else 576
        coeff = 144 if version == 3 else 72
        frame_size = (coeff * bitrate_kbps * 1000) // sample_rate + padding
    if frame_size < 4:
        return None
    return version, layer, bitrate_kbps, sample_rate, samples_per_frame, frame_size, channel_mode


def _probe_mp3_stdlib(handle: Any) -> float:
    handle.seek(0, os.SEEK_END)
    file_size = handle.tell()
    if file_size < 4:
        raise _ProbeError("Audio content does not match its file extension.")
    handle.seek(0)
    prefix = handle.read(10)
    offset = 0
    if len(prefix) == 10 and prefix[:3] == b"ID3" and all((byte & 0x80) == 0 for byte in prefix[6:10]):
        tag_size = (
            (prefix[6] << 21) | (prefix[7] << 14) | (prefix[8] << 7) | prefix[9]
        )
        offset = 10 + tag_size + (10 if (prefix[5] & 0x10) else 0)
        if offset >= file_size:
            raise _ProbeError("Audio has no usable frames or has invalid metadata.")
    handle.seek(offset)
    window = handle.read(min(65536, file_size - offset))
    found: tuple[int, tuple[int, int, int, int, int, int, int]] | None = None
    pos = 0
    while pos + 4 <= len(window):
        idx = window.find(b"\xff", pos)
        if idx < 0 or idx + 4 > len(window):
            break
        parsed = _parse_mpeg_header(window[idx:idx + 4])
        if parsed is not None:
            version, layer, _bitrate, sample_rate, _spf, frame_size, _mode = parsed
            abs_pos = offset + idx
            next_pos = abs_pos + frame_size
            if next_pos == file_size:
                found = (abs_pos, parsed)
                break
            if next_pos + 4 <= file_size:
                handle.seek(next_pos)
                next_hdr = _parse_mpeg_header(handle.read(4))
                if next_hdr is not None and next_hdr[0] == version and next_hdr[1] == layer and next_hdr[3] == sample_rate:
                    found = (abs_pos, parsed)
                    break
        pos = idx + 1
    if found is None:
        raise _ProbeError("Audio content does not match its file extension.")
    frame_offset, (version, layer, bitrate_kbps, sample_rate, samples_per_frame, frame_size, channel_mode) = found
    handle.seek(frame_offset)
    first_frame = handle.read(min(frame_size, 256))
    side_info = (17 if channel_mode == 3 else 32) if version == 3 else (9 if channel_mode == 3 else 17)
    xing_pos = 4 + side_info
    if layer == 1 and len(first_frame) >= xing_pos + 12 and first_frame[xing_pos:xing_pos + 4] in (b"Xing", b"Info"):
        flags = struct.unpack(">I", first_frame[xing_pos + 4:xing_pos + 8])[0]
        if flags & 0x01:
            total_frames = struct.unpack(">I", first_frame[xing_pos + 8:xing_pos + 12])[0]
            if total_frames > 0:
                seconds = float(total_frames * samples_per_frame) / float(sample_rate)
                return round(seconds, 6) or seconds
    if len(first_frame) >= 54 and first_frame[36:40] == b"VBRI":
        total_frames = struct.unpack(">I", first_frame[50:54])[0]
        if total_frames > 0:
            seconds = float(total_frames * samples_per_frame) / float(sample_rate)
            return round(seconds, 6) or seconds
    audio_bytes = file_size - frame_offset
    if file_size >= 128:
        handle.seek(file_size - 128)
        if handle.read(3) == b"TAG":
            audio_bytes = max(frame_size, audio_bytes - 128)
    seconds = float(audio_bytes * 8) / float(bitrate_kbps * 1000)
    if seconds <= 0:
        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
    return round(seconds, 6) or seconds


def _probe_flac_stdlib(handle: Any) -> float:
    handle.seek(0)
    header = handle.read(42)
    if len(header) < 42 or header[:4] != b"fLaC":
        raise _ProbeError("Audio content does not match its file extension.")
    block_type = header[4] & 0x7F
    block_len = (header[5] << 16) | (header[6] << 8) | header[7]
    if block_type != 0 or block_len != 34:
        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
    info = header[18:26]
    packed = int.from_bytes(info, "big")
    sample_rate = (packed >> 44) & 0xFFFFF
    channels = ((packed >> 41) & 0x07) + 1
    total_samples = packed & 0xFFFFFFFFF
    if sample_rate <= 0 or not 0 < channels <= 64 or total_samples <= 0:
        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
    seconds = float(total_samples) / float(sample_rate)
    return round(seconds, 6) or seconds


def _probe_ogg_stdlib(handle: Any, suffix: str) -> float:
    handle.seek(0, os.SEEK_END)
    file_size = handle.tell()
    handle.seek(0)
    head = handle.read(min(4096, file_size))
    if len(head) < 28 or head[:4] != b"OggS" or head[4] != 0:
        raise _ProbeError("Audio content does not match its file extension.")
    seg_count = head[26]
    payload_start = 27 + seg_count
    if len(head) < payload_start + 16:
        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
    payload = head[payload_start:]
    pre_skip = 0
    if payload.startswith(b"OpusHead") and len(payload) >= 19:
        channels = payload[9]
        pre_skip = struct.unpack("<H", payload[10:12])[0]
        sample_rate = 48000
    elif suffix == ".ogg" and payload.startswith(b"\x01vorbis") and len(payload) >= 16:
        channels = payload[11]
        sample_rate = struct.unpack("<I", payload[12:16])[0]
    else:
        raise _ProbeError("Audio content does not match its file extension.")
    if sample_rate <= 0 or not 0 < channels <= 64:
        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
    tail_size = min(65536, file_size)
    handle.seek(file_size - tail_size)
    tail = handle.read(tail_size)
    granule = -1
    cursor = len(tail)
    while True:
        idx = tail.rfind(b"OggS", 0, cursor)
        if idx < 0:
            break
        if idx + 14 <= len(tail) and tail[idx + 4] == 0:
            candidate = struct.unpack("<q", tail[idx + 6:idx + 14])[0]
            if candidate > pre_skip:
                granule = candidate
                break
        cursor = idx
    if granule <= pre_skip:
        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
    seconds = float(granule - pre_skip) / float(sample_rate)
    return round(seconds, 6) or seconds


def _probe_m4a_stdlib(handle: Any) -> float:
    handle.seek(0, os.SEEK_END)
    file_size = handle.tell()
    handle.seek(0)
    if file_size < 16:
        raise _ProbeError("Audio content does not match its file extension.")
    saw_ftyp = False
    offset = 0
    while offset + 8 <= file_size:
        handle.seek(offset)
        box_hdr = handle.read(8)
        if len(box_hdr) < 8:
            break
        size, box_type = struct.unpack(">I4s", box_hdr)
        hdr_size = 8
        if size == 1:
            ext = handle.read(8)
            if len(ext) < 8:
                break
            size = struct.unpack(">Q", ext)[0]
            hdr_size = 16
        elif size == 0:
            size = file_size - offset
        if size < hdr_size or offset + size > file_size:
            break
        if offset == 0:
            if box_type != b"ftyp":
                raise _ProbeError("Audio content does not match its file extension.")
            saw_ftyp = True
        elif box_type == b"moov" and saw_ftyp:
            child = offset + hdr_size
            end = offset + size
            while child + 8 <= end:
                handle.seek(child)
                c_hdr = handle.read(8)
                if len(c_hdr) < 8:
                    break
                c_size, c_type = struct.unpack(">I4s", c_hdr)
                c_hdr_size = 8
                if c_size == 1:
                    c_ext = handle.read(8)
                    if len(c_ext) < 8:
                        break
                    c_size = struct.unpack(">Q", c_ext)[0]
                    c_hdr_size = 16
                elif c_size == 0:
                    c_size = end - child
                if c_size < c_hdr_size or child + c_size > end:
                    break
                if c_type == b"mvhd":
                    data = handle.read(min(32, c_size - c_hdr_size))
                    if len(data) >= 20 and data[0] == 0:
                        timescale, duration = struct.unpack(">II", data[12:20])
                    elif len(data) >= 32 and data[0] == 1:
                        timescale, duration = struct.unpack(">IQ", data[20:32])
                    else:
                        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
                    if timescale <= 0 or duration <= 0:
                        raise _ProbeError("Audio has no usable frames or has invalid metadata.")
                    seconds = float(duration) / float(timescale)
                    return round(seconds, 6) or seconds
                child += c_size
        offset += size
    raise _ProbeError("Audio content does not match its file extension.")


def _fallback_probe_audio(handle: Any, suffix: str) -> float:
    if suffix == ".mp3":
        return _probe_mp3_stdlib(handle)
    if suffix == ".flac":
        return _probe_flac_stdlib(handle)
    if suffix in (".ogg", ".opus"):
        return _probe_ogg_stdlib(handle, suffix)
    if suffix == ".m4a":
        return _probe_m4a_stdlib(handle)
    raise _ProbeError("No local decoder is available to verify this audio format.")


def _soundfile_duration(handle: Any, suffix: str) -> float:
    try:
        import soundfile as sf
    except (ImportError, OSError):
        return _fallback_probe_audio(handle, suffix)
    formats = {
        ".wav": {"WAV", "WAVEX", "RF64"}, ".flac": {"FLAC"},
        ".ogg": {"OGG"}, ".opus": {"OGG"}, ".mp3": {"MPEG"},
        ".m4a": {"MPEG", "MP4", "M4A"},
    }
    try:
        handle.seek(0)
        with sf.SoundFile(handle, mode="r") as audio:
            if audio.format not in formats.get(suffix, set()):
                raise _ProbeError("Audio content does not match its file extension.")
            if audio.frames <= 0 or audio.samplerate <= 0 or not 0 < audio.channels <= 64:
                raise _ProbeError("Audio has no usable frames or has invalid metadata.")
            if len(audio.read(1, dtype="float32", always_2d=True)) != 1:
                raise _ProbeError("Audio could not be decoded.")
            seconds = float(audio.frames) / float(audio.samplerate)
            return round(seconds, 6) or seconds
    except _ProbeError:
        raise
    except Exception:
        raise _ProbeError("Audio is unsupported or could not be decoded locally.") from None


def _probe_audio(handle: Any, suffix: str) -> float:
    if suffix != ".wav":
        return _soundfile_duration(handle, suffix)
    handle.seek(0)
    try:
        reader = wave.open(handle, "rb")
    except (wave.Error, EOFError, OSError):
        try:
            return _soundfile_duration(handle, suffix)
        except _ProbeError as exc:
            raise _ProbeError(f"WAV could not be verified: {exc}") from None
    try:
        frames = reader.getnframes()
        rate = reader.getframerate()
        channels = reader.getnchannels()
        width = reader.getsampwidth()
        if frames <= 0 or rate <= 0 or not 0 < channels <= 64 or not 0 < width <= 8:
            raise _ProbeError("WAV has no usable frames or has invalid metadata.")
        frame_bytes = channels * width
        if frames * frame_bytes > os.fstat(handle.fileno()).st_size:
            raise _ProbeError("WAV audio is truncated.")
        remaining = frames
        batch = max(1, _CHUNK_BYTES // frame_bytes)
        while remaining:
            block = reader.readframes(min(remaining, batch))
            if not block or len(block) % frame_bytes:
                raise _ProbeError("WAV audio is truncated or unreadable.")
            remaining -= len(block) // frame_bytes
        seconds = float(frames) / float(rate)
        return round(seconds, 6) or seconds
    except _ProbeError:
        raise
    except Exception:
        raise _ProbeError("WAV audio is unreadable or truncated.") from None
    finally:
        reader.close()


def _duration_seconds(audio_path: Path) -> float | None:
    try:
        with audio_path.open("rb") as handle:
            return _probe_audio(handle, audio_path.suffix.lower())
    except (OSError, _ProbeError):
        return None


def _manifest_row(
    audio_path: Path, *, sample_id: str, caption: str, lyrics_path: Path | None,
    duration: float | None, instrumental: bool,
) -> dict[str, Any]:
    artist, title = _parse_artist_title(audio_path.stem)
    return {
        "id": sample_id, "audio_path": str(audio_path),
        "lyrics_path": str(lyrics_path) if lyrics_path else "", "caption": caption,
        "title": title, "artist": artist or "", "language": "unknown",
        "duration_sec": duration if duration is not None else "",
        "task": "instrumental" if instrumental else "text_to_music", "split": "train",
    }


def build_manifest_from_folder(
    source_dir: str | Path,
    output_csv: str | Path,
    *,
    recursive: bool = False,
    instrumental: bool = False,
) -> dict[str, Any]:
    source_root = Path(source_dir).resolve()
    output_path = Path(output_csv).resolve()
    walker = source_root.rglob("*") if recursive else source_root.glob("*")
    audio_files = sorted(path for path in walker if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS)

    ids = _assign_ids(source_root, audio_files)
    rows: list[dict[str, Any]] = []
    for audio_path in audio_files:
        caption, lyrics_path = _resolve_caption(audio_path, instrumental=instrumental)
        rows.append(_manifest_row(
            audio_path, sample_id=ids[audio_path], caption=caption, lyrics_path=lyrics_path,
            duration=_duration_seconds(audio_path), instrumental=instrumental,
        ))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=MANIFEST_FIELDS,
        )
        writer.writeheader()
        writer.writerows(rows)

    return {
        "output": str(output_path),
        "source_dir": str(source_root),
        "samples": len(rows),
        "instrumental": instrumental,
        "recursive": recursive,
    }


class FolderManifestError(ValueError):
    """The folder or manifest request is not safe or cannot be completed."""


class FolderManifestConflict(FolderManifestError):
    """The source no longer matches the preview."""


class FolderManifestUnavailable(FolderManifestError):
    pass


def _assign_ids(root: Path, audio_files: list[Path]) -> dict[Path, str]:
    counts = Counter(path.stem for path in audio_files)
    used = {path.stem for path in audio_files if counts[path.stem] == 1}
    result: dict[Path, str] = {}
    for path in sorted(audio_files, key=lambda item: item.relative_to(root).as_posix()):
        if counts[path.stem] == 1:
            result[path] = path.stem
            continue
        relative = path.relative_to(root).as_posix().encode("utf-8", "surrogatepass")
        suffix = hashlib.sha256(relative).hexdigest()[:16]
        candidate = f"{path.stem}-{suffix}"
        number = 1
        while candidate in used:
            candidate = f"{path.stem}-{suffix}-{number}"
            number += 1
        used.add(candidate)
        result[path] = candidate
    return result


def _require_secure_io() -> None:
    functions = (os.open, os.mkdir, os.stat, os.unlink, os.rmdir, os.link)
    if (not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY")
            or any(function not in os.supports_dir_fd for function in functions)
            or os.scandir not in os.supports_fd
            or os.stat not in os.supports_follow_symlinks):
        raise FolderManifestError("Secure folder scanning is unavailable on this system.")


def _directory_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


def _safe_component(name: str) -> bool:
    return bool(name) and not name.startswith(".") and name.isprintable()


def _source_spec(
    source_dir: str | Path,
    project_root: str | Path,
    *,
    allow_external: bool = False,
) -> tuple[Path, Path, Path]:
    _require_secure_io()
    raw = str(source_dir)
    if not raw.strip() or not raw.isprintable():
        raise FolderManifestError("Choose a project folder without control characters.")
    try:
        root = Path(project_root).resolve(strict=True)
    except OSError as exc:
        raise FolderManifestError("The project folder is unavailable.") from exc
    if not root.is_dir():
        raise FolderManifestError("The project folder is unavailable.")
    candidate = Path(raw)
    if ".." in candidate.parts:
        raise FolderManifestError("Parent traversal is not allowed in a source folder.")
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        if not allow_external:
            raise FolderManifestError("The source folder must be inside the project.") from None
        anchor = Path(candidate.anchor)
        parts = candidate.parts[1:]
        if not parts:
            raise FolderManifestError("Choose a specific audio folder rather than a filesystem root.")
        if any(not _safe_component(part) for part in parts):
            raise FolderManifestError("Hidden or control paths cannot be used as source folders.")
        try:
            parent = (anchor.joinpath(*parts[:-1])).resolve(strict=True)
        except OSError as exc:
            raise FolderManifestUnavailable(
                "The source folder is unavailable, is not a folder, or contains a symlink."
            ) from exc
        if not parent.is_dir():
            raise FolderManifestUnavailable(
                "The source folder is unavailable, is not a folder, or contains a symlink."
            )
        leaf = Path(parts[-1])
        return parent, leaf, parent / leaf
    if any(not _safe_component(part) for part in relative.parts):
        raise FolderManifestError("Hidden or control paths cannot be used as source folders.")
    return root, relative, root / relative


def _open_source(root: Path, relative: Path) -> int:
    descriptor: int | None = None
    try:
        descriptor = os.open(root, _directory_flags())
        for part in relative.parts:
            child = os.open(part, _directory_flags(), dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        raise FolderManifestUnavailable(
            "The source folder is unavailable, is not a folder, or contains a symlink."
        ) from exc


def _label(relative: Path) -> str:
    text = relative.as_posix()
    return text if text.isprintable() else ascii(text)


def _diagnostic(state: dict[str, Any], relative: Path, severity: str, code: str, message: str) -> None:
    state["diagnostics"].append({
        "path": _label(relative), "severity": severity, "code": code, "message": message,
    })


def _stat_key(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _format_bytes(size: int) -> str:
    for unit, scale in (("GiB", 1024 ** 3), ("MiB", 1024 ** 2), ("KiB", 1024)):
        if size >= scale and size % scale == 0:
            return f"{size // scale} {unit}"
    return f"{size} bytes"


def _same_regular_entry(directory_fd: int, name: str, listed: os.stat_result) -> bool:
    try:
        current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError:
        return False
    return stat.S_ISREG(current.st_mode) and _stat_key(current) == _stat_key(listed)


def _read_input(
    directory_fd: int, name: str, listed: os.stat_result, *, audio: bool, state: dict[str, Any],
) -> tuple[str, bytes | None, float | None, str | None]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(name, flags, dir_fd=directory_fd)
    with os.fdopen(descriptor, "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or _stat_key(before) != _stat_key(listed):
            raise FolderManifestError("File changed while scanning; rescan it.")
        size = before.st_size
        limit = _MAX_AUDIO_BYTES if audio else _MAX_TEXT_BYTES
        if size < 0:
            raise FolderManifestError("File reports an invalid size.")
        if size > limit:
            kind = "Audio file" if audio else "Text sidecar"
            raise FolderManifestError(
                f"{kind} exceeds the folder preview limit of {_format_bytes(limit)} per file."
            )
        if state["bytes"] + size > _MAX_TOTAL_BYTES:
            raise FolderManifestError(
                f"Folder preview exceeds the {_format_bytes(_MAX_TOTAL_BYTES)} total input limit."
            )
        state["bytes"] += size
        digest = hashlib.sha256()
        pieces: list[bytes] = []
        read = 0
        while True:
            block = handle.read(_CHUNK_BYTES)
            if not block:
                break
            read += len(block)
            if read > size:
                raise FolderManifestError("File changed while scanning; rescan it.")
            digest.update(block)
            if not audio:
                pieces.append(block)
        if read != size:
            raise FolderManifestError("File changed while scanning; rescan it.")
        duration: float | None = None
        problem: str | None = None
        if audio:
            try:
                duration = _probe_audio(handle, Path(name).suffix.lower())
            except _ProbeError as exc:
                problem = str(exc)
        after = os.fstat(handle.fileno())
        named = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if _stat_key(before) != _stat_key(after) or _stat_key(before) != _stat_key(named):
            raise FolderManifestError("File changed while scanning; rescan it.")
        return digest.hexdigest(), None if audio else b"".join(pieces), duration, problem


def _scan_folder(
    directory_fd: int, source: Path, relative: Path, *, recursive: bool,
    depth: int, state: dict[str, Any],
) -> None:
    names: list[str] = []
    try:
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                state["entries"] += 1
                if state["entries"] > _MAX_ENTRIES:
                    raise FolderManifestError(f"Folder preview exceeds the {_MAX_ENTRIES} entry limit.")
                names.append(entry.name)
    except OSError:
        _diagnostic(state, relative, "error", "unreadable_folder", "Folder could not be read.")
        return
    for name in sorted(names):
        item = relative / name
        label = _label(item)
        if not _safe_component(name):
            state["records"].append({"path": label, "kind": "control"})
            _diagnostic(state, item, "error", "control_file", "Hidden or control files are not scanned.")
            continue
        try:
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError:
            state["records"].append({"path": label, "kind": "unavailable"})
            _diagnostic(state, item, "error", "unavailable", "File is unavailable; rescan the folder.")
            continue
        if stat.S_ISLNK(info.st_mode):
            state["records"].append({"path": label, "kind": "symlink"})
            _diagnostic(state, item, "error", "symlink", "Symlinks are not allowed in source folders.")
            continue
        if stat.S_ISDIR(info.st_mode):
            state["records"].append({"path": label, "kind": "directory"})
            if not recursive:
                _diagnostic(state, item, "warning", "subfolder", "Subfolder not scanned; enable Include subfolders to scan it.")
                continue
            if depth >= _MAX_DEPTH:
                _diagnostic(
                    state, item, "error", "depth_limit",
                    f"Folder preview exceeds the subfolder depth limit of {_MAX_DEPTH} levels.",
                )
                continue
            try:
                child = os.open(name, _directory_flags(), dir_fd=directory_fd)
            except OSError:
                _diagnostic(state, item, "error", "unreadable_folder", "Subfolder could not be opened safely.")
                continue
            try:
                opened = os.fstat(child)
                if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                    _diagnostic(state, item, "error", "changed", "Subfolder changed while scanning; rescan it.")
                else:
                    _scan_folder(child, source, item, recursive=recursive, depth=depth + 1, state=state)
            finally:
                os.close(child)
            continue
        if not stat.S_ISREG(info.st_mode):
            state["records"].append({"path": label, "kind": "control"})
            _diagnostic(state, item, "error", "control_file", "Special or control files cannot be scanned.")
            continue
        is_audio = Path(name).suffix.lower() in AUDIO_EXTENSIONS
        is_sidecar = name.endswith((".caption.json", ".caption.txt", ".txt"))
        if not is_audio and not is_sidecar:
            state["records"].append({"path": label, "kind": "unsupported", "size": info.st_size})
            _diagnostic(state, item, "warning", "extension", "Unsupported file extension; file is ignored.")
            continue
        record: dict[str, Any] = {"path": label, "kind": "audio" if is_audio else "sidecar", "size": info.st_size}
        state["records"].append(record)
        audio_item: dict[str, Any] | None = None
        key = item.as_posix()
        if is_audio:
            audio_item = {"path": source / item, "relative": item, "duration": None}
            state["audio"].append(audio_item)
        else:
            state["sidecars"][key] = None
        try:
            digest, content, duration, problem = _read_input(directory_fd, name, info, audio=is_audio, state=state)
            record["sha256"] = digest
            if audio_item is not None:
                audio_item["duration"] = duration
                if problem:
                    _diagnostic(state, item, "error", "audio", problem)
            else:
                assert content is not None
                try:
                    text = content.decode("utf-8")
                    value = _caption_json_value(text) if name.endswith(".caption.json") else text.strip() or None
                    state["sidecars"][key] = value
                    if value is None:
                        state["sidecar_issues"][key] = (
                            "warning", "empty_sidecar", "Sidecar is empty; filename metadata may be used.",
                        )
                except (UnicodeError, ValueError, RecursionError):
                    message = "Caption JSON is invalid or unreadable." if name.endswith(".caption.json") else "Text sidecar is invalid or unreadable."
                    state["sidecar_issues"][key] = ("error", "sidecar", message)
        except FolderManifestError as exc:
            _diagnostic(state, item, "error", "read", str(exc))
        except OSError as exc:
            if (not is_audio and exc.errno in (errno.EACCES, errno.EPERM, errno.EIO)
                    and _same_regular_entry(directory_fd, name, info)):
                # Bind unreadable ignored files to their stable no-follow stat.
                record["unreadable_stat"] = _stat_key(info)
                state["sidecar_issues"][key] = ("error", "read", "Sidecar could not be read.")
            else:
                _diagnostic(state, item, "error", "read", "File could not be read safely.")


def preview_manifest_from_folder(
    source_dir: str | Path, project_root: str | Path, *, recursive: bool = False,
    instrumental: bool = False, allow_external: bool = False,
) -> dict[str, Any]:
    if type(recursive) is not bool or type(instrumental) is not bool or type(allow_external) is not bool:
        raise FolderManifestError("Folder options must be boolean values.")
    root, relative, source = _source_spec(source_dir, project_root, allow_external=allow_external)
    state: dict[str, Any] = {
        "entries": 0, "bytes": 0, "records": [], "audio": [], "sidecars": {},
        "sidecar_issues": {}, "diagnostics": [],
    }
    descriptor = _open_source(root, relative)
    try:
        _scan_folder(descriptor, source, Path(), recursive=recursive, depth=0, state=state)
    finally:
        os.close(descriptor)
    audio_items = sorted(state["audio"], key=lambda item: item["relative"].as_posix())
    ids = _assign_ids(source, [item["path"] for item in audio_items])
    used_sidecars: set[str] = set()
    rows: list[dict[str, Any]] = []
    for item in audio_items:
        relative_audio = item["relative"]
        json_key = relative_audio.with_suffix(".caption.json").as_posix()
        caption_key = relative_audio.with_suffix(".caption.txt").as_posix()
        plain_key = relative_audio.with_suffix(".txt").as_posix()
        used_sidecars.update((json_key, caption_key, plain_key))
        caption, lyrics = _choose_caption(
            item["path"], instrumental=instrumental,
            json_caption=state["sidecars"].get(json_key), text_caption=state["sidecars"].get(caption_key),
            plain_text=state["sidecars"].get(plain_key), has_plain=plain_key in state["sidecars"],
        )
        row = _manifest_row(
            item["path"], sample_id=ids[item["path"]], caption=caption, lyrics_path=lyrics,
            duration=item["duration"], instrumental=instrumental,
        )
        rows.append(row)
        if not row["id"].strip() or not row["caption"].strip():
            _diagnostic(state, relative_audio, "error", "metadata", "Filename does not provide usable metadata.")
    # Only tagged sidecar content/read issues depend on association; security errors remain errors.
    for key in sorted(state["sidecars"]):
        issue = state["sidecar_issues"].get(key)
        if key in used_sidecars:
            if issue:
                severity, code, message = issue
                _diagnostic(state, Path(key), severity, code, message)
            continue
        message = "Sidecar has no matching audio file and is ignored."
        if issue and issue[0] == "error":
            message += f" {issue[2]}"
        _diagnostic(state, Path(key), "warning", "orphan_sidecar", message)
    if not rows:
        _diagnostic(state, Path(), "error", "no_audio", "No audio files were found.")
    diagnostics = sorted(state["diagnostics"], key=lambda item: (item["path"], item["severity"], item["code"]))
    errors = sum(item["severity"] == "error" for item in diagnostics)
    warnings = sum(item["severity"] == "warning" for item in diagnostics)
    policy = {
        "version": 1, "recursive": recursive, "instrumental": instrumental, "invalid_files": "block",
        "unsupported_regular_files": "warn_ignore", "orphan_sidecars": "warn_ignore",
        "limits": {"entries": _MAX_ENTRIES, "depth": _MAX_DEPTH, "audio_bytes": _MAX_AUDIO_BYTES,
                   "text_bytes": _MAX_TEXT_BYTES, "total_bytes": _MAX_TOTAL_BYTES},
    }
    binding = {
        "source_dir": str(source), "policy": policy,
        "files": sorted(state["records"], key=lambda item: item["path"]),
        "rows": rows, "diagnostics": diagnostics,
    }
    encoded = json.dumps(binding, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return {
        "source_dir": str(source), "policy": policy, "rows": rows, "diagnostics": diagnostics,
        "counts": {"audio_files": len(rows), "errors": errors, "warnings": warnings},
        "can_save": bool(rows) and errors == 0, "source_digest": hashlib.sha256(encoded).hexdigest(),
    }


def _open_output_directory(parent_fd: int, name: str) -> int:
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
    except FileExistsError:
        pass
    return os.open(name, _directory_flags(), dir_fd=parent_fd)


def _write_owned_manifest(root: Path, data: bytes) -> Path:
    _require_secure_io()
    root_fd: int | None = None
    output_fd: int | None = None
    base_fd: int | None = None
    destination_fd: int | None = None
    name: str | None = None
    temporary = False
    published = False
    try:
        root_fd = os.open(root, _directory_flags())
        output_fd = _open_output_directory(root_fd, "output")
        base_fd = _open_output_directory(output_fd, "dataset-manifests")
        for _ in range(16):
            candidate = str(uuid.uuid4())
            try:
                os.mkdir(candidate, mode=0o700, dir_fd=base_fd)
            except FileExistsError:
                continue
            name = candidate
            break
        if name is None:
            raise FolderManifestError("Could not create a unique manifest folder.")
        destination_fd = os.open(name, _directory_flags(), dir_fd=base_fd)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        descriptor = os.open(".manifest.tmp", flags, 0o600, dir_fd=destination_fd)
        temporary = True
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(".manifest.tmp", "manifest.csv", src_dir_fd=destination_fd,
                dst_dir_fd=destination_fd, follow_symlinks=False)
        published = True
        os.unlink(".manifest.tmp", dir_fd=destination_fd)
        temporary = False
        try:
            os.fsync(destination_fd)
        except OSError:
            pass
        return root / "output" / "dataset-manifests" / name / "manifest.csv"
    except OSError as exc:
        raise FolderManifestError("Could not safely save the manifest in the project output folder.") from exc
    finally:
        if destination_fd is not None:
            if temporary:
                try:
                    os.unlink(".manifest.tmp", dir_fd=destination_fd)
                except OSError:
                    pass
            os.close(destination_fd)
        if base_fd is not None:
            if name is not None and not published:
                try:
                    os.rmdir(name, dir_fd=base_fd)
                except OSError:
                    pass
            os.close(base_fd)
        if output_fd is not None:
            os.close(output_fd)
        if root_fd is not None:
            os.close(root_fd)


def create_manifest_from_folder(
    source_dir: str | Path, project_root: str | Path, *, source_digest: str,
    recursive: bool = False, instrumental: bool = False, allow_external: bool = False,
) -> dict[str, Any]:
    if not isinstance(source_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", source_digest):
        raise FolderManifestError("A valid preview digest is required.")
    try:
        preview = preview_manifest_from_folder(
            source_dir, project_root, recursive=recursive, instrumental=instrumental,
            allow_external=allow_external,
        )
    except FolderManifestUnavailable as exc:
        raise FolderManifestConflict("Source folder changed or is unavailable. Rescan required.") from exc
    if preview["source_digest"] != source_digest:
        raise FolderManifestConflict("Source files or options changed. Rescan required.")
    if not preview["can_save"]:
        raise FolderManifestError("Fix the preview errors before saving a manifest.")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=MANIFEST_FIELDS)
    writer.writeheader()
    writer.writerows(preview["rows"])
    data = buffer.getvalue().encode("utf-8")
    root = Path(project_root).resolve(strict=True)
    destination = _write_owned_manifest(root, data)
    return {
        "manifest_path": str(destination), "count": len(preview["rows"]),
        "source_digest": source_digest, "manifest_digest": hashlib.sha256(data).hexdigest(),
        "provenance": {"source_dir": preview["source_dir"], "policy": preview["policy"],
                       "source_digest": source_digest},
    }
