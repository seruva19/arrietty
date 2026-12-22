from __future__ import annotations

import struct

from arrietty._workflow_codecs_ogg import read_ogg_payload, write_ogg_payload
from arrietty._workflow_codecs_riff_flac import WORKFLOW_TAG_KEY

__all__ = [
    "read_midi_payload",
    "read_mp3_payload",
    "read_ogg_payload",
    "write_midi_payload",
    "write_mp3_payload",
    "write_ogg_payload",
]

_MIDI_PREFIX = f"{WORKFLOW_TAG_KEY}:".encode("ascii")
_MAX_VLQ = 0x0FFFFFFF


# ---------------------------------------------------------------------------
# MP3 (ID3v2.3 & ID3v2.4 TXXX)
# ---------------------------------------------------------------------------

def _decode_synchsafe(raw: bytes, *, error_cls: type[Exception]) -> int:
    if len(raw) != 4 or any(b & 0x80 for b in raw):
        raise error_cls("Invalid ID3v2 synchsafe integer.")
    return (raw[0] << 21) | (raw[1] << 14) | (raw[2] << 7) | raw[3]


def _encode_synchsafe(value: int, *, error_cls: type[Exception]) -> bytes:
    if value < 0 or value > 0x0FFFFFFF:
        raise error_cls("ID3v2 size exceeds synchsafe range.")
    return bytes([(value >> 21) & 0x7F, (value >> 14) & 0x7F, (value >> 7) & 0x7F, value & 0x7F])


def _deunsync(raw: bytes) -> bytes:
    return raw.replace(b"\xff\x00", b"\xff")


def _decode_utf16_part(raw: bytes, *, encoding_byte: int, error_cls: type[Exception]) -> str:
    if not raw:
        return ""
    if encoding_byte == 2:
        codec, body = "utf-16-be", raw
    elif len(raw) >= 2 and raw[:2] == b"\xff\xfe":
        codec, body = "utf-16-le", raw[2:]
    elif len(raw) >= 2 and raw[:2] == b"\xfe\xff":
        codec, body = "utf-16-be", raw[2:]
    else:
        codec, body = "utf-16-le", raw
    try:
        return body.decode(codec)
    except UnicodeDecodeError as exc:
        raise error_cls("Invalid UTF-16 in ID3v2 TXXX frame.") from exc


def _parse_txxx_frame(body: bytes, *, error_cls: type[Exception]) -> tuple[str, str]:
    if not body:
        raise error_cls("Empty ID3v2 TXXX frame.")
    enc = body[0]
    rest = body[1:]
    if enc in (0, 3):
        sep = rest.find(b"\x00")
        if sep < 0:
            raise error_cls("Unterminated ID3v2 TXXX description.")
        desc_b, val_b = rest[:sep], rest[sep + 1 :]
        if val_b.endswith(b"\x00"):
            val_b = val_b[:-1]
        codec = "latin-1" if enc == 0 else "utf-8"
        try:
            return desc_b.decode(codec), val_b.decode(codec)
        except UnicodeDecodeError as exc:
            raise error_cls("Invalid UTF-8 in ID3v2 TXXX frame.") from exc
    if enc in (1, 2):
        sep = -1
        for i in range(0, len(rest) - 1, 2):
            if rest[i] == 0 and rest[i + 1] == 0:
                sep = i
                break
        if sep < 0:
            raise error_cls("Unterminated UTF-16 ID3v2 TXXX description.")
        desc_b, val_b = rest[:sep], rest[sep + 2 :]
        if len(val_b) >= 2 and val_b[-2:] == b"\x00\x00":
            val_b = val_b[:-2]
        return (
            _decode_utf16_part(desc_b, encoding_byte=enc, error_cls=error_cls),
            _decode_utf16_part(val_b, encoding_byte=enc, error_cls=error_cls),
        )
    raise error_cls(f"Unsupported ID3v2 TXXX text encoding: {enc}")


def _build_txxx_frame(version: int, payload: str, *, error_cls: type[Exception]) -> bytes:
    if version == 4:
        body = b"\x03" + WORKFLOW_TAG_KEY.encode("utf-8") + b"\x00" + payload.encode("utf-8")
        return b"TXXX" + _encode_synchsafe(len(body), error_cls=error_cls) + b"\x00\x00" + body
    desc_u16 = b"\xff\xfe" + WORKFLOW_TAG_KEY.encode("utf-16-le") + b"\x00\x00"
    val_u16 = b"\xff\xfe" + payload.encode("utf-16-le")
    body = b"\x01" + desc_u16 + val_u16
    return b"TXXX" + struct.pack(">IH", len(body), 0) + body


def _parse_id3_frames(
    tag_body: bytes, *, version: int, flags: int, error_cls: type[Exception], for_mutation: bool,
) -> list[tuple[bytes, bytes, bytes]]:
    """Return list of (frame_id, raw_frame_bytes, decoded_body_for_txxx_or_empty)."""
    if version not in (3, 4):
        raise error_cls(f"Unsupported ID3v2.{version} version.")
    if for_mutation and flags != 0:
        raise error_cls(f"Unsupported ID3v2.{version} header flags (0x{flags:02x}) for safe mutation.")

    body = _deunsync(tag_body) if (version == 3 and (flags & 0x80)) else tag_body
    pos = 0
    if flags & 0x40:
        if version == 3:
            if pos + 4 > len(body):
                raise error_cls("Truncated ID3v2.3 extended header.")
            ext_size = struct.unpack_from(">I", body, pos)[0]
            pos += 4 + ext_size
        else:
            if pos + 4 > len(body):
                raise error_cls("Truncated ID3v2.4 extended header.")
            ext_size = _decode_synchsafe(body[pos : pos + 4], error_cls=error_cls)
            if ext_size < 6:
                raise error_cls("Invalid ID3v2.4 extended header size.")
            pos += ext_size
        if pos > len(body):
            raise error_cls("ID3v2 extended header exceeds tag bounds.")

    frames: list[tuple[bytes, bytes, bytes]] = []
    while pos < len(body):
        if body[pos] == 0:
            break  # Padding starts
        if pos + 10 > len(body):
            raise error_cls("Truncated ID3v2 frame header.")
        fid = body[pos : pos + 4]
        if not all((65 <= b <= 90) or (48 <= b <= 57) for b in fid):
            raise error_cls(f"Invalid ID3v2 frame identifier: {fid!r}")
        fsize = (
            _decode_synchsafe(body[pos + 4 : pos + 8], error_cls=error_cls)
            if version == 4
            else struct.unpack_from(">I", body, pos + 4)[0]
        )
        fflags = struct.unpack_from(">H", body, pos + 8)[0]
        fend = pos + 10 + fsize
        if fend > len(body):
            raise error_cls(f"Truncated ID3v2 frame {fid!r}.")
        raw_frame = body[pos:fend]
        fbody = body[pos + 10 : fend]
        pos = fend

        decoded_body = b""
        if fid == b"TXXX":
            if version == 3:
                if fflags & 0x00C0:  # compression or encryption
                    raise error_cls("Compressed or encrypted ID3v2.3 TXXX frame is unsupported.")
                decoded_body = fbody
            else:
                if fflags & 0x000C:  # compression or encryption
                    raise error_cls("Compressed or encrypted ID3v2.4 TXXX frame is unsupported.")
                if for_mutation and (fflags & 0x0002):
                    raise error_cls("Unsynchronized ID3v2.4 TXXX frame is unsupported for safe mutation.")
                work = _deunsync(fbody) if ((fflags & 0x0002) or (flags & 0x80)) else fbody
                if fflags & 0x0001:  # data length indicator
                    if len(work) < 4:
                        raise error_cls("Truncated ID3v2.4 data length indicator.")
                    _decode_synchsafe(work[:4], error_cls=error_cls)
                    work = work[4:]
                decoded_body = work
        frames.append((fid, raw_frame, decoded_body))
    return frames


def _looks_like_mpeg_audio(data: bytes) -> bool:
    return len(data) >= 4 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0


def read_mp3_payload(data: bytes, *, error_cls: type[Exception], max_payload_bytes: int) -> str | None:
    if len(data) < 10 or data[:3] != b"ID3":
        if not _looks_like_mpeg_audio(data):
            raise error_cls("Not a valid MP3/ID3v2 container.")
        return None
    ver_major = data[3]
    flags = data[5]
    tag_size = _decode_synchsafe(data[6:10], error_cls=error_cls)
    footer_len = 10 if (ver_major == 4 and (flags & 0x10)) else 0
    if 10 + tag_size + footer_len > len(data):
        raise error_cls("Truncated ID3v2 tag.")
    frames = _parse_id3_frames(
        data[10 : 10 + tag_size], version=ver_major, flags=flags, error_cls=error_cls, for_mutation=False,
    )
    found: list[str] = []
    for fid, _raw, decoded in frames:
        if fid == b"TXXX":
            desc, val = _parse_txxx_frame(decoded, error_cls=error_cls)
            if desc.upper() == WORKFLOW_TAG_KEY:
                if len(val.encode("utf-8")) > max_payload_bytes:
                    raise error_cls("Embedded MP3 workflow payload exceeds maximum allowed size.")
                found.append(val)
    if len(found) > 1:
        raise error_cls("Duplicate embedded workflow metadata in MP3.")
    return found[0] if found else None


def write_mp3_payload(
    data: bytes, payload: str | None, *, error_cls: type[Exception], max_payload_bytes: int,
) -> bytes:
    if payload is not None and len(payload.encode("utf-8")) > max_payload_bytes:
        raise error_cls("Embedded MP3 payload exceeds maximum allowed size.")

    if len(data) >= 10 and data[:3] == b"ID3":
        ver_major, ver_minor, flags = data[3], data[4], data[5]
        tag_size = _decode_synchsafe(data[6:10], error_cls=error_cls)
        if 10 + tag_size > len(data):
            raise error_cls("Truncated ID3v2 tag.")
        frames = _parse_id3_frames(
            data[10 : 10 + tag_size], version=ver_major, flags=flags, error_cls=error_cls, for_mutation=True,
        )
        mpeg_tail = data[10 + tag_size :]
        kept_frames: list[bytes] = []
        for fid, raw_frame, decoded in frames:
            if fid == b"TXXX":
                desc, _val = _parse_txxx_frame(decoded, error_cls=error_cls)
                if desc.upper() == WORKFLOW_TAG_KEY:
                    continue
            kept_frames.append(raw_frame)
        target_ver = ver_major
        target_minor = ver_minor
    else:
        if not _looks_like_mpeg_audio(data):
            raise error_cls("Not a valid MP3 container.")
        kept_frames = []
        mpeg_tail = data
        target_ver = 4
        target_minor = 0

    if payload is not None:
        kept_frames.append(_build_txxx_frame(target_ver, payload, error_cls=error_cls))
    if not kept_frames:
        return mpeg_tail
    tag_bytes = b"".join(kept_frames)
    header = b"ID3" + bytes([target_ver, target_minor, 0]) + _encode_synchsafe(len(tag_bytes), error_cls=error_cls)
    return header + tag_bytes + mpeg_tail


# OGG/Opus codecs live in arrietty._workflow_codecs_ogg (re-exported above).


# ---------------------------------------------------------------------------
# MIDI (SMF 1.0 Format 0 & Format 1)
# ---------------------------------------------------------------------------

def _read_vlq(data: bytes, pos: int, end: int, *, error_cls: type[Exception]) -> tuple[int, int]:
    val = 0
    for _ in range(4):
        if pos >= end:
            raise error_cls("Truncated MIDI VLQ.")
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos
    raise error_cls("MIDI VLQ exceeded 4 bytes.")


def _encode_vlq(val: int, *, error_cls: type[Exception]) -> bytes:
    if val < 0 or val > _MAX_VLQ:
        raise error_cls("MIDI VLQ value out of 28-bit range.")
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def _parse_midi_track0(
    data: bytes, *, error_cls: type[Exception],
) -> tuple[bytes, list[tuple[int, bytes, bool, bool, bytes | None]], bytes]:
    if len(data) < 22 or data[:4] != b"MThd":
        raise error_cls("Not a valid Standard MIDI File.")
    hlen, fmt, ntrks, _div = struct.unpack_from(">IHHH", data, 4)
    if hlen < 6 or fmt not in (0, 1) or ntrks < 1 or 8 + hlen + 8 > len(data):
        raise error_cls("Invalid Standard MIDI header.")
    t0_start = 8 + hlen
    if data[t0_start : t0_start + 4] != b"MTrk":
        raise error_cls("Missing MIDI Track 0 MTrk chunk.")
    t0_len = struct.unpack_from(">I", data, t0_start + 4)[0]
    t0_body_start = t0_start + 8
    t0_end = t0_body_start + t0_len
    if t0_end > len(data):
        raise error_cls("Truncated MIDI Track 0.")

    events: list[tuple[int, bytes, bool, bool, bytes | None]] = []
    pos = t0_body_start
    running_status = 0
    saw_eot = False
    while pos < t0_end:
        delta, pos = _read_vlq(data, pos, t0_end, error_cls=error_cls)
        if pos >= t0_end:
            raise error_cls("Truncated MIDI event after delta time.")
        ev_start = pos
        status = data[pos]
        if status < 0x80:
            if running_status == 0:
                raise error_cls("MIDI running status used before channel status byte.")
            eff_status = running_status
        else:
            pos += 1
            eff_status = status
            running_status = status if status < 0xF0 else 0

        if eff_status == 0xFF:
            if pos >= t0_end:
                raise error_cls("Truncated MIDI Meta event.")
            mtype = data[pos]
            pos += 1
            mlen, pos = _read_vlq(data, pos, t0_end, error_cls=error_cls)
            if pos + mlen > t0_end:
                raise error_cls("Truncated MIDI Meta event payload.")
            mbody = data[pos : pos + mlen]
            pos += mlen
            raw_ev = data[ev_start:pos]
            if mtype == 0x2F:
                if mlen != 0 or pos != t0_end:
                    raise error_cls("Malformed MIDI End-of-Track meta event.")
                saw_eot = True
                events.append((delta, raw_ev, False, True, None))
            elif mtype == 0x01 and mbody.startswith(_MIDI_PREFIX):
                events.append((delta, raw_ev, True, False, mbody[len(_MIDI_PREFIX) :]))
            else:
                events.append((delta, raw_ev, False, False, None))
        elif eff_status in (0xF0, 0xF7):
            slen, pos = _read_vlq(data, pos, t0_end, error_cls=error_cls)
            if pos + slen > t0_end:
                raise error_cls("Truncated MIDI SysEx event.")
            pos += slen
            events.append((delta, data[ev_start:pos], False, False, None))
        elif 0x80 <= eff_status <= 0xEF:
            dlen = 1 if (eff_status & 0xF0) in (0xC0, 0xD0) else 2
            if pos + dlen > t0_end:
                raise error_cls("Truncated MIDI channel event.")
            pos += dlen
            events.append((delta, data[ev_start:pos], False, False, None))
        else:
            raise error_cls(f"Unsupported MIDI status byte 0x{eff_status:02x}.")

    if not saw_eot:
        raise error_cls("MIDI Track 0 is missing End-of-Track meta event.")
    return data[:t0_start], events, data[t0_end:]


def read_midi_payload(data: bytes, *, error_cls: type[Exception], max_payload_bytes: int) -> str | None:
    _hdr, events, _rest = _parse_midi_track0(data, error_cls=error_cls)
    found: list[str] = []
    for _delta, _raw, is_wf, _eot, wf_bytes in events:
        if is_wf and wf_bytes is not None:
            if len(wf_bytes) > max_payload_bytes:
                raise error_cls("Embedded MIDI workflow payload exceeds maximum allowed size.")
            try:
                found.append(wf_bytes.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise error_cls("Embedded MIDI workflow payload is not valid UTF-8.") from exc
    if len(found) > 1:
        raise error_cls("Duplicate embedded workflow metadata in MIDI.")
    return found[0] if found else None


def write_midi_payload(
    data: bytes, payload: str | None, *, error_cls: type[Exception], max_payload_bytes: int,
) -> bytes:
    header_prefix, events, rest_tracks = _parse_midi_track0(data, error_cls=error_cls)
    new_ev_bytes: bytes | None = None
    if payload is not None:
        raw_p = payload.encode("utf-8")
        if len(raw_p) > max_payload_bytes:
            raise error_cls("Embedded MIDI payload exceeds maximum allowed size.")
        body = _MIDI_PREFIX + raw_p
        new_ev_bytes = b"\x00\xff\x01" + _encode_vlq(len(body), error_cls=error_cls) + body

    out_track = bytearray()
    pending_delta = 0
    inserted = False
    for delta, raw_ev, is_wf, is_eot, _wf_bytes in events:
        if is_wf:
            pending_delta += delta
            if pending_delta > _MAX_VLQ:
                raise error_cls("MIDI delta time overflow while stripping workflow metadata.")
            continue
        eff_delta = delta + pending_delta
        if eff_delta > _MAX_VLQ:
            raise error_cls("MIDI delta time overflow.")
        pending_delta = 0
        if is_eot and new_ev_bytes is not None and not inserted:
            out_track.extend(new_ev_bytes)
            inserted = True
        out_track.extend(_encode_vlq(eff_delta, error_cls=error_cls))
        out_track.extend(raw_ev)

    return header_prefix + b"MTrk" + struct.pack(">I", len(out_track)) + bytes(out_track) + rest_tracks
