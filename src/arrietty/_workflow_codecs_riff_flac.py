from __future__ import annotations

import struct
from typing import Callable

WORKFLOW_FOURCC = b"arrW"
WORKFLOW_TAG_KEY = "ARRIETTY_WORKFLOW"
_MAX_FLAC_BLOCK_LEN = 0xFFFFFF
_UINT32_MAX = 0xFFFFFFFF


def parse_vorbis_comment(
    body: bytes,
    *,
    error_cls: type[Exception],
    max_payload_bytes: int,
    allow_trailing: bool = False,
) -> tuple[bytes, list[bytes], list[str], bytes]:
    """Parse an RFC 9639 / VorbisComment block into (vendor, other_entries, workflow_values, trailing)."""
    if len(body) < 8:
        raise error_cls("Truncated VorbisComment block.")
    vendor_len = struct.unpack_from("<I", body, 0)[0]
    pos = 4 + vendor_len
    if pos + 4 > len(body):
        raise error_cls("VorbisComment vendor string exceeds block bounds.")
    vendor = body[4:pos]
    count = struct.unpack_from("<I", body, pos)[0]
    pos += 4
    other_entries: list[bytes] = []
    workflow_values: list[str] = []
    for _ in range(count):
        if pos + 4 > len(body):
            raise error_cls("Truncated VorbisComment entry length.")
        entry_len = struct.unpack_from("<I", body, pos)[0]
        pos += 4
        if pos + entry_len > len(body):
            raise error_cls("VorbisComment entry exceeds block bounds.")
        entry = body[pos : pos + entry_len]
        pos += entry_len
        eq = entry.find(b"=")
        if eq > 0 and entry[:eq].decode("ascii", "ignore").upper() == WORKFLOW_TAG_KEY:
            raw_val = entry[eq + 1 :]
            if len(raw_val) > max_payload_bytes:
                raise error_cls("Embedded workflow comment exceeds maximum allowed size.")
            try:
                workflow_values.append(raw_val.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise error_cls("Embedded workflow comment is not valid UTF-8.") from exc
        else:
            other_entries.append(entry)
    trailing = body[pos:]
    if not allow_trailing and trailing:
        raise error_cls("Unexpected trailing bytes in VorbisComment block.")
    return vendor, other_entries, workflow_values, trailing


def build_vorbis_comment(
    vendor: bytes,
    other_entries: list[bytes],
    payload: str | None,
    *,
    trailing: bytes = b"",
) -> bytes:
    entries = list(other_entries)
    if payload is not None:
        entries.append(f"{WORKFLOW_TAG_KEY}={payload}".encode("utf-8"))
    parts = [struct.pack("<I", len(vendor)), vendor, struct.pack("<I", len(entries))]
    for entry in entries:
        parts.append(struct.pack("<I", len(entry)))
        parts.append(entry)
    if trailing:
        parts.append(trailing)
    return b"".join(parts)


def _parse_wav_chunks(
    data: bytes, *, error_cls: type[Exception],
) -> tuple[bool, int, list[tuple[bytes, int, int, int]]]:
    """Return (is_rf64, declared_end, [(fourcc, chunk_start, payload_start, payload_size), ...])."""
    if len(data) < 12 or data[8:12] != b"WAVE" or data[:4] not in (b"RIFF", b"RF64"):
        raise error_cls("Not a valid RIFF/RF64 WAVE container.")
    is_rf64 = data[:4] == b"RF64"
    header_size = struct.unpack_from("<I", data, 4)[0]
    ds64_sizes: dict[bytes, int] = {}
    if is_rf64:
        if header_size != _UINT32_MAX:
            raise error_cls("RF64 WAVE header size must be 0xFFFFFFFF.")
        if len(data) < 48 or data[12:16] != b"ds64":
            raise error_cls("RF64 WAVE must begin with a ds64 chunk.")
        ds64_len = struct.unpack_from("<I", data, 16)[0]
        if ds64_len < 28 or 20 + ds64_len > len(data):
            raise error_cls("Truncated or invalid RF64 ds64 chunk.")
        riff_size, data_size, _sample_count, table_len = struct.unpack_from("<QQQI", data, 20)
        if riff_size < 36 or 8 + riff_size > len(data):
            raise error_cls("RF64 ds64.riffSize is out of bounds.")
        if 28 + table_len * 12 > ds64_len:
            raise error_cls("RF64 ds64 size table exceeds ds64 chunk length.")
        ds64_sizes[b"data"] = data_size
        tpos = 48
        for _ in range(table_len):
            cid = data[tpos : tpos + 4]
            csize = struct.unpack_from("<Q", data, tpos + 4)[0]
            ds64_sizes[cid] = csize
            tpos += 12
        declared_end = 8 + riff_size
    else:
        if header_size < 4 or 8 + header_size > len(data):
            raise error_cls("Truncated or invalid RIFF WAVE size header.")
        declared_end = 8 + header_size

    chunks: list[tuple[bytes, int, int, int]] = []
    pos = 12
    while pos < declared_end:
        if pos + 8 > declared_end:
            raise error_cls("Truncated WAV subchunk header.")
        fourcc = data[pos : pos + 4]
        raw_size = struct.unpack_from("<I", data, pos + 4)[0]
        if is_rf64 and raw_size == _UINT32_MAX:
            if fourcc not in ds64_sizes:
                raise error_cls(f"Unresolved RF64 sentinel size for chunk {fourcc!r}.")
            size = ds64_sizes[fourcc]
        else:
            size = raw_size
        payload_start = pos + 8
        padded_end = payload_start + size + (size & 1)
        if payload_start + size > declared_end:
            raise error_cls(f"WAV subchunk {fourcc!r} exceeds declared container bounds.")
        # Tolerate missing final pad byte if file ends exactly at declared_end on last odd chunk
        if padded_end > declared_end:
            padded_end = declared_end
        chunks.append((fourcc, pos, payload_start, size))
        pos = padded_end
    return is_rf64, declared_end, chunks


def read_wav_payload(data: bytes, *, error_cls: type[Exception], max_payload_bytes: int) -> str | None:
    _is_rf64, _end, chunks = _parse_wav_chunks(data, error_cls=error_cls)
    found: list[str] = []
    for fourcc, _cstart, pstart, size in chunks:
        if fourcc != WORKFLOW_FOURCC:
            continue
        if size > max_payload_bytes:
            raise error_cls("Embedded WAV arrW chunk exceeds maximum allowed size.")
        try:
            found.append(data[pstart : pstart + size].decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise error_cls("Embedded WAV arrW chunk is not valid UTF-8.") from exc
    if len(found) > 1:
        raise error_cls("Duplicate embedded workflow metadata in WAV.")
    return found[0] if found else None


def write_wav_payload(
    data: bytes,
    payload: str | None,
    *,
    error_cls: type[Exception],
    max_payload_bytes: int,
) -> bytes:
    is_rf64, declared_end, chunks = _parse_wav_chunks(data, error_cls=error_cls)
    payload_bytes: bytes | None = None
    if payload is not None:
        payload_bytes = payload.encode("utf-8")
        if len(payload_bytes) > max_payload_bytes:
            raise error_cls("Embedded WAV payload exceeds maximum allowed size.")

    kept_parts: list[bytes] = []
    for fourcc, cstart, pstart, size in chunks:
        if fourcc == WORKFLOW_FOURCC:
            continue
        raw_chunk = data[cstart : pstart + size]
        if size & 1:
            raw_chunk += b"\x00"
        kept_parts.append(raw_chunk)

    if payload_bytes is not None:
        arrw = WORKFLOW_FOURCC + struct.pack("<I", len(payload_bytes)) + payload_bytes
        if len(payload_bytes) & 1:
            arrw += b"\x00"
        kept_parts.append(arrw)

    body = b"".join(kept_parts)
    new_riff_size = 4 + len(body)
    if is_rf64:
        # Update ds64.riffSize at offset 8 inside the first chunk (ds64)
        ds64 = bytearray(kept_parts[0])
        struct.pack_into("<Q", ds64, 8, new_riff_size)
        kept_parts[0] = bytes(ds64)
        body = b"".join(kept_parts)
        return b"RF64" + struct.pack("<I", _UINT32_MAX) + b"WAVE" + body + data[declared_end:]
    if new_riff_size > _UINT32_MAX:
        raise error_cls("RIFF WAVE container would exceed 4 GiB limit after embedding workflow.")
    return b"RIFF" + struct.pack("<I", new_riff_size) + b"WAVE" + body + data[declared_end:]


def _parse_flac_blocks(data: bytes, *, error_cls: type[Exception]) -> tuple[list[tuple[int, bytes]], int]:
    if len(data) < 42 or data[:4] != b"fLaC":
        raise error_cls("Not a valid FLAC container.")
    pos = 4
    blocks: list[tuple[int, bytes]] = []
    vc_count = 0
    while True:
        if pos + 4 > len(data):
            raise error_cls("Truncated FLAC metadata block header.")
        header = data[pos]
        is_last = bool(header & 0x80)
        btype = header & 0x7F
        if btype == 127:
            raise error_cls("Invalid FLAC metadata block type 127.")
        blen = int.from_bytes(data[pos + 1 : pos + 4], "big")
        pos += 4
        if pos + blen > len(data):
            raise error_cls("Truncated FLAC metadata block body.")
        body = data[pos : pos + blen]
        pos += blen
        if not blocks and (btype != 0 or blen != 34):
            raise error_cls("FLAC stream must begin with a 34-byte STREAMINFO block.")
        if btype == 4:
            vc_count += 1
            if vc_count > 1:
                raise error_cls("Duplicate VORBIS_COMMENT blocks in FLAC container.")
        blocks.append((btype, body))
        if is_last:
            break
    return blocks, pos


def read_flac_payload(data: bytes, *, error_cls: type[Exception], max_payload_bytes: int) -> str | None:
    blocks, _audio_pos = _parse_flac_blocks(data, error_cls=error_cls)
    for btype, body in blocks:
        if btype == 4:
            _vendor, _other, values, _trailing = parse_vorbis_comment(
                body, error_cls=error_cls, max_payload_bytes=max_payload_bytes,
            )
            if len(values) > 1:
                raise error_cls("Duplicate embedded workflow metadata in FLAC.")
            return values[0] if values else None
    return None


def write_flac_payload(
    data: bytes,
    payload: str | None,
    *,
    error_cls: type[Exception],
    max_payload_bytes: int,
) -> bytes:
    blocks, audio_pos = _parse_flac_blocks(data, error_cls=error_cls)
    if payload is not None and len(payload.encode("utf-8")) > max_payload_bytes:
        raise error_cls("Embedded FLAC payload exceeds maximum allowed size.")

    new_blocks: list[tuple[int, bytes]] = []
    replaced = False
    for btype, body in blocks:
        if btype == 4:
            vendor, other, _values, _trailing = parse_vorbis_comment(
                body, error_cls=error_cls, max_payload_bytes=max_payload_bytes,
            )
            new_vc = build_vorbis_comment(vendor, other, payload)
            if len(new_vc) > _MAX_FLAC_BLOCK_LEN:
                raise error_cls("Updated FLAC VORBIS_COMMENT block exceeds 24-bit size limit.")
            new_blocks.append((4, new_vc))
            replaced = True
        else:
            new_blocks.append((btype, body))

    if not replaced and payload is not None:
        new_vc = build_vorbis_comment(b"Arrietty", [], payload)
        if len(new_vc) > _MAX_FLAC_BLOCK_LEN:
            raise error_cls("New FLAC VORBIS_COMMENT block exceeds 24-bit size limit.")
        # Insert immediately after STREAMINFO (index 1)
        new_blocks.insert(1, (4, new_vc))

    out = bytearray(b"fLaC")
    last_idx = len(new_blocks) - 1
    for idx, (btype, body) in enumerate(new_blocks):
        header_byte = btype | (0x80 if idx == last_idx else 0)
        out.append(header_byte)
        out.extend(len(body).to_bytes(3, "big"))
        out.extend(body)
    out.extend(data[audio_pos:])
    return bytes(out)


def check_container_hook_signature(_fn: Callable[..., object]) -> None:
    return None
