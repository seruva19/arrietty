from __future__ import annotations

import struct

from arrietty._workflow_codecs_riff_flac import (
    build_vorbis_comment,
    parse_vorbis_comment,
)


def _build_ogg_crc_table() -> tuple[int, ...]:
    table = []
    for i in range(256):
        r = i << 24
        for _ in range(8):
            r = ((r << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if (r & 0x80000000) else (r << 1) & 0xFFFFFFFF
        table.append(r)
    return tuple(table)


_OGG_CRC_TABLE = _build_ogg_crc_table()


def _ogg_crc32(page: bytes | bytearray) -> int:
    crc = 0
    tbl = _OGG_CRC_TABLE
    for idx, byte in enumerate(page):
        b = 0 if 22 <= idx < 26 else byte
        crc = ((crc << 8) ^ tbl[((crc >> 24) ^ b) & 0xFF]) & 0xFFFFFFFF
    return crc


def _parse_ogg_pages(data: bytes, *, error_cls: type[Exception]) -> list[dict[str, object]]:
    if len(data) < 27 or data[:4] != b"OggS":
        raise error_cls("Not a valid Ogg container.")
    pos = 0
    pages: list[dict[str, object]] = []
    while pos < len(data):
        if pos + 27 > len(data) or data[pos : pos + 4] != b"OggS":
            raise error_cls("Malformed or truncated Ogg page header.")
        ver, htype, granule, serial, seq, stored_crc, nseg = struct.unpack_from("<BBqIIIB", data, pos + 4)
        if ver != 0:
            raise error_cls(f"Unsupported Ogg stream structure version: {ver}")
        seg_end = pos + 27 + nseg
        if seg_end > len(data):
            raise error_cls("Truncated Ogg segment table.")
        lacing = data[pos + 27 : seg_end]
        body_len = sum(lacing)
        page_end = seg_end + body_len
        if page_end > len(data):
            raise error_cls("Truncated Ogg page body.")
        raw_page = data[pos:page_end]
        if _ogg_crc32(raw_page) != stored_crc:
            raise error_cls("Ogg page CRC-32 mismatch.")
        pages.append({
            "htype": htype, "granule": granule, "serial": serial, "seq": seq,
            "lacing": lacing, "body": data[seg_end:page_end], "raw": raw_page,
        })
        pos = page_end
    return pages


def _extract_header_packets(
    pages: list[dict[str, object]], *, error_cls: type[Exception], for_mutation: bool,
) -> tuple[str, int, bytes, bytes, list[bytes], int]:
    """Return (codec, serial, comment_pkt, trailing_after_comment_on_same_stream, extra_pkts_same_page, next_page_idx)."""
    if not pages:
        raise error_cls("Empty Ogg stream.")
    bos = pages[0]
    if not (int(bos["htype"]) & 0x02):
        raise error_cls("First Ogg page is missing BOS flag.")
    serial = int(bos["serial"])
    if for_mutation:
        if any(int(p["serial"]) != serial for p in pages):
            raise error_cls("Multiplexed Ogg streams are not supported for safe metadata mutation.")
        if sum(1 for p in pages if int(p["htype"]) & 0x02) > 1:
            raise error_cls("Chained Ogg streams are not supported for safe metadata mutation.")

    packets: list[bytes] = []
    current = bytearray()
    page_idx = 0
    codec = ""
    while page_idx < len(pages):
        p = pages[page_idx]
        if int(p["serial"]) != serial:
            raise error_cls("Unexpected interleaved Ogg serial in header pages.")
        lacing: bytes = p["lacing"]  # type: ignore[assignment]
        body: bytes = p["body"]  # type: ignore[assignment]
        bpos = 0
        for seg in lacing:
            current.extend(body[bpos : bpos + seg])
            bpos += seg
            if seg < 255:
                packets.append(bytes(current))
                current.clear()
                if len(packets) == 1:
                    if packets[0].startswith(b"\x01vorbis"):
                        codec = "vorbis"
                    elif packets[0].startswith(b"OpusHead"):
                        codec = "opus"
                    else:
                        raise error_cls("Unsupported Ogg audio codec (expected Vorbis or Opus).")
        page_idx += 1
        if len(packets) >= 2 and not current:
            break
    if len(packets) < 2 or current:
        raise error_cls("Incomplete Ogg comment header packet.")
    comment_pkt = packets[1]
    extra_pkts = packets[2:]
    return codec, serial, comment_pkt, b"", extra_pkts, page_idx


def _paginate_ogg_packet(packet: bytes, *, serial: int, start_seq: int) -> tuple[list[bytes], int]:
    segments: list[int] = []
    rem = len(packet)
    while rem >= 255:
        segments.append(255)
        rem -= 255
    segments.append(rem)

    out_pages: list[bytes] = []
    seq = start_seq
    seg_pos = 0
    data_pos = 0
    first = True
    while seg_pos < len(segments):
        chunk_segs = segments[seg_pos : seg_pos + 255]
        seg_pos += len(chunk_segs)
        chunk_len = sum(chunk_segs)
        chunk_body = packet[data_pos : data_pos + chunk_len]
        data_pos += chunk_len
        done = seg_pos >= len(segments)
        htype = 0x00 if first else 0x01
        granule = 0 if done else -1
        header = struct.pack(
            "<4sBBqIIIB", b"OggS", 0, htype, granule, serial, seq, 0, len(chunk_segs),
        ) + bytes(chunk_segs)
        page = bytearray(header + chunk_body)
        struct.pack_into("<I", page, 22, _ogg_crc32(page))
        out_pages.append(bytes(page))
        seq += 1
        first = False
    return out_pages, seq


def read_ogg_payload(data: bytes, *, error_cls: type[Exception], max_payload_bytes: int) -> str | None:
    pages = _parse_ogg_pages(data, error_cls=error_cls)
    codec, _serial, comment_pkt, _tr, _extra, _next = _extract_header_packets(
        pages, error_cls=error_cls, for_mutation=False,
    )
    if codec == "vorbis":
        if not comment_pkt.startswith(b"\x03vorbis") or not (comment_pkt[-1] & 0x01):
            raise error_cls("Invalid Vorbis comment header packet.")
        _v, _o, values, _t = parse_vorbis_comment(
            comment_pkt[7:-1], error_cls=error_cls, max_payload_bytes=max_payload_bytes,
        )
    else:
        if not comment_pkt.startswith(b"OpusTags"):
            raise error_cls("Invalid OpusTags header packet.")
        _v, _o, values, _t = parse_vorbis_comment(
            comment_pkt[8:], error_cls=error_cls, max_payload_bytes=max_payload_bytes, allow_trailing=True,
        )
    if len(values) > 1:
        raise error_cls("Duplicate embedded workflow metadata in Ogg/Opus.")
    return values[0] if values else None


def write_ogg_payload(
    data: bytes,
    payload: str | None,
    *,
    error_cls: type[Exception],
    max_payload_bytes: int,
) -> bytes:
    if payload is not None and len(payload.encode("utf-8")) > max_payload_bytes:
        raise error_cls("Embedded Ogg/Opus payload exceeds maximum allowed size.")
    pages = _parse_ogg_pages(data, error_cls=error_cls)
    codec, serial, comment_pkt, _tr, extra_pkts, next_idx = _extract_header_packets(
        pages, error_cls=error_cls, for_mutation=True,
    )
    if codec == "vorbis":
        if not comment_pkt.startswith(b"\x03vorbis") or not (comment_pkt[-1] & 0x01):
            raise error_cls("Invalid Vorbis comment header packet.")
        vendor, other, _vals, _t = parse_vorbis_comment(
            comment_pkt[7:-1], error_cls=error_cls, max_payload_bytes=max_payload_bytes,
        )
        new_comment_pkt = b"\x03vorbis" + build_vorbis_comment(vendor, other, payload) + b"\x01"
    else:
        if not comment_pkt.startswith(b"OpusTags"):
            raise error_cls("Invalid OpusTags header packet.")
        vendor, other, _vals, trailing = parse_vorbis_comment(
            comment_pkt[8:], error_cls=error_cls, max_payload_bytes=max_payload_bytes, allow_trailing=True,
        )
        new_comment_pkt = b"OpusTags" + build_vorbis_comment(vendor, other, payload, trailing=trailing)

    out_pages: list[bytes] = [bytes(pages[0]["raw"])]  # type: ignore[arg-type]
    seq = 1
    comment_pages, seq = _paginate_ogg_packet(new_comment_pkt, serial=serial, start_seq=seq)
    out_pages.extend(comment_pages)
    for extra in extra_pkts:
        epages, seq = _paginate_ogg_packet(extra, serial=serial, start_seq=seq)
        out_pages.extend(epages)

    for rem_page in pages[next_idx:]:
        buf = bytearray(rem_page["raw"])  # type: ignore[arg-type]
        struct.pack_into("<I", buf, 18, seq)
        struct.pack_into("<I", buf, 22, _ogg_crc32(buf))
        out_pages.append(bytes(buf))
        seq += 1
    return b"".join(out_pages)
