from __future__ import annotations

import base64
import binascii
import os
import tempfile
import zlib
from pathlib import Path

from arrietty._workflow_codecs_id3_ogg_midi import (
    read_midi_payload,
    read_mp3_payload,
    read_ogg_payload,
    write_midi_payload,
    write_mp3_payload,
    write_ogg_payload,
)
from arrietty._workflow_codecs_riff_flac import (
    WORKFLOW_TAG_KEY,
    read_flac_payload,
    read_wav_payload,
    write_flac_payload,
    write_wav_payload,
)

SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".opus", ".mid", ".midi"})
MAX_EMBEDDED_WORKFLOW_BYTES = 2 * 1024 * 1024
MAX_WORKFLOW_MEDIA_BYTES = 256 * 1024 * 1024
COMPRESS_THRESHOLD_BYTES = 64 * 1024
COMPRESSED_PREFIX = "arrW:z1:"

__all__ = [
    "COMPRESS_THRESHOLD_BYTES",
    "COMPRESSED_PREFIX",
    "MAX_EMBEDDED_WORKFLOW_BYTES",
    "MAX_WORKFLOW_MEDIA_BYTES",
    "SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS",
    "WORKFLOW_TAG_KEY",
    "WorkflowMetadataError",
    "decode_workflow_payload",
    "encode_workflow_payload",
    "read_embedded_payload",
    "read_embedded_payload_bytes",
    "write_embedded_payload",
    "write_embedded_payload_bytes",
]


class WorkflowMetadataError(ValueError):
    """Raised when container workflow metadata is malformed, oversize, or unsupported."""


def encode_workflow_payload(raw_json_utf8: bytes) -> str:
    if not isinstance(raw_json_utf8, (bytes, bytearray)):
        raise WorkflowMetadataError("Workflow payload must be UTF-8 bytes.")
    raw = bytes(raw_json_utf8)
    if len(raw) > MAX_EMBEDDED_WORKFLOW_BYTES:
        raise WorkflowMetadataError(
            f"Workflow metadata exceeds {MAX_EMBEDDED_WORKFLOW_BYTES} byte limit ({len(raw)} bytes)."
        )
    if len(raw) <= COMPRESS_THRESHOLD_BYTES:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkflowMetadataError("Workflow payload is not valid UTF-8.") from exc
    compressed = zlib.compress(raw, level=6)
    encoded = COMPRESSED_PREFIX + base64.b64encode(compressed).decode("ascii")
    if len(encoded.encode("utf-8")) > MAX_EMBEDDED_WORKFLOW_BYTES:
        raise WorkflowMetadataError("Compressed workflow metadata exceeds maximum allowed size.")
    return encoded


def decode_workflow_payload(payload: str) -> bytes:
    if not isinstance(payload, str):
        raise WorkflowMetadataError("Workflow payload must be a string.")
    encoded_bytes = payload.encode("utf-8")
    if len(encoded_bytes) > MAX_EMBEDDED_WORKFLOW_BYTES:
        raise WorkflowMetadataError("Encoded workflow metadata exceeds maximum allowed size.")
    if not payload.startswith(COMPRESSED_PREFIX):
        return encoded_bytes
    b64_body = payload[len(COMPRESSED_PREFIX) :]
    try:
        compressed = base64.b64decode(b64_body.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise WorkflowMetadataError("Invalid base64 in compressed workflow metadata.") from exc
    decompressor = zlib.decompressobj()
    try:
        out = decompressor.decompress(compressed, MAX_EMBEDDED_WORKFLOW_BYTES + 1)
    except zlib.error as exc:
        raise WorkflowMetadataError("Corrupt zlib stream in workflow metadata.") from exc
    if len(out) > MAX_EMBEDDED_WORKFLOW_BYTES:
        raise WorkflowMetadataError("Decompressed workflow metadata exceeds 2 MiB safety limit.")
    if not decompressor.eof or decompressor.unconsumed_tail or decompressor.unused_data:
        raise WorkflowMetadataError("Truncated or trailing data in compressed workflow metadata.")
    return out


def _norm_suffix(suffix: str) -> str:
    ext = suffix.strip().lower()
    if ext and not ext.startswith("."):
        ext = "." + ext
    if ext not in SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS:
        raise WorkflowMetadataError(f"Unsupported media container extension: {suffix!r}")
    return ext


def read_embedded_payload_bytes(data: bytes, suffix: str) -> str | None:
    ext = _norm_suffix(suffix)
    if ext == ".wav":
        return read_wav_payload(data, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES)
    if ext == ".flac":
        return read_flac_payload(data, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES)
    if ext == ".mp3":
        return read_mp3_payload(data, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES)
    if ext in (".ogg", ".opus"):
        return read_ogg_payload(data, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES)
    return read_midi_payload(data, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES)


def write_embedded_payload_bytes(data: bytes, suffix: str, payload: str | None) -> bytes:
    ext = _norm_suffix(suffix)
    if ext == ".wav":
        return write_wav_payload(
            data, payload, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES,
        )
    if ext == ".flac":
        return write_flac_payload(
            data, payload, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES,
        )
    if ext == ".mp3":
        return write_mp3_payload(
            data, payload, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES,
        )
    if ext in (".ogg", ".opus"):
        return write_ogg_payload(
            data, payload, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES,
        )
    return write_midi_payload(
        data, payload, error_cls=WorkflowMetadataError, max_payload_bytes=MAX_EMBEDDED_WORKFLOW_BYTES,
    )


def _check_safe_regular_file(path: Path, *, allowed_root: Path | None = None) -> Path:
    if path.is_symlink() or not path.is_file():
        raise WorkflowMetadataError(f"Target media path is not a regular non-symlink file: {path}")
    resolved = path.resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise WorkflowMetadataError(f"Target media path escapes allowed root: {path}")
        cur = path
        while cur != allowed_root and cur != cur.parent:
            if cur.is_symlink():
                raise WorkflowMetadataError(f"Symlinked ancestor rejected: {cur}")
            if cur.resolve() == root_resolved:
                break
            cur = cur.parent
    size = resolved.stat().st_size
    if size > MAX_WORKFLOW_MEDIA_BYTES:
        raise WorkflowMetadataError(
            f"Media file exceeds {MAX_WORKFLOW_MEDIA_BYTES} byte limit ({size} bytes): {path.name}"
        )
    return resolved


def read_embedded_payload(path: Path) -> str | None:
    resolved = _check_safe_regular_file(path)
    return read_embedded_payload_bytes(resolved.read_bytes(), resolved.suffix)


def write_embedded_payload(
    path: Path, payload: str | None, *, allowed_root: Path | None = None,
) -> None:
    resolved = _check_safe_regular_file(path, allowed_root=allowed_root)
    raw = resolved.read_bytes()
    updated = write_embedded_payload_bytes(raw, resolved.suffix, payload)
    if updated == raw:
        return
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=resolved.parent, prefix=f".{resolved.stem}.arrw.", suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        _check_safe_regular_file(path, allowed_root=allowed_root)
        os.replace(temp_path, resolved)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
