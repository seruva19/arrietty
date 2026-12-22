"""Strictly local 127.0.0.1 UDP OSC 1.0 transport & steering bridge (disabled by default)."""
from __future__ import annotations

import socket
import struct
import threading
from typing import Any


def _pad4(data: bytes) -> bytes:
    pad_len = 4 - (len(data) % 4)
    return data + (b"\x00" * pad_len)


def _read_osc_string(data: bytes, offset: int) -> tuple[str, int]:
    nul_idx = data.find(b"\x00", offset)
    if nul_idx < 0:
        raise ValueError("Unterminated OSC string")
    raw_str = data[offset:nul_idx]
    next_offset = nul_idx + (4 - ((nul_idx - offset) % 4))
    if next_offset > len(data):
        raise ValueError("Truncated OSC string padding")
    if any(b != 0 for b in data[nul_idx:next_offset]):
        raise ValueError("Non-zero padding bytes in OSC string")
    try:
        return raw_str.decode("utf-8"), next_offset
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in OSC string") from exc


def encode_osc_message(address: str, *args: int | float | str) -> bytes:
    """Encode an OSC 1.0 message with strict 4-byte alignment (supports int32, float32, string)."""
    if not isinstance(address, str) or not address.startswith("/") or "\x00" in address or " " in address:
        raise ValueError(f"Invalid OSC address: {address!r}")

    tags = [","]
    payload_parts: list[bytes] = []
    for arg in args:
        if isinstance(arg, bool):
            raise ValueError("OSC bool arguments must be encoded explicitly as int (0/1)")
        if isinstance(arg, int):
            if not (-2147483648 <= arg <= 2147483647):
                raise ValueError(f"OSC int32 out of range: {arg}")
            tags.append("i")
            payload_parts.append(struct.pack(">i", arg))
        elif isinstance(arg, float):
            tags.append("f")
            payload_parts.append(struct.pack(">f", arg))
        elif isinstance(arg, str):
            if "\x00" in arg:
                raise ValueError("OSC string argument must not contain NUL bytes")
            tags.append("s")
            payload_parts.append(_pad4(arg.encode("utf-8")))
        else:
            raise ValueError(f"Unsupported OSC argument type: {type(arg).__name__}")

    addr_bytes = _pad4(address.encode("utf-8"))
    tag_bytes = _pad4("".join(tags).encode("ascii"))
    return addr_bytes + tag_bytes + b"".join(payload_parts)


def decode_osc_message(data: bytes) -> tuple[str, list[int | float | str]]:
    """Decode an OSC 1.0 message, raising ``ValueError`` on any malformed packet."""
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0 or (len(data) % 4) != 0:
        raise ValueError("OSC packet must be non-empty and 4-byte aligned")

    buf = bytes(data)
    address, offset = _read_osc_string(buf, 0)
    if not address.startswith("/"):
        raise ValueError(f"OSC address must start with '/': {address!r}")

    if offset >= len(buf):
        raise ValueError("OSC packet missing type tag string")

    type_tags, offset = _read_osc_string(buf, offset)
    if not type_tags.startswith(","):
        raise ValueError(f"OSC type tags must start with ',': {type_tags!r}")

    args: list[int | float | str] = []
    for tag in type_tags[1:]:
        if tag == "i":
            if offset + 4 > len(buf):
                raise ValueError("Truncated OSC int32 argument")
            args.append(struct.unpack(">i", buf[offset : offset + 4])[0])
            offset += 4
        elif tag == "f":
            if offset + 4 > len(buf):
                raise ValueError("Truncated OSC float32 argument")
            args.append(struct.unpack(">f", buf[offset : offset + 4])[0])
            offset += 4
        elif tag == "s":
            text, offset = _read_osc_string(buf, offset)
            args.append(text)
        else:
            raise ValueError(f"Unsupported OSC type tag: {tag!r}")

    if offset != len(buf):
        raise ValueError("Trailing unconsumed bytes in OSC packet")

    return address, args


def _validate_strict_loopback(host: str, *, label: str) -> str:
    if host != "127.0.0.1":
        raise ValueError(f"{label} must be strictly '127.0.0.1' (got {host!r})")
    return host


class LocalOscBridge:
    """Opt-in strictly local (`127.0.0.1`) UDP OSC bridge for DAW transport & MusicRFM steering."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        listen_port: int = 0,
        target_host: str = "127.0.0.1",
        target_port: int = 9000,
    ) -> None:
        self.host = _validate_strict_loopback(host, label="host")
        self.target_host = _validate_strict_loopback(target_host, label="target_host")
        if not (0 <= int(listen_port) <= 65535):
            raise ValueError(f"Invalid listen_port: {listen_port!r}")
        if not (1 <= int(target_port) <= 65535):
            raise ValueError(f"Invalid target_port: {target_port!r}")
        self.listen_port = int(listen_port)
        self.target_port = int(target_port)

        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        self.enabled: bool = False
        self._bound_port: int = 0
        self._bpm: float | None = None
        self._playing: bool = False
        self._steering_slots: dict[str, float] = {}
        self._received_packets: int = 0
        self._sent_packets: int = 0
        self._malformed_packets: int = 0
        self._last_address: str | None = None

    def _listen_loop(self, sock: socket.socket) -> None:
        while not self._stop_event.is_set():
            try:
                raw, _addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                address, args = decode_osc_message(raw)
            except ValueError:
                with self._lock:
                    self._malformed_packets += 1
                continue

            with self._lock:
                self._received_packets += 1
                self._last_address = address
                if address in ("/tempo/raw", "/arrietty/tempo") and args and isinstance(args[0], (int, float)):
                    val = float(args[0])
                    if 10.0 <= val <= 400.0:
                        self._bpm = val
                elif address in ("/play", "/arrietty/transport/play") and args and isinstance(args[0], (int, float)):
                    self._playing = bool(args[0])
                elif address.startswith("/arrietty/steering/") and args and isinstance(args[0], (int, float)):
                    slot_key = address[len("/arrietty/steering/"):].strip("/")
                    if slot_key:
                        self._steering_slots[slot_key] = float(args[0])

    def enable(self, *, listen_port: int | None = None, target_port: int | None = None) -> dict[str, Any]:
        with self._lock:
            if target_port is not None:
                if not (1 <= int(target_port) <= 65535):
                    raise ValueError(f"Invalid target_port: {target_port!r}")
                self.target_port = int(target_port)
            if self.enabled:
                return self._status_locked()

            bind_port = self.listen_port if listen_port is None else int(listen_port)
            if not (0 <= bind_port <= 65535):
                raise ValueError(f"Invalid listen_port: {bind_port!r}")

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.bind((self.host, bind_port))
                sock.settimeout(0.05)
                actual_port = int(sock.getsockname()[1])
            except Exception:
                sock.close()
                raise

            self._stop_event.clear()
            self._sock = sock
            self._bound_port = actual_port
            self.enabled = True
            thread = threading.Thread(target=self._listen_loop, args=(sock,), daemon=True, name="arrietty-osc")
            self._thread = thread
            thread.start()
            return self._status_locked()

    def disable(self) -> dict[str, Any]:
        thread_to_join: threading.Thread | None = None
        with self._lock:
            self._stop_event.set()
            sock = self._sock
            self._sock = None
            thread_to_join = self._thread
            self._thread = None
            self.enabled = False
            self._bound_port = 0
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=0.5)
        return self.status()

    def send(self, address: str, *args: int | float | str, target_port: int | None = None) -> None:
        packet = encode_osc_message(address, *args)
        with self._lock:
            if not self.enabled or self._sock is None:
                raise RuntimeError("LocalOscBridge is disabled; enable() must be called before sending.")
            dest_port = self.target_port if target_port is None else int(target_port)
            if not (1 <= dest_port <= 65535):
                raise ValueError(f"Invalid target_port: {dest_port!r}")
            self._sock.sendto(packet, (self.target_host, dest_port))
            self._sent_packets += 1

    def _status_locked(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "host": self.host,
            "listen_port": self._bound_port if self.enabled else self.listen_port,
            "target_host": self.target_host,
            "target_port": self.target_port,
            "bpm": self._bpm,
            "playing": self._playing,
            "steering_slots": dict(self._steering_slots),
            "received_packets": self._received_packets,
            "sent_packets": self._sent_packets,
            "malformed_packets": self._malformed_packets,
            "last_address": self._last_address,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()
