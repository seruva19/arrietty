"""Weight-free WebSocket transport for exercising Magenta RealTime duplex clients."""
from __future__ import annotations

import json
import struct
from collections import deque

from starlette.websockets import WebSocket, WebSocketDisconnect

from arrietty.assets.magenta_rt import CHANNELS, FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE


class PcmRing:
    """A fixed-capacity FIFO of interleaved little-endian PCM16 frames."""

    def __init__(self, capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError("PCM ring capacity must be positive.")
        self._frames: deque[bytes] = deque(maxlen=capacity)

    def push(self, frame: bytes) -> None:
        if len(frame) != FRAME_BYTES:
            raise ValueError(f"Expected {FRAME_BYTES} bytes of stereo PCM16.")
        if len(self._frames) == self._frames.maxlen:
            raise BufferError("PCM ring is full.")
        self._frames.append(frame)

    def pop(self) -> bytes | None:
        return self._frames.popleft() if self._frames else None


class MockAccompaniment:
    """One deterministic response per input frame, with per-session MIDI state."""

    def __init__(self) -> None:
        self.input = PcmRing()
        self.output = PcmRing()
        self.notes: set[int] = set()

    def midi(self, message: object) -> None:
        if not isinstance(message, dict) or message.get("type") != "midi":
            raise ValueError("Expected a MIDI control message.")
        note, velocity = message.get("note"), message.get("velocity")
        if type(note) is not int or type(velocity) is not int or not (0 <= note <= 127 and 0 <= velocity <= 127):
            raise ValueError("MIDI note and velocity must be integers from 0 to 127.")
        if velocity:
            self.notes.add(note)
        else:
            self.notes.discard(note)

    def exchange(self, frame: bytes) -> bytes:
        self.input.push(frame)
        samples = struct.unpack(f"<{FRAME_SAMPLES * CHANNELS}h", self.input.pop())
        gain = 2 if self.notes else 4
        self.output.push(struct.pack(f"<{len(samples)}h", *(sample // gain for sample in samples)))
        return self.output.pop()


async def magenta_rt_mock_stream(socket: WebSocket) -> None:
    await socket.accept()
    session = MockAccompaniment()
    try:
        await socket.send_json({
            "type": "ready", "engine": "mock", "variant": "mrt3_base", "sample_rate": SAMPLE_RATE,
            "channels": CHANNELS, "frame_ms": FRAME_MS, "format": "pcm_s16le", "frame_bytes": FRAME_BYTES,
        })
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            try:
                if message.get("bytes") is not None:
                    await socket.send_bytes(session.exchange(message["bytes"]))
                else:
                    session.midi(json.loads(message.get("text") or ""))
                    await socket.send_json({"type": "midi_ack"})
            except (ValueError, BufferError) as exc:
                await socket.send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        return
