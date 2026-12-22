"""Acceptance tests for local 127.0.0.1 UDP OSC transport bridge (#10c)."""
from __future__ import annotations

import socket
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.daw_sync_osc import LocalOscBridge, decode_osc_message, encode_osc_message


def test_osc_codec_roundtrip_and_malformed_rejection() -> None:
    packet = encode_osc_message("/arrietty/steering/0", 1.25, "warm", 7)
    assert len(packet) % 4 == 0
    addr, args = decode_osc_message(packet)
    assert addr == "/arrietty/steering/0"
    assert abs(float(args[0]) - 1.25) < 1e-5
    assert args[1] == "warm"
    assert args[2] == 7

    for bad in (b"", b"no_slash\x00\x00\x00\x00", b"/play\x00\x00\x00,f\x00\x00\x01"):
        with pytest.raises(ValueError):
            decode_osc_message(bad)


def test_local_osc_bridge_strict_loopback_disabled_by_default_and_roundtrip() -> None:
    # Reject non-127.0.0.1 hosts for both bind and target
    for bad_host in ("0.0.0.0", "192.168.1.5", "localhost", "::1"):
        with pytest.raises(ValueError):
            LocalOscBridge(host=bad_host)
        with pytest.raises(ValueError):
            LocalOscBridge(target_host=bad_host)

    bridge = LocalOscBridge(host="127.0.0.1", listen_port=0, target_host="127.0.0.1", target_port=9000)
    assert bridge.enabled is False
    with pytest.raises(RuntimeError):
        bridge.send("/play", 1)

    state = bridge.enable()
    try:
        assert bridge.enabled is True
        bound_port = int(state["listen_port"])
        assert bound_port > 0

        # Send bidirectional loopback packets into our own listener + malformed packet
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(encode_osc_message("/tempo/raw", 132.5), ("127.0.0.1", bound_port))
            sock.sendto(encode_osc_message("/arrietty/steering/0", 1.4), ("127.0.0.1", bound_port))
            sock.sendto(b"\x01\x02\x03", ("127.0.0.1", bound_port))

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            st = bridge.status()
            if st["bpm"] == pytest.approx(132.5, abs=1e-2) and st["malformed_packets"] >= 1:
                break
            time.sleep(0.02)

        final_st = bridge.status()
        assert final_st["bpm"] == pytest.approx(132.5, abs=1e-2)
        assert final_st["steering_slots"]["0"] == pytest.approx(1.4, abs=1e-2)
        assert final_st["malformed_packets"] >= 1
    finally:
        bridge.disable()
        assert bridge.enabled is False


def test_studio_daw_sync_api_routes_and_same_origin(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, trusted_test_client=True)
    with TestClient(app) as client:
        st = client.get("/api/studio/daw-sync/status")
        assert st.status_code == 200
        assert st.json()["enabled"] is False

        # Send while disabled -> 409 Conflict
        send_disabled = client.post("/api/studio/daw-sync/osc/send", json={"address": "/play", "args": [1]})
        assert send_disabled.status_code == 409

        # Cross-origin mutation rejected -> 403
        xorigin = client.post(
            "/api/studio/daw-sync/osc/enable",
            headers={"Origin": "https://evil.example"},
            json={"listen_port": 0},
        )
        assert xorigin.status_code == 403

        # Opt-in enable -> send -> disable
        en = client.post("/api/studio/daw-sync/osc/enable", json={"listen_port": 0})
        assert en.status_code == 200
        assert en.json()["enabled"] is True

        ok_send = client.post("/api/studio/daw-sync/osc/send", json={"address": "/tempo/raw", "args": [124.0]})
        assert ok_send.status_code == 200

        dis = client.post("/api/studio/daw-sync/osc/disable", json={})
        assert dis.status_code == 200
        assert dis.json()["enabled"] is False
