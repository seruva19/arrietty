from __future__ import annotations

import base64
import io
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.audio_workflow_codecs import (
    COMPRESS_THRESHOLD_BYTES,
    COMPRESSED_PREFIX,
    MAX_EMBEDDED_WORKFLOW_BYTES,
    WorkflowMetadataError,
    decode_workflow_payload,
    encode_workflow_payload,
    read_embedded_payload_bytes,
    write_embedded_payload_bytes,
)
from arrietty.cli import build_parser, _dispatch
from arrietty.config_base import ConfigError
from arrietty.daw_export import midi_duration_seconds
from arrietty.graph_storage import load_graph_workflow, save_graph_workflow
from arrietty.training.artifact_index import write_artifact_index
from arrietty.workflow_audio_metadata import (
    ENVELOPE_FORMAT,
    ENVELOPE_FORMAT_VERSION,
    build_workflow_envelope,
    embed_workflow_in_file,
    embed_workflow_in_run_outputs,
    extract_workflow_from_bytes,
    extract_workflow_from_file,
    resolve_embed_mode,
    rewrite_audio_workflow_bytes,
)


def _sample_graph(*, extra_nodes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = [
        {
            "id": "src-1",
            "type": "audio_source",
            "params": {"path": "studio_uploads/lead.wav"},
            "position": {"x": 0, "y": 0},
        },
        {
            "id": "gen-1",
            "type": "inference_acestep",
            "params": {
                "prompt": "ambient piano with subtle tape hiss",
                "tokenizer_model": "checkpoints/yue_tokenizer.model",
                "use_token_level_interleave": True,
                "max_tokens": 2048,
            },
            "position": {"x": 320, "y": 0},
        },
    ]
    if extra_nodes:
        nodes.extend(extra_nodes)
    return {
        "version": 8,
        "name": "Embedded Probe Workflow",
        "nodes": nodes,
        "edges": [
            {
                "source": "src-1",
                "source_port": "audio",
                "target": "gen-1",
                "target_port": "audio",
            }
        ],
    }


def _make_audio_bytes(fmt: str, subtype: str | None = None) -> tuple[bytes, np.ndarray, int]:
    sr = 16000
    t = np.linspace(0.0, 0.15, int(sr * 0.15), endpoint=False, dtype=np.float32)
    wave = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format=fmt, subtype=subtype)
    raw = buf.getvalue()
    decoded, read_sr = sf.read(io.BytesIO(raw), dtype="float32")
    return raw, decoded, read_sr


def _ogg_crc32(page: bytes) -> int:
    crc = 0
    for byte in page:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if (crc & 0x80000000) else (crc << 1) & 0xFFFFFFFF
    return crc


def _build_ogg_page(
    packets: list[bytes],
    *,
    header_type: int,
    granule_pos: int,
    serial: int,
    page_seq: int,
) -> bytes:
    lacing: list[int] = []
    body = bytearray()
    for pkt in packets:
        body.extend(pkt)
        rem = len(pkt)
        while rem >= 255:
            lacing.append(255)
            rem -= 255
        lacing.append(rem)
    header = struct.pack(
        "<4sBBqIIIB",
        b"OggS",
        0,
        header_type,
        granule_pos,
        serial,
        page_seq,
        0,
        len(lacing),
    ) + bytes(lacing)
    page = bytearray(header + body)
    crc = _ogg_crc32(bytes(page))
    struct.pack_into("<I", page, 22, crc)
    return bytes(page)


def _make_minimal_opus_bytes(*, trailing_bytes: bytes = b"") -> bytes:
    serial = 0x12345678
    opus_head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, 312, 48000, 0, 0)
    vendor = b"ArriettyTest"
    opus_tags = (
        b"OpusTags"
        + struct.pack("<I", len(vendor))
        + vendor
        + struct.pack("<I", 1)
        + struct.pack("<I", len(b"TITLE=OpusProbe"))
        + b"TITLE=OpusProbe"
        + trailing_bytes
    )
    fake_audio = b"\xf8\xff\xfe" + b"\x11" * 24
    p0 = _build_ogg_page([opus_head], header_type=0x02, granule_pos=0, serial=serial, page_seq=0)
    p1 = _build_ogg_page([opus_tags], header_type=0x00, granule_pos=0, serial=serial, page_seq=1)
    p2 = _build_ogg_page([fake_audio], header_type=0x04, granule_pos=960, serial=serial, page_seq=2)
    return p0 + p1 + p2


def _make_minimal_mp3_frames() -> bytes:
    # Two valid-looking MPEG1 Layer 3 128kbps 44.1kHz frames (417 bytes each)
    frame = b"\xff\xfb\x90\x00" + bytes(range(256)) + b"\xaa" * (417 - 4 - 256)
    return frame * 2


def _make_id3v23_mp3(mpeg_frames: bytes) -> bytes:
    tit2_body = b"\x00Test Track"
    apic_body = b"\x00image/png\x00\x03\x00\x89PNG\r\n\x1a\n"
    frames = (
        b"TIT2" + struct.pack(">IH", len(tit2_body), 0) + tit2_body
        + b"APIC" + struct.pack(">IH", len(apic_body), 0) + apic_body
    )
    size = len(frames)
    synchsafe = bytes([(size >> 21) & 0x7F, (size >> 14) & 0x7F, (size >> 7) & 0x7F, size & 0x7F])
    return b"ID3\x03\x00\x00" + synchsafe + frames + mpeg_frames


def _make_midi_bytes(*, fmt: int = 0, eot_delta: int = 120) -> bytes:
    def vlq(n: int) -> bytes:
        out = [n & 0x7F]
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    # Track 0 with running status (two Note On events sharing 0x90) + non-zero EOT delta
    track0_events = (
        b"\x00\xff\x51\x03\x07\xa1\x20"  # Tempo 120 BPM
        + b"\x00\x90\x3c\x64"            # Note On C4
        + b"\x60\x3c\x00"                # Running status Note On vel 0 (Note Off) at +96 ticks
        + vlq(eot_delta) + b"\xff\x2f\x00"
    )
    track0 = b"MTrk" + struct.pack(">I", len(track0_events)) + track0_events
    if fmt == 0:
        header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        return header + track0
    track1_events = b"\x00\x91\x40\x50\x78\x81\x40\x00\x00\xff\x2f\x00"
    track1 = b"MTrk" + struct.pack(">I", len(track1_events)) + track1_events
    header = b"MThd" + struct.pack(">IHHH", 6, 1, 2, 480)
    return header + track0 + track1


def _make_rf64_wav_bytes() -> bytes:
    pcm = struct.pack("<8h", 0, 1000, -1000, 2000, -2000, 500, -500, 0)
    fmt_body = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    data_chunk = b"data" + struct.pack("<I", 0xFFFFFFFF) + pcm
    ds64_body = struct.pack("<QQQI", 0, len(pcm), len(pcm) // 2, 0)
    ds64_chunk = b"ds64" + struct.pack("<I", len(ds64_body)) + ds64_body
    riff_size = 4 + len(ds64_chunk) + len(fmt_chunk) + len(data_chunk)
    ds64_body = struct.pack("<QQQI", riff_size, len(pcm), len(pcm) // 2, 0)
    ds64_chunk = b"ds64" + struct.pack("<I", len(ds64_body)) + ds64_body
    return b"RF64" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + ds64_chunk + fmt_chunk + data_chunk


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT"])
def test_wav_roundtrip_bit_exact_and_idempotent(subtype: str) -> None:
    raw, orig_samples, orig_sr = _make_audio_bytes("WAV", subtype)
    payload = '{"format":"arrietty-audio-workflow","odd":12}'  # odd length (45B) tests padding
    assert len(payload.encode("utf-8")) % 2 == 1

    embedded = write_embedded_payload_bytes(raw, ".wav", payload)
    assert read_embedded_payload_bytes(embedded, ".wav") == payload
    after_samples, after_sr = sf.read(io.BytesIO(embedded), dtype="float32")
    assert after_sr == orig_sr
    np.testing.assert_array_equal(after_samples, orig_samples)

    # Idempotent overwrite + strip
    updated = write_embedded_payload_bytes(embedded, ".wav", '{"v":2}')
    assert read_embedded_payload_bytes(updated, ".wav") == '{"v":2}'
    stripped = write_embedded_payload_bytes(updated, ".wav", None)
    assert read_embedded_payload_bytes(stripped, ".wav") is None


def test_rf64_wav_preserves_ds64_and_roundtrips() -> None:
    raw = _make_rf64_wav_bytes()
    payload = '{"rf64":true,"note":"preserve ds64"}'
    embedded = write_embedded_payload_bytes(raw, ".wav", payload)
    assert embedded[:4] == b"RF64"
    assert read_embedded_payload_bytes(embedded, ".wav") == payload
    stripped = write_embedded_payload_bytes(embedded, ".wav", None)
    assert read_embedded_payload_bytes(stripped, ".wav") is None


def test_flac_roundtrip_preserves_audio_and_existing_tags() -> None:
    raw, orig_samples, orig_sr = _make_audio_bytes("FLAC", "PCM_16")
    payload = '{"format":"arrietty-audio-workflow","flac":true}'
    embedded = write_embedded_payload_bytes(raw, ".flac", payload)
    assert read_embedded_payload_bytes(embedded, ".flac") == payload

    after_samples, after_sr = sf.read(io.BytesIO(embedded), dtype="float32")
    assert after_sr == orig_sr
    np.testing.assert_array_equal(after_samples, orig_samples)

    stripped = write_embedded_payload_bytes(embedded, ".flac", None)
    assert read_embedded_payload_bytes(stripped, ".flac") is None


def test_mp3_no_id3_and_id3v23_preserve_mpeg_bytes_verbatim() -> None:
    mpeg = _make_minimal_mp3_frames()
    payload = '{"mp3":"utf8-✓"}'

    emb_bare = write_embedded_payload_bytes(mpeg, ".mp3", payload)
    assert emb_bare.endswith(mpeg)
    assert read_embedded_payload_bytes(emb_bare, ".mp3") == payload
    assert write_embedded_payload_bytes(emb_bare, ".mp3", None) == mpeg

    v23 = _make_id3v23_mp3(mpeg)
    emb_v23 = write_embedded_payload_bytes(v23, ".mp3", payload)
    assert emb_v23.endswith(mpeg)
    assert b"TIT2" in emb_v23 and b"APIC" in emb_v23
    assert read_embedded_payload_bytes(emb_v23, ".mp3") == payload


def test_ogg_vorbis_and_opus_roundtrip_including_multipage() -> None:
    raw_ogg, orig_samples, orig_sr = _make_audio_bytes("OGG", "VORBIS")
    # Small payload
    small = '{"ogg":"small"}'
    emb_small = write_embedded_payload_bytes(raw_ogg, ".ogg", small)
    assert read_embedded_payload_bytes(emb_small, ".ogg") == small
    after_samples, after_sr = sf.read(io.BytesIO(emb_small), dtype="float32")
    assert after_sr == orig_sr
    np.testing.assert_array_equal(after_samples, orig_samples)

    # Multi-page (> 64 KiB) compressed payload + exact 255-byte boundary
    large_json = json.dumps({"pad": "x" * 70000}).encode("utf-8")
    large_payload = encode_workflow_payload(large_json)
    assert large_payload.startswith(COMPRESSED_PREFIX)
    emb_large = write_embedded_payload_bytes(raw_ogg, ".ogg", large_payload)
    assert decode_workflow_payload(read_embedded_payload_bytes(emb_large, ".ogg") or "") == large_json
    after_large, _ = sf.read(io.BytesIO(emb_large), dtype="float32")
    np.testing.assert_array_equal(after_large, orig_samples)

    # Opus with trailing vendor bytes
    trailing = b"\x01\x02\x03\x04OPUS_EXTRA"
    raw_opus = _make_minimal_opus_bytes(trailing_bytes=trailing)
    emb_opus = write_embedded_payload_bytes(raw_opus, ".opus", small)
    assert read_embedded_payload_bytes(emb_opus, ".opus") == small
    assert trailing in emb_opus


@pytest.mark.parametrize("fmt", [0, 1])
def test_midi_format0_and_format1_preserve_duration_and_running_status(tmp_path: Path, fmt: int) -> None:
    raw = _make_midi_bytes(fmt=fmt, eot_delta=120)
    orig_path = tmp_path / f"orig_{fmt}.mid"
    emb_path = tmp_path / f"emb_{fmt}.mid"
    orig_path.write_bytes(raw)

    payload = '{"midi":"smf-ok"}'
    embedded = write_embedded_payload_bytes(raw, ".mid", payload)
    emb_path.write_bytes(embedded)

    assert read_embedded_payload_bytes(embedded, ".mid") == payload
    assert midi_duration_seconds(emb_path) == pytest.approx(midi_duration_seconds(orig_path))
    assert write_embedded_payload_bytes(embedded, ".mid", None) == raw


def test_payload_thresholds_and_zip_bomb_rejection() -> None:
    exact_64k = b"a" * COMPRESS_THRESHOLD_BYTES
    enc_64k = encode_workflow_payload(exact_64k)
    assert not enc_64k.startswith(COMPRESSED_PREFIX)
    assert decode_workflow_payload(enc_64k) == exact_64k

    over_64k = b"a" * (COMPRESS_THRESHOLD_BYTES + 1)
    enc_over = encode_workflow_payload(over_64k)
    assert enc_over.startswith(COMPRESSED_PREFIX)
    assert decode_workflow_payload(enc_over) == over_64k

    with pytest.raises(WorkflowMetadataError):
        encode_workflow_payload(b"a" * (MAX_EMBEDDED_WORKFLOW_BYTES + 1))

    # Zlib bomb: small compressed input expanding to 2 MiB + 16 bytes
    bomb_raw = zlib.compress(b"0" * (MAX_EMBEDDED_WORKFLOW_BYTES + 16), level=9)
    bomb_payload = COMPRESSED_PREFIX + base64.b64encode(bomb_raw).decode("ascii")
    with pytest.raises(WorkflowMetadataError):
        decode_workflow_payload(bomb_payload)

    # Invalid base64
    with pytest.raises(WorkflowMetadataError):
        decode_workflow_payload(COMPRESSED_PREFIX + "!!!not-base64!!!")

    # Trailing unused_data after valid zlib stream
    valid_z = zlib.compress(b'{"ok":true}') + b"EXTRA_TRAILING"
    with pytest.raises(WorkflowMetadataError):
        decode_workflow_payload(COMPRESSED_PREFIX + base64.b64encode(valid_z).decode("ascii"))


def test_fuzz_malformed_containers_and_duplicate_tags() -> None:
    for suffix in (".wav", ".flac", ".mp3", ".ogg", ".opus", ".mid"):
        with pytest.raises(WorkflowMetadataError):
            write_embedded_payload_bytes(b"\x00\x01\x02", suffix, '{"a":1}')

    # Duplicate arrW chunks in WAV must fail on read
    raw, _, _ = _make_audio_bytes("WAV", "PCM_16")
    once = write_embedded_payload_bytes(raw, ".wav", '{"a":1}')
    dup_chunk = b"arrW" + struct.pack("<I", 7) + b'{"a":2}\x00'
    dup_wav = bytearray(once + dup_chunk)
    struct.pack_into("<I", dup_wav, 4, len(dup_wav) - 8)
    with pytest.raises(WorkflowMetadataError):
        read_embedded_payload_bytes(bytes(dup_wav), ".wav")


def test_envelope_secret_scrubbing_and_cross_platform_path_sanitization(tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    project_root.mkdir()
    internal_file = project_root / "checkpoints" / "model.pt"
    internal_file.parent.mkdir()
    internal_file.write_bytes(b"pt")

    graph = _sample_graph(
        extra_nodes=[
            {
                "id": "secrets-node",
                "type": "custom_node",
                "params": {
                    "api_key": "sk-live-secret",
                    "hf_token": "hf_abc123",
                    "credentials": {"user": "alice", "password": "hunter2"},
                    "remote_url": "https://alice:hunter2@example.com/a.wav\nhttps://bob:pw@example.org/b.wav",
                    "tokenizer_model": "checkpoints/tokenizer.model",
                    "use_token_level_interleave": True,
                    "internal_ckpt": str(internal_file),
                    "win_external": r"C:\Users\alice\Music\private_vocal.wav",
                    "unc_external": r"\\fileserver\private\stem.flac",
                    "posix_external": "/home/alice/private/lead.wav",
                    "rel_escape": "../../outside/secret.mid",
                    "midi_paths": "C:\\Users\\alice\\a.mid\n/tmp/b.mid",
                },
                "position": {"x": 640, "y": 0},
            }
        ]
    )

    full_env = build_workflow_envelope(graph, project_root=project_root, mode="full", backend="acestep", effective_seed=42)
    assert full_env is not None
    assert full_env["format"] == ENVELOPE_FORMAT
    assert full_env["format_version"] == ENVELOPE_FORMAT_VERSION
    full_params = full_env["graph"]["nodes"][-1]["params"]
    assert full_params["api_key"] == ""
    assert full_params["hf_token"] == ""
    assert full_params["credentials"] == ""
    assert "hunter2" not in full_params["remote_url"]
    assert "bob:pw" not in full_params["remote_url"]
    assert "https://example.com/a.wav" in full_params["remote_url"]
    assert full_params["tokenizer_model"] == "checkpoints/tokenizer.model"
    assert full_params["use_token_level_interleave"] is True
    assert full_params["internal_ckpt"] == "checkpoints/model.pt"
    assert full_params["win_external"] == r"C:\Users\alice\Music\private_vocal.wav"
    assert full_env["portable_paths_redacted"] is False

    port_env = build_workflow_envelope(graph, project_root=project_root, mode="portable", backend="acestep", effective_seed=42)
    assert port_env is not None
    port_params = port_env["graph"]["nodes"][-1]["params"]
    assert port_params["internal_ckpt"] == "checkpoints/model.pt"
    assert port_params["win_external"] == "private_vocal.wav"
    assert port_params["unc_external"] == "stem.flac"
    assert port_params["posix_external"] == "lead.wav"
    assert port_params["rel_escape"] == "secret.mid"
    assert port_params["midi_paths"] == "a.mid\nb.mid"
    assert port_env["portable_paths_redacted"] is True
    assert "secrets-node.win_external" in port_env["redacted_path_fields"]
    assert "secrets-node.posix_external" in port_env["redacted_path_fields"]

    assert build_workflow_envelope(graph, project_root=project_root, mode="off") is None


def test_seed_recipe_embed_mode_precedence() -> None:
    base_graph = _sample_graph()
    assert resolve_embed_mode(base_graph, env={}) == "full"
    assert resolve_embed_mode(base_graph, env={"ARRIETTY_EMBED_WORKFLOW_METADATA": "portable"}) == "portable"
    assert resolve_embed_mode(base_graph, env={"ARRIETTY_EMBED_WORKFLOW_METADATA": "off"}) == "off"

    # Legacy opt-out: embed_recipe_metadata=False with unset OR "inherit" workflow_embed_mode
    legacy_graph = _sample_graph(extra_nodes=[{
        "id": "sr", "type": "seed_recipe", "position": {"x": 0, "y": 100},
        "params": {"embed_recipe_metadata": False},
    }])
    assert resolve_embed_mode(legacy_graph, env={"ARRIETTY_EMBED_WORKFLOW_METADATA": "full"}) == "off"

    inherit_legacy = _sample_graph(extra_nodes=[{
        "id": "sr", "type": "seed_recipe", "position": {"x": 0, "y": 100},
        "params": {"embed_recipe_metadata": False, "workflow_embed_mode": "inherit"},
    }])
    assert resolve_embed_mode(inherit_legacy, env={"ARRIETTY_EMBED_WORKFLOW_METADATA": "full"}) == "off"

    # Explicit node mode overrides both legacy boolean and env
    explicit_graph = _sample_graph(extra_nodes=[{
        "id": "sr", "type": "seed_recipe", "position": {"x": 0, "y": 100},
        "params": {"embed_recipe_metadata": False, "workflow_embed_mode": "portable"},
    }])
    assert resolve_embed_mode(explicit_graph, env={"ARRIETTY_EMBED_WORKFLOW_METADATA": "off"}) == "portable"


def test_rewrite_and_run_output_embedding_safety(tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    output_dir = project_root / "runs" / "r1"
    output_dir.mkdir(parents=True)
    graph_path = output_dir / "workflow.graph.json"
    graph = _sample_graph(extra_nodes=[{
        "id": "ext", "type": "audio_source", "position": {"x": 0, "y": 200},
        "params": {"path": r"C:\Users\alice\secret_stem.wav"},
    }])
    graph_path.write_text(json.dumps(graph), encoding="utf-8")

    raw_wav, _, _ = _make_audio_bytes("WAV", "PCM_16")
    good_wav = output_dir / "samples" / "take_01.wav"
    good_wav.parent.mkdir()
    good_wav.write_bytes(raw_wav)

    # Internal audio dir must be skipped
    internal_wav = output_dir / "lada-audio" / "temp.wav"
    internal_wav.parent.mkdir()
    internal_wav.write_bytes(raw_wav)

    # Corrupt audio must emit warning and NOT raise or corrupt good outputs
    corrupt_wav = output_dir / "samples" / "broken.wav"
    corrupt_wav.write_bytes(b"NOT_A_WAV")

    warnings: list[str] = []
    count = embed_workflow_in_run_outputs(
        output_dir,
        graph_path,
        project_root=project_root,
        backend="acestep",
        model_variant="xl-sft",
        on_warning=warnings.append,
    )
    assert count == 1
    assert len(warnings) == 1
    assert extract_workflow_from_file(internal_wav) is None
    extracted = extract_workflow_from_file(good_wav)
    assert extracted is not None
    assert extracted["embed_mode"] == "full"
    assert extracted["graph"]["nodes"][-1]["params"]["path"] == r"C:\Users\alice\secret_stem.wav"

    # On-the-fly portable rewrite leaves disk file untouched
    portable_bytes = rewrite_audio_workflow_bytes(good_wav, mode="portable", project_root=project_root)
    portable_env = extract_workflow_from_bytes(portable_bytes, ".wav")
    assert portable_env is not None
    assert portable_env["embed_mode"] == "portable"
    assert portable_env["graph"]["nodes"][-1]["params"]["path"] == "secret_stem.wav"
    assert extract_workflow_from_file(good_wav)["embed_mode"] == "full"

    # On-the-fly strip leaves disk file untouched
    stripped_bytes = rewrite_audio_workflow_bytes(good_wav, mode="off", project_root=project_root)
    assert extract_workflow_from_bytes(stripped_bytes, ".wav") is None
    assert extract_workflow_from_file(good_wav) is not None


def test_http_portable_download_and_inspect_media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_root = tmp_path / "proj"
    (project_root / "configs").mkdir(parents=True)
    (project_root / "web").mkdir(parents=True)
    run_dir = project_root / "runs" / "run1"
    sample_dir = run_dir / "samples"
    sample_dir.mkdir(parents=True)

    raw_wav, _, _ = _make_audio_bytes("WAV", "PCM_16")
    wav_path = sample_dir / "тест_take.wav"
    wav_path.write_bytes(raw_wav)
    corrupt_path = sample_dir / "bad.wav"
    corrupt_path.write_bytes(b"BROKEN_WAV")

    graph = _sample_graph(extra_nodes=[{
        "id": "ext", "type": "audio_source", "position": {"x": 0, "y": 200},
        "params": {"path": r"C:\Users\alice\private_take.wav"},
    }])
    env = build_workflow_envelope(graph, project_root=project_root, mode="full", backend="acestep", effective_seed=77)
    assert env is not None
    embed_workflow_in_file(wav_path, env)

    index = write_artifact_index(run_dir)
    art_good = next(item for item in index["artifacts"] if item["name"] == "тест_take.wav")
    art_bad = next(item for item in index["artifacts"] if item["name"] == "bad.wav")

    app = create_app(project_root, trusted_test_client=True)
    from arrietty.training.runtime import get_trainer_manager

    manager = get_trainer_manager(project_root)
    monkeypatch.setattr(manager, "get_run", lambda rid: {"run_id": rid, "output_dir": str(run_dir)} if rid == "run1" else None)

    client = TestClient(app)

    # Portable download with Unicode filename -> RFC 6266 header + redacted path, disk untouched
    resp = client.get(f"/api/runs/run1/artifacts/{art_good['artifact_id']}/content?metadata=portable")
    assert resp.status_code == 200
    assert "filename*=UTF-8''" in resp.headers.get("content-disposition", "")
    parsed_port = extract_workflow_from_bytes(resp.content, ".wav")
    assert parsed_port is not None
    assert parsed_port["embed_mode"] == "portable"
    assert parsed_port["graph"]["nodes"][-1]["params"]["path"] == "private_take.wav"
    assert extract_workflow_from_file(wav_path)["embed_mode"] == "full"

    # Strip download (?metadata=off)
    resp_off = client.get(f"/api/runs/run1/artifacts/{art_good['artifact_id']}/content?metadata=off")
    assert resp_off.status_code == 200
    assert extract_workflow_from_bytes(resp_off.content, ".wav") is None

    # Invalid metadata mode -> 400
    assert client.get(f"/api/runs/run1/artifacts/{art_good['artifact_id']}/content?metadata=full").status_code == 400

    # Corrupt audio on portable rewrite -> fail closed 400 (never silently return unredacted bytes)
    assert client.get(f"/api/runs/run1/artifacts/{art_bad['artifact_id']}/content?metadata=portable").status_code == 400

    # POST /api/graphs/inspect-media (embedded, plain, corrupt)
    ins_ok = client.post("/api/graphs/inspect-media?name=take.wav", content=wav_path.read_bytes())
    assert ins_ok.status_code == 200
    ins_body = ins_ok.json()
    assert ins_body["has_workflow"] is True
    assert ins_body["graph"]["version"] == 8
    assert ins_body["envelope"]["effective_seed"] == 77

    ins_plain = client.post("/api/graphs/inspect-media?name=plain.wav", content=raw_wav)
    assert ins_plain.status_code == 200
    assert ins_plain.json()["has_workflow"] is False

    ins_bad = client.post("/api/graphs/inspect-media?name=bad.wav", content=b"NOT_A_WAV")
    assert ins_bad.status_code == 400


def test_cli_inspect_workflow_and_saved_graph_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project_root = tmp_path / "proj"
    (project_root / "configs").mkdir(parents=True)
    (project_root / "web").mkdir(parents=True)
    raw_wav, _, _ = _make_audio_bytes("WAV", "PCM_16")
    wav_path = tmp_path / "track.wav"
    wav_path.write_bytes(raw_wav)

    graph = _sample_graph(extra_nodes=[
        {"id": "sr", "type": "seed_recipe", "position": {"x": 0, "y": 150},
         "params": {"embed_recipe_metadata": False, "workflow_embed_mode": "inherit"}},
        {"id": "ext", "type": "audio_source", "position": {"x": 0, "y": 250},
         "params": {"path": "/home/alice/private/vocal.wav"}},
    ])
    saved = save_graph_workflow(graph, name="Roundtrip Embed Mode", project_root=project_root)
    reloaded = load_graph_workflow(saved.slug, project_root=project_root)
    assert resolve_embed_mode(reloaded.graph, env={"ARRIETTY_EMBED_WORKFLOW_METADATA": "full"}) == "off"

    env = build_workflow_envelope(graph, project_root=project_root, mode="full", backend="acestep", effective_seed=9)
    assert env is not None
    embed_workflow_in_file(wav_path, env)

    parser = build_parser()
    exported_json = tmp_path / "exported.json"
    stripped_wav = tmp_path / "stripped.wav"
    args = parser.parse_args([
        "inspect-workflow", str(wav_path), "--json",
        "--export-graph", str(exported_json),
        "--strip-to", str(stripped_wav), "--mode", "portable",
    ])
    assert _dispatch(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["has_workflow"] is True
    assert json.loads(exported_json.read_text(encoding="utf-8"))["version"] == 8
    port_env = extract_workflow_from_file(stripped_wav)
    assert port_env is not None
    assert port_env["embed_mode"] == "portable"
    assert port_env["graph"]["nodes"][-1]["params"]["path"] == "vocal.wav"

    # Reject aliasing input for both --strip-to and --export-graph
    with pytest.raises(ConfigError):
        _dispatch(parser.parse_args(["inspect-workflow", str(wav_path), "--strip-to", str(wav_path)]))
    with pytest.raises(ConfigError):
        _dispatch(parser.parse_args(["inspect-workflow", str(wav_path), "--export-graph", str(wav_path)]))


def test_stage2_security_sanitization_parity_and_cli_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import arrietty.audio_workflow_codecs as codecs_mod

    project_root = tmp_path / "proj"
    project_root.mkdir()
    raw_wav, _, _ = _make_audio_bytes("WAV", "PCM_16")

    # 1. rewrite_audio_workflow_bytes enforces MAX_WORKFLOW_MEDIA_BYTES before reading
    big_wav = tmp_path / "big.wav"
    big_wav.write_bytes(raw_wav)
    monkeypatch.setattr(codecs_mod, "MAX_WORKFLOW_MEDIA_BYTES", 64)
    with pytest.raises(WorkflowMetadataError, match="limit"):
        rewrite_audio_workflow_bytes(big_wav, mode="portable", project_root=project_root)
    monkeypatch.undo()

    # 2. zlib zip-bomb (8 MiB zeroes) rejected without unbounded flush
    bomb_payload = codecs_mod.COMPRESSED_PREFIX + base64.b64encode(zlib.compress(b"\x00" * (8 * 1024 * 1024), 9)).decode("ascii")
    with pytest.raises(WorkflowMetadataError):
        decode_workflow_payload(bomb_payload)

    # 3. Chained Ogg (stream 1 clean, stream 2 has workflow) rejected on metadata=portable rewrite
    ogg1 = _make_minimal_opus_bytes()
    ogg2 = write_embedded_payload_bytes(_make_minimal_opus_bytes(), ".opus", '{"stub":1}')
    chained_ogg = tmp_path / "chained.opus"
    chained_ogg.write_bytes(ogg1 + ogg2)
    with pytest.raises(WorkflowMetadataError):
        rewrite_audio_workflow_bytes(chained_ogg, mode="portable", project_root=project_root)

    # 4 & 18. Sanitization: ~/ and C:secret.wav redacted, "/ chorus" preserved, checkpoints\foo.pt normalized
    g = _sample_graph(extra_nodes=[
        {
            "id": "p", "type": "audio_source", "position": {"x": 0, "y": 200},
            "params": {
                "home_path": "~/private/take.wav",
                "drive_rel_path": "C:secret.wav",
                "rel_win_path": r"checkpoints\foo.pt",
                "lyrics": "/ chorus",
            },
        },
    ])
    env_p = build_workflow_envelope(g, project_root=project_root, mode="portable", backend="acestep")
    assert env_p is not None
    p_params = env_p["graph"]["nodes"][-1]["params"]
    assert p_params["home_path"] == "take.wav"
    assert p_params["drive_rel_path"] == "secret.wav"
    assert p_params["rel_win_path"] == "checkpoints/foo.pt"
    assert p_params["lyrics"] == "/ chorus"
    assert "p.home_path" in env_p["redacted_path_fields"]
    assert "p.drive_rel_path" in env_p["redacted_path_fields"]
    assert "p.lyrics" not in env_p["redacted_path_fields"]

    # 5. Re-exporting an already-portable file preserves redacted_path_fields and portable_paths_redacted
    portable_wav = tmp_path / "already_portable.wav"
    portable_wav.write_bytes(raw_wav)
    embed_workflow_in_file(portable_wav, env_p)
    re_portable_bytes = rewrite_audio_workflow_bytes(portable_wav, mode="portable", project_root=project_root)
    re_env = extract_workflow_from_bytes(re_portable_bytes, ".wav")
    assert re_env is not None
    assert re_env["portable_paths_redacted"] is True
    assert "p.home_path" in re_env["redacted_path_fields"]

    # 6 & 7. Deeply nested JSON (RecursionError) and 1e400/NaN raise WorkflowMetadataError
    deep_wav = write_embedded_payload_bytes(raw_wav, ".wav", "[" * 2000 + "]" * 2000)
    with pytest.raises(WorkflowMetadataError):
        extract_workflow_from_bytes(deep_wav, ".wav")
    inf_json = json.dumps(env_p).replace('"version": 8', '"version": 8, "bad": 1e400')
    inf_wav = write_embedded_payload_bytes(raw_wav, ".wav", inf_json)
    with pytest.raises(WorkflowMetadataError):
        extract_workflow_from_bytes(inf_wav, ".wav")

    # 8. RF64 with non-0xFFFFFFFF header size rejected (parity with TS)
    bad_rf64 = bytearray(_make_rf64_wav_bytes())
    struct.pack_into("<I", bad_rf64, 4, 0)
    with pytest.raises(WorkflowMetadataError):
        read_embedded_payload_bytes(bytes(bad_rf64), ".wav")

    # 10. MIDI Track 0 with data after EOT rejected
    valid_midi = _make_midi_bytes()
    trk0_len = struct.unpack_from(">I", valid_midi, 18)[0]
    trailing_midi = valid_midi[:18] + struct.pack(">I", trk0_len + 4) + valid_midi[22:] + b"\x00\xff\x01\x00"
    with pytest.raises(WorkflowMetadataError):
        read_embedded_payload_bytes(trailing_midi, ".mid")

    # 15. CLI inspect-workflow --json on plain file returns exit code 1 while emitting JSON
    parser = build_parser()
    plain_wav = tmp_path / "plain.wav"
    plain_wav.write_bytes(raw_wav)
    rc_plain = _dispatch(parser.parse_args(["inspect-workflow", str(plain_wav), "--json"]))
    assert rc_plain == 1
    plain_out = json.loads(capsys.readouterr().out)
    assert plain_out["has_workflow"] is False

    # 19. CLI --strip-to --mode off strips corrupted JSON payload from valid WAV
    corrupt_wav = tmp_path / "corrupt_json.wav"
    corrupt_wav.write_bytes(write_embedded_payload_bytes(raw_wav, ".wav", "{not-valid-json"))
    cleaned_wav = tmp_path / "cleaned.wav"
    rc_strip = _dispatch(
        parser.parse_args(["inspect-workflow", str(corrupt_wav), "--strip-to", str(cleaned_wav), "--mode", "off"]),
    )
    assert rc_strip == 0
    assert extract_workflow_from_file(cleaned_wav) is None


