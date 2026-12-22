from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from arrietty.cache_integrity import MANIFEST_VERSION, file_fingerprint
from arrietty.training import precompute_store as precompute_module
from arrietty.training.precompute_store import PrecomputeStore, payload_schema, source_signature
from arrietty.training.optimization_capabilities import optimization_capabilities


def _config(tmp_path, **overrides):
    trainer = {
        "precompute_vae_latents": True,
        "precompute_conditioning_embeddings": False,
        "precompute_reuse": True,
        "precompute_rebuild": False,
        "precompute_cache_dir": tmp_path / "cache",
        "model_variant": "test-model",
    }
    trainer.update(overrides)
    return SimpleNamespace(trainer=SimpleNamespace(**trainer))


def test_precompute_store_reuses_content_addressed_payload(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "backend")
    calls = 0

    def build():
        nonlocal calls
        calls += 1
        return {"tokens": [1, 2, 3]}

    first, first_reused = store.get({"audio": "same"}, build)
    second, second_reused = store.get({"audio": "same"}, build)

    assert first == second == {"tokens": [1, 2, 3]}
    assert not first_reused
    assert second_reused
    assert calls == 1


def test_precompute_store_rebuild_and_source_digest(tmp_path):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"first")
    first_signature = source_signature(audio)
    audio.write_bytes(b"second")
    assert source_signature(audio)["sha256"] != first_signature["sha256"]

    store = PrecomputeStore(_config(tmp_path, precompute_rebuild=True), "backend")
    calls = 0

    def build():
        nonlocal calls
        calls += 1
        return {"value": calls}

    assert store.get({"id": 1}, build)[0]["value"] == 1
    assert store.get({"id": 1}, build)[0]["value"] == 2


def test_precompute_store_bypasses_disk_when_node_is_disabled(tmp_path):
    config = _config(tmp_path, precompute_vae_latents=False)
    store = PrecomputeStore(config, "backend")
    payload, reused = store.get({"id": 1}, lambda: {"tokens": [4]})

    assert payload == {"tokens": [4]}
    assert not reused
    assert not (tmp_path / "cache").exists()


def test_optimization_capabilities_match_real_native_integrations():
    for backend in ("acestep", "diffrhythm2", "funmusic", "heartlib", "minimax_music3", "musicgen", "shao", "songbloom", "songgeneration", "stable_audio3", "yue"):
        assert optimization_capabilities(backend).frozen_int8
    for backend in ("acestep", "diffrhythm2", "heartlib", "minimax_music3", "musicgen", "shao", "songbloom", "songgeneration", "stable_audio3", "yue"):
        assert optimization_capabilities(backend).precompute_vae_latents
    for backend in ("acestep", "diffrhythm2", "heartlib", "minimax_music3", "muse", "musicgen", "songbloom", "yue"):
        assert optimization_capabilities(backend).precompute_conditioning_embeddings
    assert not optimization_capabilities("stable_audio3").precompute_conditioning_embeddings


def _records(store):
    return sorted((store.root / f"v{MANIFEST_VERSION}").glob("*/*.manifest.json"))


def _latest_record(store):
    manifest_path = max(_records(store), key=lambda path: path.name)
    manifest = json.loads(manifest_path.read_text())
    return manifest_path, manifest_path.parent / manifest["payload"]["file"], manifest


def _counted_builder():
    calls = []

    def build():
        calls.append(1)
        return {"encoded": torch.tensor([len(calls)], dtype=torch.int64)}

    return calls, build


def test_changed_source_bytes_invalidate_independently(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"alpha")
    store = PrecomputeStore(
        _config(tmp_path, backend="diffrhythm2"), "diffrhythm2",
        identity_metadata={"model": {"revision": "one"}},
    )
    calls, build = _counted_builder()
    first_identity = {"audio": source_signature(audio), "sample_rate": 24000}
    assert not store.get(first_identity, build)[1]
    assert store.get(first_identity, build)[1]
    audio.write_bytes(b"bravo")
    second_identity = {"audio": source_signature(audio), "sample_rate": 24000}
    assert first_identity["audio"]["sha256"] != second_identity["audio"]["sha256"]
    assert not store.get(second_identity, build)[1]
    assert store.get(second_identity, build)[1]
    assert len(calls) == 2
    assert len(_records(store)) == 2


def test_model_and_checkpoint_declarations_invalidate_independently(tmp_path):
    checkpoint = tmp_path / "weights.bin"
    checkpoint.write_bytes(b"weights-a")
    config = _config(tmp_path, backend="diffrhythm2", base_model="repo-a", checkpoints_dir=tmp_path / "models-a")
    metadata = {"model": {"revision": "one"}, "checkpoint": file_fingerprint(checkpoint)}
    store = PrecomputeStore(config, "diffrhythm2", identity_metadata=metadata)
    calls, build = _counted_builder()
    identity = {"audio": "unchanged"}
    assert not store.get(identity, build)[1]
    assert store.get(identity, build)[1]
    metadata["model"]["revision"] = "two"
    assert not store.get(identity, build)[1]
    checkpoint.write_bytes(b"different checkpoint bytes")
    metadata["checkpoint"] = file_fingerprint(checkpoint)
    assert not store.get(identity, build)[1]
    config.trainer.base_model = "repo-b"
    assert not store.get(identity, build)[1]
    config.trainer.checkpoints_dir = tmp_path / "models-b"
    assert not store.get(identity, build)[1]
    assert store.get(identity, build)[1]
    assert len(calls) == 5
    assert store.last_report.provenance.status == "unknown"
    assert not store.last_report.verified


def test_model_file_stat_change_is_only_a_weak_identity_hint(tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"one")
    config = _config(tmp_path, base_model=str(model))
    store = PrecomputeStore(config, "backend")
    calls, build = _counted_builder()
    assert not store.get({"id": 1}, build)[1]
    assert store.get({"id": 1}, build)[1]
    model.write_bytes(b"a different length")
    assert not store.get({"id": 1}, build)[1]
    assert len(calls) == 2
    assert store.last_report.provenance.status == "unknown"


def test_transform_policy_changes_invalidate_independently(tmp_path):
    config = _config(tmp_path, backend="diffrhythm2", precision="bf16")
    config.dataset = SimpleNamespace(
        max_duration=10.0, preprocess_steps=[{"type": "audio_resample", "params": {"sample_rate": 24000}}],
    )
    config.diffrhythm2 = SimpleNamespace(max_secs=20.0)
    store = PrecomputeStore(config, "diffrhythm2", identity_metadata={"model": {"revision": "one"}})
    calls, build = _counted_builder()
    identity = {"audio": "unchanged"}
    assert not store.get(identity, build)[1]
    assert store.get(identity, build)[1]
    config.dataset.max_duration = 12.0
    assert not store.get(identity, build)[1]
    config.dataset.preprocess_steps[0]["params"]["sample_rate"] = 32000
    assert not store.get(identity, build)[1]
    config.trainer.precision = "fp32"
    assert not store.get(identity, build)[1]
    config.diffrhythm2.max_secs = 15.0
    assert not store.get(identity, build)[1]
    assert len(calls) == 5


@pytest.mark.parametrize("damage", ["missing_manifest", "invalid_json", "duplicate_keys", "future_version", "missing_payload"])
def test_partial_and_invalid_manifests_are_not_hits_and_are_preserved(tmp_path, damage):
    store = PrecomputeStore(_config(tmp_path), "backend")
    calls, build = _counted_builder()
    identity = {"id": 1}
    assert not store.get(identity, build)[1]
    manifest_path, payload_path, manifest = _latest_record(store)
    if damage == "missing_manifest":
        manifest_path.unlink()
    elif damage == "invalid_json":
        manifest_path.write_text("{")
    elif damage == "duplicate_keys":
        manifest_path.write_text('{"format":"a","format":"b"}')
    elif damage == "future_version":
        manifest["version"] = MANIFEST_VERSION + 1
        manifest_path.write_text(json.dumps(manifest))
    else:
        payload_path.unlink()
    damaged_manifest = manifest_path.read_bytes() if manifest_path.exists() else None
    damaged_payload = payload_path.read_bytes() if payload_path.exists() else None

    payload, reused = store.get(identity, build)
    assert not reused
    assert payload["encoded"].item() == 2
    assert store.last_report.integrity.status == "invalid"
    assert not store.last_report.verified
    if damaged_manifest is not None:
        assert manifest_path.read_bytes() == damaged_manifest
    if damaged_payload is not None:
        assert payload_path.read_bytes() == damaged_payload
    assert store.get(identity, build)[1]
    assert len(calls) == 2


def test_payload_digest_corruption_is_rejected_before_deserialization(tmp_path, monkeypatch):
    store = PrecomputeStore(_config(tmp_path), "backend")
    calls, build = _counted_builder()
    identity = {"id": 1}
    store.get(identity, build)
    manifest_path, payload_path, _ = _latest_record(store)
    manifest_bytes = manifest_path.read_bytes()
    damaged = bytearray(payload_path.read_bytes())
    damaged[len(damaged) // 2] ^= 1
    payload_path.write_bytes(damaged)
    loaded = []
    real_load = torch.load

    def watched_load(*args, **kwargs):
        loaded.append(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", watched_load)
    payload, reused = store.get(identity, build)
    assert not reused and payload["encoded"].item() == 2
    assert loaded == []
    assert any("sha256" in issue for issue in store.last_report.integrity.issues)
    assert manifest_path.read_bytes() == manifest_bytes
    assert payload_path.read_bytes() == bytes(damaged)
    assert len(calls) == 2


def test_tensor_schema_mismatch_is_rejected_even_with_matching_payload_digest(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "backend")
    calls, build = _counted_builder()
    identity = {"id": 1}
    store.get(identity, build)
    manifest_path, payload_path, manifest = _latest_record(store)
    buffer = io.BytesIO()
    torch.save({"encoded": torch.zeros(3, dtype=torch.int64)}, buffer)
    raw = buffer.getvalue()
    payload_path.write_bytes(raw)
    manifest["payload"]["bytes"] = len(raw)
    manifest["payload"]["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    damaged_manifest = manifest_path.read_bytes()

    payload, reused = store.get(identity, build)
    assert not reused and payload["encoded"].item() == 2
    assert store.last_report.integrity.valid
    assert store.last_report.schema.status == "invalid"
    assert not store.last_report.payload_verified
    assert manifest_path.read_bytes() == damaged_manifest
    assert payload_path.read_bytes() == raw
    assert len(calls) == 2


def test_expected_shape_change_invalidates_and_reports_scope(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "backend", identity_metadata={"model": {"revision": "one"}})
    identity = {"id": 1}
    schema_two = payload_schema({"encoded": torch.zeros(2)})
    schema_three = payload_schema({"encoded": torch.zeros(3)})
    assert not store.get(identity, lambda: {"encoded": torch.zeros(2)}, expected_schema=schema_two)[1]
    assert store.get(identity, lambda: {"encoded": torch.zeros(2)}, expected_schema=schema_two)[1]
    assert store.last_report.integrity.valid and store.last_report.schema.valid
    assert store.last_report.payload_verified
    assert store.last_report.provenance.status == "unknown"
    assert not store.last_report.verified
    old_records = _records(store)
    payload, reused = store.get(identity, lambda: {"encoded": torch.zeros(3)}, expected_schema=schema_three)
    assert not reused and list(payload["encoded"].shape) == [3]
    assert store.last_report.schema.status == "invalid"
    assert all(path.exists() for path in old_records)
    assert store.get(identity, lambda: {"encoded": torch.zeros(3)}, expected_schema=schema_three)[1]


def _write_marker(path):
    Path(path).write_text("unexpected")
    return "unexpected"


class _UnsafePayload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return _write_marker, (str(self.marker),)


def test_matching_digest_never_enables_unsafe_deserialization(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    store = PrecomputeStore(_config(tmp_path), "backend")
    calls, build = _counted_builder()
    identity = {"id": 1}
    store.get(identity, build)
    manifest_path, payload_path, manifest = _latest_record(store)
    buffer = io.BytesIO()
    torch.save({"encoded": _UnsafePayload(marker)}, buffer)
    raw = buffer.getvalue()
    payload_path.write_bytes(raw)
    manifest["payload"]["bytes"] = len(raw)
    manifest["payload"]["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    seen = []
    real_load = torch.load

    def watched_load(*args, **kwargs):
        seen.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", watched_load)
    assert not store.get(identity, build)[1]
    assert seen == [True]
    assert not marker.exists()
    assert payload_path.read_bytes() == raw
    assert store.last_report.integrity.status == "invalid"
    assert len(calls) == 2


def test_legacy_cache_is_ignored_and_preserved(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "backend")
    identity = {"audio": "legacy"}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    legacy = store.root / f"{hashlib.sha256(encoded).hexdigest()[:32]}.pt"
    torch.save({"encoded": torch.tensor([-1])}, legacy)
    old_bytes = legacy.read_bytes()
    calls, build = _counted_builder()
    payload, reused = store.get(identity, build)
    assert not reused and payload["encoded"].item() == 1
    assert any("legacy" in issue for issue in store.last_report.integrity.issues)
    assert legacy.read_bytes() == old_bytes
    assert store.get(identity, build)[1]
    assert len(calls) == 1


@pytest.mark.parametrize("flags", [
    {"precompute_reuse": False},
    {"precompute_rebuild": True},
    {"precompute_reuse": False, "precompute_rebuild": True},
])
def test_reuse_and_rebuild_flags_write_new_preserved_generations(tmp_path, flags):
    store = PrecomputeStore(_config(tmp_path, **flags), "backend")
    calls, build = _counted_builder()
    assert not store.get({"id": 1}, build)[1]
    old = _records(store)
    assert not store.get({"id": 1}, build)[1]
    assert len(calls) == 2
    assert len(_records(store)) == 2
    assert all(path.exists() for path in old)


def test_shape_and_sum_batch_identity_cannot_reuse_without_content_digest(tmp_path):
    store = PrecomputeStore(_config(tmp_path, backend="audioldm"), "audioldm_encoded")
    identity = {"batch": 0, "captions": ["caption"], "shape": [2], "sum": 3.0, "vae": True, "conditioning": False}
    values = [1, 2]
    calls = []

    def build():
        calls.append(1)
        return {"encoded": torch.tensor(values)}

    assert not store.get(identity, build)[1]
    values[:] = [2, 1]
    payload, reused = store.get(identity, build)
    assert not reused and payload["encoded"].tolist() == [2, 1]
    assert any("shape/sum" in issue for issue in store.last_report.integrity.issues)
    assert not (store.root / f"v{MANIFEST_VERSION}").exists()
    first_digest = hashlib.sha256(bytes(values)).hexdigest()
    assert not store.get(identity, build, input_sha256=first_digest)[1]
    assert store.get(identity, build, input_sha256=first_digest)[1]
    values[:] = [1, 2]
    second_digest = hashlib.sha256(bytes(values)).hexdigest()
    assert not store.get(identity, build, input_sha256=second_digest)[1]
    assert len(calls) == 4


def test_interrupted_publication_leaves_debris_but_never_a_hit(tmp_path, monkeypatch):
    store = PrecomputeStore(_config(tmp_path), "backend")
    calls, build = _counted_builder()
    identity = {"id": 1}
    real_link = os.link

    def interrupted(source, destination, *args, **kwargs):
        if str(destination).endswith(".manifest.json"):
            raise OSError("simulated interruption")
        return real_link(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(precompute_module.os, "link", interrupted)
        with pytest.raises(OSError):
            store.get(identity, build)
    entry = next((store.root / f"v{MANIFEST_VERSION}").iterdir())
    debris = {path: path.read_bytes() for path in entry.iterdir() if path.is_file()}
    assert any(path.name.endswith(".pt") for path in debris)
    assert any(path.name.endswith(".tmp") for path in debris)
    assert not store.get(identity, build)[1]
    assert store.last_report.integrity.status == "invalid"
    assert all(path.read_bytes() == data for path, data in debris.items())
    assert store.get(identity, build)[1]
    assert len(calls) == 2


def test_concurrent_writers_and_reader_only_observe_complete_generations(tmp_path):
    reader = PrecomputeStore(_config(tmp_path), "backend")
    writers = [PrecomputeStore(_config(tmp_path, precompute_rebuild=True), "backend") for _ in range(2)]
    identity = {"id": 1}
    assert not reader.get(identity, lambda: {"encoded": torch.zeros(2, dtype=torch.int64)})[1]
    barrier = Barrier(3)

    def write(store, value):
        barrier.wait()
        for _ in range(5):
            payload, reused = store.get(identity, lambda: {"encoded": torch.full((2,), value, dtype=torch.int64)})
            assert not reused and payload["encoded"].tolist() == [value, value]

    def read():
        barrier.wait()
        for _ in range(15):
            payload, reused = reader.get(identity, lambda: {"encoded": torch.full((2,), -1, dtype=torch.int64)})
            assert reused
            assert payload["encoded"].tolist() in ([0, 0], [1, 1], [2, 2])

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(write, writers[0], 1), executor.submit(write, writers[1], 2), executor.submit(read)]
        for future in futures:
            future.result()
    assert len(_records(reader)) == 11
