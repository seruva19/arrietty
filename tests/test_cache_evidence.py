import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from arrietty.cache_integrity import MANIFEST_VERSION, file_fingerprint
from arrietty.training.cache_evidence import (
    PreparedEvidenceChanged,
    capture_revision_evidence,
    evidence_changes,
    input_tree_sha256,
)
from arrietty.training.precompute_store import PrecomputeStore, payload_schema


_DEFAULT = object()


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


def _evidence(tmp_path, *, source_revision="source-1", model_revision="model-1",
              transform_revision="transform-1", parameters=_DEFAULT):
    source = tmp_path / "preprocessor.py"
    encoder = tmp_path / "encoder.bin"
    if not source.exists():
        source.write_bytes(b"source-code")
    if not encoder.exists():
        encoder.write_bytes(b"weights-a")
    if parameters is _DEFAULT:
        parameters = {"crop": {"mode": "fixed", "start": 0, "length": 2}, "sample_rate": 24000}
    return capture_revision_evidence(
        {"source": source, "encoder": encoder}, required_roles=("source", "encoder"),
        source_revision=source_revision, model_revision=model_revision,
        transform_revision=transform_revision, transform_parameters=parameters,
    )


def _records(store):
    return sorted((store.root / f"v{MANIFEST_VERSION}").glob("*/*.manifest.json"))


def _generation_bytes(store):
    result = {}
    for manifest_path in _records(store):
        result[manifest_path] = manifest_path.read_bytes()
        manifest = json.loads(result[manifest_path])
        payload = manifest_path.parent / manifest["payload"]["file"]
        result[payload] = payload.read_bytes()
    return result


def _schema(size=2):
    # This fixture is the producer contract, not a schema read from a manifest.
    return payload_schema({"encoded": torch.zeros(size)})


def test_typed_fingerprint_uses_actual_bytes_types_order_and_strides():
    first = torch.tensor([1.0, 2.0, 3.0, 4.0])
    second = torch.tensor([4.0, 3.0, 2.0, 1.0])
    assert first.shape == second.shape and first.sum() == second.sum()
    assert input_tree_sha256(first) != input_tree_sha256(second)
    assert input_tree_sha256(first) != input_tree_sha256(first.to(torch.float64))
    assert input_tree_sha256([1, 2]) != input_tree_sha256((1, 2))
    assert input_tree_sha256(True) != input_tree_sha256(1)
    assert input_tree_sha256(-0.0) != input_tree_sha256(0.0)
    assert input_tree_sha256({"a": 1, "b": 2}) != input_tree_sha256({"b": 2, "a": 1})
    assert input_tree_sha256(torch.tensor(3.0)) != input_tree_sha256(torch.empty(0))

    view = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)[:, ::2]
    equivalent = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)[:, ::2]
    contiguous = view.contiguous()
    assert torch.equal(view, contiguous) and view.stride() != contiguous.stride()
    assert input_tree_sha256(view) == input_tree_sha256(equivalent)
    assert input_tree_sha256(view) != input_tree_sha256(contiguous)

    grad_input = torch.tensor([1.0, 2.0], requires_grad=True)
    version = grad_input._version
    input_tree_sha256(grad_input)
    assert grad_input.requires_grad and grad_input.grad is None and grad_input._version == version


def test_unsupported_or_nonfinite_inputs_are_explicitly_rejected(tmp_path):
    sparse = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,))
    for value in (float("nan"), complex(1, float("inf")), torch.tensor([float("inf")]),
                  sparse, torch.empty(1, device="meta"), tmp_path / "audio.wav", object()):
        with pytest.raises((TypeError, ValueError)) as error:
            input_tree_sha256(value)
        assert "0x" not in str(error.value)


def test_numpy_input_is_rejected_if_numpy_is_available():
    numpy = pytest.importorskip("numpy")
    with pytest.raises(TypeError, match="NumPy inputs are unsupported"):
        input_tree_sha256(numpy.array([1, 2]))


def test_revision_snapshot_is_immutable_and_partial_roles_are_distinct(tmp_path):
    evidence = _evidence(tmp_path)
    document = evidence.as_dict()
    encoder = tmp_path / "encoder.bin"
    snapshot = document["roles"]["encoder"]["files"][0]
    assert snapshot["sha256"] == hashlib.sha256(b"weights-a").hexdigest()
    assert snapshot["bytes"] == len(b"weights-a")
    document["roles"]["encoder"]["files"][0]["sha256"] = "changed"
    assert evidence.as_dict()["roles"]["encoder"]["files"][0]["sha256"] == snapshot["sha256"] or snapshot["sha256"] == "changed"
    assert evidence.as_dict()["roles"]["encoder"]["files"][0]["sha256"] == hashlib.sha256(b"weights-a").hexdigest()
    assert evidence.revision_report().valid and evidence.transform_report().valid
    assert any("declared-only" in issue for issue in evidence.revision_report().issues)
    encoder.write_bytes(b"weights-b")
    assert evidence.as_dict()["roles"]["encoder"]["files"][0]["sha256"] == hashlib.sha256(b"weights-a").hexdigest()
    assert any("role 'encoder' changed" in issue for issue in evidence_changes(evidence, _evidence(tmp_path)))

    partial = capture_revision_evidence(
        {"encoder": [encoder, tmp_path / "missing.bin"]}, required_roles=("encoder", "source"),
        source_revision=None, model_revision="model-1", transform_revision="transform-1",
        transform_parameters={"crop": {"mode": "fixed", "start": 0}},
    )
    revision = partial.revision_report()
    assert revision.status == "unknown"
    assert any("role 'encoder' is partial" in issue for issue in revision.issues)
    assert any("role 'source' is missing" in issue for issue in revision.issues)
    assert any("source_revision is unknown" in issue for issue in revision.issues)
    assert any("model_revision label is declared-only" in issue for issue in revision.issues)
    assert partial.transform_report().status == "unknown"
    assert any("length is missing" in issue for issue in partial.transform_report().issues)


def test_prepared_builder_gets_one_isolated_sample_and_hit_is_usable_unverified(tmp_path):
    evidence = _evidence(tmp_path)
    store = PrecomputeStore(_config(tmp_path), "prepared", identity_metadata={
        "verified": True, "model": {"verified": True}, "loaded_model_provenance": {"verified": True},
    })

    class Dataset:
        calls = 0

        def __getitem__(self, index):
            self.calls += 1
            return {"audio": torch.tensor([1.0, 2.0]), "caption": ("hello",)}

    dataset = Dataset()
    sample = dataset[0]
    calls = []

    def build(captured):
        calls.append(captured)
        assert captured is not sample and captured["audio"] is not sample["audio"]
        assert type(captured) is dict and type(captured["caption"]) is tuple
        assert captured["audio"].device == sample["audio"].device
        assert not captured["audio"].requires_grad
        return {"encoded": captured["audio"].clone()}

    payload, reused = store.get_prepared({"id": 1}, sample, build, evidence=evidence, expected_schema=_schema())
    assert not reused and payload["encoded"].tolist() == [1.0, 2.0]
    first_record = _records(store)[0]
    manifest = json.loads(first_record.read_text())
    assert manifest["identity"]["input_sha256"] == input_tree_sha256(sample)
    payload, reused = store.get_prepared({"id": 1}, sample, build, evidence=evidence, expected_schema=_schema())
    assert reused and payload["encoded"].tolist() == [1.0, 2.0]
    assert dataset.calls == 1 and len(calls) == 1
    assert sample["audio"].tolist() == [1.0, 2.0]
    report = store.last_prepared_report
    assert report.usable_unverified and not report.verified
    assert report.payload_integrity.valid and report.expected_schema.valid
    assert report.input_binding.valid and report.revision_binding.valid and report.transform_binding.valid
    assert report.loaded_model_provenance.status == "unknown"
    assert store.last_report.provenance.status == "unknown" and not store.last_report.verified
    assert report.to_dict()["loaded_model_provenance"]["status"] == "unknown"


def test_input_source_revisions_and_transform_independently_partition_generations(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"one")
    store = PrecomputeStore(_config(tmp_path), "prepared")
    evidence = _evidence(tmp_path)
    identity = {"id": 1, "source": file_fingerprint(audio)}
    calls = []

    def build(sample):
        calls.append(1)
        return {"encoded": sample["audio"].clone()}

    first = {"audio": torch.tensor([1.0, 2.0])}
    changed = {"audio": torch.tensor([2.0, 1.0])}
    assert first["audio"].shape == changed["audio"].shape
    assert first["audio"].sum() == changed["audio"].sum()
    assert not store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    assert store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    old = _generation_bytes(store)
    assert not store.get_prepared(identity, changed, build, evidence=evidence, expected_schema=_schema())[1]
    assert any("prepared input" in reason for reason in store.last_prepared_report.reasons)
    assert store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]

    audio.write_bytes(b"two")
    identity = {"id": 1, "source": file_fingerprint(audio)}
    assert not store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    assert any("caller/source identity changed" in reason for reason in store.last_prepared_report.reasons)
    (tmp_path / "encoder.bin").write_bytes(b"weights-b")
    evidence = _evidence(tmp_path)
    assert not store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    assert any("role 'encoder' changed" in reason for reason in store.last_prepared_report.reasons)
    evidence = _evidence(tmp_path, source_revision="source-2")
    assert not store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    assert any("source_revision changed" in reason for reason in store.last_prepared_report.reasons)
    evidence = _evidence(tmp_path, source_revision="source-2", model_revision="model-2")
    assert not store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    assert any("model_revision changed" in reason for reason in store.last_prepared_report.reasons)
    evidence = _evidence(tmp_path, source_revision="source-2", model_revision="model-2", transform_revision="transform-2")
    assert not store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    assert any("transform revision changed" in reason for reason in store.last_prepared_report.reasons)
    evidence = _evidence(
        tmp_path, source_revision="source-2", model_revision="model-2", transform_revision="transform-2",
        parameters={"crop": {"mode": "fixed", "start": 1, "length": 2}, "sample_rate": 24000},
    )
    assert not store.get_prepared(identity, first, build, evidence=evidence, expected_schema=_schema())[1]
    assert any("transform/crop parameters changed" in reason for reason in store.last_prepared_report.reasons)
    assert len(calls) == 8 and len(_records(store)) == 8
    assert all(path.read_bytes() == data for path, data in old.items())
    assert not store.last_prepared_report.verified


@pytest.mark.parametrize("parameters", [
    None, {}, {"crop": {"mode": "fixed", "start": 0}},
    {"crop": {"mode": "random", "start": 0, "length": 2}},
    {"crop": {"mode": "partial"}},
])
def test_incomplete_crop_bypasses_only_prepared_persistence(tmp_path, parameters):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    evidence = _evidence(tmp_path, parameters=parameters)
    calls = []

    def build(sample):
        calls.append(1)
        return {"encoded": sample.clone()}

    for _ in range(2):
        assert not store.get_prepared({"id": 1}, torch.tensor([1.0, 2.0]), build,
                                      evidence=evidence, expected_schema=_schema())[1]
        assert store.last_prepared_report.decision == "bypassed"
        assert store.last_prepared_report.transform_binding.status == "unknown"
        assert not store.last_prepared_report.verified
        assert any("crop" in reason for reason in store.last_prepared_report.reasons)
    assert len(calls) == 2 and not _records(store)
    # The original get API remains available and is not globally disabled.
    assert not store.get({"legacy": 1}, lambda: {"encoded": torch.zeros(2)})[1]
    assert store.get({"legacy": 1}, lambda: {"encoded": torch.zeros(2)})[1]


@pytest.mark.parametrize("mode", ["fixed", "random"])
@pytest.mark.parametrize(("field", "value", "requirement"), [
    ("start", "not-a-position", "a finite number"),
    ("start", "0", "a finite number"),
    ("start", True, "a finite number"),
    ("start", False, "a finite number"),
    ("start", None, "a finite number"),
    ("start", [], "a finite number"),
    ("start", -1, "nonnegative"),
    ("start", -0.5, "nonnegative"),
    ("start", float("nan"), "a finite number"),
    ("start", float("inf"), "a finite number"),
    ("start", float("-inf"), "a finite number"),
    ("length", "not-a-length", "a finite number"),
    ("length", "2", "a finite number"),
    ("length", True, "a finite number"),
    ("length", False, "a finite number"),
    ("length", {}, "a finite number"),
    ("length", None, "a finite number"),
    ("length", 0, "positive"),
    ("length", -0.0, "positive"),
    ("length", -1, "positive"),
    ("length", -0.5, "positive"),
    ("length", float("nan"), "a finite number"),
    ("length", float("inf"), "a finite number"),
    ("length", float("-inf"), "a finite number"),
])
def test_malformed_crop_bypasses_prepared_reads_and_writes(
    tmp_path, monkeypatch, mode, field, value, requirement,
):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    crop = {"mode": mode, "start": 0, "length": 2}
    if mode == "random":
        crop["seed"] = 17
    crop[field] = value
    parameters = {"crop": crop, "sample_rate": 24000}
    before_parameters = repr(parameters)
    evidence = _evidence(tmp_path, parameters=parameters)
    issue = f"crop {field} must be {requirement}"
    assert evidence.transform_report().status == "unknown"
    assert issue in evidence.transform_report().issues
    json.dumps(evidence.as_dict(), allow_nan=False)

    def forbidden(*args, **kwargs):
        pytest.fail("malformed crop attempted persistent cache access")

    monkeypatch.setattr(store, "_read_candidate", forbidden)
    monkeypatch.setattr(store, "_publish", forbidden)
    sample = torch.tensor([1.0, 2.0])
    original = sample.clone()
    version = sample._version
    calls = []

    def build(captured):
        assert captured is not sample and captured.data_ptr() != sample.data_ptr()
        assert torch.equal(captured, sample)
        calls.append(captured)
        return {"encoded": captured + len(calls)}

    for index in (1, 2):
        payload, reused = store.get_prepared(
            {"id": 1}, sample, build, evidence=evidence, expected_schema=_schema(),
        )
        assert not reused and payload["encoded"].tolist() == [1.0 + index, 2.0 + index]
        report = store.last_prepared_report
        assert report is not None
        assert report.decision == "bypassed"
        assert report.status == "unknown" and not report.verified and not report.usable_unverified
        assert report.payload_integrity.status == "unknown"
        assert report.input_binding.valid and report.revision_binding.valid and report.expected_schema.valid
        assert report.transform_binding.status == "unknown" and issue in report.transform_binding.issues
        assert report.loaded_model_provenance.status == "unknown"
        assert issue in report.reasons and report.candidate is None and report.published is None
        assert not _records(store)
    assert len(calls) == 2 and calls[0] is not calls[1]
    assert torch.equal(sample, original) and sample._version == version
    assert repr(parameters) == before_parameters
    assert not (store.root / f"v{MANIFEST_VERSION}").exists()


def test_missing_revision_and_schema_bypass_without_publishing(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    missing = _evidence(tmp_path, model_revision=None)
    calls = []

    def build(sample):
        calls.append(1)
        return {"encoded": sample.clone()}

    for _ in range(2):
        assert not store.get_prepared({"id": 1}, torch.tensor([1.0, 2.0]), build,
                                      evidence=missing, expected_schema=_schema())[1]
    assert store.last_prepared_report.revision_binding.status == "unknown"
    assert any("model_revision is unknown" in reason for reason in store.last_prepared_report.reasons)
    complete = _evidence(tmp_path)
    assert not store.get_prepared({"id": 1}, torch.tensor([1.0, 2.0]), build, evidence=complete)[1]
    assert store.last_prepared_report.expected_schema.status == "unknown"
    assert any("expected schema missing" in reason for reason in store.last_prepared_report.reasons)
    assert len(calls) == 3 and not _records(store)


@pytest.mark.parametrize("crop", [
    {"mode": "fixed", "start": 0, "length": 2},
    {"mode": "fixed", "start": -0.0, "length": 0.5},
    {"mode": "random", "start": 0, "length": 2, "seed": 0},
    {"mode": "random", "start": 0.5, "length": 1.5, "seed": "seed-v1"},
    {"mode": "none"},
    {"mode": "not_applicable"},
])
def test_complete_crop_modes_still_reuse_prepared_generation(tmp_path, crop):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    parameters = {"crop": crop, "sample_rate": 24000}
    before_parameters = repr(parameters)
    evidence = _evidence(tmp_path, parameters=parameters)
    assert evidence.transform_report().valid
    sample = torch.tensor([1.0, 2.0])
    original = sample.clone()
    calls = []

    def build(captured):
        calls.append(captured)
        return {"encoded": captured.clone()}

    payload, reused = store.get_prepared(
        {"id": 1}, sample, build, evidence=evidence, expected_schema=_schema(),
    )
    assert not reused and torch.equal(payload["encoded"], sample)
    report = store.last_prepared_report
    assert report.decision == "built" and report.transform_binding.valid
    assert not report.verified and not report.usable_unverified and report.published is not None
    assert len(_records(store)) == 1
    generation = _generation_bytes(store)

    payload, reused = store.get_prepared(
        {"id": 1}, sample, build, evidence=evidence, expected_schema=_schema(),
    )
    assert reused and torch.equal(payload["encoded"], sample)
    report = store.last_prepared_report
    assert report.decision == "reused" and report.usable_unverified
    assert report.status == "unknown" and not report.verified
    assert report.transform_binding.valid and report.loaded_model_provenance.status == "unknown"
    assert store.last_report.provenance.status == "unknown" and not store.last_report.verified
    assert len(calls) == 1 and torch.equal(sample, original)
    assert repr(parameters) == before_parameters
    assert _generation_bytes(store) == generation


def test_mutation_of_captured_view_is_detected_without_mutating_original(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    evidence = _evidence(tmp_path)
    base = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    sample = {"audio": base[:, 1::2]}
    original = base.clone()
    calls = []

    def mutate_then_restore(captured):
        calls.append(1)
        assert captured["audio"].stride() == sample["audio"].stride()
        assert captured["audio"].storage_offset() == sample["audio"].storage_offset()
        assert captured["audio"].device == sample["audio"].device
        assert not captured["audio"].requires_grad
        captured["audio"].add_(1)
        captured["audio"].sub_(1)
        return {"encoded": torch.zeros(2)}

    with pytest.raises(PreparedEvidenceChanged, match="captured prepared input mutated"):
        store.get_prepared({"id": 1}, sample, mutate_then_restore, evidence=evidence, expected_schema=_schema())
    assert calls == [1] and torch.equal(base, original)
    assert not _records(store)
    assert store.last_prepared_report.input_binding.status == "invalid"
    assert any("mutated" in reason for reason in store.last_prepared_report.reasons)


def test_malformed_and_trainable_prepared_inputs_do_not_call_builder_or_publish(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    evidence = _evidence(tmp_path)
    calls = []

    def build(sample):
        calls.append(1)
        return {"encoded": torch.zeros(2)}

    sparse = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,))
    for sample in (torch.tensor([float("nan")]), sparse, tmp_path / "clip.wav",
                   torch.tensor([1.0], requires_grad=True), object()):
        with pytest.raises((TypeError, ValueError)):
            store.get_prepared({"id": 1}, sample, build, evidence=evidence, expected_schema=_schema())
        assert store.last_prepared_report.input_binding.status == "invalid"
    assert calls == [] and not _records(store)


def test_malformed_crop_cannot_read_old_matching_generation(tmp_path, monkeypatch):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    identity = {"id": 1}
    sample = torch.tensor([1.0, 2.0])
    original = sample.clone()
    valid = _evidence(tmp_path)
    payload, reused = store.get_prepared(
        identity, sample, lambda captured: {"encoded": captured.clone()},
        evidence=valid, expected_schema=_schema(),
    )
    assert not reused and torch.equal(payload["encoded"], sample)
    valid_generation = _generation_bytes(store)
    assert valid_generation

    parameters = {
        "crop": {"mode": "fixed", "start": "not-a-position", "length": False},
        "sample_rate": 24000,
    }
    before_parameters = repr(parameters)
    malformed = _evidence(tmp_path, parameters=parameters)
    # Recreate the exact prepared identity through the untouched legacy API,
    # modeling a generation published by the pre-fix implementation.
    wrapped = {"prepared_v1": {"caller": identity, "revision_evidence": malformed.as_dict()}}
    digest = input_tree_sha256(sample)
    cached_payload = {"encoded": torch.tensor([91.0, 92.0])}
    _, reused = store.get(wrapped, lambda: cached_payload, expected_schema=_schema(), input_sha256=digest)
    assert not reused and len(_records(store)) == 2
    generations = _generation_bytes(store)
    assert all(generations[path] == content for path, content in valid_generation.items())

    cached, reused = store.get(
        wrapped, lambda: pytest.fail("matching old generation should be readable through legacy get"),
        expected_schema=_schema(), input_sha256=digest,
    )
    assert reused and torch.equal(cached["encoded"], cached_payload["encoded"])
    calls = []

    def build(captured):
        assert captured is not sample and captured.data_ptr() != sample.data_ptr()
        calls.append(captured)
        return {"encoded": captured + 10 * len(calls)}

    def forbidden(*args, **kwargs):
        pytest.fail("malformed crop attempted persistent cache access")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_read_candidate", forbidden)
        patch.setattr(store, "_publish", forbidden)
        for index in (1, 2):
            payload, reused = store.get_prepared(
                identity, sample, build, evidence=malformed, expected_schema=_schema(),
            )
            assert not reused and payload["encoded"].tolist() == [1.0 + 10 * index, 2.0 + 10 * index]
            report = store.last_prepared_report
            assert report.decision == "bypassed" and report.transform_binding.status == "unknown"
            assert report.status == "unknown" and not report.verified and not report.usable_unverified
            assert report.loaded_model_provenance.status == "unknown"
            assert "crop start must be a finite number" in report.reasons
            assert "crop length must be a finite number" in report.reasons
            assert report.candidate is None and report.published is None

    assert len(calls) == 2 and calls[0] is not calls[1]
    assert torch.equal(sample, original) and repr(parameters) == before_parameters
    assert len(_records(store)) == 2 and _generation_bytes(store) == generations
    payload, reused = store.get_prepared(
        identity, sample, lambda _: pytest.fail("valid old generation should be reused"),
        evidence=valid, expected_schema=_schema(),
    )
    assert reused and torch.equal(payload["encoded"], sample)
    assert store.last_prepared_report.usable_unverified
    assert store.last_prepared_report.loaded_model_provenance.status == "unknown"
    cached, reused = store.get(
        wrapped, lambda: pytest.fail("legacy generation should remain reusable"),
        expected_schema=_schema(), input_sha256=digest,
    )
    assert reused and torch.equal(cached["encoded"], cached_payload["encoded"])
    assert store.last_report.provenance.status == "unknown" and not store.last_report.verified
    assert _generation_bytes(store) == generations


def test_changed_identity_or_schema_during_build_preserves_old_generation(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    evidence = _evidence(tmp_path)
    identity = {"id": 1}
    sample = torch.tensor([1.0, 2.0])
    schema = _schema()
    assert not store.get_prepared(identity, sample, lambda x: {"encoded": x.clone()},
                                  evidence=evidence, expected_schema=schema)[1]
    old = _generation_bytes(store)
    store.rebuild = True

    def change_identity(captured):
        identity["id"] = 2
        return {"encoded": captured.clone()}

    with pytest.raises(PreparedEvidenceChanged, match="caller/source identity changed"):
        store.get_prepared(identity, sample, change_identity, evidence=evidence, expected_schema=schema)
    assert all(path.read_bytes() == data for path, data in old.items())
    assert len(_records(store)) == 1
    assert any("previous generations retained" in reason for reason in store.last_prepared_report.reasons)

    identity["id"] = 1

    def change_schema(captured):
        schema["items"]["encoded"]["shape"] = [3]
        return {"encoded": captured.clone()}

    with pytest.raises(PreparedEvidenceChanged, match="expected schema changed"):
        store.get_prepared(identity, sample, change_schema, evidence=evidence, expected_schema=schema)
    assert store.last_prepared_report.expected_schema.status == "invalid"
    assert all(path.read_bytes() == data for path, data in old.items())
    assert len(_records(store)) == 1


def test_corruption_and_expected_schema_change_publish_fresh_preserved_generations(tmp_path):
    store = PrecomputeStore(_config(tmp_path), "prepared")
    evidence = _evidence(tmp_path)
    sample = torch.tensor([1.0, 2.0])
    calls = []

    def build(captured):
        calls.append(1)
        return {"encoded": captured.clone()}

    assert not store.get_prepared({"id": 1}, sample, build, evidence=evidence, expected_schema=_schema())[1]
    manifest_path = _records(store)[0]
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    payload_path = manifest_path.parent / manifest["payload"]["file"]
    damaged = bytearray(payload_path.read_bytes())
    damaged[len(damaged) // 2] ^= 1
    payload_path.write_bytes(damaged)
    assert not store.get_prepared({"id": 1}, sample, build, evidence=evidence, expected_schema=_schema())[1]
    assert store.last_prepared_report.payload_integrity.status == "invalid"
    assert any("sha256" in reason for reason in store.last_prepared_report.reasons)
    assert any("retained" in reason for reason in store.last_prepared_report.reasons)
    assert manifest_path.read_bytes() == manifest_bytes and payload_path.read_bytes() == bytes(damaged)
    assert store.get_prepared({"id": 1}, sample, build, evidence=evidence, expected_schema=_schema())[1]
    assert store.last_prepared_report.usable_unverified
    preserved = _generation_bytes(store)

    assert not store.get_prepared({"id": 1}, sample, lambda _: {"encoded": torch.zeros(3)},
                                  evidence=evidence, expected_schema=_schema(3))[1]
    assert store.last_prepared_report.expected_schema.status == "invalid"
    assert any("schema" in reason for reason in store.last_prepared_report.reasons)
    assert all(path.read_bytes() == data for path, data in preserved.items())
    assert len(_records(store)) == 3
