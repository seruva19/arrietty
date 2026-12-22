from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import pytest

from arrietty.training.artifact_index import (
    artifact_path,
    build_artifact_index,
    load_artifact_index,
    materialize_declared_outputs,
    metric_history,
    retain_generated_output_files,
)
from arrietty.training.run_store import RunStore, read_persisted_events
from arrietty.training.package_export import create_adapter_package


def _record(run_dir: Path, status: str = "completed") -> dict[str, object]:
    return {
        "run_id": "run-1",
        "project_name": "demo",
        "output_dir": str(run_dir),
        "status": status,
        "stage": status,
        "started_at": "2026-01-01T00:00:00Z",
    }


def test_run_store_recovers_registry_and_marks_active_run_interrupted(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.upsert(_record(tmp_path / "external-run", status="running"))

    restored = RunStore(tmp_path).get("run-1")

    assert restored is not None
    assert restored["status"] == "interrupted"


def test_artifact_index_exposes_epoch_samples_and_confines_content(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    sample = run_dir / "samples" / "epoch-003.wav"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"RIFFdemo")
    checkpoint = run_dir / "checkpoints" / "step-000120"
    checkpoint.mkdir(parents=True)

    index = build_artifact_index(run_dir)
    sample_record = next(item for item in index["artifacts"] if item["kind"] == "sample")

    assert sample_record["epoch"] == 3
    assert artifact_path(run_dir, sample_record["artifact_id"]) == sample.resolve()
    assert any(item["kind"] == "checkpoint" and item["step"] == 120 for item in index["artifacts"])


def test_external_declared_audio_and_native_midi_are_retained_as_run_samples(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "generated" / "sample.wav"
    external.parent.mkdir()
    external.write_bytes(b"RIFFdemo")
    midi = external.with_suffix(".mid")
    midi.write_bytes(b"MThd-demo")
    unrelated = external.parent / "unrelated.mid"
    unrelated.write_bytes(b"do not copy")
    event = {
        "kind": "sample",
        "payload": {"path": str(external), "midi": str(midi), "other": str(unrelated)},
    }
    (run_dir / "events.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")

    retained = materialize_declared_outputs(run_dir, external)
    index = build_artifact_index(run_dir)

    assert {path.name for path in retained} == {"sample.wav", "sample.mid"}
    samples = [item for item in index["artifacts"] if item["kind"] == "sample"]
    assert {item["name"] for item in samples} == {"sample.wav", "sample.mid"}
    assert not (run_dir / "samples" / "unrelated.mid").exists()
    assert all(artifact_path(run_dir, item["artifact_id"]) is not None for item in samples)


def test_retain_generated_outputs_copies_only_explicit_files_and_keeps_internal_files(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training import artifact_index

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    paths = [external / "score.wav", external / "score.mid", external / "score.abc"]
    for path in paths:
        path.write_text(path.name, encoding="utf-8")
    (external / "unrelated.wav").write_text("not an output", encoding="utf-8")
    retained = retain_generated_output_files(run_dir, paths)
    assert [path.name for path in retained] == [path.name for path in paths]
    assert all(path.is_file() and path.parent == run_dir / "samples" for path in retained)
    assert not (run_dir / "samples" / "unrelated.wav").exists()
    index = build_artifact_index(run_dir)
    assert {item["name"] for item in index["artifacts"]} == {path.name for path in paths}
    assert next(item for item in index["artifacts"] if item["name"] == "score.abc")["kind"] == "score"

    monkeypatch.setattr(artifact_index.shutil, "copyfileobj", lambda *_args: pytest.fail("internal output must not be copied"))
    assert retain_generated_output_files(run_dir, retained) == [path.resolve() for path in retained]


@pytest.mark.parametrize("escape", ["directory", "file"])
@pytest.mark.parametrize("inside", [False, True])
def test_retain_generated_outputs_rejects_symlink_escape(tmp_path: Path, escape: str, inside: bool) -> None:
    from arrietty.config import ConfigError

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external.wav"
    external.write_bytes(b"generated")
    destination = (run_dir if inside else tmp_path) / "other"
    destination.mkdir()
    samples = run_dir / "samples"
    try:
        if escape == "directory":
            samples.symlink_to(destination, target_is_directory=True)
        else:
            samples.mkdir()
            (samples / external.name).symlink_to(destination / external.name)
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    with pytest.raises(ConfigError, match="symlink"):
        retain_generated_output_files(run_dir, [external])
    assert not (destination / external.name).exists()


@pytest.mark.parametrize("same_file", [False, True])
def test_existing_identical_run_output_is_reused_without_a_write(tmp_path: Path, monkeypatch, same_file: bool) -> None:
    from arrietty.training import artifact_index

    run_dir = tmp_path / "run"
    samples = run_dir / "samples"
    samples.mkdir(parents=True)
    source = tmp_path / "sample.wav"
    source.write_bytes(b"identical output")
    target = samples / source.name
    if same_file:
        try:
            os.link(source, target)
        except OSError:
            pytest.skip("Hardlink creation is unavailable")
    else:
        target.write_bytes(source.read_bytes())
    previous = target.stat()
    (run_dir / "events.jsonl").write_text(
        json.dumps({"kind": "sample", "payload": {"path": str(source)}}) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(artifact_index.shutil, "copyfileobj", lambda *_args: pytest.fail("identical output must not be rewritten"))
    assert retain_generated_output_files(run_dir, [source]) == [target]
    assert materialize_declared_outputs(run_dir, source) == [target]
    assert target.read_bytes() == b"identical output"
    assert target.stat().st_mtime_ns == previous.st_mtime_ns


@pytest.mark.parametrize("kind", ["regular", "hardlink", "directory"])
def test_existing_different_run_output_is_never_overwritten(tmp_path: Path, kind: str) -> None:
    from arrietty.config import ConfigError

    run_dir = tmp_path / "run"
    samples = run_dir / "samples"
    samples.mkdir(parents=True)
    source = tmp_path / "sample.wav"
    source.write_bytes(b"new audio")
    target = samples / source.name
    protected = tmp_path / "protected.wav"
    protected.write_bytes(b"old audio")
    if kind == "hardlink":
        try:
            os.link(protected, target)
        except OSError:
            pytest.skip("Hardlink creation is unavailable")
    elif kind == "directory":
        target.mkdir()
    else:
        target.write_bytes(protected.read_bytes())
    with pytest.raises(ConfigError, match="already exists.*fresh run directory"):
        retain_generated_output_files(run_dir, [source])
    assert protected.read_bytes() == b"old audio"
    if kind == "directory":
        assert target.is_dir()
    else:
        assert target.read_bytes() == b"old audio"
    assert source.read_bytes() == b"new audio"


def test_materialize_does_not_overwrite_a_previously_retained_producer_output(tmp_path: Path) -> None:
    from arrietty.config import ConfigError

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    source = tmp_path / "sample.wav"
    source.write_bytes(b"first")
    retained = retain_generated_output_files(run_dir, [source])[0]
    (run_dir / "events.jsonl").write_text(
        json.dumps({"kind": "sample", "payload": {"path": str(source)}}) + "\n", encoding="utf-8"
    )
    source.write_bytes(b"other")
    with pytest.raises(ConfigError, match="already exists.*fresh run directory"):
        materialize_declared_outputs(run_dir, source)
    assert retained.read_bytes() == b"first"
    assert source.read_bytes() == b"other"


@pytest.mark.parametrize("identical", [False, True])
def test_retaining_output_does_not_overwrite_a_concurrently_created_target(
    tmp_path: Path, monkeypatch, identical: bool,
) -> None:
    from arrietty.config import ConfigError

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    source = tmp_path / "sample.wav"
    source.write_bytes(b"first")
    target = run_dir / "samples" / source.name
    competing = b"first" if identical else b"other"
    original_open = Path.open
    injected = []

    def concurrent_open(self, mode="r", *args, **kwargs):
        if self == target and mode == "xb" and not injected:
            injected.append(True)
            with original_open(self, "wb") as output:
                output.write(competing)
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", concurrent_open)
    if identical:
        assert retain_generated_output_files(run_dir, [source]) == [target]
    else:
        with pytest.raises(ConfigError, match="already exists.*fresh run directory"):
            retain_generated_output_files(run_dir, [source])
    assert injected and target.read_bytes() == competing
    assert source.read_bytes() == b"first"


def test_persisted_events_feed_metric_history(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = [
        {"index": 0, "timestamp": "t0", "level": "info", "kind": "epoch", "message": "epoch", "payload": {"loss": 0.5, "epoch": 1}},
        {"index": 1, "timestamp": "t1", "level": "info", "kind": "checkpoint", "message": "saved", "payload": {"path": "checkpoint"}},
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    record = _record(run_dir)

    assert len(read_persisted_events(record)) == 2
    history = metric_history(run_dir)
    assert history[0]["metrics"] == {"loss": 0.5, "epoch": 1}
    assert history[1]["kind"] == "checkpoint"


def test_adapter_package_includes_checkpoint_and_only_explicit_samples(tmp_path: Path) -> None:
    run_dir = tmp_path / 'run'
    checkpoint = run_dir / 'checkpoints' / 'step-000010'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'adapter.safetensors').write_bytes(b'weights')
    (run_dir / 'config.resolved.yaml').write_text('project_name: demo' + chr(10), encoding='utf-8')
    sample = run_dir / 'samples' / 'epoch-001.wav'
    sample.parent.mkdir()
    sample.write_bytes(b'RIFFdemo')
    index = build_artifact_index(run_dir)
    source = next(item for item in index['artifacts'] if item['kind'] == 'checkpoint')
    selected = next(item for item in index['artifacts'] if item['kind'] == 'sample')
    ref = {'run_id': 'run-1', 'artifact_id': selected['artifact_id']}

    result = create_adapter_package(
        run_dir, source_run_id='run-1', artifact_id=source['artifact_id'], package_name='demo adapter',
        workflow='demo', sample_refs=[ref], sample_run_roots={'run-1': run_dir}, license_note='Research use',
    )

    with zipfile.ZipFile(result['package_path']) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert archive.read('adapter/step-000010/adapter.safetensors') == b'weights'
        assert archive.read(manifest['samples'][0]['path']) == b'RIFFdemo'
        assert manifest['samples'][0]['ref'] == ref
        assert manifest['license_note']['text'] == 'Research use'
        assert manifest['license_note']['permission_grant'] is False
        assert 'reports/config.resolved.yaml' not in archive.namelist()


def test_checkpoint_stack_binds_latest_artifact_from_named_workflow(tmp_path: Path) -> None:
    from arrietty.graph_runtime_bindings import bind_runtime_artifacts

    run_dir = tmp_path / "run"
    older = run_dir / "checkpoints" / "step-000010"
    newer = run_dir / "checkpoints" / "step-000020"
    older.mkdir(parents=True)
    newer.mkdir()
    older.touch()
    newer.touch()
    graph = {
        "name": "Inference",
        "nodes": [
            {
                "id": "stack",
                "type": "checkpoint_index",
                "params": {"workflow_name": "Training", "run_scope": "all"},
            }
        ],
        "edges": [],
    }

    bound = bind_runtime_artifacts(
        graph,
        [{**_record(run_dir), "workflow_name": "Training"}],
    )
    params = bound["nodes"][0]["params"]

    assert params["selected_run_id"] == "run-1"
    assert params["selected_checkpoint_step"] == 20
    assert params["selected_checkpoint_path"].endswith("step-000020")
    assert "selected_checkpoint_path" not in graph["nodes"][0]["params"]


def test_checkpoint_stack_prefers_peft_adapter_directory_over_generated_tokens(tmp_path: Path) -> None:
    from arrietty.graph_runtime_bindings import bind_runtime_artifacts

    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    tokens = run_dir / "samples" / "muse_tokens.pt"
    tokens.parent.mkdir()
    tokens.write_bytes(b"tokens")
    graph = {
        "name": "Inference",
        "nodes": [{
            "id": "stack",
            "type": "checkpoint_index",
            "params": {"workflow_name": "Training", "run_scope": "all"},
        }],
        "edges": [],
    }

    index = build_artifact_index(run_dir)
    assert not any(item["name"] == "muse_tokens.pt" for item in index["artifacts"])
    adapter_artifact = next(item for item in index["artifacts"] if item["kind"] == "adapter")
    assert adapter_artifact["path"] == str(adapter.resolve())

    bound = bind_runtime_artifacts(graph, [{**_record(run_dir), "workflow_name": "Training"}])
    assert bound["nodes"][0]["params"]["selected_checkpoint_path"] == str(adapter.resolve())


def _paired_adapter(root: Path) -> None:
    for head in ("transformer", "transformer2"):
        directory = root / head
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 32}', encoding="utf-8")
        (directory / "adapter_model.safetensors").write_bytes(b"weights")


def test_songgeneration_pair_roots_replace_components_in_adapter_and_checkpoint_index(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    checkpoint = run_dir / "checkpoints" / "step-000001"
    final = run_dir / "final_adapter"
    _paired_adapter(checkpoint)
    _paired_adapter(final)

    index = build_artifact_index(run_dir)
    loadable = [item for item in index["artifacts"] if item["kind"] in {"adapter", "checkpoint", "weights"}]

    assert index["version"] == 4
    assert {(item["path"], item["kind"]) for item in loadable} == {
        (str(checkpoint.resolve()), "adapter"),
        (str(final.resolve()), "adapter"),
    }
    assert next(item for item in loadable if item["path"] == str(checkpoint.resolve()))["step"] == 1


def test_checkpoint_binding_rebuilds_stale_component_cache_without_rewriting_history(tmp_path: Path) -> None:
    from arrietty.graph_runtime_bindings import bind_runtime_artifacts

    run_dir = tmp_path / "run"
    checkpoint = run_dir / "checkpoints" / "step-000001"
    final = run_dir / "final_adapter"
    _paired_adapter(checkpoint)
    _paired_adapter(final)
    os.utime(checkpoint, (100, 100))
    os.utime(final, (200, 200))
    stale = json.dumps({"version": 1, "run_dir": str(run_dir), "artifacts": [{
        "artifact_id": "old-component-id", "kind": "adapter", "name": "transformer2",
        "path": str(final / "transformer2"), "modified_at": 300,
    }]})
    cache = run_dir / "artifacts.json"
    cache.write_text(stale, encoding="utf-8")
    graph = {"name": "Inference", "nodes": [{"id": "stack", "type": "checkpoint_index", "params": {
        "workflow_name": "Training", "selected_run_id": "run-1", "selected_checkpoint_path": str(final),
    }}], "edges": []}

    bound = bind_runtime_artifacts(graph, [{**_record(run_dir), "workflow_name": "Training"}])

    assert bound["nodes"][0]["params"]["selected_checkpoint_path"] == str(final.resolve())
    assert load_artifact_index(run_dir)["version"] == 4
    assert cache.read_text(encoding="utf-8") == stale


def test_checkpoint_binding_preserves_explicit_paired_checkpoint_artifact_id(tmp_path: Path) -> None:
    from arrietty.graph_runtime_bindings import bind_runtime_artifacts

    run_dir = tmp_path / "run"
    checkpoint = run_dir / "checkpoints" / "step-000001"
    final = run_dir / "final_adapter"
    _paired_adapter(checkpoint)
    _paired_adapter(final)
    os.utime(checkpoint, (100, 100))
    os.utime(final, (200, 200))
    indexed = next(item for item in build_artifact_index(run_dir)["artifacts"] if item["path"] == str(checkpoint.resolve()))
    graph = {"name": "Inference", "nodes": [{"id": "stack", "type": "checkpoint_index", "params": {
        "workflow_name": "Training", "selected_checkpoint_id": indexed["artifact_id"],
    }}], "edges": []}

    bound = bind_runtime_artifacts(graph, [{**_record(run_dir), "workflow_name": "Training"}])

    assert bound["nodes"][0]["params"]["selected_checkpoint_path"] == str(checkpoint.resolve())


@pytest.mark.parametrize("incomplete", ["missing_head", "missing_weights", "empty_weights", "invalid_config"])
def test_incomplete_songgeneration_pair_does_not_hide_legacy_component(tmp_path: Path, incomplete: str) -> None:
    final = tmp_path / "run" / "final_adapter"
    first = final / "transformer"
    first.mkdir(parents=True)
    (first / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    (first / "adapter_model.safetensors").write_bytes(b"weights")
    if incomplete != "missing_head":
        second = final / "transformer2"
        second.mkdir()
        (second / "adapter_config.json").write_text("not-json" if incomplete == "invalid_config" else '{"peft_type": "LORA"}', encoding="utf-8")
        if incomplete != "missing_weights":
            (second / "adapter_model.safetensors").write_bytes(b"" if incomplete == "empty_weights" else b"weights")

    adapters = [item["path"] for item in build_artifact_index(final.parent)["artifacts"] if item["kind"] == "adapter"]

    assert str(final.resolve()) not in adapters
    assert str(first.resolve()) in adapters


def test_songgeneration_pair_does_not_promote_linked_external_head(tmp_path: Path) -> None:
    final = tmp_path / "run" / "final_adapter"
    _paired_adapter(final)
    outside = tmp_path / "outside.json"
    outside.write_text('{"peft_type": "LORA"}', encoding="utf-8")
    config = final / "transformer2" / "adapter_config.json"
    config.unlink()
    try:
        config.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation is unavailable")

    adapters = [item["path"] for item in build_artifact_index(final.parent)["artifacts"] if item["kind"] == "adapter"]

    assert str(final.resolve()) not in adapters


def test_paired_adapter_package_contains_both_complete_heads(tmp_path: Path) -> None:
    run_dir = tmp_path / 'run'
    final = run_dir / 'final_adapter'
    _paired_adapter(final)
    source = next(item for item in build_artifact_index(run_dir)['artifacts'] if item['path'] == str(final.resolve()))

    result = create_adapter_package(
        run_dir, source_run_id='run-1', artifact_id=source['artifact_id'], package_name='paired',
        workflow='demo', sample_refs=[], sample_run_roots={},
    )

    with zipfile.ZipFile(result['package_path']) as archive:
        files = {name for name in archive.namelist() if not name.endswith('/')}
        assert files == {
            'adapter/final_adapter/transformer/adapter_config.json',
            'adapter/final_adapter/transformer/adapter_model.safetensors',
            'adapter/final_adapter/transformer2/adapter_config.json',
            'adapter/final_adapter/transformer2/adapter_model.safetensors',
            'manifest.json', 'model-card.md',
        }
        assert archive.read('adapter/final_adapter/transformer/adapter_model.safetensors') == b'weights'
        assert archive.read('adapter/final_adapter/transformer2/adapter_model.safetensors') == b'weights'
        assert json.loads(archive.read('manifest.json'))['samples'] == []
