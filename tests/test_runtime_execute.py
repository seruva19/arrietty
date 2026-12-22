from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arrietty.model_backends.registry import iter_backend_modules
from arrietty.config import ConfigError, load_run_config
from arrietty.training.runtime import (
    TrainerManager, _expects_audio_artifact, _validate_rule_guided_midi_artifacts,
)
from arrietty.training.runtime_execute import _runtime_contract, _sample_after_training


def test_cancelled_run_skips_post_training_sample() -> None:
    managed = SimpleNamespace(record=SimpleNamespace(status="cancelled"))

    _sample_after_training(managed, object())


@pytest.mark.parametrize("backend", ["folkrnn", "midigpt", "ultimate_drums"])
def test_symbolic_generation_does_not_require_an_audio_artifact(backend: str) -> None:
    config = SimpleNamespace(
        run_mode="generate",
        trainer=SimpleNamespace(backend=backend, sample_every_n_epochs=0),
    )

    assert _expects_audio_artifact(config) is False


def test_audio_generation_keeps_audio_quality_routing() -> None:
    config = SimpleNamespace(
        run_mode="generate",
        trainer=SimpleNamespace(backend="musicgen", sample_every_n_epochs=0),
    )

    assert _expects_audio_artifact(config) is True


def test_rule_guided_generation_requires_midi_instead_of_audio() -> None:
    config = SimpleNamespace(
        run_mode="generate",
        trainer=SimpleNamespace(backend="rule_guided_music", sample_every_n_epochs=0),
    )
    assert _expects_audio_artifact(config) is False


def test_rule_guided_midi_validation_preserves_notes_and_timing(tmp_path: Path) -> None:
    import pretty_midi

    target = tmp_path / "fresh" / "sample_0_y_1.midi"
    target.parent.mkdir()
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.append(pretty_midi.Note(velocity=96, pitch=60, start=0.0, end=0.5))
    midi.instruments.append(instrument)
    midi.write(str(target))
    config = SimpleNamespace(eval=SimpleNamespace(audio_output=tmp_path / "fresh.mid"))
    report = _validate_rule_guided_midi_artifacts(config, tmp_path / "run")
    assert report["ok"] is True and report["format"] == "midi"
    assert report["artifacts"][0]["notes"] == 1
    assert report["artifacts"][0]["duration_seconds"] == pytest.approx(0.5)


@pytest.mark.parametrize("case", ["missing", "empty"])
def test_rule_guided_midi_validation_rejects_invalid_output(tmp_path: Path, case: str) -> None:
    import pretty_midi

    if case == "empty":
        target = tmp_path / "fresh" / "sample_0_y_1.midi"
        target.parent.mkdir()
        pretty_midi.PrettyMIDI().write(str(target))
    config = SimpleNamespace(eval=SimpleNamespace(audio_output=tmp_path / "fresh.mid"))
    with pytest.raises(ConfigError, match="Rule-Guided"):
        _validate_rule_guided_midi_artifacts(config, tmp_path / "run")


@pytest.mark.parametrize(
    ("sample_every_n_epochs", "expected"),
    [(0, False), (1, True)],
)
def test_audio_training_requires_quality_only_when_sampling(
    sample_every_n_epochs: int, expected: bool
) -> None:
    config = SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(
            backend="musicgen", sample_every_n_epochs=sample_every_n_epochs
        ),
    )

    assert _expects_audio_artifact(config) is expected


def test_every_backend_owns_train_and_generate_runtime_contracts() -> None:
    modules = iter_backend_modules()

    assert len(modules) >= 12
    for module in modules:
        backend = module.BACKEND
        assert _runtime_contract(backend, "train")
        assert _runtime_contract(backend, "generate")


def _offline_config(tmp_path: Path, *, offline: bool) -> SimpleNamespace:
    return SimpleNamespace(
        trainer=SimpleNamespace(
            backend="acestep",
            checkpoints_dir=tmp_path,
            model_variant="xl_base",
            vendor_repo=None,
            auto_download_checkpoints=True,
            asset_offline_mode=offline,
        )
    )


def _managed() -> SimpleNamespace:
    return SimpleNamespace(record=SimpleNamespace(stage="", config_path=Path("config.yaml")), events=[])


def test_offline_mode_never_downloads_runtime_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_config):
        raise AssertionError("download_runtime_assets must not run in offline mode")

    monkeypatch.setattr("arrietty.runtime_assets.download_runtime_assets", refuse)
    monkeypatch.setattr("arrietty.training.runtime.missing_checkpoints", lambda *args, **kwargs: [])

    TrainerManager._ensure_checkpoints(
        object(), _offline_config(tmp_path, offline=True), _managed()
    )


def test_online_mode_still_downloads_runtime_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        "arrietty.runtime_assets.download_runtime_assets",
        lambda config: calls.append(config) or {},
    )
    monkeypatch.setattr("arrietty.training.runtime.missing_checkpoints", lambda *args, **kwargs: [])

    TrainerManager._ensure_checkpoints(
        object(), _offline_config(tmp_path, offline=False), _managed()
    )

    assert len(calls) == 1


def test_ultimate_drums_offline_missing_assets_fail_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(trainer=SimpleNamespace(
        backend="ultimate_drums", checkpoints_dir=tmp_path,
        model_variant="ultimate-drums-4l-v4", vendor_repo=None,
        auto_download_checkpoints=True, asset_offline_mode=True,
    ))
    monkeypatch.setattr("arrietty.training.runtime.missing_checkpoints",
                        lambda *args, **kwargs: ["source", "checkpoint"])
    monkeypatch.setattr("arrietty.training.runtime.download_required_checkpoints",
                        lambda *args, **kwargs: pytest.fail("offline mode contacted downloader"))
    with pytest.raises(Exception, match="offline mode"):
        TrainerManager._ensure_checkpoints(object(), config, _managed())


def _ultimate_generation_config(tmp_path: Path):
    source = Path(__file__).resolve().parent.parent / "configs" / "ultimate_drums" / "example.yaml"
    config = load_run_config(source, run_mode="generate")
    config.output_dir = tmp_path / "runs"
    config.trainer.checkpoints_dir = tmp_path / "assets"
    config.ultimate_drums.source_dir = tmp_path / "assets"
    config.ultimate_drums.checkpoint_path = tmp_path / "assets" / "assets" / "model.pth"
    config.ultimate_drums.condition_midi = tmp_path / "condition.mid"
    return config


def test_ultimate_drums_runtime_provisions_before_strict_vendor_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    config = _ultimate_generation_config(tmp_path)
    manager = TrainerManager(tmp_path)
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    monkeypatch.setattr(
        manager, "_ensure_checkpoints", lambda loaded, managed: calls.append("provision")
    )

    def validate(loaded) -> None:
        assert loaded.trainer.backend == "ultimate_drums"
        assert calls == ["provision"]
        calls.append("validate")

    def execute(managed, loaded) -> None:
        assert calls == ["provision", "validate"]
        calls.append("execute")

    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", validate)
    monkeypatch.setattr("arrietty.training.runtime.execute_backend_run", execute)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["status"] == "completed"
    assert calls == ["provision", "validate", "execute"]


@pytest.mark.parametrize("outcome", ["success", "collision", "failed", "cancelled", "stopped"])
def test_run_finalization_preserves_artifacts_and_reports_retention_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    import json

    from arrietty.training import artifact_index, runtime
    from arrietty.training.runtime_io import emit_run_event

    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    config = _ultimate_generation_config(tmp_path)
    config.eval.audio_output = tmp_path / "generated.wav"
    manager = TrainerManager(tmp_path)
    monkeypatch.setattr(manager, "_ensure_checkpoints", lambda *_args: None)
    monkeypatch.setattr(runtime, "validate_vendor_repo", lambda _config: None)
    managed_runs = []
    observed_status = []
    final_notifications = []
    original_materialize = artifact_index.materialize_declared_outputs

    def materialize(run_dir, declared_output):
        observed_status.append(managed_runs[0].record.status)
        return original_materialize(run_dir, declared_output)

    def execute(managed, loaded):
        managed_runs.append(managed)
        original_notify = managed.condition.notify_all

        def notify():
            saved = manager._store.get(managed.record.run_id)
            if saved and saved.get("finished_at"):
                final_notifications.append(saved["status"])
            original_notify()

        monkeypatch.setattr(managed.condition, "notify_all", notify)
        source = loaded.eval.audio_output
        source.write_bytes(b"first")
        artifact_index.retain_generated_output_files(managed.record.output_dir, [source])
        emit_run_event(managed, level="info", kind="sample", message="Generated sample", payload={"path": str(source)})
        if outcome != "success":
            source.write_bytes(b"other")
        if outcome == "failed":
            raise RuntimeError("original backend failure")
        if outcome in {"cancelled", "stopped"}:
            managed.record.status = outcome
            managed.record.stage = outcome

    monkeypatch.setattr(artifact_index, "materialize_declared_outputs", materialize)
    monkeypatch.setattr(runtime, "execute_backend_run", execute)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    persisted = json.loads((record.output_dir / "run.json").read_text(encoding="utf-8"))
    stored = manager._store.get(record.run_id)
    expected = {"success": "completed", "collision": "failed", "failed": "failed",
                "cancelled": "cancelled", "stopped": "stopped"}[outcome]
    assert final["status"] == persisted["status"] == stored["status"] == expected
    assert final_notifications == [expected]
    assert observed_status == ["running" if outcome in {"success", "collision"} else expected]
    assert (record.output_dir / "samples" / "generated.wav").read_bytes() == b"first"
    assert (record.output_dir / "artifacts.json").is_file()
    events = manager.get_events(record.run_id)
    completed = [event for event in events if event["kind"] == "lifecycle" and event["message"] == "Run completed."]
    assert len(completed) == (1 if outcome == "success" else 0)
    if outcome == "collision":
        assert "fresh run directory" in final["error"]
        assert any(event["kind"] == "failure" and "fresh run directory" in event["message"] for event in events)
    elif outcome == "failed":
        assert final["error"] == "original backend failure"
        assert any(event["kind"] == "artifact" and "fresh run directory" in event["message"] for event in events)
    elif outcome in {"cancelled", "stopped"}:
        assert final["error"] is None
        assert any(event["kind"] == "artifact" and "fresh run directory" in event["message"] for event in events)


@pytest.mark.parametrize("collision", [False, True])
def test_validation_only_completion_waits_for_artifact_retention(tmp_path: Path, monkeypatch, collision: bool) -> None:
    from arrietty.training import artifact_index, runtime

    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    config = _ultimate_generation_config(tmp_path)
    config.run_mode = "train"
    config.dataset.preprocess_steps = [{"type": "dataset_validator", "params": {"validation_only": True}}]
    manager = TrainerManager(tmp_path)
    monkeypatch.setattr(manager, "_ensure_checkpoints", lambda *_args: pytest.fail("validation-only must not load weights"))
    monkeypatch.setattr("arrietty.data.manifest_paths.materialize_manifest_paths", lambda *_args: None)
    monkeypatch.setattr("arrietty.data.pipeline.materialize_dataset_pipeline", lambda *_args: {
        "output_examples": 0, "validation_only": True,
    })
    managed_runs = []
    seen_status = []
    original_emit = runtime.emit_run_event

    def capture(managed, **kwargs):
        if not managed_runs:
            managed_runs.append(managed)
        return original_emit(managed, **kwargs)

    def materialize(_run_dir, _declared_output):
        seen_status.append(managed_runs[0].record.status)
        if collision:
            raise ConfigError("Synthetic retention conflict; use a fresh run directory")
        return []

    monkeypatch.setattr(runtime, "emit_run_event", capture)
    monkeypatch.setattr(artifact_index, "materialize_declared_outputs", materialize)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert seen_status == ["running"]
    assert final["status"] == ("failed" if collision else "completed")
    events = manager.get_events(record.run_id)
    assert not any(event["message"] == "Run completed." for event in events)
    assert any(event["kind"] == "dataset" and "validation completed" in event["message"] for event in events)
    if collision:
        assert "fresh run directory" in final["error"]
        assert any(event["kind"] == "failure" for event in events)


def test_ultimate_drums_runtime_provision_failure_never_validates_or_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    config = _ultimate_generation_config(tmp_path)
    config.trainer.asset_offline_mode = True
    manager = TrainerManager(tmp_path)
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")

    def fail_provision(loaded, managed) -> None:
        calls.append("provision")
        raise ConfigError("Missing checkpoints in Model Assets offline mode: source, checkpoint")

    monkeypatch.setattr(manager, "_ensure_checkpoints", fail_provision)
    monkeypatch.setattr(
        "arrietty.training.runtime.validate_vendor_repo",
        lambda loaded: pytest.fail("vendor validation ran after provisioning failure"),
    )
    monkeypatch.setattr(
        "arrietty.training.runtime.execute_backend_run",
        lambda managed, loaded: pytest.fail("backend executed after provisioning failure"),
    )
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["status"] == "failed"
    assert "offline mode" in final["error"]
    assert calls == ["provision"]


def test_tria_runtime_provisions_before_strict_vendor_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = Path(__file__).resolve().parent.parent / "configs" / "tria" / "example.yaml"
    config = load_run_config(source, run_mode="generate")
    config.output_dir = tmp_path / "runs"
    config.trainer.checkpoints_dir = tmp_path / "assets"
    config.trainer.auto_download_checkpoints = True
    config.quality.audio_fail_run = False
    config.tria.rhythm_wav = tmp_path / "rhythm.wav"
    config.tria.timbre_wav = tmp_path / "timbre.wav"
    calls: list[str] = []
    manager = TrainerManager(tmp_path)
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    monkeypatch.setattr(manager, "_ensure_checkpoints", lambda *_args: calls.append("provision"))
    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo",
                        lambda _config: calls.append("validate"))
    monkeypatch.setattr("arrietty.training.runtime.execute_backend_run",
                        lambda *_args: calls.append("execute"))
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert final["status"] == "completed"
    assert calls == ["provision", "validate", "execute"]


def _deepafx_generation_config(tmp_path: Path):
    source = Path(__file__).resolve().parent.parent / "configs" / "deepafx_st" / "example.yaml"
    config = load_run_config(source, run_mode="generate")
    config.output_dir = tmp_path / "runs"
    config.trainer.checkpoints_dir = tmp_path / "assets"
    config.trainer.auto_download_checkpoints = True
    config.deepafx_st.source_path = tmp_path / "assets" / "source"
    config.deepafx_st.checkpoint_path = (
        tmp_path / "assets" / "epoch=362-step=1210241-val-jamendo-autodiff.ckpt"
    )
    config.deepafx_st.asset_manifest = tmp_path / "assets" / "asset-manifest.json"
    config.deepafx_st.source_wav_path = tmp_path / "source.wav"
    config.deepafx_st.reference_wav_path = tmp_path / "reference.wav"
    config.deepafx_st.output_path = tmp_path / "generated.wav"
    return config


def test_deepafx_runtime_provisions_then_strictly_validates_before_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    provisioned = False
    config = _deepafx_generation_config(tmp_path)
    manager = TrainerManager(tmp_path)
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")

    def missing(*_args, **_kwargs):
        return [] if provisioned else ["source", "checkpoint", "asset-manifest.json"]

    def provision(*_args, **_kwargs):
        nonlocal provisioned
        assert not provisioned
        calls.append("provision")
        provisioned = True
        return {"root": str(config.trainer.checkpoints_dir)}

    def validate(loaded) -> None:
        assert loaded.trainer.backend == "deepafx_st" and provisioned
        calls.append("validate")

    def execute(managed, loaded) -> None:
        import math
        import wave
        from array import array

        assert loaded.trainer.backend == "deepafx_st"
        assert calls == ["provision", "validate", "validate"]
        output = loaded.deepafx_st.output_path
        output.parent.mkdir(parents=True, exist_ok=True)
        samples = array("h", (
            int(8192 * math.sin(2 * math.pi * 440 * index / 24_000))
            for index in range(12_000)
        ))
        with wave.open(str(output), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(24_000)
            handle.writeframes(samples.tobytes())
        calls.append("execute")

    monkeypatch.setattr("arrietty.training.runtime.missing_checkpoints", missing)
    monkeypatch.setattr("arrietty.training.runtime.download_required_checkpoints", provision)
    monkeypatch.setattr("arrietty.runtime_assets.download_runtime_assets", lambda _config: {})
    monkeypatch.setattr("arrietty.vendor_assets.verify_vendor_source", validate)
    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", validate)
    monkeypatch.setattr("arrietty.training.runtime.execute_backend_run", execute)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["status"] == "completed"
    assert calls == ["provision", "validate", "validate", "execute"]
    audio = __import__("json").loads((record.output_dir / "audio.validation.json").read_text())
    assert audio["ok"] is True
    assert audio["roots"][-1] == str(config.deepafx_st.output_path.resolve())
    assert audio["audio"][0]["path"] == str(config.deepafx_st.output_path.resolve())
    assert audio["audio"][0]["sample_rate"] == 24_000
    assert audio["audio"][0]["rms"] > 0


def test_deepafx_offline_missing_assets_never_validate_or_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _deepafx_generation_config(tmp_path)
    config.trainer.asset_offline_mode = True
    manager = TrainerManager(tmp_path)
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    monkeypatch.setattr("arrietty.training.runtime.missing_checkpoints",
                        lambda *_args, **_kwargs: ["source", "checkpoint"])
    monkeypatch.setattr(
        "arrietty.training.runtime.download_required_checkpoints",
        lambda *_args, **_kwargs: pytest.fail("offline mode contacted provisioner"),
    )
    monkeypatch.setattr(
        "arrietty.training.runtime.validate_vendor_repo",
        lambda _loaded: pytest.fail("strict validation ran after offline provisioning failure"),
    )
    monkeypatch.setattr(
        "arrietty.training.runtime.execute_backend_run",
        lambda _managed, _loaded: pytest.fail("backend executed after offline provisioning failure"),
    )
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["status"] == "failed"
    assert "offline mode" in final["error"]


def test_generation_ignores_training_only_dataset_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    source = Path(__file__).resolve().parent.parent / "configs" / "lumina_t2music" / "example.yaml"
    config = load_run_config(source, run_mode="generate")
    assert config.dataset.preprocess_steps
    config.output_dir = tmp_path / "runs"

    def vendor_boundary(_config):
        raise RuntimeError("vendor boundary reached")

    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", vendor_boundary)
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["status"] == "failed"
    assert final["error"] == "vendor boundary reached"
    assert not (record.output_dir / "dataset.validation.json").exists()


@pytest.mark.parametrize("selected_exists", [False, True])
def test_ezaudio_native_dataset_preflight_precedes_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected_exists: bool,
) -> None:
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    source = Path(__file__).resolve().parent.parent / "configs" / "ezaudio" / "example.yaml"
    config = load_run_config(source)
    config.output_dir = tmp_path / "runs"
    config.dataset.preprocess_steps = []
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,split,audio_length\n"
        "ignored.wav,,validation,10\n"
        "selected.wav,,train,10\n",
        encoding="utf-8",
    )
    config.dataset.manifest_csv = manifest
    if selected_exists:
        (tmp_path / "selected.wav").touch()

    def vendor_boundary(_config):
        raise RuntimeError("vendor boundary reached")

    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", vendor_boundary)
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["status"] == "failed"
    assert final["error"] == (
        "vendor boundary reached" if selected_exists
        else "ezaudio dataset preflight failed: EzAudio audio file does not exist: selected.wav"
    )
    assert (record.output_dir / "dataset.preflight.json").is_file()


def test_musegran_latent_training_does_not_require_unused_audio_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    source = Path(__file__).resolve().parent.parent / "configs" / "musegran" / "example.yaml"
    config = load_run_config(source)
    config.output_dir = tmp_path / "runs"
    config.dataset.preprocess_steps = []
    config.musegran.data_mode = "latent"
    np.save(tmp_path / "latent.npy", np.ones((4, 16), dtype=np.float32), allow_pickle=False)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,latent_path\nmissing-unused.wav,latent.npy\n",
        encoding="utf-8",
    )
    config.dataset.manifest_csv = manifest

    def vendor_boundary(_config):
        raise RuntimeError("vendor boundary reached")

    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", vendor_boundary)
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["error"] == "vendor boundary reached"
    assert (record.output_dir / "dataset.preflight.json").is_file()


def test_sonicmaster_managed_run_resolves_both_relative_pair_paths_before_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    import csv

    source = Path(__file__).resolve().parent.parent / "configs" / "sonicmaster" / "example.yaml"
    config = load_run_config(source)
    config.output_dir = tmp_path / "runs"
    config.dataset.preprocess_steps = []
    media = tmp_path / "media"
    media.mkdir()
    for name in ("degraded.wav", "clean.wav"):
        (media / name).write_bytes(b"RIFF")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        "input_wav,clean_wav,caption\ndegraded.wav,clean.wav,restore clarity\n",
        encoding="utf-8",
    )
    config.dataset.manifest_csv = manifest
    config.dataset.audio_dir = media
    config.sonicmaster.audio_column = "input_wav"
    config.sonicmaster.target_column = "clean_wav"

    def vendor_boundary(_config):
        raise RuntimeError("vendor boundary reached")

    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", vendor_boundary)
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)

    assert final["error"] == "vendor boundary reached"
    resolved = record.output_dir / "dataset.resolved.csv"
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["input_wav"] == str((media / "degraded.wav").resolve())
    assert row["clean_wav"] == str((media / "clean.wav").resolve())
    saved = load_run_config(record.output_dir / "config.resolved.yaml")
    assert saved.dataset.manifest_csv == resolved


def _phrase_midi_config(tmp_path, *, output=None, count=1, mode="generate"):
    return SimpleNamespace(
        run_mode=mode,
        eval=SimpleNamespace(audio_output=output, compare_base=False, candidate_count=1),
        trainer=SimpleNamespace(backend="phraseldm", sample_every_n_epochs=0),
        phraseldm=SimpleNamespace(num_outputs=count, soundfont_path=None),
    )


def _write_valid_phrase_midi(path):
    import pretty_midi
    path.parent.mkdir(parents=True, exist_ok=True)
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0, end=0.5))
    midi.instruments.append(instrument)
    midi.write(str(path))


@pytest.mark.parametrize("suffix", [None, ".mid", ".wav"])
def test_phraseldm_requires_its_exact_canonical_midi_output(tmp_path, suffix):
    from arrietty.training.runtime import _validate_phraseldm_midi_artifacts
    output = None if suffix is None else tmp_path / ("external" + suffix)
    config = _phrase_midi_config(tmp_path, output=output)
    expected = (output or tmp_path / "run/phraseldm.mid").with_suffix(".mid")
    _write_valid_phrase_midi(expected)
    report = _validate_phraseldm_midi_artifacts(config, tmp_path / "run")
    assert report["artifacts"][0]["path"] == str(expected.resolve())
    assert report["artifacts"][0]["notes"] == 1
    assert _expects_audio_artifact(config) is False
    config.phraseldm.soundfont_path = tmp_path / "requested.sf2"
    assert _expects_audio_artifact(config) is True  # Requested rendering remains fail-closed.


@pytest.mark.parametrize("case", ["missing", "empty", "corrupt"])
def test_phraseldm_rejects_missing_or_invalid_numbered_midi(tmp_path, case):
    from arrietty.training.runtime import _validate_phraseldm_midi_artifacts
    output = tmp_path / "external.wav"
    config = _phrase_midi_config(tmp_path, output=output, count=2)
    _write_valid_phrase_midi(output.with_suffix(".mid"))
    _write_valid_phrase_midi(tmp_path / "unrelated.mid")
    second = tmp_path / "external_1.mid"
    if case == "empty":
        import pretty_midi
        pretty_midi.PrettyMIDI().write(str(second))
    elif case == "corrupt":
        second.write_bytes(b"not a MIDI file")
    with pytest.raises(ConfigError, match="PhraseLDM"):
        _validate_phraseldm_midi_artifacts(config, tmp_path / "run")


def test_phraseldm_validates_post_train_sample_subtree_without_original_eval_path(tmp_path):
    from arrietty.training.runtime import _validate_phraseldm_midi_artifacts
    config = _phrase_midi_config(tmp_path, output=tmp_path / "unused.wav", mode="train")
    _write_valid_phrase_midi(tmp_path / "run/samples/checkpoint/generated.mid")
    assert _validate_phraseldm_midi_artifacts(config, tmp_path / "run")["ok"]


@pytest.mark.parametrize("compare", [False, True])
def test_phraseldm_validates_generic_candidate_and_comparison_outputs(tmp_path, compare):
    from arrietty.training.runtime import _validate_phraseldm_midi_artifacts
    from arrietty.training.runtime_execute import _candidate_output
    config = _phrase_midi_config(tmp_path, output=tmp_path / "requested.wav", count=2)
    config.eval.compare_base = compare
    config.eval.adapter_path = tmp_path / "selected-adapter" if compare else None
    config.eval.candidate_count = 2
    roots = [tmp_path / "run/comparison/base", tmp_path / "run/comparison/lora"] if compare else [config.eval.audio_output]
    for root in roots:
        for index in (1, 2):
            first = _candidate_output(root, tmp_path / "run", index).with_suffix(".mid")
            _write_valid_phrase_midi(first)
            _write_valid_phrase_midi(first.with_name(first.stem + "_1.mid"))
    report = _validate_phraseldm_midi_artifacts(config, tmp_path / "run")
    assert len(report["artifacts"]) == (8 if compare else 4)


def test_phraseldm_base_only_compare_flag_validates_candidate_outputs(tmp_path):
    from arrietty.training.runtime import _validate_phraseldm_midi_artifacts
    from arrietty.training.runtime_execute import _candidate_output

    output = tmp_path / "requested.wav"
    config = _phrase_midi_config(tmp_path, output=output, count=2)
    config.eval.compare_base = True
    config.eval.adapter_path = None
    config.eval.candidate_count = 2
    for index in (1, 2):
        first = _candidate_output(output, tmp_path / "run", index).with_suffix(".mid")
        _write_valid_phrase_midi(first)
        _write_valid_phrase_midi(first.with_name(first.stem + "_1.mid"))
    report = _validate_phraseldm_midi_artifacts(config, tmp_path / "run")
    assert len(report["artifacts"]) == 4


@pytest.mark.parametrize("valid", [False, True])
def test_phraseldm_runtime_enforces_midi_even_when_audio_quality_is_disabled(tmp_path, monkeypatch, valid):
    source = Path(__file__).resolve().parents[1] / "configs/phraseldm/example.yaml"
    config = load_run_config(source)
    config.run_mode = "generate"
    config.output_dir = tmp_path / "runs"
    config.eval.adapter_path = tmp_path / "selected-adapter"
    config.eval.audio_output = tmp_path / "generated.wav"
    config.eval.compare_base = False
    config.quality.audio_fail_run = False
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    manager = TrainerManager(tmp_path)
    monkeypatch.setattr(manager, "_ensure_checkpoints", lambda *_: None)
    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", lambda *_: None)
    monkeypatch.setattr("arrietty.adapter_quality.inspect_adapter_tree", lambda *_args, **_kwargs: {"ok": True})
    def execute(_managed, loaded):
        if valid:
            _write_valid_phrase_midi(loaded.eval.audio_output.with_suffix(".mid"))
    monkeypatch.setattr("arrietty.training.runtime.execute_backend_run", execute)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert final["status"] == ("completed" if valid else "failed")
    if not valid:
        assert "PhraseLDM" in final["error"]
    else:
        assert (Path(final["output_dir"]) / "midi.validation.json").is_file()
        assert not (Path(final["output_dir"]) / "audio.validation.json").exists()
