import json
from pathlib import Path

from arrietty import audio_quality
from arrietty.training.artifact_index import build_artifact_index, load_artifact_index


def test_artifact_index_skips_only_internal_run_audio_roots(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    hidden = [
        run_dir / "lada-audio" / "run-1" / "partial.wav",
        run_dir / "audio-preparation" / "job-1" / "prepared.wav",
    ]
    visible = [
        run_dir / "samples" / "final.wav",
        run_dir / "project" / "lada-audio" / "nested.wav",
        run_dir / "project" / "audio-preparation" / "nested.wav",
    ]
    for path in hidden + visible:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RIFF")

    artifacts = build_artifact_index(run_dir)["artifacts"]
    indexed_paths = {Path(item["path"]) for item in artifacts if item["kind"] == "sample"}

    assert indexed_paths == {path.resolve() for path in visible}


def test_old_artifact_index_rebuilds_under_new_exclusion_semantics(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    hidden = run_dir / "lada-audio" / "run-1" / "partial.wav"
    visible = run_dir / "samples" / "final.wav"
    for path in (hidden, visible):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RIFF")
    (run_dir / "artifacts.json").write_text(
        json.dumps(
            {
                "version": 2,
                "run_dir": str(run_dir),
                "artifacts": [
                    {"kind": "sample", "relative_path": "lada-audio/run-1/partial.wav", "path": str(hidden)},
                    {"kind": "sample", "relative_path": "samples/final.wav", "path": str(visible)},
                ],
            }
        ),
        encoding="utf-8",
    )

    index = load_artifact_index(run_dir)

    assert index["version"] == 4
    assert {Path(item["path"]) for item in index["artifacts"] if item["kind"] == "sample"} == {visible.resolve()}


def test_audio_quality_skips_only_internal_run_audio_roots(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    hidden = [
        run_dir / "lada-audio" / "run-1" / "partial.wav",
        run_dir / "audio-preparation" / "job-1" / "prepared.wav",
    ]
    visible = [
        run_dir / "samples" / "final.wav",
        run_dir / "project" / "lada-audio" / "nested.wav",
        run_dir / "project" / "audio-preparation" / "nested.wav",
    ]
    external = tmp_path / "audio-preparation" / "external.wav"
    for path in hidden + visible + [external]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    inspected: list[Path] = []

    def inspect(path, **_thresholds):
        inspected.append(Path(path))
        return {"path": str(path), "ok": True, "issues": []}

    monkeypatch.setattr(audio_quality, "inspect_audio", inspect)
    report = audio_quality.inspect_audio_paths(
        [run_dir, run_dir / "lada-audio", external.parent],
        run_root=run_dir,
    )

    assert report["ok"] is True
    assert set(inspected) == {path.resolve() for path in visible + [external]}
