from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty import cli
from arrietty.cli import _apply_generate_overrides, build_parser
from arrietty.config import RunConfig
from arrietty.config_base import ConfigError


@pytest.fixture(autouse=True)
def _no_process_termination(monkeypatch) -> None:
    """On Windows `cli.main` ends the process with TerminateProcess, which kills pytest itself.
    Stand in a SystemExit so tests that call `main()` observe the exit code instead."""

    def _exit(code: int) -> None:
        raise SystemExit(code)

    monkeypatch.setattr(cli, "_windows_terminate", _exit)


def test_production_check_accepts_conditional_terms_flag() -> None:
    args = build_parser().parse_args([
        "production-check", "--config", "run.yaml", "--commercial",
        "--accept-conditional-terms", "--require-full-quality",
    ])
    assert args.commercial
    assert args.accept_conditional_terms
    assert args.require_full_quality


@pytest.mark.parametrize(
    ("commercial", "accept_conditional_terms", "expected"),
    [(False, False, True), (True, False, False), (True, True, True)],
)
def test_mlp_singer_conditional_terms_production_check(
    commercial: bool, accept_conditional_terms: bool, expected: bool, monkeypatch, tmp_path: Path,
) -> None:
    from arrietty import production_preflight

    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="mlp_singer", model_variant="fixture", checkpoints_dir=tmp_path, vendor_repo=None),
        output_dir=tmp_path / "run",
    )
    monkeypatch.setattr(production_preflight, "missing_checkpoints", lambda *_args, **_kwargs: ["fixture"])
    monkeypatch.setattr(production_preflight.importlib.util, "find_spec", lambda _name: None)

    report = production_preflight.production_report(
        config, commercial=commercial, accept_conditional_terms=accept_conditional_terms,
    )
    check = next(item for item in report["checks"] if item["name"] == "commercial_use")
    assert check["detail"]["status"] == "conditional"
    assert check["ok"] is expected


@pytest.mark.parametrize("backend", ["diffrhythm", "diffrhythm2", "tango", "tango2"])
@pytest.mark.parametrize(
    ("commercial", "accept_conditional_terms", "expected"),
    [(False, False, True), (True, False, False), (True, True, False)],
)
def test_noncommercial_backends_reject_commercial_production_check(
    backend: str, commercial: bool, accept_conditional_terms: bool, expected: bool,
    monkeypatch, tmp_path: Path,
) -> None:
    from arrietty import production_preflight

    config = SimpleNamespace(
        trainer=SimpleNamespace(
            backend=backend, model_variant="fixture", checkpoints_dir=tmp_path, vendor_repo=None,
        ),
        output_dir=tmp_path / "run",
    )
    monkeypatch.setattr(production_preflight, "missing_checkpoints", lambda *_args, **_kwargs: ["fixture"])
    monkeypatch.setattr(production_preflight.importlib.util, "find_spec", lambda _name: None)

    report = production_preflight.production_report(
        config, commercial=commercial, accept_conditional_terms=accept_conditional_terms,
    )
    check = next(item for item in report["checks"] if item["name"] == "commercial_use")
    assert check["detail"]["status"] == "restricted"
    assert check["ok"] is expected


@pytest.mark.parametrize(
    ("token_source", "require_full_quality", "assets_missing", "quality_ok", "runtime_ok"),
    [
        ("official_encoder", True, False, True, True),
        ("exact", True, False, True, True),
        ("bridge_experimental", True, False, False, False),
        ("bridge_experimental", False, False, True, False),
        ("official_encoder", True, True, False, False),
    ],
)
def test_heartlib_production_quality_tracks_encoder_and_assets(
    token_source: str, require_full_quality: bool, assets_missing: bool,
    quality_ok: bool, runtime_ok: bool, monkeypatch, tmp_path: Path,
) -> None:
    from arrietty import production_preflight
    from arrietty import heartlib_assets

    config = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="heartlib", model_variant="heartmula_3b",
            checkpoints_dir=tmp_path / "missing-assets", vendor_repo=None,
        ),
        heartlib=SimpleNamespace(token_source=token_source, bridge_path=None),
        run_mode="train",
        output_dir=tmp_path / "run",
    )
    monkeypatch.setattr(production_preflight.importlib.util, "find_spec", lambda _name: None)
    if not assets_missing:
        monkeypatch.setattr(production_preflight, "missing_checkpoints", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(heartlib_assets, "validate_heartlib_codec_layout", lambda *args, **kwargs: None)

    report = production_preflight.production_report(config, require_full_quality=require_full_quality)
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["sampling_quality"]["detail"]["tier"] == "full-if-assets"
    assert checks["sampling_quality"]["ok"] is quality_ok
    assert checks["runtime_assets"]["ok"] is runtime_ok
    assert checks["checkpoints"]["ok"] is (not assets_missing)
    if assets_missing:
        assert checks["checkpoints"]["detail"]["missing"]
    if token_source == "bridge_experimental":
        issues = checks["runtime_assets"]["detail"]["issues"]
        assert any("compatible bridge checkpoint" in issue for issue in issues)
        assert any("approximate" in issue for issue in issues) is require_full_quality


def test_validate_dataset_cli_reports_backend_contract_and_exit_status(monkeypatch, tmp_path: Path, capsys) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("sound,note\nmissing.wav,60\n", encoding="utf-8")
    config = SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend="nsynth"),
        dataset=SimpleNamespace(manifest_csv=manifest),
        nsynth=SimpleNamespace(audio_column="sound", pitch_column="note"),
    )
    monkeypatch.setattr(cli, "load_run_config", lambda _path: config)
    args = build_parser().parse_args(["validate-dataset", "--config", "config.yaml"])

    assert cli._dispatch(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["target_backend"] == "nsynth"
    assert {issue["code"] for issue in report["backends"][0]["issues"]} == {"missing_file"}

    (tmp_path / "missing.wav").touch()
    assert cli._dispatch(args) == 0
    assert json.loads(capsys.readouterr().out)["compatible"]


def test_validate_dataset_cli_refuses_uncovered_backend(monkeypatch, tmp_path: Path) -> None:
    config = SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend="not_registered"),
        dataset=SimpleNamespace(manifest_csv=tmp_path / "not-a-csv"),
    )
    monkeypatch.setattr(cli, "load_run_config", lambda _path: config)
    with pytest.raises(ConfigError, match="no canonical CSV validation contract"):
        cli.validate_dataset_command("config.yaml")


def test_validate_dataset_cli_checks_native_folkrnn_source(monkeypatch, tmp_path: Path, capsys) -> None:
    corpus = tmp_path / "tunes.abc"
    corpus.write_text("X:1\nK:C\nC D E\n", encoding="utf-8")
    config = SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend="folkrnn"),
        folkrnn=SimpleNamespace(abc_corpus_path=corpus),
    )
    monkeypatch.setattr(cli, "load_run_config", lambda _path: config)
    assert cli.validate_dataset_command("config.yaml") == 0
    assert json.loads(capsys.readouterr().out)["compatible"]
    corpus.unlink()
    assert cli.validate_dataset_command("config.yaml") == 2


def test_validate_dataset_cli_rejects_generation_config(monkeypatch, tmp_path: Path) -> None:
    config = SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(backend="nsynth"))
    monkeypatch.setattr(cli, "load_run_config", lambda _path: config)
    with pytest.raises(ConfigError, match="requires a training config"):
        cli.validate_dataset_command(str(tmp_path / "config.yaml"))


def test_generate_overrides_preserve_complete_eval_recipe(tmp_path: Path) -> None:
    config = RunConfig.from_dict({
        "project_name": "arrietty-test",
        "output_dir": str(tmp_path / "runs"),
        "run_mode": "generate",
        "trainer": {"backend": "musicgen", "checkpoints_dir": str(tmp_path / "models")},
        "eval": {"adapter_path": str(tmp_path / "old"), "candidate_count": 4, "compare_base": True, "seeds_per_prompt": 3},
    })
    object.__setattr__(config, "run_mode", "train")
    original = replace(config.eval)

    updated = _apply_generate_overrides(
        config,
        adapter=str(tmp_path / "new"),
        output=str(tmp_path / "audio"),
    )

    assert updated.eval.adapter_path == tmp_path / "new"
    assert updated.run_mode == "generate"
    assert updated.eval.audio_output == tmp_path / "audio"
    assert updated.eval.candidate_count == original.candidate_count
    assert updated.eval.compare_base == original.compare_base
    assert updated.eval.seeds_per_prompt == original.seeds_per_prompt


def test_generate_base_model_override_is_explicitly_yue2_only(tmp_path: Path) -> None:
    config = RunConfig.from_dict({
        "project_name": "yue2-base",
        "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(tmp_path / "manifest.csv")},
        "trainer": {
            "backend": "yue2", "model_variant": "YuE2-3B",
            "vendor_repo": str(tmp_path / "vendor"),
            "checkpoints_dir": str(tmp_path / "models"),
        },
    })

    updated = _apply_generate_overrides(
        config, adapter=None, output=str(tmp_path / "base.wav"), base_model=True,
    )

    assert updated.run_mode == "generate"
    assert updated.yue2.generation_mode == "base"
    assert updated.eval.adapter_path is None
    assert updated.eval.audio_output == tmp_path / "base.wav"

    object.__setattr__(updated.trainer, "backend", "musicgen")
    with pytest.raises(ConfigError, match="only for YuE2"):
        _apply_generate_overrides(updated, adapter=None, output=None, base_model=True)


def test_generate_cli_rejects_adapter_and_base_model_together() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "generate", "--config", "run.yaml", "--adapter", "adapter", "--base-model",
        ])


def test_version_flag_reports_the_package_version(capsys) -> None:
    import arrietty

    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"arrietty {arrietty.__version__}"


def test_main_reports_config_errors_as_one_clean_line(monkeypatch, capsys) -> None:
    from arrietty.config_base import ConfigError

    def _boom(_args) -> None:
        raise ConfigError("trainer.backend is required")

    monkeypatch.setattr(cli, "_dispatch", _boom)
    monkeypatch.setattr(sys, "argv", ["arrietty", "validate-manifest", "--manifest", "m.csv"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == "error: trainer.backend is required"
    assert "Traceback" not in captured.err


def test_main_reports_manifest_errors_as_one_clean_line(monkeypatch, capsys) -> None:
    from arrietty.data.manifest import ManifestError

    def _boom(_args) -> None:
        raise ManifestError("row 3: audio_path is empty")

    monkeypatch.setattr(cli, "_dispatch", _boom)
    monkeypatch.setattr(sys, "argv", ["arrietty", "validate-manifest", "--manifest", "m.csv"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 1
    assert capsys.readouterr().err.strip() == "error: row 3: audio_path is empty"


def test_main_does_not_swallow_unexpected_errors(monkeypatch) -> None:
    def _boom(_args) -> None:
        raise RuntimeError("internal invariant broken")

    monkeypatch.setattr(cli, "_dispatch", _boom)
    monkeypatch.setattr(sys, "argv", ["arrietty", "show-plan"])

    with pytest.raises(RuntimeError):
        cli.main()


def test_dependency_status_keeps_multi_line_error_detail(monkeypatch) -> None:
    def _raise(_name):
        raise ImportError("Could not load libtorchcodec.\nLikely causes:\n  1) FFmpeg is not installed.")

    monkeypatch.setattr(cli.importlib, "import_module", _raise)
    status = cli._dependency_status("torchcodec")

    assert status["ok"] is False
    assert "Likely causes" in status["error"]
    assert "FFmpeg is not installed" in status["error"]
    assert "\n" not in status["error"]


def test_dependency_status_bounds_very_long_errors(monkeypatch) -> None:
    def _raise(_name):
        raise ImportError("x " * 600)

    monkeypatch.setattr(cli.importlib, "import_module", _raise)
    status = cli._dependency_status("torchcodec")

    assert len(status["error"]) <= 420
    assert status["error"].endswith("...")


@pytest.mark.parametrize("status,expected", [("completed", 0), ("failed", 1), ("cancelled", 1)])
def test_run_exit_code_requires_completed_status(status: str, expected: int) -> None:
    assert cli._run_exit_code({"status": status}) == expected


@pytest.mark.parametrize("command", ["train", "generate"])
@pytest.mark.parametrize("status,expected", [("completed", 0), ("failed", 1), ("cancelled", 1)])
def test_run_commands_return_terminal_status(monkeypatch, tmp_path: Path, command: str, status: str, expected: int) -> None:
    record = SimpleNamespace(run_id="run-1", output_dir=tmp_path / "run")

    class Manager:
        def start_run(self, _config):
            return record

        def iter_events(self, _run_id):
            return iter(())

        def wait_for_run(self, _run_id):
            return {"status": status, "error": "boom" if status == "failed" else None}

    config = SimpleNamespace(source_path=tmp_path / "config.yaml", validate=lambda: None)
    monkeypatch.setattr(cli, "load_run_config", lambda _path, **_kwargs: config)
    monkeypatch.setattr(cli, "get_trainer_manager", lambda: Manager())
    if command == "generate":
        monkeypatch.setattr(cli, "_apply_generate_overrides", lambda loaded, **_kwargs: loaded)
        result = cli.generate_command("config.yaml")
    else:
        result = cli.train_command("config.yaml")
    assert result == expected


def test_generate_validates_effective_mode_after_cli_overrides(monkeypatch, tmp_path: Path) -> None:
    import yaml

    source = Path(__file__).resolve().parent.parent / "configs" / "lumina_t2music" / "example.yaml"
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload.pop("dataset")
    payload["run_mode"] = "train"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    adapter = tmp_path / "adapter"
    seen = []

    class Manager:
        def start_run(self, config):
            seen.append(config)
            return SimpleNamespace(run_id="run-1", output_dir=tmp_path / "run")

        def iter_events(self, _run_id):
            return iter(())

        def wait_for_run(self, _run_id):
            return {"status": "completed", "error": None}

    monkeypatch.setattr(cli, "get_trainer_manager", lambda: Manager())
    assert cli.generate_command(str(path), adapter=str(adapter)) == 0
    assert seen[0].run_mode == "generate"
    assert seen[0].dataset.manifest_csv is None
    assert seen[0].eval.adapter_path == adapter.resolve()


def test_main_exits_nonzero_when_dispatch_reports_failed_run(monkeypatch) -> None:
    monkeypatch.setattr(cli, "_dispatch", lambda _args: 1)
    monkeypatch.setattr(sys, "argv", ["arrietty", "show-plan"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 1


def test_windows_cleanup_preserves_computed_exit_code(monkeypatch) -> None:
    observed: list[int] = []
    monkeypatch.setattr(cli, "_dispatch", lambda _args: 1)
    monkeypatch.setattr(cli, "_windows_terminate", observed.append)
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", ["arrietty", "show-plan"])

    cli.main()

    assert observed == [1]
