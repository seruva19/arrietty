from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import Event
from types import SimpleNamespace

import pytest

from arrietty.acestep_paths import (
    acestep_effective_tensor_cache_root,
    validate_acestep_path_roots,
)
from arrietty.config import RunConfig
import arrietty.production_preflight as production_preflight
import arrietty.training.acestep as acestep_training


def test_compatible_windows_drive_roots_are_validated_on_posix() -> None:
    root = validate_acestep_path_roots(
        {
            "output directory": PureWindowsPath("C:/runs/job"),
            "dataset manifest": PureWindowsPath("C:/data/manifest.csv"),
            "checkpoint directory": PureWindowsPath("C:/checkpoints"),
        }
    )

    assert isinstance(root, PureWindowsPath)
    assert root == PureWindowsPath("C:/")


def test_incompatible_windows_drives_have_named_actionable_error() -> None:
    with pytest.raises(ValueError) as raised:
        validate_acestep_path_roots(
            {
                "output directory": PureWindowsPath("C:/runs"),
                "checkpoint directory": PureWindowsPath("D:/checkpoints"),
            }
        )

    message = str(raised.value)
    assert "output directory" in message
    assert "checkpoint directory" in message
    assert "common root" in message
    assert "same drive or one UNC share" in message


def test_unc_paths_accept_one_share_and_reject_different_shares() -> None:
    root = validate_acestep_path_roots(
        {
            "output directory": PureWindowsPath("//nas/project/runs"),
            "checkpoint directory": PureWindowsPath("//nas/project/checkpoints"),
        }
    )
    assert root == PureWindowsPath("//nas/project")

    with pytest.raises(ValueError) as raised:
        validate_acestep_path_roots(
            {
                "output directory": PureWindowsPath("//nas/project/runs"),
                "checkpoint directory": PureWindowsPath("//nas/archive/checkpoints"),
            }
        )
    assert "output directory" in str(raised.value)
    assert "checkpoint directory" in str(raised.value)


def test_posix_roots_remain_compatible_and_backslashes_are_posix_characters() -> None:
    root = validate_acestep_path_roots(
        {
            "output directory": PurePosixPath("/srv/runs"),
            "dataset manifest": PurePosixPath("/mnt/data/manifest.csv"),
            "checkpoint directory": PurePosixPath("/var/checkpoints"),
        }
    )
    assert root == PurePosixPath("/")

    backslash_name = "run" + chr(92) + "output"
    local_root = validate_acestep_path_roots(
        {
            "output directory": PurePosixPath("/work") / backslash_name,
            "checkpoint directory": PurePosixPath("/work/checkpoints"),
        }
    )
    assert local_root == PurePosixPath("/work")


def test_effective_tensor_cache_root_keeps_windows_flavor() -> None:
    cache_root = acestep_effective_tensor_cache_root(
        PureWindowsPath("E:/tensor-cache"), "xl_base"
    )
    assert cache_root == PureWindowsPath("E:/tensor-cache/acestep/xl_base")

    with pytest.raises(ValueError) as raised:
        validate_acestep_path_roots(
            {
                "output directory": PureWindowsPath("C:/runs"),
                "effective tensor cache root": cache_root,
            }
        )
    assert "effective tensor cache root" in str(raised.value)


def _runtime_config(
    *,
    checkpoints,
    manifest,
    configured_output=None,
    audio_dir=None,
    cache_dir=None,
    precompute=False,
):
    return SimpleNamespace(
        output_dir=(
            configured_output
            if configured_output is not None
            else Path("/configured/output")
        ),
        dataset=SimpleNamespace(
            manifest_csv=manifest,
            audio_dir=audio_dir,
            tensor_dir=None,
        ),
        trainer=SimpleNamespace(
            backend="acestep",
            vendor_repo=Path("/vendor"),
            checkpoints_dir=checkpoints,
            model_variant="base",
            precompute_vae_latents=precompute,
            precompute_conditioning_embeddings=False,
            precompute_cache_dir=(
                cache_dir
                if cache_dir is not None
                else PureWindowsPath("C:/cache")
            ),
        ),
    )


def _managed(output_dir, dataset_json, tensor_dir):
    return SimpleNamespace(
        record=SimpleNamespace(
            stage="queued",
            output_dir=output_dir,
            dataset_json=dataset_json,
            tensor_dir=tensor_dir,
            latest_metrics={},
            status='queued',
        ),
        stop_event=Event(),
    )


def _stub_training_io(monkeypatch):
    observed = {
        "dataset_builds": 0,
        "metadata_writes": 0,
        "events": 0,
        "launches": [],
    }

    def build_dataset_json(*_args, **_kwargs):
        observed["dataset_builds"] += 1
        return {"samples": []}

    def write_json(*_args, **_kwargs):
        observed["metadata_writes"] += 1

    def emit_run_event(*_args, **_kwargs):
        observed["events"] += 1

    def run_subprocess(_managed_run, _command, *, cwd, env_root):
        observed["launches"].append(cwd)

    monkeypatch.setattr(acestep_training, "build_dataset_json", build_dataset_json)
    monkeypatch.setattr(acestep_training, "write_json", write_json)
    monkeypatch.setattr(acestep_training, "emit_run_event", emit_run_event)
    monkeypatch.setattr(acestep_training, "run_subprocess", run_subprocess)
    monkeypatch.setattr(
        acestep_training, "build_preprocess_command", lambda *_args, **_kwargs: ["preprocess"]
    )
    monkeypatch.setattr(
        acestep_training, "build_train_command", lambda *_args, **_kwargs: ["train"]
    )
    return observed


def test_execute_rejects_drive_conflict_before_dataset_writes_or_launches(monkeypatch) -> None:
    config = _runtime_config(
        checkpoints=PureWindowsPath("D:/checkpoints"),
        manifest=PureWindowsPath("C:/data/manifest.csv"),
        configured_output=PureWindowsPath("C:/configured-output"),
    )
    managed = _managed(
        PureWindowsPath("C:/runs/job"),
        PureWindowsPath("C:/runs/job/dataset.json"),
        PureWindowsPath("C:/runs/job/tensors"),
    )
    observed = _stub_training_io(monkeypatch)

    with pytest.raises(ValueError) as raised:
        acestep_training.execute_acestep_training(managed, config)

    assert "managed output directory" in str(raised.value)
    assert "checkpoint directory" in str(raised.value)
    assert observed["dataset_builds"] == 0
    assert observed["metadata_writes"] == 0
    assert observed["launches"] == []
    assert managed.record.stage == "queued"


def test_execute_checks_effective_cache_root_before_dataset_writes(monkeypatch) -> None:
    config = _runtime_config(
        checkpoints=PureWindowsPath("C:/checkpoints"),
        manifest=PureWindowsPath("C:/data/manifest.csv"),
        configured_output=PureWindowsPath("C:/configured-output"),
        cache_dir=PureWindowsPath("D:/tensor-cache"),
        precompute=True,
    )
    managed = _managed(
        PureWindowsPath("C:/runs/job"),
        PureWindowsPath("C:/runs/job/dataset.json"),
        PureWindowsPath("C:/runs/job/tensors"),
    )
    observed = _stub_training_io(monkeypatch)

    with pytest.raises(ValueError) as raised:
        acestep_training.execute_acestep_training(managed, config)

    assert "effective tensor cache root" in str(raised.value)
    assert observed["dataset_builds"] == 0
    assert observed["metadata_writes"] == 0
    assert observed["launches"] == []


def test_execute_uses_actual_managed_paths_not_configured_output_guess(
    monkeypatch, tmp_path: Path
) -> None:
    config = _runtime_config(
        checkpoints=tmp_path / "checkpoints",
        manifest=tmp_path / "manifest.csv",
        configured_output=Path("/unrelated/configured-output"),
    )
    managed = _managed(
        tmp_path / "managed" / "run",
        tmp_path / "managed" / "run" / "dataset.json",
        tmp_path / "managed" / "run" / "tensors",
    )
    observed = _stub_training_io(monkeypatch)

    acestep_training.execute_acestep_training(managed, config)

    expected_root = tmp_path.resolve()
    assert observed["dataset_builds"] == 1
    assert observed["metadata_writes"] == 1
    assert observed["launches"] == [expected_root, expected_root]
    assert managed.record.stage == "train"


def _production_config(tmp_path: Path) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "acestep-path-preflight-test",
            "output_dir": str(tmp_path / "runs"),
            "dataset": {"manifest_csv": str(tmp_path / "manifest.csv")},
            "trainer": {
                "backend": "acestep",
                "vendor_repo": str(tmp_path / "vendor"),
                "checkpoints_dir": str(tmp_path / "checkpoints"),
            },
        }
    )


def _stub_production_dependencies(monkeypatch) -> None:
    monkeypatch.setattr(
        production_preflight.importlib.util, "find_spec", lambda _name: object()
    )
    monkeypatch.setattr(
        production_preflight, "missing_checkpoints", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(
        production_preflight, "_asset_issues", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(
        production_preflight.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=20 * 2**30),
    )


def _other_windows_path(tmp_path: Path, leaf: str) -> PureWindowsPath:
    current_drive = Path(tmp_path).drive.casefold()
    drive = "Y:" if current_drive == "z:" else "Z:"
    return PureWindowsPath(f"{drive}/{leaf}")


def test_real_production_report_checks_consumed_audio_path(
    monkeypatch, tmp_path: Path
) -> None:
    config = _production_config(tmp_path)
    config.dataset.audio_dir = _other_windows_path(tmp_path, "audio")
    _stub_production_dependencies(monkeypatch)

    report = production_preflight.production_report(config)

    path_check = next(item for item in report["checks"] if item["name"] == "path_roots")
    detail = " ".join(path_check["detail"]["issues"])
    assert set(report) == {"backend", "ok", "checks"}
    assert not path_check["ok"]
    assert "configured output directory" in detail
    assert "consumed audio directory" in detail


def test_real_production_report_checks_effective_tensor_cache_root(
    monkeypatch, tmp_path: Path
) -> None:
    config = _production_config(tmp_path)
    config.trainer.precompute_vae_latents = True
    config.trainer.precompute_cache_dir = _other_windows_path(tmp_path, "tensor-cache")
    _stub_production_dependencies(monkeypatch)

    report = production_preflight.production_report(config)

    path_check = next(item for item in report["checks"] if item["name"] == "path_roots")
    detail = " ".join(path_check["detail"]["issues"])
    assert not path_check["ok"]
    assert "configured output directory" in detail
    assert "effective tensor cache root" in detail


def test_production_report_keeps_path_check_ace_step_specific(
    monkeypatch, tmp_path: Path
) -> None:
    config = _production_config(tmp_path)
    config.trainer.backend = "muse"
    _stub_production_dependencies(monkeypatch)

    report = production_preflight.production_report(config)

    assert set(report) == {"backend", "ok", "checks"}
    assert all(item["name"] != "path_roots" for item in report["checks"])
