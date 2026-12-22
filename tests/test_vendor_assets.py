from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
import subprocess

from arrietty.vendor_assets import (
    USER_PROVISIONED_VENDOR_DIRS,
    VENDOR_SOURCES,
    bundled_vendor_source,
    provision_vendor_source,
    resolve_vendor_source,
    verify_vendor_source,
)


def config_for(target: Path | None, *, backend: str = "acestep", offline: bool = False):
    return SimpleNamespace(
        trainer=SimpleNamespace(
            backend=backend,
            vendor_repo=target,
            asset_offline_mode=offline,
        )
    )


def test_present_vendor_source_passes(tmp_path: Path) -> None:
    target = tmp_path / "vendor" / "ACE-Step-1.5"
    target.mkdir(parents=True)
    (target / "train.py").write_text("present", encoding="utf-8")

    assert verify_vendor_source(config_for(target)) is None


def test_backend_without_a_vendor_tree_is_a_noop() -> None:
    assert verify_vendor_source(config_for(None, backend="audioldm")) is None


def test_missing_vendor_source_names_the_restore_command(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "vendor" / "ACE-Step-1.5"
    monkeypatch.setattr("arrietty.vendor_assets.bundled_vendor_source", lambda _backend: None)

    with pytest.raises(ConfigError, match="fetch_vendor_assets.py --only acestep-source"):
        verify_vendor_source(config_for(target))


def test_shao_requires_an_explicit_pinned_checkout(tmp_path: Path) -> None:
    assert bundled_vendor_source("shao") is None
    assert VENDOR_SOURCES["shao"].revision == "3f338d58c4de1a7a7ddcd887ac5dba163fe0911f"

    with pytest.raises(ConfigError, match="arrietty vendors fetch --backend shao --root ./vendor"):
        verify_vendor_source(config_for(tmp_path / "vendor" / "Shao", backend="shao"))


def test_installed_shao_provisioner_clones_checks_out_and_verifies_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], int]] = []
    revision = VENDOR_SOURCES["shao"].revision
    monkeypatch.setattr("arrietty.vendor_assets.shutil.which", lambda _name: "/usr/bin/git")

    def fake_run(command, **kwargs):
        calls.append((list(command), kwargs["timeout"]))
        return subprocess.CompletedProcess(command, 0, stdout=f"{revision}\n" if "rev-parse" in command else "")

    monkeypatch.setattr("arrietty.vendor_assets.subprocess.run", fake_run)
    destination = provision_vendor_source("shao", root=tmp_path / "vendor")

    assert destination == (tmp_path / "vendor" / "Shao").resolve()
    staging = calls[0][0][-1]
    assert Path(staging).parent == destination.parent
    assert Path(staging).name.startswith(".Shao.staging-")
    assert calls == [
        (["/usr/bin/git", "clone", "--no-checkout", VENDOR_SOURCES["shao"].repository, staging], 600),
        (["/usr/bin/git", "-C", staging, "checkout", "--detach", revision], 120),
        (["/usr/bin/git", "-C", staging, "rev-parse", "HEAD"], 30),
    ]


def test_installed_shao_provisioner_refuses_existing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "vendor" / "Shao"
    destination.mkdir(parents=True)
    monkeypatch.setattr("arrietty.vendor_assets.shutil.which", lambda _name: "/usr/bin/git")
    monkeypatch.setattr(
        "arrietty.vendor_assets.subprocess.run",
        lambda *_args, **_kwargs: pytest.fail("must refuse before invoking Git"),
    )

    with pytest.raises(ConfigError, match="Refusing to overwrite"):
        provision_vendor_source("shao", root=tmp_path / "vendor")


def test_installed_shao_provisioner_rejects_unexpected_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arrietty.vendor_assets.shutil.which", lambda _name: "/usr/bin/git")

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="0" * 40 + "\n" if "rev-parse" in command else "")

    monkeypatch.setattr("arrietty.vendor_assets.subprocess.run", fake_run)

    with pytest.raises(ConfigError, match="expected 3f338d58"):
        provision_vendor_source("shao", root=tmp_path / "vendor")

    assert not (tmp_path / "vendor" / "Shao").exists()
    assert not list((tmp_path / "vendor").glob(".Shao.staging-*"))


@pytest.mark.parametrize("backend,directory", [
    ("shao", "Shao"), ("hq_svc", "HQSVC"),
    ("yingmusic_singer_v1", "YingMusicSingerV1"),
    ("tango", "Tango"), ("tango2", "Tango"),
])
def test_git_provision_failure_cleans_staging_and_allows_retry(
    backend: str, directory: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "vendor"
    revision = VENDOR_SOURCES[backend].revision
    attempts = 0
    monkeypatch.setattr("arrietty.vendor_assets.shutil.which", lambda _name: "/usr/bin/git")

    def fake_run(command, **kwargs):
        nonlocal attempts
        if "clone" in command:
            attempts += 1
            if attempts == 1:
                raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, stdout=f"{revision}\n" if "rev-parse" in command else "")

    monkeypatch.setattr("arrietty.vendor_assets.subprocess.run", fake_run)
    with pytest.raises(ConfigError, match="Could not provision pinned"):
        provision_vendor_source(backend, root=root)

    assert not (root / directory).exists()
    assert not list(root.glob(f".{directory}.staging-*"))
    assert provision_vendor_source(backend, root=root) == (root / directory).resolve()


def test_provision_commit_refuses_destination_created_during_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "vendor"
    destination = root / "Shao"
    revision = VENDOR_SOURCES["shao"].revision
    monkeypatch.setattr("arrietty.vendor_assets.shutil.which", lambda _name: "/usr/bin/git")

    def fake_run(command, **kwargs):
        if "rev-parse" in command:
            destination.mkdir()
            (destination / "owned.txt").write_text("keep", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, stdout=f"{revision}\n")
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr("arrietty.vendor_assets.subprocess.run", fake_run)
    with pytest.raises(ConfigError, match="Refusing to overwrite"):
        provision_vendor_source("shao", root=root)

    assert (destination / "owned.txt").read_text(encoding="utf-8") == "keep"
    assert not list(root.glob(".Shao.staging-*"))


def test_installed_shao_provisioner_requires_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arrietty.vendor_assets.shutil.which", lambda _name: None)

    with pytest.raises(ConfigError, match="Git is required"):
        provision_vendor_source("shao", root=tmp_path / "vendor")


@pytest.mark.parametrize("backend", sorted(USER_PROVISIONED_VENDOR_DIRS))
def test_installed_vendor_cli_parses_manual_source_destination(backend: str) -> None:
    from arrietty.cli import build_parser

    args = build_parser().parse_args([
        "vendors", "fetch", "--backend", backend, "--root", "./vendor",
    ])

    assert (args.command, args.vendor_command, args.backend, args.root) == (
        "vendors", "fetch", backend, "./vendor",
    )


@pytest.mark.parametrize(
    "backend",
    ["hq_svc", "songecho", "yingmusic_singer_v1", "tango", "tango2"],
)
def test_manual_sources_are_user_provisioned_and_pinned(backend: str, tmp_path: Path) -> None:
    assert bundled_vendor_source(backend) is None
    assert backend in USER_PROVISIONED_VENDOR_DIRS
    assert len(VENDOR_SOURCES[backend].revision or "") == 40
    with pytest.raises(ConfigError, match=rf"vendors fetch --backend {backend}"):
        verify_vendor_source(config_for(tmp_path / "vendor" / backend, backend=backend))


def test_songecho_provisioner_fetches_only_pinned_code_files(tmp_path: Path, monkeypatch) -> None:
    calls = []
    cache = tmp_path / "cache"
    cache.mkdir()

    content = b"source"
    import hashlib
    monkeypatch.setattr("arrietty.vendor_assets.SONGECHO_SOURCE_FILES", {
        name: hashlib.sha256(content).hexdigest() for name in (
            "MuseControlLite_attn_processor.py", "melody_processing.py",
            "stable_audio_multi_cfg_pipe.py", "pipeline.py",
        )
    })

    def fake_download(**kwargs):
        calls.append(kwargs)
        path = cache / kwargs["filename"]
        path.write_bytes(content)
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    destination = provision_vendor_source("songecho", root=tmp_path / "vendor")
    assert destination.name == "SongEcho"
    assert {call["filename"] for call in calls} == {
        "MuseControlLite_attn_processor.py", "melody_processing.py",
        "stable_audio_multi_cfg_pipe.py", "pipeline.py",
    }
    assert all(call["revision"] == VENDOR_SOURCES["songecho"].revision for call in calls)
    assert not any("safetensors" in call["filename"] for call in calls)
    assert not list((tmp_path / "vendor").glob(".SongEcho.staging-*"))


def test_songecho_rejects_bad_source_digest_and_removes_partial_tree(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "cached.py"
    cache.write_bytes(b"untrusted source")
    monkeypatch.setattr("arrietty.vendor_assets.SONGECHO_SOURCE_FILES", {"pipeline.py": "0" * 64})
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kwargs: str(cache))

    with pytest.raises(ConfigError, match="source digest mismatch"):
        provision_vendor_source("songecho", root=tmp_path / "vendor")

    assert not (tmp_path / "vendor" / "SongEcho").exists()
    assert not list((tmp_path / "vendor").glob(".SongEcho.staging-*"))
    assert cache.read_bytes() == b"untrusted source"


def test_empty_vendor_directory_counts_as_missing(tmp_path: Path) -> None:
    target = tmp_path / "vendor" / "ACE-Step-1.5"
    target.mkdir(parents=True)

    with pytest.raises(ConfigError, match="is missing at"):
        verify_vendor_source(config_for(target))


def test_missing_source_never_reports_a_download(tmp_path: Path, monkeypatch) -> None:
    """A run provisions model assets only; it must not offer to clone source."""
    target = tmp_path / "vendor" / "ACE-Step-1.5"
    monkeypatch.setattr("arrietty.vendor_assets.bundled_vendor_source", lambda _backend: None)

    with pytest.raises(ConfigError) as excinfo:
        verify_vendor_source(config_for(target))

    assert "is not downloaded during a run" in str(excinfo.value)


def test_backend_outside_the_source_table_still_reports_the_path(tmp_path: Path) -> None:
    target = tmp_path / "vendor" / "Nothing"

    with pytest.raises(ConfigError, match="complete checkout of this repository"):
        verify_vendor_source(config_for(target, backend="audioldm"))


def test_every_vendor_source_pins_a_revision() -> None:
    unpinned = {name for name, source in VENDOR_SOURCES.items() if source.revision is None}

    assert unpinned == set(), (
        "Every vendor source must pin an upstream commit so a checkout is reproducible. "
        "When an upstream repository disappears, pin a mirror whose content was verified "
        "against the vendored tree (see the songgeneration entry) rather than dropping "
        f"the revision. Unpinned: {sorted(unpinned)}"
    )


def test_songgeneration_pins_the_verified_mirror_commit() -> None:
    """The original tencent-ailab remote is gone, so the entry must point at the
    mirror whose blobs were verified against vendor/SongGeneration (documented in
    that directory's UPSTREAM_NOTICE.md), not at the dead upstream URL."""
    source = VENDOR_SOURCES["songgeneration"]

    assert "tencent-ailab" not in source.repository
    assert source.repository == "https://github.com/syang1993/SongGeneration.git"
    assert source.revision == "b1b03ec93a38ae4a566ad8a22010f51dd49cb803"


def deepafx_config(source_path: Path | None, vendor_repo: Path | None = None):
    return SimpleNamespace(
        trainer=SimpleNamespace(
            backend="deepafx_st", vendor_repo=vendor_repo, asset_offline_mode=True,
        ),
        deepafx_st=SimpleNamespace(source_path=source_path),
    )


def test_deepafx_source_path_satisfies_shared_vendor_contract(tmp_path: Path) -> None:
    source = tmp_path / "source"
    required = source / "deepafx_st" / "system.py"
    required.parent.mkdir(parents=True)
    required.write_text("# pinned checkout fixture\n", encoding="utf-8")
    config = deepafx_config(source)

    assert resolve_vendor_source(config) == source
    assert config.trainer.vendor_repo == source

    from arrietty.training.runtime_prepare import validate_vendor_repo
    assert validate_vendor_repo(config) is None


def test_deepafx_rejects_conflicting_explicit_source_paths(tmp_path: Path) -> None:
    vendor = tmp_path / "vendor-source"
    backend = tmp_path / "backend-source"
    vendor.mkdir()
    backend.mkdir()

    with pytest.raises(ConfigError, match="must refer to the same pinned source checkout"):
        resolve_vendor_source(deepafx_config(backend, vendor))


def test_deepafx_source_path_still_requires_contract_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    config = deepafx_config(source)

    from arrietty.training.runtime_prepare import validate_vendor_repo
    with pytest.raises(ConfigError, match=r"missing: deepafx_st/system.py"):
        validate_vendor_repo(config)


def ultimate_drums_config(source_dir: Path, vendor_repo: Path | None = None):
    return SimpleNamespace(
        trainer=SimpleNamespace(
            backend="ultimate_drums", vendor_repo=vendor_repo, asset_offline_mode=True,
        ),
        ultimate_drums=SimpleNamespace(source_dir=source_dir),
    )


def test_ultimate_drums_source_dir_satisfies_shared_vendor_contract(tmp_path: Path) -> None:
    source_root = tmp_path / "ultimate-drums-assets"
    source = source_root / "source"
    source.mkdir(parents=True)
    (source / "TMIDIX.py").write_text("# pinned source fixture\n", encoding="utf-8")
    (source / "x_transformer_1_23_2.py").write_text(
        "# pinned source fixture\n", encoding="utf-8",
    )
    config = ultimate_drums_config(source_root)

    from arrietty.training.runtime_prepare import validate_vendor_repo

    assert validate_vendor_repo(config) is None
    assert config.trainer.vendor_repo == source.resolve()


def test_ultimate_drums_rejects_conflicting_explicit_source_paths(tmp_path: Path) -> None:
    source_root = tmp_path / "ultimate-drums-assets"
    source_root.mkdir()
    explicit = tmp_path / "other-source"
    explicit.mkdir()
    config = ultimate_drums_config(source_root, explicit)

    from arrietty.training.runtime_prepare import validate_vendor_repo

    with pytest.raises(ConfigError, match="must refer to the same pinned source checkout"):
        validate_vendor_repo(config)


def test_ultimate_drums_source_dir_still_requires_contract_files(tmp_path: Path) -> None:
    source_root = tmp_path / "ultimate-drums-assets"
    (source_root / "source").mkdir(parents=True)
    config = ultimate_drums_config(source_root)

    from arrietty.training.runtime_prepare import validate_vendor_repo

    with pytest.raises(ConfigError, match=r"missing: TMIDIX.py, x_transformer_1_23_2.py"):
        validate_vendor_repo(config)
