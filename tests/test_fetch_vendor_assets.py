from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.vendor_assets import USER_PROVISIONED_VENDOR_DIRS, VENDOR_SOURCES
from scripts import fetch_vendor_assets
from scripts.fetch_vendor_assets import VENDOR_CHECKOUTS


def _record_calls(monkeypatch, calls: list[tuple[list[str], Path]]) -> None:
    monkeypatch.setattr(
        fetch_vendor_assets.subprocess,
        "run",
        lambda command, *, cwd, check: calls.append((list(command), Path(cwd))),
    )


def _refuse_calls(monkeypatch) -> None:
    monkeypatch.setattr(
        fetch_vendor_assets.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("must not clone an existing checkout"),
    )


def test_every_checkout_derives_its_repo_and_revision_from_the_shared_table() -> None:
    """The table names a backend; VENDOR_SOURCES owns the URL and the pin."""
    for checkout in VENDOR_CHECKOUTS:
        if checkout.repository is not None:
            assert checkout.backend not in VENDOR_SOURCES, checkout.backend
            continue
        source = VENDOR_SOURCES[checkout.backend]
        assert checkout.repo == source.repository, checkout.backend
        assert checkout.revision == source.revision, checkout.backend


def test_every_vendor_source_has_a_restore_target(tmp_path: Path, monkeypatch) -> None:
    """Every source has the restoration command advertised by the installed runtime."""
    from types import SimpleNamespace
    from arrietty.config import ConfigError
    from arrietty.vendor_assets import verify_vendor_source

    covered = {checkout.backend for checkout in VENDOR_CHECKOUTS}
    manual = set(USER_PROVISIONED_VENDOR_DIRS)
    assert set(VENDOR_SOURCES) <= covered | manual, sorted(set(VENDOR_SOURCES) - covered - manual)
    monkeypatch.setattr("arrietty.vendor_assets.bundled_vendor_source", lambda backend: None)
    for backend in VENDOR_SOURCES:
        config = SimpleNamespace(trainer=SimpleNamespace(backend=backend, vendor_repo=tmp_path / backend))
        with pytest.raises(ConfigError) as error:
            verify_vendor_source(config)
        if backend in manual:
            assert f"arrietty vendors fetch --backend {backend}" in str(error.value)
        else:
            assert f"--only {backend}-source" in str(error.value)
            assert fetch_vendor_assets.resolve_target(f"{backend}-source").backend == backend


def test_shared_trees_resolve_to_one_directory() -> None:
    directories = {checkout.backend: checkout.directory for checkout in VENDOR_CHECKOUTS}

    assert directories["jasco"] == directories["magnet"] == directories["musicgen_style"] == "AudioCraft"
    assert USER_PROVISIONED_VENDOR_DIRS["tango"] == USER_PROVISIONED_VENDOR_DIRS["tango2"] == "Tango"


def test_rule_guided_checkout_uses_the_reviewed_official_source() -> None:
    checkout = next(item for item in VENDOR_CHECKOUTS if item.backend == "rule_guided_music")
    source = VENDOR_SOURCES["rule_guided_music"]

    assert checkout.directory == "rule-guided-music"
    assert checkout.marker == ("guided_diffusion", "dit.py")
    assert source.repository == "https://github.com/yjhuangcd/rule-guided-music.git"
    assert source.revision == "8ab4fa72aad202af16c3ddf676615e52d3d85c63"


@pytest.mark.parametrize("backend", ["shao", "openmusic", "mustango", "fluxmusic", "musicldm"])
def test_fetch_source_clones_and_pins_the_recorded_revision(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(fetch_vendor_assets, "VENDOR_DIR", tmp_path / "vendor")
    monkeypatch.setattr(fetch_vendor_assets, "REPO_ROOT", tmp_path)
    _record_calls(monkeypatch, calls)

    assert fetch_vendor_assets.fetch_source(f"{backend}-source") == "ok"
    destination = tmp_path / "vendor" / fetch_vendor_assets.resolve_target(f"{backend}-source").directory
    assert calls == [
        (["git", "clone", VENDOR_SOURCES[backend].repository, str(destination)], tmp_path),
        (["git", "checkout", "--detach", VENDOR_SOURCES[backend].revision], destination),
    ]


def test_fetch_source_reuses_an_existing_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "vendor" / "Mustango"
    destination.mkdir(parents=True)
    (destination / "models.py").write_text("present", encoding="utf-8")
    monkeypatch.setattr(fetch_vendor_assets, "VENDOR_DIR", tmp_path / "vendor")
    _refuse_calls(monkeypatch)

    assert fetch_vendor_assets.fetch_source("mustango-source") == "skip"


def test_tango_aliases_use_only_the_installed_staged_provisioner() -> None:
    checkout_backends = {checkout.backend for checkout in VENDOR_CHECKOUTS}

    assert {"tango", "tango2"}.isdisjoint(checkout_backends)


def test_a_partial_checkout_without_its_marker_is_not_treated_as_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "vendor" / "Mustango").mkdir(parents=True)
    monkeypatch.setattr(fetch_vendor_assets, "VENDOR_DIR", tmp_path / "vendor")

    assert fetch_vendor_assets.resolve_target("mustango-source").is_present() is False


def test_recursive_checkout_initialises_submodules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(fetch_vendor_assets, "VENDOR_DIR", tmp_path / "vendor")
    monkeypatch.setattr(fetch_vendor_assets, "REPO_ROOT", tmp_path)
    _record_calls(monkeypatch, calls)

    assert fetch_vendor_assets.fetch_source("funmusic-source") == "ok"
    assert calls[-1][0] == ["git", "submodule", "update", "--init", "--recursive"]


def test_an_unpinned_checkout_clones_shallowly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MuCodec has no VENDOR_SOURCES entry, so there is no revision to check out."""
    calls: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(fetch_vendor_assets, "VENDOR_DIR", tmp_path / "vendor")
    monkeypatch.setattr(fetch_vendor_assets, "REPO_ROOT", tmp_path)
    _record_calls(monkeypatch, calls)

    assert fetch_vendor_assets.fetch_source("mucodec-source") == "ok"
    assert len(calls) == 1
    assert calls[0][0][:4] == ["git", "clone", "--depth", "1"]


def test_legacy_directory_named_targets_still_resolve() -> None:
    assert fetch_vendor_assets.resolve_target("audiocraft-source").directory == "AudioCraft"
    assert fetch_vendor_assets.resolve_target("stable-audio-tools-source").directory == "stable-audio-tools"


def test_an_unknown_target_names_the_ones_that_exist() -> None:
    with pytest.raises(SystemExit) as excinfo:
        fetch_vendor_assets.resolve_target("nonsense-source")

    message = str(excinfo.value)
    assert "nonsense-source" in message
    assert "mustango-source" in message
    assert "xcodec" in message


def test_list_reports_every_tree_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(fetch_vendor_assets, "VENDOR_DIR", tmp_path / "vendor")

    assert fetch_vendor_assets.main(["--list"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if " source -> " in line]

    assert len(lines) == len({checkout.directory for checkout in VENDOR_CHECKOUTS})
    assert all("MISSING" in line for line in lines)
