"""Verified private data copies for eSpeak's bounded native path buffer."""
from pathlib import Path

import pytest


def source_tree(tmp_path):
    source = tmp_path / ("d" * 100) / "espeak-ng-data"
    source.mkdir(parents=True)
    (source / "phontab").write_bytes(b"synthetic phoneme table")
    (source / "voices").mkdir()
    (source / "voices" / "en").write_bytes(b"synthetic voice")
    return source


def test_short_data_path_keeps_original_without_copy(tmp_path, monkeypatch):
    from arrietty import packaged_espeak as setup

    monkeypatch.setattr(setup, "_DATA_PATH_BYTES", 10000)
    monkeypatch.setattr(setup.shutil, "copytree", lambda *a, **k: pytest.fail("unexpected copy"))
    assert setup._short_data_path(tmp_path) == tmp_path


def test_long_data_copy_is_private_complete_and_retained(tmp_path, monkeypatch):
    from arrietty import packaged_espeak as setup

    monkeypatch.setattr(setup, "_DATA_COPIES", {})
    source = source_tree(tmp_path)
    assert len(bytes(source)) > 159
    selected = setup._short_data_path(source)
    assert len(bytes(selected)) <= 159
    assert setup._data_manifest(selected) == setup._data_manifest(source)
    assert not selected.is_symlink()
    if setup.os.name == "posix":
        assert selected.parent.stat().st_mode & 0o777 == 0o700
    assert not (selected.parent / "partial").exists()
    assert setup._short_data_path(source) == selected
    (source / "voices" / "en").unlink()
    assert (selected / "voices" / "en").read_bytes() == b"synthetic voice"


@pytest.mark.parametrize("changed", ["copy", "source"])
def test_changed_data_is_never_published(tmp_path, monkeypatch, changed):
    from arrietty import packaged_espeak as setup

    monkeypatch.setattr(setup, "_DATA_COPIES", {})
    source = source_tree(tmp_path)
    original = setup.shutil.copytree
    attempted = []

    def copy(src, dst, *args, **kwargs):
        value = original(src, dst, *args, **kwargs)
        if Path(src) == source:
            attempted.append(Path(dst).parent)
            (Path(dst) if changed == "copy" else Path(src)).joinpath("phontab").write_bytes(b"changed")
        return value

    monkeypatch.setattr(setup.shutil, "copytree", copy)
    with pytest.raises(RuntimeError, match="changed during"):
        setup._short_data_path(source)
    assert not setup._DATA_COPIES
    assert attempted and all(not root.exists() for root in attempted)


def test_no_short_temporary_root_fails_before_native_use(tmp_path, monkeypatch):
    from arrietty import packaged_espeak as setup

    monkeypatch.setattr(setup, "_DATA_PATH_BYTES", 1)
    monkeypatch.setattr(setup, "_DATA_COPIES", {})
    with pytest.raises(RuntimeError, match="short writable temporary"):
        setup._short_data_path(source_tree(tmp_path))


def test_symbolic_link_data_is_rejected_before_copy(tmp_path):
    from arrietty import packaged_espeak as setup

    source = source_tree(tmp_path)
    try:
        (source / "alias").symlink_to(source / "phontab")
    except OSError:
        pytest.skip("Creating symbolic links requires platform permission")
    with pytest.raises(RuntimeError, match="symbolic links"):
        setup._data_manifest(source)
