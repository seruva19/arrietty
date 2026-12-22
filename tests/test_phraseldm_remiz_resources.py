from __future__ import annotations

import hashlib
import importlib
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty import phraseldm_remiz as provider


def test_official_resource_bytes_and_string_mapping_are_preserved():
    data = resources.files(provider.RESOURCE_PACKAGE).joinpath("dict_time_signature.yaml").read_bytes()
    assert len(data) == 3903
    assert hashlib.sha256(data).hexdigest() == provider.RESOURCE_SHA256
    mapping = provider._verified_yaml(data)
    assert len(mapping) == 254 and mapping["s-9"] == "(4, 4)"


def test_resource_corruption_and_nonregular_existing_resource_fail_closed(tmp_path):
    with pytest.raises(ConfigError, match="integrity"):
        provider._verified_yaml(b"changed")
    canonical = tmp_path / "dict_time_signature.yaml"
    canonical.mkdir()
    with pytest.raises(ConfigError, match="regular file"):
        provider._installed_resource(canonical)
    damaged = tmp_path / "damaged.yaml"
    damaged.write_bytes(b"changed")
    with pytest.raises(ConfigError, match="integrity"):
        provider._installed_resource(damaged)


def test_real_midi_roundtrip_and_all_time_signature_readers(tmp_path):
    import miditoolkit
    from remi_z import MultiTrack
    from remi_z.time_signature_utils import TimeSignatureUtil, convert_time_signature_to_ts_token

    for name, expected in provider.CONSUMER_PINS.items():
        source = Path(importlib.import_module(name).__file__)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
        assert not source.with_name("dict_time_signature.yaml").exists()
    first = provider.prepare_remiz_resources()
    modules = [importlib.import_module(name) for name in provider.CONSUMER_PINS]
    readers = [module.read_yaml for module in modules]
    assert provider.prepare_remiz_resources() == first
    assert [module.read_yaml for module in modules] == readers
    if hasattr(TimeSignatureUtil, "ts_dict"):
        del TimeSignatureUtil.ts_dict
    assert TimeSignatureUtil.convert_time_signature_to_ts_token(4, 4) == "s-9"
    assert TimeSignatureUtil.convert_time_signature_token_to_tuple("s-9") == (4, 4)
    assert convert_time_signature_to_ts_token(4, 4) == "s-9"

    midi = miditoolkit.MidiFile(ticks_per_beat=480)
    piano = miditoolkit.Instrument(program=0)
    piano.notes = [miditoolkit.Note(velocity=80, pitch=pitch, start=i * 480, end=(i + 1) * 480)
                   for i, pitch in enumerate((60, 64, 67, 72))]
    midi.instruments.append(piano)
    source = tmp_path / "owned-C-major.mid"
    midi.dump(str(source))
    song = MultiTrack.from_midi(str(source))
    assert song.ts_dict["s-9"] == "(4, 4)"
    reconstructed = MultiTrack.from_remiz_str(song.to_remiz_str())
    target = tmp_path / "roundtrip.mid"
    reconstructed.to_midi(str(target), tempo=90, verbose=False)
    loaded = miditoolkit.MidiFile(str(target))
    assert sum(len(track.notes) for track in loaded.instruments) == 4
    unrelated = tmp_path / "caller.yaml"
    unrelated.write_text("caller: unchanged\n", encoding="utf-8")
    assert modules[0].read_yaml(unrelated) == {"caller": "unchanged"}


def test_both_consumers_are_checked_before_either_reader_changes(monkeypatch):
    modules = [importlib.import_module(name) for name in provider.CONSUMER_PINS]
    readers = [module.read_yaml for module in modules]
    monkeypatch.setitem(provider.CONSUMER_PINS, "remi_z.time_signature_utils", "0" * 64)
    with pytest.raises(ConfigError, match="consumer source integrity"):
        provider.prepare_remiz_resources()
    assert [module.read_yaml for module in modules] == readers


def test_existing_correct_resource_keeps_normal_readers(tmp_path, monkeypatch):
    modules = {}
    for name in provider.CONSUMER_PINS:
        original = importlib.import_module(name)
        source = tmp_path / Path(original.__file__).name
        source.write_bytes(Path(original.__file__).read_bytes())
        reader = getattr(original.read_yaml, "_arrietty_remiz_original", original.read_yaml)
        modules[name] = SimpleNamespace(__file__=str(source), read_yaml=reader)
    canonical = tmp_path / "dict_time_signature.yaml"
    canonical.write_bytes(resources.files(provider.RESOURCE_PACKAGE).joinpath(canonical.name).read_bytes())
    import_module = provider.importlib.import_module
    monkeypatch.setattr(provider.importlib, "import_module",
                        lambda name: modules[name] if name in modules else import_module(name))
    readers = [module.read_yaml for module in modules.values()]
    report = provider.prepare_remiz_resources()
    assert not report["bundled"]
    assert [module.read_yaml for module in modules.values()] == readers
    assert modules["remi_z.multitrack"].read_yaml(canonical)["s-9"] == "(4, 4)"
