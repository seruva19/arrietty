from __future__ import annotations

import json
import builtins
import pickle
import stat
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.training import openmusic_runtime


@pytest.mark.parametrize("legacy_namespace", [False, True])
def test_clap_numpy_scalar_load_is_scoped_and_restored(
    tmp_path: Path, legacy_namespace: bool,
) -> None:
    import numpy as np
    import torch

    vendor = tmp_path / "vendor"
    checkpoints = tmp_path / "checkpoints"
    vendor.mkdir()
    checkpoints.mkdir()
    clap = checkpoints / "clap_music_speech_audioset_epoch_15_esc_89.98.pt"
    modern = tmp_path / "modern.pt"
    torch.save({"metric": np.float64(0.5)}, modern, pickle_protocol=2)
    # Rewrite only the GLOBAL opcode in our own tiny, model-free ZIP fixture.
    with zipfile.ZipFile(modern) as source, zipfile.ZipFile(clap, "w") as target:
        for entry in source.infolist():
            payload = source.read(entry.filename)
            if entry.filename.endswith("/data.pkl") and legacy_namespace:
                old = b"cnumpy._core.multiarray\nscalar\n"
                new = b"cnumpy.core.multiarray\nscalar\n"
                assert old in payload or new in payload
                payload = payload.replace(old, new)
            target.writestr(entry, payload)
    other = tmp_path / clap.name
    other.write_bytes(clap.read_bytes())
    original_load = torch.load
    original_open = builtins.open
    original_cwd = Path.cwd()
    original_path = list(sys.path)
    original_globals = set(torch.serialization.get_safe_globals())

    with pytest.raises(RuntimeError, match="context exit"):
        with openmusic_runtime.openmusic_import_context(vendor, checkpoints):
            loaded = torch.load(clap, map_location="cpu")
            assert isinstance(loaded["metric"], np.float64)
            assert loaded["metric"] == 0.5
            assert set(torch.serialization.get_safe_globals()) == original_globals
            with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
                torch.load(other, map_location="cpu")
            assert set(torch.serialization.get_safe_globals()) == original_globals
            torch.save({"unrelated": SimpleNamespace(value=1)}, clap)
            with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
                torch.load(clap, map_location="cpu")
            assert set(torch.serialization.get_safe_globals()) == original_globals
            clap.write_bytes(other.read_bytes())
            raise RuntimeError("context exit")

    assert torch.load is original_load
    assert builtins.open is original_open
    assert Path.cwd() == original_cwd
    assert sys.path == original_path
    assert set(torch.serialization.get_safe_globals()) == original_globals
    with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
        torch.load(clap, map_location="cpu", weights_only=True)


def test_import_context_intercepts_only_offset_reads_without_mutation(tmp_path: Path) -> None:
    vendor = tmp_path / "vendor"
    checkpoints = tmp_path / "checkpoints"
    vendor.mkdir()
    checkpoints.mkdir()
    offset = vendor / "offset_pretrained_checkpoints.json"
    original = b'{"original": true}\r\n'
    offset.write_bytes(original)
    offset.chmod(stat.S_IREAD)
    other = tmp_path / "other" / offset.name
    other.parent.mkdir()
    other.write_bytes(b'{"other": true}')

    try:
        with openmusic_runtime.openmusic_import_context(vendor, checkpoints):
            with open(offset.name, "rb") as stream:
                injected = json.loads(stream.read())
            with open(offset.name, encoding="utf-8") as stream:
                assert json.load(stream) == injected
            assert injected["clap_music"] == str(
                checkpoints / "clap_music_speech_audioset_epoch_15_esc_89.98.pt"
            )
            assert other.read_bytes() == b'{"other": true}'
        assert offset.read_bytes() == original
    finally:
        offset.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_prepare_openmusic_source_uses_complete_asset_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vendor = tmp_path / "vendor"
    marker = vendor / "audioldm_train" / "modules" / "latent_diffusion" / "ddpm.py"
    marker.parent.mkdir(parents=True)
    marker.write_text("", encoding="utf-8")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    config = SimpleNamespace(trainer=SimpleNamespace(vendor_repo=vendor, checkpoints_dir=checkpoints))
    monkeypatch.setattr(
        openmusic_runtime,
        "missing_openmusic_checkpoints",
        lambda root: ["flan-t5-large/model.safetensors"],
    )

    with pytest.raises(ConfigError, match="checkpoints are incomplete.*model.safetensors"):
        openmusic_runtime.prepare_openmusic_source(config)


def test_official_state_accepts_exact_checkpoint_mapping() -> None:
    seen = {}

    class Model:
        def load_state_dict(self, state, *, strict):
            seen.update(state=state, strict=strict)
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    payload = {"weight": object()}
    openmusic_runtime._load_official_state(Model(), {"state_dict": payload})
    assert seen == {"state": payload, "strict": False}


def test_official_state_reports_all_checkpoint_incompatibility() -> None:
    class Model:
        def load_state_dict(self, state, *, strict):
            return SimpleNamespace(
                missing_keys=["model.expected.weight"],
                unexpected_keys=["model.old.weight"],
            )

    with pytest.raises(ConfigError) as error:
        openmusic_runtime._load_official_state(Model(), {"state_dict": {}})
    message = str(error.value)
    assert "missing 1: model.expected.weight" in message
    assert "unexpected 1: model.old.weight" in message


def test_official_state_rejects_non_mapping_payload() -> None:
    with pytest.raises(ConfigError, match="state_dict mapping"):
        openmusic_runtime._load_official_state(SimpleNamespace(), ["not", "a", "mapping"])
