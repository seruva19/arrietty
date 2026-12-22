"""V1 packaged eSpeak setup and fail-fast contracts without model dependencies."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_v1_declares_packaged_espeak() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"(?ms)^yingmusic_singer_v1 = (\[.*?^\])", text)
    assert match is not None
    declared = ast.literal_eval(match.group(1))
    assert "phonemizer>=3.4,<4" in declared
    assert "espeakng-loader==0.2.4" in declared


def test_v1_smokes_six_locales_and_both_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty import yingmusic_singer_v1_dependencies as setup

    events: list[object] = []
    monkeypatch.setattr(setup, "configure_packaged_espeak", lambda: events.append("configured") or {"library": "lib", "data": "data"})

    class Backend:
        def __init__(self, language, **options):
            assert events[0] == "configured"
            self.language = language
            events.append((language, options))

        def phonemize(self, texts, **options):
            assert texts == [setup.LANGUAGE_SAMPLES[self.language]]
            assert options["strip"] is True and options["njobs"] == 1
            return ["synthetic phones"]

    modules = {"phonemizer.backend": SimpleNamespace(EspeakBackend=Backend),
               "phonemizer.separator": SimpleNamespace(Separator=lambda **kwargs: kwargs)}
    monkeypatch.setattr(setup, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    result = setup.prepare_yingmusic_singer_v1_espeak()
    constructors = [event for event in events if isinstance(event, tuple)]
    assert len(constructors) == 12
    assert [language for language, _ in constructors[:6]] == list(setup.LANGUAGE_SAMPLES)
    assert result == {"library": "lib", "data": "data", "languages": list(setup.LANGUAGE_SAMPLES), "profiles_checked": 2}


@pytest.mark.parametrize("failure", ["import", "backend", "empty"])
def test_v1_phonemizer_failures_are_actionable(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    from arrietty import yingmusic_singer_v1_dependencies as setup
    from arrietty.config_base import ConfigError

    monkeypatch.setattr(setup, "configure_packaged_espeak", lambda: {"library": "lib", "data": "data"})

    def backend(*args, **kwargs):
        if failure == "backend":
            raise RuntimeError("synthetic library failure")
        return SimpleNamespace(phonemize=lambda *args, **kwargs: [""])

    def load(name):
        if failure == "import":
            raise ModuleNotFoundError(name)
        return SimpleNamespace(EspeakBackend=backend, Separator=lambda **kwargs: kwargs)

    monkeypatch.setattr(setup, "importlib", SimpleNamespace(import_module=load))
    with pytest.raises(ConfigError, match=r"arrietty\[yingmusic-singer-v1\]") as caught:
        setup.prepare_yingmusic_singer_v1_espeak()
    assert caught.value.__cause__ is not None


def test_v1_espeak_failure_precedes_checkpoint_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty import yingmusic_singer_v1_assets as assets
    from arrietty import yingmusic_singer_v1_dependencies as setup
    from arrietty.config_base import ConfigError

    monkeypatch.setattr(setup, "prepare_yingmusic_singer_v1_espeak", lambda: (_ for _ in ()).throw(ConfigError("synthetic unavailable")))
    monkeypatch.setattr(assets, "_fetch", lambda *args, **kwargs: pytest.fail("checkpoint fetch preceded eSpeak gate"))
    with pytest.raises(ConfigError, match="synthetic unavailable"):
        assets.download_yingmusic_singer_v1_checkpoints(tmp_path, "yingmusic-singer-v1")
    assert not list(tmp_path.iterdir())


def test_v1_espeak_failure_precedes_vendor_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty import yingmusic_singer_v1_dependencies as setup
    from arrietty.config_base import ConfigError
    from arrietty.training import yingmusic_singer_v1_runtime as runtime

    model = tmp_path / "poly.onnx"
    model.write_bytes(b"synthetic")
    monkeypatch.setattr(runtime, "_LOADED", {})
    monkeypatch.setattr(setup, "prepare_yingmusic_singer_v1_espeak", lambda: (_ for _ in ()).throw(ConfigError("synthetic unavailable")))
    before = {name: module for name, module in __import__("sys").modules.items() if name == "singer" or name.startswith("singer.")}
    with pytest.raises(ConfigError, match="synthetic unavailable"):
        runtime.load_vendor(tmp_path, model)
    after = {name: module for name, module in __import__("sys").modules.items() if name == "singer" or name.startswith("singer.")}
    assert after == before
