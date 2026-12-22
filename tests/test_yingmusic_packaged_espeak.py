"""Packaged eSpeak setup and fail-fast contracts, without model dependencies."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/YingMusicSinger/src/YingMusicSinger/utils/f5_tts/g2p"


def test_yingmusic_declares_packaged_espeak():
    import re

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"(?ms)^yingmusic_singer = (\[.*?^\])", text)
    assert match is not None
    declared = ast.literal_eval(match.group(1))
    assert "phonemizer>=3.4,<4" in declared
    assert "espeakng-loader==0.2.4" in declared
    assert "py3langid==0.2.2" in declared


@pytest.mark.parametrize("missing", [None, "library", "data"])
def test_packaged_library_configures_both_paths_before_use(tmp_path, monkeypatch, missing):
    from arrietty import packaged_espeak as setup
    from arrietty.config_base import ConfigError

    # This control isolates path selection; relocation is tested separately.
    monkeypatch.setattr(setup, "_DATA_PATH_BYTES", 10000)
    library = tmp_path / "lib"; data = tmp_path / "data"
    if missing != "library": library.write_bytes(b"synthetic")
    if missing != "data": data.mkdir()
    calls = []
    modules = {
        "espeakng_loader": SimpleNamespace(get_library_path=lambda: str(library), get_data_path=lambda: str(data)),
        "phonemizer.backend.espeak.wrapper": SimpleNamespace(EspeakWrapper=SimpleNamespace(
            set_library=lambda path: calls.append(("library", path)),
            set_data_path=lambda path: calls.append(("data", path)))),
    }
    monkeypatch.setattr(setup, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    if missing:
        with pytest.raises(ConfigError, match="Packaged eSpeak NG is unavailable"):
            setup.configure_packaged_espeak()
        assert not calls
    else:
        assert setup.configure_packaged_espeak() == {"library": str(library), "data": str(data)}
        assert calls == [("library", str(library)), ("data", str(data))]


def test_yingmusic_smokes_actual_vendor_locales_and_option_profiles(monkeypatch):
    from arrietty import yingmusic_singer_dependencies as setup

    events = []
    monkeypatch.setattr(setup, "configure_packaged_espeak", lambda: events.append("configured") or {"library": "lib", "data": "data"})

    class Backend:
        def __init__(self, language, **options):
            assert events[0] == "configured"
            self.language = language
            events.append((language, options))

        def phonemize(self, texts, **options):
            assert texts == [setup.LANGUAGE_SAMPLES[self.language]]
            assert options["strip"] is True and options["njobs"] == 1
            assert set(options) == {"strip", "njobs", "separator"}
            events.append(("phones", self.language, options["separator"]))
            return ["synthetic phones"]

    modules = {"phonemizer.backend": SimpleNamespace(EspeakBackend=Backend),
               "phonemizer.separator": SimpleNamespace(Separator=lambda **kwargs: kwargs)}
    monkeypatch.setattr(setup, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    result = setup.prepare_yingmusic_singer_espeak()
    constructors = [x for x in events if isinstance(x, tuple) and x[0] != "phones"]
    tree = ast.parse((VENDOR / "utils/g2p.py").read_text(encoding="utf-8"))
    vendor_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "EspeakBackend"]
    expected = [(ast.literal_eval(n.args[0]), {kw.arg: ast.literal_eval(kw.value) for kw in n.keywords}) for n in vendor_calls]
    assert constructors[:len(expected)] == expected
    tokenizer = ast.parse((VENDOR / "g2p/text_tokenizers.py").read_text(encoding="utf-8"))
    init = next(n for n in ast.walk(tokenizer) if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = dict(zip([x.arg for x in init.args.args][-len(init.args.defaults):], init.args.defaults))
    punctuation = next(ast.literal_eval(n.value) for n in ast.walk(init) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Attribute) and t.attr == "preserve_punctuation_marks" for t in n.targets))
    second = {name: ast.literal_eval(defaults[name]) for name in ("preserve_punctuation", "with_stress", "tie", "language_switch", "words_mismatch")}
    second["punctuation_marks"] = punctuation
    assert constructors[len(expected):] == [(language, second) for language, _ in expected]
    assert result["languages"] == [language for language, _ in expected]
    assert result["profiles_checked"] == 2
    assert len([x for x in events if isinstance(x, tuple) and x[0] == "phones"]) == 12
    assert events[2][2] == {"word": " _ ", "syllable": "|", "phone": " "}
    assert events[14][2] == {"word": "|_|", "syllable": "-", "phone": "|"}


@pytest.mark.parametrize("failure", ["import", "backend", "empty"])
def test_yingmusic_phonemizer_failures_are_actionable(monkeypatch, failure):
    from arrietty import yingmusic_singer_dependencies as setup
    from arrietty.config_base import ConfigError

    monkeypatch.setattr(setup, "configure_packaged_espeak", lambda: {"library": "lib", "data": "data"})
    def backend(*args, **kwargs):
        if failure == "backend": raise RuntimeError("synthetic library failure")
        return SimpleNamespace(phonemize=lambda *args, **kwargs: [""])
    def load(name):
        if failure == "import": raise ModuleNotFoundError(name)
        return SimpleNamespace(EspeakBackend=backend, Separator=lambda **kwargs: kwargs)
    monkeypatch.setattr(setup, "importlib", SimpleNamespace(import_module=load))
    with pytest.raises(ConfigError, match=r"arrietty\[yingmusic-singer\]") as caught:
        setup.prepare_yingmusic_singer_espeak()
    assert caught.value.__cause__ is not None


def test_espeak_failure_precedes_checkpoint_download(tmp_path, monkeypatch):
    from arrietty import yingmusic_singer_assets as assets
    from arrietty import yingmusic_singer_dependencies as setup
    from arrietty.config_base import ConfigError

    def unavailable(): raise ConfigError("synthetic espeak unavailable")
    def unexpected(*args, **kwargs): pytest.fail("checkpoint acquisition started before eSpeak check")
    monkeypatch.setattr(setup, "prepare_yingmusic_singer_espeak", unavailable)
    monkeypatch.setattr(assets, "_fetch", unexpected)
    with pytest.raises(ConfigError, match="synthetic espeak"):
        assets.download_yingmusic_singer_checkpoints(tmp_path, "yingmusic-singer-plus")
    assert not list(tmp_path.iterdir())


def test_espeak_failure_precedes_vendor_import_side_effects(tmp_path, monkeypatch):
    from arrietty.training import yingmusic_singer_runtime as runtime
    from arrietty import yingmusic_singer_dependencies as setup
    from arrietty.config_base import ConfigError
    import os
    import sys

    model = tmp_path / "poly.onnx"; model.write_bytes(b"synthetic")
    monkeypatch.setattr(runtime, "_LOADED", {})
    def unavailable(): raise ConfigError("synthetic espeak unavailable")
    monkeypatch.setattr(setup, "prepare_yingmusic_singer_espeak", unavailable)
    before_path, before_cwd = list(sys.path), os.getcwd()
    before_modules = {key: value for key, value in sys.modules.items() if key == "src" or key.startswith("src.")}
    with pytest.raises(ConfigError, match="synthetic espeak"):
        runtime.load_vendor(tmp_path, model)
    assert sys.path == before_path and os.getcwd() == before_cwd
    assert {key: value for key, value in sys.modules.items() if key == "src" or key.startswith("src.")} == before_modules
