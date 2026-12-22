"""Pinned original DiffSinger source import closure requires a legacy PL runtime."""

from __future__ import annotations

from pathlib import Path

from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def test_original_diffsinger_extra_contains_runtime_import_closure() -> None:
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    ))["project"]
    extra = project["optional-dependencies"]["diffsinger"]
    requirements = {Requirement(item).name.lower().replace("_", "-"): Requirement(item)
                    for item in extra}
    assert {
        "arrietty", "torch", "numpy", "scipy", "librosa", "soundfile", "safetensors",
        "pytorch-lightning", "praat-parselmouth", "pretty-midi", "pypinyin", "textgrid",
        "pycwt", "resemblyzer", "g2pm", "pandas", "matplotlib", "scikit-image",
        "scikit-learn", "pyloudnorm", "webrtcvad", "jieba", "h5py", "tqdm",
    } <= requirements.keys()
    assert str(requirements["pytorch-lightning"].specifier) == "==0.7.1"
    assert str(requirements["pycwt"].specifier) == "==0.4.0b0"
    for name, version in (
        ("torch", "2.7.1"), ("numpy", "1.26.4"), ("scipy", "1.15.2"),
        ("librosa", "0.10.2"), ("praat-parselmouth", "0.4.7"),
    ):
        assert version in requirements[name].specifier
