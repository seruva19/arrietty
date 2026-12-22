"""Tests for the ESPnet SVS backend.

Pinned here: every downloaded file's size and digest, the vendored tree against its notice (no case-colliding names, LF
bytes as in the commit), the vendored packages importing without leaking `espnet` / `espnet2`, config validation, the
score parsing, and `SVSPreprocessor`'s arrays on ESPnet's own docstring example. None of it needs the checkpoint.
"""

from __future__ import annotations

import hashlib
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "ESPnetSVS"
TOKENS = ["<blank>", "<unk>", "SP", "AP", "r", "en", "z", "ou"]


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.espnet_svs_assets import ESPNET, PINS, REPO

    assert len(REPO[1]) == 40 and len(ESPNET[1]) == 40
    for name, size, digest in PINS:
        assert size > 100 and re.fullmatch(r"[0-9a-f]{64}", digest), name


def test_vendored_files_match_the_notice() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", notice, flags=re.M))
    assert len(rows) == 100
    present = {p.relative_to(VENDOR).as_posix() for p in VENDOR.rglob("*") if p.is_file() and p.name != "UPSTREAM_NOTICE.md"
               and "__pycache__" not in p.parts}
    assert present == set(rows)
    assert len({name.lower() for name in rows}) == len(rows)
    for name, digest in rows.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == digest, name


def _config(**section):
    from arrietty.config_espnet_svs import ESPnetSVSConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="visinger2-ace-opencpop-40singer"),
                           dataset=SimpleNamespace(manifest_csv=None), espnet_svs=ESPnetSVSConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_espnet_svs import validate_espnet_svs_config

    validate_espnet_svs_config(_config(notes="63 63", note_durations="0.25 0.25", note_phones="r_en en", note_slurs="0 1",
                                       phones="r en en", phone_durations="0.125 0.125 0.125"))
    with pytest.raises(ConfigError, match="singers 1-30"):
        validate_espnet_svs_config(_config(singer="31"))
    with pytest.raises(ConfigError, match="one entry per note"):
        validate_espnet_svs_config(_config(notes="63", note_durations="0.25 0.25", note_phones="r_en en"))
    with pytest.raises(ConfigError, match="note_phones carry"):
        validate_espnet_svs_config(_config(notes="63", note_durations="0.25", note_phones="r_en", phones="r en en"))
    with pytest.raises(ConfigError, match="pitch_shift"):
        validate_espnet_svs_config(_config(pitch_shift=30))


def test_scores_parse_as_espnet_reads_them() -> None:
    from arrietty.training.espnet_svs_data import parse_score

    parsed = parse_score("63 0 64", "0.5 0.25 0.5", "z_ou SP ou", "0 0 1", "", "", TOKENS, "row", pitch_shift=2)
    assert parsed["score"][1] == [(0.0, 0.5, "z_ou", 65.0, "z_ou"), (0.5, 0.75, "SP", 0.0, "SP"), (0.75, 1.25, "—", 66.0, "ou")]
    assert parsed["label"] is None and parsed["phones"] == ["z", "ou", "SP", "ou"]
    with pytest.raises(ConfigError, match="token list"):
        parse_score("63", "0.5", "zh_ang", "", "", "", TOKENS, "row")
    with pytest.raises(ConfigError, match="note phones in order"):
        parse_score("63", "0.5", "z_ou", "", "ou z", "", TOKENS, "row")
    with pytest.raises(ConfigError, match="phone durations"):
        parse_score("63", "0.5", "z_ou", "", "", "0.5", TOKENS, "row")


def test_arrays_follow_svs_preprocessor_on_its_docstring_example() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.espnet_svs_data import parse_score, score_arrays

    # SingingGenerate's example: "r_en" at 63 for 0.25 s, then a slur on "en"; phones 0.125 s each; hop 512 at 44.1 kHz
    parsed = parse_score("63 63", "0.25 0.25", "r_en en", "0 1", "r en en", "0.125 0.125 0.125", TOKENS, "example")
    arrays = score_arrays(parsed, TOKENS)
    assert arrays["label"].tolist() == [4, 5, 5]
    assert arrays["midi"].tolist() == [63, 63, 63] and arrays["slur"].tolist() == [0, 0, 1]
    assert arrays["duration_phn"].tolist() == [11, 11, 11]
    assert arrays["duration_ruled_phn"].tolist() == [5, 16, 22]
    assert arrays["duration_syb"].tolist() == [22, 22, 22] and arrays["phn_cnt"].tolist() == [2, 1]
    bare = score_arrays(parse_score("63 63", "0.25 0.25", "r_en en", "0 1", "", "", TOKENS, "example"), TOKENS)
    assert bare["duration_phn"] is None and bare["duration_ruled_phn"].tolist() == [5, 16, 22]
    assert all(v.dtype == np.int64 for k, v in arrays.items())


def test_batches_pad_as_common_collate_fn() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from arrietty.training.espnet_svs_data import collate, parse_score, score_arrays

    long = score_arrays(parse_score("63 63", "0.25 0.25", "r_en en", "0 1", "r en en", "0.125 0.125 0.125", TOKENS, "a"), TOKENS)
    short = score_arrays(parse_score("60", "0.2", "SP", "", "SP", "0.2", TOKENS, "b"), TOKENS)
    batch = collate([{"arrays": long, "singing": np.ones(100, np.float32), "sid": 30},
                     {"arrays": short, "singing": np.ones(40, np.float32), "sid": 7}], "cpu")
    assert batch["label"].tolist() == [[4, 5, 5], [2, 0, 0]] and batch["label_lengths"].tolist() == [3, 1]
    assert batch["singing"].shape == (2, 100) and batch["singing"][1, 40:].abs().sum() == 0
    assert batch["sids"].tolist() == [[30], [7]] and batch["text"] is batch["label"]


def test_the_tree_imports_without_leaking_its_package_names(tmp_path: Path) -> None:
    for name in ("torch", "typeguard", "humanfriendly", "torch_complex", "numba", "librosa", "pyworld", "packaging"):
        pytest.importorskip(name)
    from arrietty.training import espnet_svs_runtime as runtime

    impostor = types.ModuleType("espnet2")
    impostor.__file__ = str(tmp_path / "espnet2" / "__init__.py")
    sys.modules["espnet2"] = impostor
    try:
        runtime._LOADED.clear()
        upstream = runtime.load_vendor(VENDOR)
        assert upstream.VITS.__module__ == "espnet2.gan_svs.vits.vits"
        assert sys.modules["espnet2"] is impostor and "espnet" not in sys.modules
        assert Path(upstream.modules["espnet"].__file__).resolve().is_relative_to(VENDOR.resolve())
    finally:
        sys.modules.pop("espnet2", None)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import espnet_svs as backend

    assert backend_attribute("espnet_svs", "READINESS") is backend.READINESS
    assert backend.READINESS["non_commercial"] is True and "precision" in backend.RUNTIME_FLAGS["unsupported"]


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/espnet_svs.py", "src/arrietty/configs/espnet_svs.py", "src/arrietty/assets/espnet_svs.py",
                 "src/arrietty/training/espnet_svs.py", "src/arrietty/training/espnet_svs_data.py", "src/arrietty/training/espnet_svs_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
