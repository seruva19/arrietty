from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import arrietty.training.diffrhythm2_helpers as helpers
from arrietty.training.diffrhythm2_helpers import CNENTokenizer


def _vendor_fixture(root: Path, monkeypatch) -> Path:
    vendor = root / "vendor"
    (vendor / "g2p" / "g2p").mkdir(parents=True)
    (vendor / "g2p" / "g2p" / "vocab.json").write_text('{"vocab": {"x": 1}}')
    companions = vendor / "g2p" / "sources" / "g2p_chinese_model"
    companions.mkdir(parents=True)
    fixture_hashes = {}
    for name in CNENTokenizer._COMPANION_SHA256:
        content = f"fixture:{name}".encode()
        (companions / name).write_bytes(content)
        fixture_hashes[name] = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(CNENTokenizer, "_COMPANION_SHA256", fixture_hashes)
    return vendor


def test_tokenizer_configures_external_model_without_constructing_session(
    tmp_path: Path, monkeypatch,
) -> None:
    vendor = _vendor_fixture(tmp_path, monkeypatch)
    model = tmp_path / "managed" / "g2p" / "poly_bert_model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"verified elsewhere")
    monkeypatch.setattr(helpers, "_valid_g2p_model", lambda path: path == model)
    configured = []
    monkeypatch.setitem(
        sys.modules, "g2p.g2p_generation",
        SimpleNamespace(chn_eng_g2p=lambda text: (text, [3])),
    )
    monkeypatch.setitem(
        sys.modules, "g2p.g2p.mandarin",
        SimpleNamespace(configure_polyphone_model=lambda path: configured.append(path)),
    )

    tokenizer = CNENTokenizer(vendor, model)

    assert configured == [model]
    assert tokenizer.encode("hello") == [4]


def test_tokenizer_rejects_changed_companion_before_import(tmp_path: Path, monkeypatch) -> None:
    vendor = _vendor_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(helpers, "_valid_g2p_model", lambda _path: True)
    (vendor / "g2p" / "sources" / "g2p_chinese_model" / "vocab.txt").write_bytes(b"changed")
    monkeypatch.setitem(
        sys.modules, "g2p.g2p_generation",
        SimpleNamespace(chn_eng_g2p=lambda _text: pytest.fail("must not import tokenizer")),
    )

    with pytest.raises(RuntimeError, match="vocab.txt"):
        CNENTokenizer(vendor, tmp_path / "poly_bert_model.onnx")


def test_tokenizer_rejects_unverified_model_before_g2p_import(tmp_path: Path, monkeypatch) -> None:
    vendor = _vendor_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(helpers, "_valid_g2p_model", lambda _path: False)
    monkeypatch.setitem(
        sys.modules, "g2p.g2p_generation",
        SimpleNamespace(chn_eng_g2p=lambda _text: pytest.fail("must not import tokenizer")),
    )

    with pytest.raises(RuntimeError, match="integrity"):
        CNENTokenizer(vendor, tmp_path / "poly_bert_model.onnx")
