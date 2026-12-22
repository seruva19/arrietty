from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.training import mupt_tokenizer, songcomposer_runtime


class _CallableTokenizer:
    unk_token_id = 1
    pad_token_id = 0
    eos_token_id = 2
    vocab_size = 3

    def __call__(self, text, **_kwargs):
        return {"input_ids": [len(text)]}

    def decode(self, _ids):
        return ""


def _install_fake_transformers(monkeypatch, calls):
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append((path, kwargs))
            return _CallableTokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=AutoTokenizer))


def test_mupt_accepts_only_reviewed_local_tokenizer_module(tmp_path, monkeypatch):
    code = b"# reviewed fixture\n"
    (tmp_path / "tokenization_mupt.py").write_bytes(code)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_mupt.MuptTokenizer", None]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(mupt_tokenizer, "TOKENIZER_CODE_SHA256", hashlib.sha256(code).hexdigest())
    calls = []
    _install_fake_transformers(monkeypatch, calls)

    loaded = mupt_tokenizer.load_tokenizer(str(tmp_path))

    assert isinstance(loaded, mupt_tokenizer.MuptTokenizer)
    assert calls == [(str(tmp_path), {"trust_remote_code": True, "local_files_only": True})]


def test_mupt_rejects_auto_map_escape_before_loader_call(tmp_path, monkeypatch):
    code = b"# reviewed fixture\n"
    (tmp_path / "tokenization_mupt.py").write_bytes(code)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["unreviewed.Tokenizer", None]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(mupt_tokenizer, "TOKENIZER_CODE_SHA256", hashlib.sha256(code).hexdigest())
    calls = []
    _install_fake_transformers(monkeypatch, calls)

    with pytest.raises(ValueError, match="auto_map"):
        mupt_tokenizer.load_tokenizer(str(tmp_path))
    assert calls == []


def test_mupt_rejects_tampered_tokenizer_code_before_loader_call(tmp_path, monkeypatch):
    reviewed = b"# reviewed fixture\n"
    (tmp_path / "tokenization_mupt.py").write_bytes(reviewed + b"# modified\n")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_mupt.MuptTokenizer", None]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(mupt_tokenizer, "TOKENIZER_CODE_SHA256", hashlib.sha256(reviewed).hexdigest())
    calls = []
    _install_fake_transformers(monkeypatch, calls)

    with pytest.raises(ValueError, match="differs from the pinned release"):
        mupt_tokenizer.load_tokenizer(str(tmp_path))
    assert calls == []


def _songcomposer_fixture(tmp_path, monkeypatch, auto_map):
    contents = {
        "configuration_internlm.py": b"configuration\n",
        "tokenization_internlm.py": b"tokenizer\n",
        "build_mlp.py": b"mlp\n",
        "modeling_internlm2.py": b"model\n",
    }
    for name, value in contents.items():
        (tmp_path / name).write_bytes(value)
    monkeypatch.setitem(
        songcomposer_runtime.MODEL_CODE_SHA256,
        "fixture",
        {name: hashlib.sha256(value).hexdigest() for name, value in contents.items()},
    )
    (tmp_path / "config.json").write_text(json.dumps({"auto_map": auto_map}), encoding="utf-8")


def test_songcomposer_accepts_reviewed_code_and_auto_map(tmp_path, monkeypatch):
    _songcomposer_fixture(
        tmp_path,
        monkeypatch,
        {"AutoConfig": "configuration_internlm.InternLMConfig", "AutoModel": "modeling_internlm2.InternLMModel"},
    )
    songcomposer_runtime.verify_model_code(tmp_path, "fixture")


def test_songcomposer_rejects_auto_map_escape(tmp_path, monkeypatch):
    _songcomposer_fixture(tmp_path, monkeypatch, {"AutoModel": "unreviewed.Payload"})
    with pytest.raises(ConfigError, match="outside the reviewed allowlist"):
        songcomposer_runtime.verify_model_code(tmp_path, "fixture")


def test_songcomposer_rejects_tampered_reviewed_code(tmp_path, monkeypatch):
    _songcomposer_fixture(
        tmp_path,
        monkeypatch,
        {"AutoConfig": "configuration_internlm.InternLMConfig", "AutoModel": "modeling_internlm2.InternLMModel"},
    )
    with (tmp_path / "modeling_internlm2.py").open("ab") as handle:
        handle.write(b"# modified\n")

    with pytest.raises(ConfigError, match="not the reviewed"):
        songcomposer_runtime.verify_model_code(tmp_path, "fixture")
