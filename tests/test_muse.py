from __future__ import annotations

import json
from pathlib import Path

from arrietty.config import RunConfig
from arrietty.checkpoints import MUSE_BASE_REPOS, missing_checkpoints
from arrietty.training.muse import build_muse_sample_commands, build_muse_train_command
from arrietty.training.muse_infer import generation_history
from arrietty.training.muse_decode import install_decode_only_muq_shim
from arrietty.training.muse_train import MessagesDataset, should_save_epoch


_TOKENIZER_VOCAB = {'mus': 1, 'ic': 2, 'm': 3, 'u': 4, 's': 5, 'i': 6, 'c': 7, 'mu': 8}


class _TokenizerBackend:
    def to_str(self):
        return json.dumps({
            'version': '1.0', 'truncation': None, 'padding': None, 'added_tokens': [],
            'normalizer': None, 'pre_tokenizer': None, 'post_processor': None, 'decoder': None,
            'model': {
                'type': 'BPE', 'dropout': None, 'unk_token': None,
                'continuing_subword_prefix': None, 'end_of_word_suffix': None,
                'fuse_unk': False, 'byte_fallback': False, 'ignore_merges': False,
                'vocab': _TOKENIZER_VOCAB, 'merges': ['m u', 'mu s', 'i c'],
            },
        }, sort_keys=True)


class _Tokenizer:
    is_fast = True
    muse_token_cache_contract = 'muse-serialized-fast-v1'
    muse_token_cache_adapter_revision = 'test-muse-tokenizer-v1'
    padding_side = 'right'
    truncation_side = 'right'
    model_max_length = 32
    model_input_names = ['input_ids', 'attention_mask']
    special_tokens_map_extended = {}
    all_special_ids = []
    all_special_tokens = []
    chat_template = 'music'

    def __init__(self, *, reject_encode: bool = False) -> None:
        self.reject_encode = reject_encode
        self.backend_tokenizer = _TokenizerBackend()
        self.init_kwargs = {'model_max_length': 32}

    def get_vocab(self):
        return dict(_TOKENIZER_VOCAB)

    def apply_chat_template(self, _messages, **_kwargs):
        return "music"

    def __call__(self, _text, **_kwargs):
        if self.reject_encode:
            raise AssertionError("cache hit must not tokenize again")
        return {"input_ids": [1, 2]}


def _config(tmp_path: Path) -> RunConfig:
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    row = {"messages": [{"role": "user", "content": "make music"}, {"role": "assistant", "content": ""}]}
    train.write_text(json.dumps(row) + "\n", encoding="utf-8")
    validation.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return RunConfig.from_dict({
        "project_name": "muse-test", "output_dir": str(tmp_path / "out"),
        "dataset": {"dataset_json": str(train)},
        "trainer": {"backend": "muse", "vendor_repo": str(tmp_path / "Muse"), "checkpoints_dir": str(tmp_path / "checkpoints"), "model_variant": "Muse-0.6b", "epochs": 1},
        "lora": {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]},
        "muse": {"train_jsonl": str(train), "validation_jsonl": str(validation), "mucodec_repo": str(tmp_path / "MuCodec")},
    })


def test_muse_train_command_is_lora_and_headless(tmp_path: Path) -> None:
    from arrietty.training.muse_train import parser
    config = _config(tmp_path)
    config.trainer.block_swap_count = 2
    config.trainer.block_swap_pin_memory = False
    command = build_muse_train_command(config, tmp_path / "run")
    assert Path(command[1]).name == "runtime_entry.py"
    assert command[2] == "muse-train"
    assert command[command.index("--rank") + 1] == "8"
    modules = command[command.index("--target-modules") + 1:command.index("--logging-steps")]
    assert modules == ["q_proj", "v_proj"]
    assert command[command.index("--save-every") + 1] == "10"
    args = parser().parse_args(command[3:])
    assert args.block_swap_count == 2 and args.no_block_swap_pin_memory


def test_muse_checkpoint_interval_honors_zero_and_epoch_cadence() -> None:
    assert should_save_epoch(1, 0) is False
    assert should_save_epoch(2, 3) is False
    assert should_save_epoch(3, 3) is True


def test_muse_sampling_generates_tokens_then_audio(tmp_path: Path) -> None:
    config = _config(tmp_path)
    commands = build_muse_sample_commands(config, adapter_path=tmp_path / "adapter", output_dir=tmp_path / "samples")
    assert len(commands) == 2
    assert commands[0][2:4] == ["muse-infer", "--model"]
    assert commands[1][2:4] == ["muse-decode", "--mucodec-repo"]
    assert commands[1][commands[1].index("--seed") + 1] == str(config.eval.seed)
    assert commands[1][commands[1].index("--steps") + 1] == "20"


def test_muse_decoder_python_serializes_as_text(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.muse.decoder_python = tmp_path / "decoder" / "bin" / "python"
    assert config.to_dict()["muse"]["decoder_python"] == str(config.muse.decoder_python)


def test_muse_decoder_can_skip_unused_fairseq_encoder(monkeypatch) -> None:
    import importlib.util
    import sys
    import torch

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.delitem(sys.modules, "muq_dev.test", raising=False)

    assert install_decode_only_muq_shim() is True
    assert isinstance(sys.modules["muq_dev.test"].load_model(), torch.nn.Identity)


def test_generation_history_stops_at_first_assistant() -> None:
    messages = [
        {"role": "user", "content": "first"}, {"role": "assistant", "content": "tokens"},
        {"role": "user", "content": "next"}, {"role": "assistant", "content": ""},
    ]
    assert generation_history(messages) == messages[:1]


def test_muse_checkpoint_contract_uses_released_model(tmp_path: Path) -> None:
    assert MUSE_BASE_REPOS["Muse-0.6b"] == "bolshyC/Muse-0.6b"
    assert missing_checkpoints(tmp_path, "Muse-0.6b", backend="muse") == [
        "Muse-0.6b/config.json", "Muse-0.6b/*.safetensors"
    ]
    model_dir = tmp_path / "Muse-0.6b"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"safe")
    assert missing_checkpoints(tmp_path, "Muse-0.6b", backend="muse") == []


def test_muse_precompute_cache_reuses_tokenized_inputs(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"messages": [{"role": "user", "content": "music"}]}) + "\n", encoding="utf-8")
    cache = tmp_path / "cache"

    first = MessagesDataset(source, _Tokenizer(), 32, cache_dir=cache)
    second = MessagesDataset(source, _Tokenizer(reject_encode=True), 32, cache_dir=cache)

    assert first.examples == second.examples
