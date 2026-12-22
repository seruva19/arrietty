from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from arrietty.training.music3_core import conditioning_generate
from arrietty.training.music3_core.conditioning_model import AUDIO_OFFSET, SEMANTIC_VOCAB


class _Embedding:
    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return ids.to(torch.float32).unsqueeze(-1).repeat(*(1 for _ in range(ids.ndim)), 2) / 1000


class _Core:
    def __init__(self) -> None:
        self.embed_tokens = _Embedding()

    def __call__(self, *, inputs_embeds: torch.Tensor, past_key_values=None, **_kwargs):
        hidden = inputs_embeds + (0 if past_key_values is None else 1)
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=past_key_values)


class _Head:
    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*hidden.shape[:-1], AUDIO_OFFSET + SEMANTIC_VOCAB), device=hidden.device)


class _LanguageModel:
    def __init__(self) -> None:
        self.model = _Core()
        self.lm_head = _Head()
        self.device = torch.device("cpu")
        self.dtype = torch.float32


class _AudioEmbedding:
    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return ids.to(torch.float32).unsqueeze(-1).repeat(*(1 for _ in range(ids.ndim)), 2) / 1000


class _AudioHead:
    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*hidden.shape[:-1], 1024), device=hidden.device)


class _Decoder:
    def __init__(self) -> None:
        self.audio_embeddings = _AudioEmbedding()
        self.audio_heads = [_AudioHead() for _ in range(7)]

    def projection(self, value: torch.Tensor) -> torch.Tensor:
        return value

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


class _Tokenizer:
    def __call__(self, _prompt: str, *, return_tensors: str):
        assert return_tensors == "pt"
        return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))


def _sample_sequence(monkeypatch, frames: list[list[int]]) -> None:
    values = iter(value for frame in frames for value in frame)

    def sample_token(_logits, _generator, _top_k):
        return torch.tensor([next(values)], dtype=torch.long)

    monkeypatch.setattr(conditioning_generate, "sample_token", sample_token)


def test_generate_conditioning_captures_only_codes_for_emitted_frames(monkeypatch) -> None:
    warmup = [101, 1, 2, 3, 4, 5, 6, 7]
    emitted_one = [201, 11, 12, 13, 14, 15, 16, 17]
    emitted_two = [301, 21, 22, 23, 24, 25, 26, 27]
    _sample_sequence(monkeypatch, [warmup, emitted_one, emitted_two])

    conditioning, codes = conditioning_generate.generate_conditioning(
        _LanguageModel(), _Decoder(), _Tokenizer(), "caption", "[instrumental]", 2,
        return_codes=True,
    )

    assert conditioning.shape == (2, 16)
    assert codes.tolist() == [
        [200, 11, 12, 13, 14, 15, 16, 17],
        [300, 21, 22, 23, 24, 25, 26, 27],
    ]
    assert codes.dtype == torch.long
    assert codes.device.type == "cpu"


def test_generate_conditioning_default_still_returns_tensor(monkeypatch) -> None:
    _sample_sequence(monkeypatch, [
        [101, 1, 2, 3, 4, 5, 6, 7],
        [201, 11, 12, 13, 14, 15, 16, 17],
    ])

    result = conditioning_generate.generate_conditioning(
        _LanguageModel(), _Decoder(), _Tokenizer(), "caption", "[instrumental]", 1,
    )

    assert isinstance(result, torch.Tensor)
    assert result.shape == (1, 16)


def test_generate_conditioning_rejects_eos_before_first_usable_frame(monkeypatch) -> None:
    monkeypatch.setattr(
        conditioning_generate, "sample_token",
        lambda _logits, _generator, _top_k: torch.tensor([0], dtype=torch.long),
    )

    with pytest.raises(RuntimeError, match="no audio frames"):
        conditioning_generate.generate_conditioning(
            _LanguageModel(), _Decoder(), _Tokenizer(), "caption", "[instrumental]", 1,
            return_codes=True,
        )
