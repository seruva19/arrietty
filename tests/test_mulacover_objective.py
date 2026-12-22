from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.training.mulacover_objective import teacher_forcing_logits, teacher_forcing_loss


class _Layer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, hidden, *, mask, input_pos):
        assert mask.shape[-2:] == (hidden.shape[1], hidden.shape[1])
        assert input_pos.shape == hidden.shape[:2]
        return self.proj(hidden)


class _Decoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, hidden, *, mask, input_pos):
        assert mask.shape == (hidden.shape[0], hidden.shape[1], hidden.shape[1])
        return self.proj(hidden)


class _Backbone(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(dim)])
        self.norm = nn.Identity()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        dim, vocab, books = 6, 11, 8
        self.config = SimpleNamespace(
            audio_num_codebooks=books,
            audio_vocab_size=vocab,
            qwen_dim=4,
            muq_dim=3,
            train_tag=False,
        )
        self.anchor = nn.Parameter(torch.zeros(()))
        self.text_embeddings = nn.Embedding(20, dim)
        self.audio_embeddings = nn.Embedding(vocab * books, dim)
        self.qwen_linear = nn.Linear(4, dim, bias=False)
        self.muq_linear = nn.Linear(3, dim, bias=False)
        self.backbone = _Backbone(dim)
        self.peft_layers = nn.ModuleList([nn.Identity()])
        self.tag_mlp_layers = nn.ModuleList([nn.Identity()])
        self.projection = nn.Linear(dim, dim, bias=False)
        self.decoder = _Decoder(dim)
        self.codebook0_head = nn.Linear(dim, vocab, bias=False)
        self.audio_head = nn.Parameter(torch.randn(books - 1, dim, vocab) * 0.05)

    def _embed_audio(self, book, tokens):
        return self.audio_embeddings(tokens + book * self.config.audio_vocab_size)

    def _embed_tokens(self, tokens, uncond_mask=None):
        text = self.text_embeddings(tokens[:, :, -1]).unsqueeze(2)
        offsets = torch.arange(8, device=tokens.device) * self.config.audio_vocab_size
        audio = self.audio_embeddings(tokens[:, :, :-1] + offsets).reshape(
            tokens.shape[0], tokens.shape[1], 8, -1
        )
        return torch.cat((audio, text), dim=2)


def _inputs(codes: torch.Tensor | None = None):
    prompt = torch.zeros((4, 9), dtype=torch.long)
    mask = torch.zeros_like(prompt, dtype=torch.bool)
    mask[:, -1] = True
    return {
        "prompt_tokens": prompt,
        "prompt_mask": mask,
        "codes": codes if codes is not None else torch.arange(24).reshape(3, 8) % 11,
        "pianoroll": torch.zeros((5, 256)),
        "drum_pianoroll": torch.zeros((5, 128)),
        "chord": torch.zeros((5, 12)),
        "context_mask": torch.ones(5, dtype=torch.bool),
        "qwen_embedding": torch.ones(4),
        "qwen_index": 1,
        "muq_embedding": torch.ones(3),
        "muq_index": 2,
    }


def test_mulacover_objective_returns_all_codebook_logits_and_gradients():
    model = _Model()
    inputs = _inputs()
    logits = teacher_forcing_logits(model, **inputs)
    assert len(logits) == 8
    assert all(value.shape == (3, 11) for value in logits)
    loss = teacher_forcing_loss(model, **inputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.codebook0_head.weight.grad is not None
    assert model.audio_head.grad is not None
    assert model.audio_embeddings.weight.grad is not None


def test_mulacover_backbone_alignment_does_not_feed_last_target_frame():
    torch.manual_seed(1)
    model = _Model()
    first = _inputs()
    changed_codes = first["codes"].clone()
    changed_codes[-1] = (changed_codes[-1] + 3) % 11
    second = _inputs(changed_codes)
    logits_a = teacher_forcing_logits(model, **first)[0]
    logits_b = teacher_forcing_logits(model, **second)[0]
    assert torch.equal(logits_a, logits_b)


def test_mulacover_decoder_teacher_forces_only_earlier_codebooks():
    torch.manual_seed(2)
    model = _Model()
    codes = _inputs()["codes"]
    changed = codes.clone()
    changed[:, 1] = (changed[:, 1] + 4) % 11
    logits_a = teacher_forcing_logits(model, **_inputs(codes))
    logits_b = teacher_forcing_logits(model, **_inputs(changed))
    # cb1 is predicted from cb0, so changing cb1 cannot leak into its logits.
    assert torch.equal(logits_a[1], logits_b[1])
    # cb2 is conditioned on the teacher-forced cb1 and must observe the change.
    assert not torch.equal(logits_a[2], logits_b[2])


def test_mulacover_objective_rejects_bad_target_shape_and_range():
    model = _Model()
    with pytest.raises(ValueError, match="shape"):
        teacher_forcing_loss(model, **_inputs(torch.zeros((2, 7), dtype=torch.long)))
    bad = torch.zeros((2, 8), dtype=torch.long)
    bad[0, 0] = 11
    with pytest.raises(ValueError, match="outside"):
        teacher_forcing_loss(model, **_inputs(bad))
