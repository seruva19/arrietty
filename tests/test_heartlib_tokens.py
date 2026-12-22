from pathlib import Path

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training.heartlib_tokens import load_heartcodec_tokens, scheduled_sampling_probability
from arrietty.training.heartlib_objective import build_prompt_hidden, teacher_forcing_loss
from arrietty.training.heartlib_cache import _normalise_encoder_codes, _token_identity
from arrietty.training.heartlib_codec import initialize_heartlib_rope_caches, load_heartcodec_compatible


def test_heartlib_default_token_source_uses_official_encoder(tmp_path):
    from arrietty.config_generation import HeartlibConfig

    section = HeartlibConfig.from_dict({}, base_dir=tmp_path)
    assert section.token_source == "official_encoder"


class _IdentitySequence(torch.nn.Module):
    def forward(self, hidden, **_kwargs):
        return hidden


class _TinyHeartModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tokens = torch.nn.Embedding(64, 8)
        self.audio = torch.nn.ModuleList([torch.nn.Embedding(64, 8) for _ in range(2)])
        self.muq_linear = torch.nn.Linear(512, 8)
        self.backbone = _IdentitySequence()
        self.decoder = _IdentitySequence()
        self.projection = torch.nn.Identity()
        self.codebook0_head = torch.nn.Linear(8, 64)
        self.audio_head = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(8, 64))])

    def _embed_tokens(self, tokens, uncond_mask=None):
        return self.tokens(tokens)

    def _embed_audio(self, index, codes):
        return self.audio[index](codes)


def test_cache_bounds_inference_tensor_without_mutating_the_encoder_output() -> None:
    with torch.inference_mode():
        encoded = torch.tensor([[-3, 4, 9000]], dtype=torch.int64)

    bounded = _normalise_encoder_codes(encoded, 8191)

    assert not torch.is_inference(bounded)
    assert bounded.tolist() == [[0, 4, 8191]]
    assert encoded.tolist() == [[-3, 4, 9000]]


def test_inline_heartcodec_tokens_are_not_probed_as_a_path(tmp_path: Path) -> None:
    inline = "[[1,2,3,4,5,6,7,8]]" * 40

    assert _token_identity(inline, tmp_path) == {"inline": inline}


def test_initializes_every_heartlib_rope_module() -> None:
    class Rope(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ready = False

        def rope_init(self) -> None:
            self.ready = True

    model = torch.nn.Sequential(Rope(), Rope())

    assert initialize_heartlib_rope_caches(model) == 2
    assert all(module.ready for module in model)


def test_heartcodec_loader_repairs_scalar_initted_markers(tmp_path: Path) -> None:
    class Codec(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.initted = torch.tensor(False)

        @classmethod
        def from_pretrained(cls, path: Path, *, ignore_mismatched_sizes: bool):
            assert path == tmp_path
            assert ignore_mismatched_sizes is True
            return cls()

    codec = load_heartcodec_compatible(Codec, tmp_path)

    assert codec.initted.item() is True


def test_load_exact_heartcodec_tokens_transposes_codebook_first_tensor(tmp_path: Path) -> None:
    path = tmp_path / "tokens.pt"
    torch.save(torch.arange(24).reshape(8, 3), path)

    tokens = load_heartcodec_tokens(path.name, manifest_dir=tmp_path, codebooks=8)

    assert tokens.shape == (3, 8)
    assert tokens[0].tolist() == [0, 3, 6, 9, 12, 15, 18, 21]


def test_exact_heartcodec_tokens_reject_wrong_codebook_count(tmp_path: Path) -> None:
    path = tmp_path / "tokens.pt"
    torch.save(torch.zeros(3, 7, dtype=torch.long), path)

    with pytest.raises(ConfigError, match="shape"):
        load_heartcodec_tokens(path.name, manifest_dir=tmp_path, codebooks=8)


def test_scheduled_sampling_ramps_from_start_epoch_to_maximum() -> None:
    values = [scheduled_sampling_probability(epoch, total_epochs=5, start_epoch=2, maximum=0.4) for epoch in range(5)]

    assert values == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


def test_cached_prompt_hidden_matches_regular_teacher_forcing() -> None:
    torch.manual_seed(3)
    model = _TinyHeartModel()
    prompt_tokens = torch.tensor([[1, 0, 0], [2, 0, 0]], dtype=torch.long)
    prompt_mask = torch.tensor([[True, False, False], [True, False, False]])
    muq_embed = torch.zeros(512)
    codes = torch.tensor([[3, 4], [5, 6], [7, 8]], dtype=torch.long)
    cached = build_prompt_hidden(model, prompt_tokens, prompt_mask, muq_embed, 0)

    regular = teacher_forcing_loss(
        model, prompt_tokens=prompt_tokens, prompt_mask=prompt_mask,
        muq_embed=muq_embed, muq_idx=0, codes=codes,
    )
    precomputed = teacher_forcing_loss(
        model, prompt_tokens=prompt_tokens, prompt_mask=prompt_mask,
        muq_embed=muq_embed, muq_idx=0, codes=codes, prompt_hidden=cached,
    )

    assert torch.allclose(regular, precomputed)


def test_heartlib_objective_supports_native_stack_checkpointing() -> None:
    torch.manual_seed(4)
    model = _TinyHeartModel()
    model._heartlib_gradient_checkpointing = True
    loss = teacher_forcing_loss(
        model,
        prompt_tokens=torch.tensor([[1, 0, 0], [2, 0, 0]], dtype=torch.long),
        prompt_mask=torch.tensor([[True, False, False], [True, False, False]]),
        muq_embed=torch.zeros(512),
        muq_idx=0,
        codes=torch.tensor([[3, 4], [5, 6], [7, 8]], dtype=torch.long),
    )

    loss.backward()

    assert model.codebook0_head.weight.grad is not None
    assert torch.count_nonzero(model.codebook0_head.weight.grad)
