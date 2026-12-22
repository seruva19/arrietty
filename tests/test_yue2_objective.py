import sys
from pathlib import Path

import pytest
import torch


SOURCE = Path(__file__).parents[1] / "vendor" / "YuE2" / "src"
sys.path.insert(0, str(SOURCE))
from yue2.modeling_yue2 import YuE2Config, YuE2ForCausalLM  # noqa: E402

from arrietty.training.yue2_objective import (  # noqa: E402
    CODEC_OFFSET, LATENT_END, LATENT_PAD, LATENT_START, MUSIC_END, MUSIC_START,
    _hybrid_mask, acoustic_loss, aligned_nar_window, joint_ce_kl,
    joint_semantic_loss, resolved_timestep_sampler, sample_timestep, semantic_loss,
)
from arrietty.training.lora_utils import apply_lora_adapters, freeze_module  # noqa: E402


def tiny(shift=1.0):
    torch.manual_seed(4)
    config = YuE2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, intermediate_size=48,
        vocab_size=184704, max_position_embeddings=64,
        max_latent_frames=64, timestep_shift=shift,
    )
    return YuE2ForCausalLM(config)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_acoustic_gradients_reach_nar_decoder_and_heads(checkpointing):
    model = tiny()
    clean = torch.randn(3, 64)
    loss = acoustic_loss(
        model, [12, MUSIC_START], clean, [1, 2], checkpointing,
        noise=torch.randn_like(clean), t=torch.tensor(.4),
    )
    loss.backward()
    assert model.model.layers[0].nar_self_attn.q_proj.weight.grad is not None
    assert model.model.layers[1].nar_mlp.down_proj.weight.grad is not None
    assert model.vae2llm.weight.grad is not None
    assert model.llm2vae.weight.grad is not None
    assert model.model.layers[0].self_attn.q_proj.weight.grad is not None


def test_differentiable_velocity_matches_native_inference_velocity():
    model = tiny(shift=2.5).eval()
    clean = torch.randn(2, 64)
    noise = torch.randn_like(clean)
    physical_t = torch.tensor(.3)
    state = clean * .7 + noise * .3
    captured = {}

    def compare(_module, _args, output):
        captured["prediction"] = output.detach()[0]

    hook = model.llm2vae.register_forward_hook(compare)
    acoustic_loss(model, [9, MUSIC_START], clean, None, False, noise, physical_t)
    hook.remove()
    tokens = torch.tensor([[9, MUSIC_START, LATENT_START, LATENT_PAD, LATENT_PAD, LATENT_END]])
    ar_mask = torch.tensor([[1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    nar_mask = ~ar_mask
    content = torch.tensor([[0, 0, 0, 1, 1, 0]], dtype=torch.bool)
    raw_t = torch.logit(physical_t).item()
    expected = model.nar_velocity(tokens, ar_mask, nar_mask, content, state, raw_t, nar_cond_end=2)
    torch.testing.assert_close(captured["prediction"], expected, rtol=2e-5, atol=2e-5)


def test_flow_direction_is_noise_minus_clean():
    model = tiny()
    clean, noise = torch.zeros(2, 64), torch.ones(2, 64)
    with torch.no_grad():
        model.llm2vae.weight.zero_()
        model.llm2vae.bias.fill_(1)
    assert acoustic_loss(model, [MUSIC_START], clean, [], False, noise, torch.tensor(.5)).item() == 0


def test_hybrid_mask_blocks_ar_leakage_and_restricts_text_only_conditioning():
    ar = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
    nar = ~ar
    full = _hybrid_mask(ar, nar, 0)[0, 0]
    assert not full[0, 1] and not full[2, 3]
    assert full[3].all()
    restricted = _hybrid_mask(ar, nar, 2)[0, 0]
    assert restricted[3, :2].all() and not restricted[3, 2]
    assert restricted[3, 3:].all()


def test_zero_boundary_frames_are_injected():
    model = tiny()
    observed = {}
    def capture(_module, args):
        observed["latent"] = args[0].detach().clone()
    hook = model.vae2llm.register_forward_pre_hook(capture)
    acoustic_loss(model, [MUSIC_START], torch.ones(2, 64), [], False,
                  torch.zeros(2, 64), torch.tensor(.25))
    hook.remove()
    assert torch.count_nonzero(observed["latent"][:, [0, -1]]) == 0
    assert torch.count_nonzero(observed["latent"][:, 1:-1]) > 0


def test_semantic_masked_ce_and_checkpoint_gradients():
    model = tiny()
    ids = torch.tensor([[4, 5, 6, 7]])
    labels = torch.tensor([[-100, -100, 6, 7]])
    loss = semantic_loss(model, ids, labels, True)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.model.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.lm_head.weight.grad is not None
    assert model.model.layers[0].nar_self_attn.q_proj.weight.grad is None


def test_semantic_loss_matches_native_forward():
    model = tiny().eval()
    ids = torch.tensor([[4, 5, 6, 7]])
    labels = torch.tensor([[-100, -100, 6, 7]])
    expected = model(input_ids=ids, labels=labels, use_cache=False).loss
    actual = semantic_loss(model, ids, labels, False)
    torch.testing.assert_close(actual, expected)


def test_frozen_base_joint_lora_gradients_reach_ar_and_nar_adapters():
    model = tiny()
    freeze_module(model)
    names = apply_lora_adapters(
        model,
        target_modules=[
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.nar_self_attn.q_proj",
        ],
        rank=2, alpha=2, dropout=0.0, bias_mode="none",
    )
    assert len(names) == 2
    acoustic = acoustic_loss(
        model, [MUSIC_START], torch.randn(2, 64), [], True,
        noise=torch.randn(2, 64), t=torch.tensor(.4),
    )
    semantic = semantic_loss(
        model, torch.tensor([[4, 5, 6]]), torch.tensor([[-100, 5, 6]]), True
    )
    (acoustic + semantic).backward()
    ar_adapter = model.model.layers[0].self_attn.q_proj
    nar_adapter = model.model.layers[0].nar_self_attn.q_proj
    assert torch.count_nonzero(ar_adapter.lora_B.grad) > 0
    assert torch.count_nonzero(nar_adapter.lora_B.grad) > 0


def test_bfloat16_acoustic_timestep_path():
    model = tiny(shift=3.0).to(torch.bfloat16)
    loss = acoustic_loss(
        model, [MUSIC_START], torch.randn(2, 64), None, False,
        noise=torch.randn(2, 64), t=torch.tensor(.37, dtype=torch.float32),
    )
    assert torch.isfinite(loss)


def test_validation_requires_music_start_and_valid_time():
    model = tiny()
    with pytest.raises(ValueError, match="MUSIC_START"):
        acoustic_loss(model, [3], torch.zeros(1, 64), None)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        acoustic_loss(model, [MUSIC_START], torch.zeros(1, 64), None,
                      t=torch.tensor(1.1))


def test_modern_timestep_samplers_are_seeded_and_match_their_formulas():
    assert resolved_timestep_sampler("joint") == "sigmoid_normal"
    assert resolved_timestep_sampler("acoustic") == "beta"

    actual = sample_timestep(
        "sigmoid_normal", generator=torch.Generator().manual_seed(19)
    )
    expected = torch.randn((), generator=torch.Generator().manual_seed(19)).sigmoid()
    torch.testing.assert_close(actual, expected)

    actual = sample_timestep("beta", generator=torch.Generator().manual_seed(23))
    uniform = torch.rand(4, generator=torch.Generator().manual_seed(23))
    gamma = -uniform.log().reshape(2, 2).sum(-1)
    expected = (gamma[0] / gamma.sum()).clamp(.02, .98)
    torch.testing.assert_close(actual, expected)
    assert .02 <= actual.item() <= .98


def test_aligned_nar_window_has_generator_controlled_offset():
    latents = torch.arange(8 * 64, dtype=torch.float32).reshape(8, 64)
    semantics = list(range(100, 108))
    first = aligned_nar_window(
        latents, semantics, 3, generator=torch.Generator().manual_seed(31)
    )
    second = aligned_nar_window(
        latents, semantics, 3, generator=torch.Generator().manual_seed(31)
    )
    clean, tokens, offset = first
    assert offset == second[2]
    torch.testing.assert_close(clean, second[0])
    assert tokens == second[1] == semantics[offset:offset + 3]
    torch.testing.assert_close(clean, latents[offset:offset + 3])


def test_semantic_conditioned_nar_uses_the_same_latent_and_token_window():
    model = tiny()
    latents = torch.arange(6 * 64, dtype=torch.float32).reshape(6, 64) / 100
    semantics = [10, 11, 12, 13, 14, 15]
    observed = {}

    def capture_tokens(_module, args):
        observed["tokens"] = args[0].detach().clone()

    def capture_latents(_module, args):
        observed["latents"] = args[0].detach().clone()

    token_hook = model.model.embed_tokens.register_forward_pre_hook(capture_tokens)
    latent_hook = model.vae2llm.register_forward_pre_hook(capture_latents)
    acoustic_loss(
        model, [MUSIC_START], latents, semantics, False,
        noise=torch.zeros(3, 64), t=torch.tensor(0.0),
        window_frames=3, window_offset=2,
    )
    token_hook.remove()
    latent_hook.remove()

    assert observed["tokens"][0, :5].tolist() == [
        MUSIC_START, 12 + CODEC_OFFSET, 13 + CODEC_OFFSET,
        14 + CODEC_OFFSET, MUSIC_END,
    ]
    torch.testing.assert_close(observed["latents"][0, 1:-1], latents[2:5])


def test_joint_ce_kl_is_forward_base_to_adapted_and_decomposes():
    base = torch.tensor([[2.0, -1.0, .5], [-.25, .75, 1.5]])
    adapted = torch.tensor([[1.0, .5, -.5], [.5, 1.25, -.75]], requires_grad=True)
    targets = torch.tensor([0, 2])
    ce, kl = joint_ce_kl(adapted, targets, base)
    expected_ce = torch.nn.functional.cross_entropy(adapted, targets)
    base_logp = base.log_softmax(-1)
    expected_kl = (
        base_logp.exp() * (base_logp - adapted.log_softmax(-1))
    ).sum(-1).mean()
    torch.testing.assert_close(ce, expected_ce)
    torch.testing.assert_close(kl, expected_kl)
    (ce + .2 * kl).backward()
    assert adapted.grad is not None and torch.count_nonzero(adapted.grad)


def test_joint_semantic_loss_starts_with_zero_kl_then_anchors_lora():
    model = tiny()
    freeze_module(model)

    class SwitchableAdapter(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base_layer = base
            self.lora_A = torch.nn.Parameter(torch.randn(2, base.in_features) * .1)
            self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, 2))
            self.disable_adapters = False

        def enable_adapters(self, enabled):
            self.disable_adapters = not enabled

        def forward(self, values):
            result = self.base_layer(values)
            if not self.disable_adapters:
                result = result + values @ self.lora_A.T @ self.lora_B.T
            return result

    layer = model.model.layers[0].self_attn
    layer.q_proj = SwitchableAdapter(layer.q_proj)
    ids = torch.tensor([[4, 5, 6, 7]])
    labels = torch.tensor([[-100, -100, 6, 7]])
    _, initial = joint_semantic_loss(model, ids, labels, False)
    assert initial.abs() < 1e-7
    projection = layer.q_proj
    with torch.no_grad():
        projection.lora_B.normal_(0, .1)
    ce, kl = joint_semantic_loss(model, ids, labels, False)
    assert kl > 0
    (ce + .2 * kl).backward()
    assert projection.lora_A.grad is not None
    assert projection.lora_B.grad is not None
    assert projection.base_layer.weight.grad is None
