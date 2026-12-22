"""Numerical and persistence contracts for frozen AR prefix replay."""
import pytest
import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open

from test_yue2_objective import tiny
from arrietty.training.yue2_kv_cache import YuE2ARCache
from arrietty.training.yue2_objective import MUSIC_START, acoustic_loss


@pytest.mark.parametrize("semantic", [None, [2, 3, 4]])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_cached_loss_and_nar_gradients_match_full_sequence(tmp_path, semantic, checkpointing):
    model = tiny().eval()
    model.requires_grad_(False)
    for layer in model.model.layers:
        layer.nar_self_attn.q_proj.weight.requires_grad_(True)
        layer.nar_mlp.down_proj.weight.requires_grad_(True)
    model.vae2llm.weight.requires_grad_(True)
    clean = torch.randn(3, 64)
    noise = torch.randn_like(clean)
    args = (model, [42, MUSIC_START], clean, semantic, checkpointing)
    kwargs = {"noise": noise, "t": torch.tensor(.37)}
    full = acoustic_loss(*args, **kwargs)
    full.backward()
    gradients = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    cache = YuE2ARCache(tmp_path, {"base": "fixture", "split": "train"})
    cached = acoustic_loss(*args, **kwargs, kv_cache=cache)
    torch.testing.assert_close(cached, full, rtol=2e-5, atol=2e-5)
    cached.backward()
    for name, reference in gradients.items():
        torch.testing.assert_close(dict(model.named_parameters())[name].grad, reference, rtol=3e-4, atol=2e-5)
    assert len(list(tmp_path.glob("*.safetensors"))) == 1
    model.zero_grad(set_to_none=True)
    torch.testing.assert_close(acoustic_loss(*args, **kwargs, kv_cache=cache), full, rtol=2e-5, atol=2e-5)


def test_identity_and_token_sequence_partition_entries(tmp_path):
    model = tiny().eval().requires_grad_(False)
    first = YuE2ARCache(tmp_path, {"base": "a"})
    second = YuE2ARCache(tmp_path, {"base": "b"})
    first.get_or_create(model, [42, MUSIC_START])
    first.get_or_create(model, [43, MUSIC_START])
    second.get_or_create(model, [42, MUSIC_START])
    assert len(list(tmp_path.glob("*.safetensors"))) == 3


def test_trainable_ar_path_is_rejected(tmp_path):
    model = tiny().eval()
    with pytest.raises(ValueError, match="frozen"):
        YuE2ARCache(tmp_path, {"base": "a"}).get_or_create(model, [42, MUSIC_START])


def test_corrupt_payload_fails_closed(tmp_path):
    model = tiny().eval().requires_grad_(False)
    cache = YuE2ARCache(tmp_path, {"base": "a"})
    tokens = [42, MUSIC_START]
    expected = cache.get_or_create(model, tokens)
    path, = tmp_path.glob("*.safetensors")
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    tensors = load_file(path)
    tensors["k_0"][0, 0, 0, 0] += 1
    replacement = tmp_path / "modified.safetensors"
    save_file(tensors, replacement, metadata=metadata)
    import os
    os.replace(replacement, path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.get_or_create(model, tokens)
    assert expected[0][0].shape == tensors["k_0"].shape
