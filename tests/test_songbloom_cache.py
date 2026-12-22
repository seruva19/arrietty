from __future__ import annotations

import pickle
from pathlib import Path

import pytest
import torch

from arrietty.training.songbloom_cache import load_cached_songbloom_batch


def test_cached_batch_preserves_tensors_and_pads_lengths(tmp_path: Path) -> None:
    paths = {}
    for name, length in (("short", 2), ("long", 3)):
        path = tmp_path / f"{name}.pt"
        torch.save({"latent_length": length, "latent": torch.ones(2, length),
                    "sketch": torch.arange(length), "conditions": None}, path)
        paths[name] = path

    latents, lengths, sketches, conditions = load_cached_songbloom_batch(
        ["short", "long"], paths, device=torch.device("cpu"), eos_token_id=99,
    )
    assert lengths.tolist() == [2, 3]
    assert tuple(latents.shape) == (2, 2, 3)
    assert torch.equal(latents[0, :, :2], torch.ones(2, 2))
    assert not latents[0, :, 2].any()
    assert sketches.tolist() == [[0, 1, 99], [0, 1, 2]]
    assert conditions is None


def test_cached_batch_rejects_executable_pickle(tmp_path: Path) -> None:
    marker = tmp_path / "pickle-executed"

    class Payload:
        def __reduce__(self):
            return eval, (f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')",)

    path = tmp_path / "untrusted.pt"
    torch.save({"latent": Payload()}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_cached_songbloom_batch(["bad"], {"bad": path}, device=torch.device("cpu"), eos_token_id=99)
    assert not marker.exists()
