from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import torch

from arrietty.training.openmusic import _configure_gradient_checkpointing
from arrietty.training.openmusic_cache import _encoded_cache_identity
from arrietty.training.openmusic_data import OpenMusicDataset


def test_openmusic_gradient_checkpointing_sets_vendor_flags_and_supports_block_kwargs() -> None:
    calls = []

    def checkpoint(function, *args, **kwargs):
        calls.append(kwargs)
        return function(*args)

    namespace = {"checkpoint": checkpoint}
    exec(
        "def auto_grad_checkpoint(module, *args, **kwargs):\n"
        "    return checkpoint(module, *args, **kwargs)\n",
        namespace,
    )

    class Diffusion(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = torch.nn.Linear(2, 2)

    exec(
        "def forward(self, value):\n"
        "    return auto_grad_checkpoint(self.block, value, ids_keep=None)\n",
        namespace,
    )
    Diffusion.forward = namespace["forward"]

    diffusion = Diffusion()
    for parameter in diffusion.parameters():
        parameter.requires_grad = False
    _configure_gradient_checkpointing(diffusion, True)

    assert all(module.grad_checkpointing for module in diffusion.modules())
    assert all(module.grad_checkpointing_step == 1 for module in diffusion.modules())
    diffusion(torch.ones(1, 2))
    assert calls == [{"ids_keep": None, "use_reentrant": False}]


def test_openmusic_gradient_checkpointing_disabled_leaves_model_untouched() -> None:
    diffusion = torch.nn.Linear(2, 2)
    _configure_gradient_checkpointing(diffusion, False)
    assert not hasattr(diffusion, "grad_checkpointing")


def test_raw_feature_cache_uses_audio_contents_even_when_timestamp_is_unchanged(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"first audio payload")
    timestamp = audio.stat().st_mtime_ns
    dataset = OpenMusicDataset.__new__(OpenMusicDataset)
    dataset.duration = 10.24
    dataset.cache = tmp_path / "cache"
    first = dataset._cache_path({"audio": audio})

    audio.write_bytes(b"other audio payload")
    os.utime(audio, ns=(timestamp, timestamp))
    second = dataset._cache_path({"audio": audio})

    assert first != second


def test_encoded_cache_identity_tracks_checkpoint_config_and_precision(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    vendor = tmp_path / "vendor"
    checkpoint = checkpoints / "qa_mdt" / "checkpoint_389999.ckpt"
    model_config = vendor / "audioldm_train" / "config" / "mos_as_token" / "qa_mdt.yaml"
    checkpoint.parent.mkdir(parents=True)
    model_config.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights-a")
    model_config.write_text("model: a\n", encoding="utf-8")
    config = SimpleNamespace(trainer=SimpleNamespace(
        checkpoints_dir=checkpoints, vendor_repo=vendor,
        precision="fp32", model_variant="qa_mdt",
    ))

    original = _encoded_cache_identity(config)
    config.trainer.precision = "bf16"
    assert _encoded_cache_identity(config) != original
    config.trainer.precision = "fp32"
    checkpoint.write_bytes(b"weights-b")
    assert _encoded_cache_identity(config) != original
    checkpoint.write_bytes(b"weights-a")
    model_config.write_text("model: b\n", encoding="utf-8")
    assert _encoded_cache_identity(config) != original
