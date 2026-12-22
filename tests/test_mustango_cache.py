from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from arrietty.training.mustango_cache import build_mustango_cache


def test_mustango_cache_invalidates_changed_weights_and_precision(tmp_path):
    model = tmp_path / "models" / "mustango"
    model.mkdir(parents=True)
    weights = model / "weights.bin"
    weights.write_bytes(b"first")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    config = SimpleNamespace(
        trainer=SimpleNamespace(
            checkpoints_dir=model.parent, model_variant="mustango", precision="fp32",
            precompute_vae_latents=True, precompute_conditioning_embeddings=False,
            precompute_reuse=True, precompute_rebuild=False, precompute_cache_dir=tmp_path / "cache",
        ),
        mustango=SimpleNamespace(duration_seconds=4),
    )
    rows = [dict(audio=str(audio), caption="piano", beats=[[], []], chords=[], chord_times=[])]
    calls = []

    def encode(_row):
        calls.append(True)
        return torch.ones(1, 2)

    def run():
        return build_mustango_cache(config, rows, encode, lambda row: {})

    run()
    run()
    assert len(calls) == 1
    weights.write_bytes(b"other")
    run()
    assert len(calls) == 2
    config.trainer.precision = "bf16"
    run()
    assert len(calls) == 3
