"""Tests for the Fish Diffusion backend.

Pinned here: every downloaded file's digest and the vendored copies; the tree imports without mmengine, loguru or its
package `__init__` files and leaves nothing `fish_diffusion.*` behind; the model built from it has the release's shapes
and parameter counts and takes the release's tensor names; the release split and the ContentVec truncation; and the data
path restated from upstream (augmentation draw, pitch post-processing, collate, the schedule, slicing). None of it needs
the checkpoints.
"""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "FishDiffusion"
RUNTIME_IMPORTS = ("torch", "torchaudio", "librosa", "pyworld", "transformers", "safetensors", "soundfile", "tqdm")


def _need_runtime() -> None:
    for name in RUNTIME_IMPORTS:
        pytest.importorskip(name)


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.fish_diffusion_assets import CODE, CONTENTVEC, CONTENTVEC_WEIGHTS, RELEASE_MD5, RELEASE_PIN

    for repo in (CODE, CONTENTVEC):
        assert len(repo[1]) == 40
    for _, size, sha in (RELEASE_PIN, CONTENTVEC_WEIGHTS):
        assert size > 10_000_000 and len(sha) == 64
    assert len(RELEASE_MD5) == 32


def test_vendored_files_are_the_pinned_tag_copies() -> None:
    expected = {
        "LICENSE": "4b519c58a2eeccd2b5b3efab622e872c161acbae13a5fe213a873c63df7d49ec",
        "configs/_base_/archs/diff_svc_v2.py": "24eb3f149d4cb8ed0bc629e447d49786567401690f7b5c9c4519837f929705f1",
        "configs/_base_/datasets/naive_svc.py": "f626fcb515ec7c67d2a2ac3fbab686f19d4018285c1d89fe986f8b5c344b37ba",
        "configs/_base_/schedulers/warmup_cosine_finetune.py": "551e14cb7179636e6bbbc41b5631b9d9a6f371178cd61568c83d628e20a6b22f",
        "configs/_base_/trainers/base.py": "b4f7ad08dbe9d83c7d763e16d61edc8a921db0cce59c82f574da701752707975",
        "configs/svc_content_vec_finetune.py": "ec0a8b759ac949e34935423369299d604a231760b9371380e257ac8d439dac95",
        "fish_diffusion/archs/diffsinger/diffusions/builder.py": "9a4e34a5f359dfe5a9ea7e09a3da85c8feac2a0313780b409b95f4409b27da0a",
        "fish_diffusion/archs/diffsinger/diffusions/diffusion.py": "74a94745ea089ae60e9542307fcf4e7ea03cdd30fdd0f977f30821e7d1d7f736",
        "fish_diffusion/archs/diffsinger/diffusions/noise_predictor.py": "5cc55e11975be5b1717c1de33c187342e8006036ce44a9eab4fbf70ad00dee12",
        "fish_diffusion/modules/encoders/builder.py": "5fffbe295e51cb35833c32e8668ee0f1b6cf76462bf665b8149dec5ae958bc6b",
        "fish_diffusion/modules/encoders/naive_projection.py": "9977b679d8fa2fb04b350896e02a4158d585733424399a45a3cae6c786d3c0c4",
        "fish_diffusion/modules/pitch_extractors/builder.py": "f69d71ca72b1cd8705e2d4475b6d55d2b9be0689d2785bbadcd745d6574ec6ba",
        "fish_diffusion/modules/pitch_extractors/world.py": "2d1fdc9a44a52902ddd33d37bef34a341f5533c9a32059e55f773f7c1df6a6be",
        "fish_diffusion/modules/vocoders/nsf_hifigan/models.py": "755b9085fd09b2dca996a07bb83784f6512ea0beeea0d9b020f828d86fba6cb5",
        "fish_diffusion/modules/wavenet.py": "8a42fd51b726d420e85dcef707e232c5f8846eca79f6abf8cc6dc273eed7cad3",
        "fish_diffusion/schedulers/warmup_cosine_scheduler.py": "edacbc1549ac8b96dd578e6985c1f4c5ba81ee01679fb5f69a302fe9779749ad",
        "fish_diffusion/utils/pitch.py": "4ed7e70a5e445d43fdd3cfdaf22e5a3c79436015025a42adff7f26295417930e",
        "fish_diffusion/utils/pitch_adjustable_mel.py": "f2602e01ec615a82c12593b817223e9887c4ee9cf1e9a3fb3e3ee68e26624331",
        "fish_diffusion/utils/tensor.py": "4db4c5e2f763c29ecc7aac81e854b0382a63f7b96cb83cae491f58a79293452a",
        "tools/nsf_hifigan/config_v1.json": "c2873cdae6728ef69fd7f662421712e92c3b47a7df78c0dc4b14534414a858df",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    for absent in ("fish_diffusion/modules/pitch_extractors/parsel_mouth.py", "fish_diffusion/modules/feature_extractors",
                   "fish_diffusion/archs/diffsinger/diffsinger.py", "fish_diffusion/__init__.py"):
        assert not (VENDOR / absent).exists(), absent
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()


def _config(variant="fish-diffusion-content-vec-v1", warmup=1000, **section):
    from arrietty.config_fish_diffusion import FishDiffusionConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant, warmup_steps=warmup),
                           dataset=SimpleNamespace(manifest_csv=None), fish_diffusion=FishDiffusionConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_fish_diffusion import validate_fish_diffusion_config

    validate_fish_diffusion_config(_config())
    with pytest.raises(ConfigError, match="variant"):
        validate_fish_diffusion_config(_config(variant="diff-svc"))
    with pytest.raises(ConfigError, match="decay_steps"):
        validate_fish_diffusion_config(_config(warmup=6000))
    with pytest.raises(ConfigError, match="sampler_interval"):
        validate_fish_diffusion_config(_config(sampler_interval=7))
    with pytest.raises(ConfigError, match="key_shift"):
        validate_fish_diffusion_config(_config(key_shift=30))
    with pytest.raises(ConfigError, match="augmentation_probability"):
        validate_fish_diffusion_config(_config(augmentation_probability=-1))


def test_the_tree_imports_in_isolation_and_builds_the_release_model() -> None:
    torch = pytest.importorskip("torch")
    _need_runtime()
    from arrietty.training import fish_diffusion_runtime as runtime

    path_before, modules_before = list(sys.path), set(sys.modules)
    runtime._LOADED.clear()
    upstream = runtime.load_vendor(VENDOR)
    assert sys.path == path_before
    assert not {name for name in set(sys.modules) - modules_before if name.split(".")[0] in ("fish_diffusion", "mmengine", "loguru")}
    model = runtime.build_model(upstream, 3)
    counts = {name: sum(p.numel() for p in getattr(model, name).parameters()) for name in ("text_encoder", "diffusion", "pitch_encoder", "pitch_shift_encoder")}
    assert counts == {"text_encoder": 65_792, "diffusion": 54_994_560, "pitch_encoder": 512, "pitch_shift_encoder": 512}
    assert model.speaker_encoder.embedding.weight.shape == (3, 256)
    names = set(model.state_dict())
    assert "diffusion.denoise_fn.residual_layers.19.output_projection.conv.weight" in names
    assert "diffusion.naive_noise_predictor.posterior_mean_coef2" in names and runtime.SPEAKER_TABLE in names
    state = {k: v for k, v in model.state_dict().items() if k != runtime.SPEAKER_TABLE}
    missing, unexpected = runtime.build_model(upstream, 1).load_state_dict(state, strict=False)
    assert missing == [runtime.SPEAKER_TABLE] and not unexpected
    # the vocoder the release carries: weight norm removed, OpenVPI's 44.1 kHz layout
    import json

    settings = json.loads((VENDOR / runtime.VOCODER_CONFIG).read_text(encoding="utf-8"))
    generator = upstream.Generator(upstream.AttrDict(settings))
    generator.remove_weight_norm()
    assert sum(p.numel() for p in generator.parameters()) == 14_168_523
    assert not any(name.endswith(("weight_g", "weight_v")) for name in generator.state_dict())
    del torch


def test_forward_features_and_loss_shapes() -> None:
    torch = pytest.importorskip("torch")
    _need_runtime()
    from arrietty.training import fish_diffusion_runtime as runtime

    upstream = runtime.load_vendor(VENDOR)
    model = runtime.build_model(upstream, 2)
    b, t = 2, 12
    contents, pitches = torch.randn(b, t, 256), torch.full((b, t, 1), 220.0)
    base = runtime.forward_features(upstream, model, contents, pitches, torch.zeros(b, 1), torch.tensor([0, 1]))
    assert base.shape == (b, t, 256)
    no_speaker = runtime.forward_features(upstream, model, contents, pitches, torch.zeros(b, 1), None)
    delta = base - no_speaker
    assert torch.allclose(delta[0, 0], model.speaker_encoder.embedding.weight[0], atol=1e-6)
    # log2 pitch: an octave adds the projection weight once
    octave = runtime.forward_features(upstream, model, contents, pitches * 2, torch.zeros(b, 1), None)
    assert torch.allclose((octave - no_speaker)[0, 0], model.pitch_encoder.projection.weight[:, 0], atol=1e-5)
    mel = torch.rand(b, t, 128) * -5
    mask = runtime.mask_from_lengths(torch.tensor([t, t - 3]), t)
    assert mask[1, -3:].all() and not mask[0].any()
    loss = model.diffusion.train_step(base, mel, mask)["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_release_split_and_contentvec_truncation() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from arrietty.fish_diffusion_assets import contentvec_model, split_release, truncated_contentvec

    model, vocoder = split_release({"model.text_encoder.projection.bias": 1, "model.diffusion.betas": 2, "vocoder.model.conv_pre.weight": 3})
    assert model == {"text_encoder.projection.bias": 1, "diffusion.betas": 2} and vocoder == {"conv_pre.weight": 3}
    with pytest.raises(RuntimeError, match="unexpected"):
        split_release({"model.speaker_encoder.embedding.weight": 0})
    small = {"hidden_size": 768, "classifier_proj_size": 256, "do_stable_layer_norm": False, "num_hidden_layers": 12, "num_attention_heads": 12,
             "intermediate_size": 64, "conv_dim": [8, 8], "conv_stride": [5, 2], "conv_kernel": [10, 3], "num_feat_extract_layers": 2,
             "num_conv_pos_embeddings": 4, "num_conv_pos_embedding_groups": 2, "architectures": ["HubertModelWithFinalProj"]}
    port = contentvec_model({k: v for k, v in small.items() if k != "architectures"}).state_dict()
    state, config = truncated_contentvec(port, small)
    assert config["num_hidden_layers"] == 9 and "architectures" not in config
    assert not any(k.startswith(("encoder.layers.9.", "encoder.layers.11.")) for k in state) and "final_proj.weight" in state
    assert torch.equal(state["encoder.layers.8.feed_forward.output_dense.weight"], port["encoder.layers.8.feed_forward.output_dense.weight"])
    with pytest.raises(RuntimeError, match="768-d"):
        truncated_contentvec(port, dict(small, classifier_proj_size=512))


def test_augmentation_draw_restates_safe_process() -> None:
    from arrietty.training.fish_diffusion_data import augmentation_plan

    always = augmentation_plan(50, 1.5, 5.0, random.Random(0))
    assert all(shift is not None and -5.0 <= shift <= 5.0 for shift in always)
    assert augmentation_plan(10, 0.0, 5.0, random.Random(0)) == [None] * 10
    half = augmentation_plan(400, 0.5, 5.0, random.Random(1))
    assert 150 < sum(shift is not None for shift in half) < 250


def test_harvest_pitch_is_frame_aligned_and_interpolated() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    _need_runtime()
    from arrietty.training import fish_diffusion_runtime as runtime

    upstream = runtime.load_vendor(VENDOR)
    rate = 44100
    t = np.arange(rate) / rate
    tone = sum(0.3 / k * np.sin(2 * np.pi * 330 * k * t) for k in range(1, 9))
    audio = np.concatenate([tone, np.zeros(rate // 2), tone]).astype(np.float32)
    frames = len(audio) // 512 + 1
    f0 = runtime.pitch_extractor(upstream)(torch.from_numpy(audio)[None], rate, pad_to=frames)
    assert f0.shape == (frames,) and bool((f0 > 0).all())
    assert abs(float(f0.median()) - 330) < 5


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pitch_post_process_keeps_zero_singleton_and_many_indices_one_dimensional(device: str) -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    _need_runtime()
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from arrietty.training import fish_diffusion_runtime as runtime

    upstream = runtime.load_vendor(VENDOR)
    extractor = runtime.pitch_extractor(upstream)
    wave = torch.zeros((1, 32), dtype=torch.float32, device=device)
    cases = (
        (np.array([0.0, 0.0, 0.0, 0.0]), [0.0, 0.0, 0.0, 0.0], torch.float32),
        (np.array([0.0, 220.0, 0.0, 0.0]), [220.0, 220.0, 220.0, 220.0], torch.float64),
        (np.array([0.0, 100.0, 0.0, 300.0]), [100.0, 100.0, 200.0, 300.0], torch.float64),
    )
    for values, expected, dtype in cases:
        placed = extractor.post_process(wave, 44_100, values, pad_to=4)
        assert placed.shape == (4,) and placed.device == wave.device and placed.dtype == dtype
        assert placed.cpu().tolist() == pytest.approx(expected)

    extractor.keep_zeros = True
    kept = extractor.post_process(wave, 44_100, np.array([0.0, 220.0, 0.0, 0.0]), pad_to=4)
    assert kept.shape == (4,) and kept.device == wave.device and kept.dtype == torch.float32
    assert kept.cpu().tolist() == pytest.approx([0.0, 220.0, 0.0, 0.0])


def test_collate_pads_and_crops() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.fish_diffusion_data import collate, fixed_crops

    def item(frames, shift=0.0, speaker=0):
        return {"mel": torch.ones(frames, 128), "contents": torch.ones(frames, 256), "pitches": torch.full((frames,), 200.0),
                "key_shift": shift, "speaker": speaker, "seconds": 1.0}

    batch = collate([item(10), item(7, 2.5, 1)], torch.device("cpu"))
    assert batch["mel"].shape == (2, 10, 128) and batch["pitches"].shape == (2, 10, 1) and batch["key_shift"].shape == (2, 1)
    assert batch["lengths"].tolist() == [10, 7] and float(batch["mel"][1, 7:].abs().sum()) == 0.0 and batch["speaker"].tolist() == [0, 1]
    crops = fixed_crops([item(20), item(30, 3.0), item(25)], 4, 16)
    assert len(crops) == 4 and all(c["mel"].shape == (16, 128) and c["key_shift"] == 0.0 for c in crops)
    with pytest.raises(ConfigError, match="frames"):
        fixed_crops([item(5)], 2, 16)


def test_schedule_and_slicing() -> None:
    np = pytest.importorskip("numpy")
    _need_runtime()
    from arrietty.training import fish_diffusion_runtime as runtime
    from arrietty.training.fish_diffusion import slices

    upstream = runtime.load_vendor(VENDOR)
    schedule = upstream.LambdaWarmUpCosineScheduler(warm_up_steps=1000, lr_min=1e-4, lr_max=4e-4, lr_start=1e-5, max_decay_steps=5000)
    assert schedule(0) == pytest.approx(1e-5) and schedule(1000) == pytest.approx(4e-4) and schedule(5000) == pytest.approx(1e-4)
    rate = 44100
    audio = np.concatenate([np.zeros(rate), 0.5 * np.sin(np.arange(3 * rate) * 0.05), np.zeros(rate)]).astype(np.float32)
    parts = slices(audio, rate, 30.0, 60)
    assert len(parts) == 1 and parts[0][0] < 1.1 * rate and parts[0][1] > 3.9 * rate
    chunked = slices(audio, rate, 1.0, 60)
    # librosa.effects.split pads the interval to frame edges (about 3.07 s here): ceil(3.07 / 1) chunks of equal size
    assert len(chunked) == -(-(parts[0][1] - parts[0][0]) // rate) and chunked[0][0] == parts[0][0]


def test_speaker_choice() -> None:
    from arrietty.training.fish_diffusion import choose_speaker

    assert choose_speaker(SimpleNamespace(speaker=""), {}) == (None, "")
    assert choose_speaker(SimpleNamespace(speaker=""), {"v": 0}) == (0, "v")
    with pytest.raises(ConfigError, match="not one of"):
        choose_speaker(SimpleNamespace(speaker="w"), {"v": 0})
    with pytest.raises(ConfigError, match="required"):
        choose_speaker(SimpleNamespace(speaker=""), {"v": 0, "w": 1})
    with pytest.raises(ConfigError, match="adapter"):
        choose_speaker(SimpleNamespace(speaker="v"), {})


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import fish_diffusion as backend

    assert backend.READINESS["non_commercial"] is True
    assert "precision" in backend.RUNTIME_FLAGS["unsupported"]
    assert backend_attribute("fish_diffusion", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/fish_diffusion.py", "src/arrietty/configs/fish_diffusion.py", "src/arrietty/assets/fish_diffusion.py",
                 "src/arrietty/training/fish_diffusion.py", "src/arrietty/training/fish_diffusion_data.py", "src/arrietty/training/fish_diffusion_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
