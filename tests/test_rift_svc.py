"""Tests for the RIFT-SVC backend.

Pinned here: every downloaded file's digest and the vendored copies; the tree imports without running its Lightning
`__init__`, without leaking `rift_svc`, the parselmouth and Lightning stand-ins or slicer's logging configuration; the
crop, batch, optimiser-group, schedule and slice-join logic restated from upstream. None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "RIFTSVC"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.rift_svc_assets import (
        CODE, CONTENTVEC, CONTENTVEC_CONFIG_PIN, CONTENTVEC_WEIGHTS, DIT_PINS, MODULES, PRETRAINED, VOCODER_CONFIG_PIN,
        VOCODER_NOTICE_PIN, VOCODER_PIN,
    )
    from arrietty.config_rift_svc import VARIANTS

    assert set(DIT_PINS) == set(VARIANTS)
    for repo in (CODE, PRETRAINED, MODULES, CONTENTVEC):
        assert len(repo[1]) == 40
    for _, size, sha in (*DIT_PINS.values(), VOCODER_PIN, CONTENTVEC_WEIGHTS):
        assert size > 10_000_000 and len(sha) == 64
    for _, size, sha in (VOCODER_CONFIG_PIN, VOCODER_NOTICE_PIN, CONTENTVEC_CONFIG_PIN):
        assert size > 0 and len(sha) == 64


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    expected = {
        "rift_svc/rf.py": "d4785bd3ad73276b08ee623ebf902ac52db4ebd6151e38fd8dd9d08b456c835e",
        "rift_svc/dit.py": "baab03997c650cee91174558cfce053b005d3aafa0c6f91b8c9b5d0202be53cc",
        "rift_svc/modules.py": "10ba9d8750fbd15dc1bf548a4cab198ce50a3e78296c2c13d05944598da584d7",
        "rift_svc/utils.py": "4d44f132dcd8dcebaffdc87e181b2dea6fc5758de732aed56a4c8e23753b72dd",
        "rift_svc/feature_extractors.py": "ace9a8584f64d0a7dff9544724eee03c866c401e86631cd13fe56c85fef73394",
        "slicer.py": "ab8aeadcd89430b9d7abe378f9454d88c48da9fcc92797d1aeb9bd407acb6230",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert not (VENDOR / "rift_svc" / "rmvpe").exists()
    assert not (VENDOR / "rift_svc" / "lightning_module.py").exists()


def _config(variant="rift-svc-v3-768-12", **section):
    from arrietty.config_rift_svc import RIFTSVCConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), rift_svc=RIFTSVCConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_rift_svc import validate_rift_svc_config

    validate_rift_svc_config(_config())
    with pytest.raises(ConfigError, match="no licence"):
        validate_rift_svc_config(_config(f0_extractor="rmvpe"))
    with pytest.raises(ConfigError, match="cfg_skip_layers"):
        validate_rift_svc_config(_config(skip_cfg_strength=0.5, cfg_skip_layers=12))
    validate_rift_svc_config(_config(skip_cfg_strength=0.5, cfg_skip_layers=6))
    with pytest.raises(ConfigError, match="variant"):
        validate_rift_svc_config(_config(variant="rift-svc-v2"))
    with pytest.raises(ConfigError, match="drop_speaker_prob"):
        validate_rift_svc_config(_config(drop_speaker_prob=1.0))


def test_the_tree_imports_in_isolation_and_leaks_nothing() -> None:
    pytest.importorskip("torch")
    for name in ("x_transformers", "jaxtyping", "torchdiffeq", "einops", "librosa", "transformers", "yaml", "matplotlib",
                 "PIL", "pyworld", "scipy", "soundfile", "torchaudio"):
        pytest.importorskip(name)
    from arrietty.training import rift_svc_runtime as runtime

    impostor = types.ModuleType("pytorch_lightning")
    sys.modules["pytorch_lightning"] = impostor
    root_logger = logging.getLogger()
    handlers, level = list(root_logger.handlers), root_logger.level
    try:
        runtime._LOADED.clear()
        upstream = runtime.load_vendor(VENDOR)
        assert upstream.RF.__module__ == "rift_svc.rf"
        assert sys.modules["pytorch_lightning"] is impostor
    finally:
        del sys.modules["pytorch_lightning"]
    assert "rift_svc" not in sys.modules and "parselmouth" not in sys.modules
    assert root_logger.handlers == handlers and root_logger.level == level
    with runtime.activated(upstream):
        assert sys.modules["rift_svc.dit"].DiT is upstream.DiT
    assert "rift_svc.dit" not in sys.modules

    # upstream's pitch placement: unvoiced frames bridged for the interpolation, then zero again
    np = pytest.importorskip("numpy")
    f0 = np.array([0, 0, 200, 200, 0, 0, 0, 0, 220, 220, 0, 0], dtype=np.float32)
    placed = upstream.post_process_f0(f0.copy(), 44100, 512, 10, silence_front=0.0, cut_last=False)
    assert len(placed) == 10 and placed[0] == 0 and placed[2] == pytest.approx(200, rel=0.05)


@pytest.mark.parametrize("steps", [1, 2])
def test_sampling_steps_count_euler_updates_through_converter(monkeypatch, steps: int) -> None:
    import numpy as np
    import torch

    from arrietty.training import rift_svc as training
    from arrietty.training import rift_svc_runtime as runtime_module

    upstream = runtime_module.load_vendor(VENDOR)

    class ConstantVelocity(torch.nn.Module):
        dim = 1

        def __init__(self, velocity: float):
            super().__init__()
            self.velocity = torch.nn.Parameter(torch.tensor(velocity))
            self.inputs = []

        def forward(self, x, **_):
            self.inputs.append(x.detach().clone())
            return torch.ones_like(x) * self.velocity

    class RecordingRF(upstream.RF):
        def sample(self, *args, **kwargs):
            sampled, trajectory = super().sample(*args, **kwargs)
            self.trajectory = trajectory
            return sampled, trajectory

    class RecordingVocoder:
        def __init__(self):
            self.mel = None

        def __call__(self, mel, _f0):
            self.mel = mel.detach().clone()
            return torch.zeros((mel.shape[0], 4), dtype=mel.dtype)

    feature_values = {
        "frames": 2,
        "mel": torch.zeros((2, 1)),
        "rms": torch.ones(2),
        "f0": torch.zeros(2),
        "cvec": torch.zeros((2, 1)),
    }
    monkeypatch.setattr(training, "normalize_loudness", lambda audio, **_: (audio, None))
    monkeypatch.setattr(training, "features", lambda *_args, **_kwargs: feature_values)
    section = SimpleNamespace(
        key_shift=0.0,
        steps=steps,
        ds_cfg_strength=0.0,
        spk_cfg_strength=0.0,
        skip_cfg_strength=0.0,
        cfg_skip_layers=None,
        cfg_rescale=0.0,
        cvec_downsample_rate=1,
    )

    def integrate(velocity: float):
        transformer = ConstantVelocity(velocity)
        model = RecordingRF(transformer)
        vocoder = RecordingVocoder()
        runtime = SimpleNamespace(upstream=upstream, device=torch.device("cpu"), vocoder=vocoder)
        torch.manual_seed(1234)
        wave = training.convert_segment(runtime, model, np.zeros(4, dtype=np.float32), 0, section)

        assert len(transformer.inputs) == steps
        assert model.trajectory.shape[0] == steps + 1
        expected_normalized = model.trajectory[0] + transformer.velocity.detach()
        torch.testing.assert_close(model.trajectory[-1], expected_normalized)
        torch.testing.assert_close(vocoder.mel, model.denorm_mel(expected_normalized))
        assert wave.tolist() == [0.0] * 4
        return vocoder.mel

    slower = integrate(-0.25)
    faster = integrate(0.5)
    torch.testing.assert_close(faster - slower, torch.full_like(faster, 7.0 * 0.75))


def test_the_new_speaker_row_is_the_only_missing_key_and_freezing_matches_upstream() -> None:
    torch = pytest.importorskip("torch")
    for name in ("x_transformers", "jaxtyping", "torchdiffeq", "einops", "librosa", "transformers", "matplotlib", "PIL", "pyworld"):
        pytest.importorskip(name)
    from arrietty.training import rift_svc_runtime as runtime
    from arrietty.training.rift_svc import optimizer_groups

    upstream = runtime.load_vendor(VENDOR)
    model = runtime.build_model(upstream, None, "rift-svc-v3-512-8", 2, torch.device("cpu"))
    state = {k: v for k, v in model.state_dict().items() if k not in runtime.NEW_SPEAKER_KEYS}
    result = model.load_state_dict(state, strict=False)
    assert list(result.missing_keys) == runtime.NEW_SPEAKER_KEYS
    model.transformer.freeze_adaln_and_tembed()
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert any(n.startswith("transformer.tembed.") for n in frozen) and "transformer.spk_embed.weight" not in frozen
    grouped = sum(p.numel() for g in optimizer_groups(model, 1e-4, 0.01) for p in g["params"])
    assert grouped == sum(p.numel() for p in model.parameters() if p.requires_grad)
    runtime.use_null_speaker(model)
    assert torch.equal(model.transformer.spk_embed.weight[1], model.transformer.null_spk_embed.weight[0])


def test_optimizer_groups_follow_upstreams_spectral_rates() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.rift_svc import optimizer_groups

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp_proj = torch.nn.Linear(2, 8)
            self.attn_out = torch.nn.Linear(8, 2)
            self.embed = torch.nn.Embedding(3, 2)
            self.frozen_proj = torch.nn.Linear(2, 2)
            self.frozen_proj.weight.requires_grad = False

    groups = optimizer_groups(Tiny(), 1e-3, 0.01)
    by_lr = {round(g["lr"], 8): g for g in groups}
    assert by_lr[4e-3]["params"][0].shape == (8, 2) and by_lr[4e-3]["weight_decay"] == 0.01
    assert by_lr[2.5e-4]["params"][0].shape == (2, 8)
    plain = [g for g in groups if g["lr"] == 1e-3]
    decay = next(g for g in plain if g["weight_decay"] == 0.01)
    assert [p.shape for p in decay["params"]] == [(3, 2)]
    no_decay = next(g for g in plain if g["weight_decay"] == 0.0)
    assert len(no_decay["params"]) == 3  # the three biases, including the frozen layer's


def test_warmup_then_linear_decay() -> None:
    from arrietty.training.rift_svc import warmup_decay

    factor = warmup_decay(4, 14)
    assert [factor(s) for s in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert factor(9) == pytest.approx(0.5) and factor(14) == 0.0
    assert warmup_decay(0, 10)(0) == 1.0


def test_full_state_snapshot_is_atomic_and_records_completed_epoch(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from arrietty.training.checkpoint_evaluation import _saved_checkpoint_paths
    from arrietty.training.rift_svc import ADAPTER_CONFIG, ADAPTER_FILE, _save_full_state

    class Value:
        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def contiguous(self):
            return self

    model = SimpleNamespace(state_dict=lambda: {"transformer.weight": Value()})
    config = SimpleNamespace(
        trainer=SimpleNamespace(model_variant="rift-svc-v3-512-8"),
        rift_svc=SimpleNamespace(freeze_adaln_and_tembed=True, f0_extractor="fcpe"),
    )
    destination = tmp_path / "checkpoint-epoch-0002"

    def save(state, path, metadata):
        assert list(state) == ["transformer.weight"]
        assert metadata == {"format": "rift-svc-v3-rf"}
        Path(path).write_bytes(b"full-state")

    _save_full_state(model, destination, config, {"voice": 0}, save, epoch=2, step=6)

    assert (destination / ADAPTER_FILE).read_bytes() == b"full-state"
    settings = json.loads((destination / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    assert settings["spk2idx"] == {"voice": 0}
    assert (settings["epoch"], settings["step"]) == (2, 6)
    assert _saved_checkpoint_paths(tmp_path) == [destination]
    assert not tmp_path.with_name(f".{tmp_path.name}-staging").exists()

    _save_full_state(model, destination, config, {"voice": 0}, save, epoch=2, step=7)
    replaced = json.loads((destination / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    assert replaced["step"] == 7

    prior = tmp_path / "checkpoint-epoch-0004"
    prior.mkdir()
    (prior / "complete").write_text("prior", encoding="utf-8")

    def fail(_state, path, metadata):
        assert metadata == {"format": "rift-svc-v3-rf"}
        Path(path).write_bytes(b"partial")
        raise OSError("writer failed")

    with pytest.raises(OSError, match="writer failed"):
        _save_full_state(model, prior, config, {"voice": 0}, fail, epoch=4, step=12)
    assert (prior / "complete").read_text(encoding="utf-8") == "prior"
    assert not tmp_path.with_name(f".{tmp_path.name}-staging").exists()


def test_crops_redraw_unvoiced_windows_and_keep_short_clips_whole() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.rift_svc_data import collate, sample_crop

    frames = 600
    f0 = torch.zeros(frames)
    f0[500:] = 220.0
    clip = {"speaker": "a", "frames": frames, "mel": torch.arange(frames).float()[:, None].repeat(1, 128),
            "rms": torch.ones(frames), "f0": f0, "cvec": torch.zeros(frames, 768)}
    voiced = 0
    for seed in range(20):
        crop = sample_crop(clip, 256, random.Random(seed))
        assert crop["mel"].shape == (256, 128) and crop["frame_len"] == 256
        voiced += float((crop["f0"] > 0).float().mean()) > 0.1
    assert voiced >= 15  # ten draws make a mostly unvoiced window rare

    short = dict(clip, frames=100, mel=clip["mel"][:100], rms=clip["rms"][:100], f0=clip["f0"][:100], cvec=clip["cvec"][:100], speaker="b")
    batch = collate([sample_crop(clip, 256, random.Random(0)), sample_crop(short, 256, random.Random(0))], {"a": 0, "b": 1}, torch.device("cpu"))
    assert batch["mel"].shape == (2, 256, 128) and batch["frame_len"].tolist() == [256, 100] and batch["spk_id"].tolist() == [0, 1]
    assert float(batch["mel"][1, 100:].abs().sum()) == 0.0


def test_speakers_are_numbered_in_sorted_order_and_resolved_by_name() -> None:
    from arrietty.training.rift_svc import speaker_id
    from arrietty.training.rift_svc_data import speaker_index

    index = speaker_index([(Path("x"), "zoe"), (Path("y"), "adam"), (Path("z"), "zoe")])
    assert index == {"adam": 0, "zoe": 1}
    assert speaker_id(index, "zoe") == 1 and speaker_id({"solo": 0}, "") == 0 and speaker_id({}, "") == 0
    with pytest.raises(ConfigError, match="required"):
        speaker_id(index, "")
    with pytest.raises(ConfigError, match="not one of"):
        speaker_id(index, "eve")


def test_slices_are_joined_with_upstreams_fades() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.rift_svc import assemble

    joined = assemble([(0, np.ones(10)), (8, np.ones(10))], 18, 4)
    assert joined.shape == (18,)
    assert joined[:7].tolist() == [1.0] * 7
    # the first slice fades out linearly over its last 4 samples (6..9); at the second slice's start that tail is faded
    # again, and the second slice fades in over the first half of a Hann window of 8
    hann = np.hanning(8)[:4]
    assert joined[7:12].tolist() == pytest.approx([2 / 3, 1 / 3, hann[1], hann[2], hann[3]])
    assert joined[12:].tolist() == [1.0] * 6
    single = assemble([(0, np.ones(10))], 10, 4)
    assert single.tolist() == [1.0] * 10


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import rift_svc as backend

    assert backend.READINESS["non_commercial"] is True
    assert backend_attribute("rift_svc", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/rift_svc.py", "src/arrietty/configs/rift_svc.py", "src/arrietty/assets/rift_svc.py",
                 "src/arrietty/training/rift_svc.py", "src/arrietty/training/rift_svc_data.py", "src/arrietty/training/rift_svc_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
