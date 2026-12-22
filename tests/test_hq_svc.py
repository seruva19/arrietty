"""Tests for HQ-SVC asset pins, source provisioning, state filtering, and data contracts."""

from __future__ import annotations

import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.hq_svc_assets import CODE, DECODER_PIN, ENCODER_PIN, FACODEC_REPO, MODEL_PIN, MODEL_REPO, VOCODER_ARCHIVE_PIN, VOCODER_MEMBERS

    for repo in (CODE, MODEL_REPO, FACODEC_REPO):
        assert len(repo[1]) == 40
    for _, size, sha in (MODEL_PIN, ENCODER_PIN, DECODER_PIN):
        assert size > 10_000_000 and len(sha) == 64
    assert VOCODER_ARCHIVE_PIN[0] > 10_000_000 and len(VOCODER_ARCHIVE_PIN[1]) == 64
    assert set(VOCODER_MEMBERS) == {"nsf_hifigan/model", "nsf_hifigan/config.json", "nsf_hifigan/NOTICE.txt"}
    assert all(len(sha) == 64 for _, sha in VOCODER_MEMBERS.values())


def test_source_is_user_provisioned_at_the_pinned_commit() -> None:
    from arrietty.vendor_assets import VENDOR_SOURCES, bundled_vendor_source

    source = VENDOR_SOURCES["hq_svc"]
    assert source.repository == "https://github.com/ShawnPi233/HQ-SVC.git"
    assert source.revision == "853a18883f6d380d5e9f9b4bf244d602b6d9d320"
    assert bundled_vendor_source("hq_svc") is None


def _config(variant="hq-svc-250k", **section):
    from arrietty.config_hq_svc import HQSVCConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), hq_svc=HQSVCConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_hq_svc import validate_hq_svc_config

    validate_hq_svc_config(_config())
    with pytest.raises(ConfigError, match="no licence"):
        validate_hq_svc_config(_config(f0_extractor="rmvpe"))
    with pytest.raises(ConfigError, match="method"):
        validate_hq_svc_config(_config(method="unipc"))
    with pytest.raises(ConfigError, match="k_step"):
        validate_hq_svc_config(_config(k_step=101))
    with pytest.raises(ConfigError, match="speedup"):
        validate_hq_svc_config(_config(k_step=20, speedup=50))
    with pytest.raises(ConfigError, match="variant"):
        validate_hq_svc_config(_config(variant="hq-svc"))


def test_activation_is_scoped_and_restores_existing_modules() -> None:
    from arrietty.training import hq_svc_runtime as runtime

    previous = types.ModuleType("hqsvc")
    supplied = types.ModuleType("hqsvc")
    solver = types.ModuleType("hqsvc.models.dpm_solver_pytorch")
    sys.modules["hqsvc"] = previous
    upstream = SimpleNamespace(modules={"hqsvc": supplied, "hqsvc.models.dpm_solver_pytorch": solver})
    try:
        with runtime.activated(upstream):
            assert sys.modules["hqsvc"] is supplied
            assert sys.modules["hqsvc.models.dpm_solver_pytorch"] is solver
        assert sys.modules["hqsvc"] is previous
        assert "hqsvc.models.dpm_solver_pytorch" not in sys.modules
    finally:
        sys.modules.pop("hqsvc", None)


def test_only_the_two_dead_modules_are_dropped_from_the_release() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training import hq_svc_runtime as runtime

    model = torch.nn.Linear(3, 2)
    state = dict(model.state_dict())
    state["ddsp_model.unit2ctrl.ca.key_layer.weight"] = torch.zeros(1)
    state["ddsp_model.unit2ctrl.fusion.cbn.bn.running_mean"] = torch.zeros(1)
    used, dropped = runtime.split_state(state)
    assert dropped == ["ddsp_model.unit2ctrl.ca.key_layer.weight", "ddsp_model.unit2ctrl.fusion.cbn.bn.running_mean"]
    result = model.load_state_dict(used, strict=True)
    assert not result.missing_keys and not result.unexpected_keys


def test_speaker_loss_receives_flat_embeddings() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.hq_svc import model_losses

    seen = {}
    class Model:
        ddsp_model = SimpleNamespace(unit2ctrl=SimpleNamespace(timbre_extractor=lambda value: value[:, None]))
        def __call__(self, *args, **kwargs):
            return torch.tensor(1.0), torch.tensor(2.0), None, None, None, None
    def infonce(value, ids, temperature):
        seen.update(shape=tuple(value.shape), ids=ids, temperature=temperature)
        return value.sum() * 0
    runtime = SimpleNamespace(upstream=SimpleNamespace(modules={}, infonce_loss=infonce), vocoder=None)
    batch = {"content": torch.zeros(2, 1), "f0": torch.zeros(2, 1), "volume": torch.zeros(2, 1),
             "spk": torch.zeros(2, 256), "spk_id": torch.tensor([0, 1]), "mel": torch.zeros(2, 1, 1)}
    losses = model_losses(runtime, Model(), batch, speaker_loss=True, f0_loss=False)
    assert seen == {"shape": (2, 256), "ids": batch["spk_id"], "temperature": 0.1}
    assert set(losses) == {"ddsp", "diff", "speaker"}


def test_pitch_is_placed_on_the_hop_grid_as_upstream_places_rmvpe() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.hq_svc_runtime import PitchExtractor

    extractor = PitchExtractor("harvest", "cpu")
    track = np.zeros(100, dtype=np.float32)
    track[20:80] = 220.0
    extractor.track = lambda audio: track.copy()
    audio = np.zeros(44_100, dtype=np.float32)  # one second: 87 hop frames
    f0 = extractor.extract(audio)
    assert len(f0) == 44_100 // 512 + 1
    times = np.arange(len(f0)) * 512 / 44_100
    assert (f0[(times > 0.21) & (times < 0.79)] == pytest.approx(220.0))
    assert (f0[times < 0.18] == 0).all() and (f0[(times > 0.81) & (times < 0.99)] == 0).all()
    filled = extractor.extract(audio, uv_interp=True)
    assert (filled >= 60.0).all()
    with pytest.raises(ConfigError, match="pitch extractor"):
        PitchExtractor("rmvpe", "cpu")


def test_crops_batches_and_the_per_example_f0_target() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.hq_svc import log_f0_stats
    from arrietty.training.hq_svc_data import collate, crop_frames, sample_crop

    frames = crop_frames(2.0)
    assert frames == 172
    clip = {"name": "a", "speaker": "b", "frames": 400, "spk": torch.ones(256), "content": torch.arange(400).float()[:, None].repeat(1, 256),
            "f0": torch.full((400,), 220.0), "volume": torch.ones(400), "mel": torch.zeros(400, 128)}
    crop = sample_crop(clip, frames, random.Random(3))
    assert crop["content"].shape == (172, 256) and crop["mel"].shape == (172, 128)
    assert float(crop["content"][1, 0] - crop["content"][0, 0]) == 1.0
    with pytest.raises(ConfigError, match="fewer than"):
        sample_crop(dict(clip, frames=100), frames, random.Random(0))
    batch = collate([crop, crop], {"a": 1, "b": 0}, torch.device("cpu"))
    assert batch["spk"].shape == (2, 256) and batch["spk_id"].tolist() == [0, 0]
    f0 = torch.stack([torch.full((10,), 700.0), torch.full((10,), 0.0)])
    mean, var = log_f0_stats(f0)
    assert mean.shape == (2, 1) and float(mean[0]) == pytest.approx(float(torch.log(torch.tensor(2.0)))) and float(var.abs().max()) < 1e-6


def test_reference_files_speakers_and_voice_table(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from arrietty.training.hq_svc import target_voice, voice_table
    from arrietty.training.hq_svc_data import reference_files, speaker_index

    for name in ("b.wav", "a.flac", "notes.txt", "c.wav"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in reference_files(tmp_path, 2)] == ["a.flac", "b.wav"]
    assert speaker_index([(Path("x"), "zoe"), (Path("y"), "adam")]) == {"adam": 0, "zoe": 1}

    clips = [{"speaker": "v", "spk": torch.zeros(256), "f0_origin": np.array([0.0, 200.0])},
             {"speaker": "v", "spk": torch.ones(256) * 2, "f0_origin": np.array([400.0, 0.0])}]
    table = voice_table(clips)
    assert float(table["v"]["spk"][0]) == 1.0 and table["v"]["mean_f0"] == 300.0

    section = SimpleNamespace(reference_path=None, speaker="")
    spk, f0, origin = target_voice(None, section, table)
    assert f0 == 300.0 and origin == "adapter voice v"
    with pytest.raises(ConfigError, match="not one of"):
        target_voice(None, SimpleNamespace(reference_path=None, speaker="w"), table)
    with pytest.raises(ConfigError, match="required"):
        target_voice(None, section, dict(table, w=table["v"]))
    assert target_voice(None, section, {})[0] is None


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import hq_svc as backend

    assert backend.READINESS["non_commercial"] is True
    assert backend_attribute("hq_svc", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/hq_svc.py", "src/arrietty/configs/hq_svc.py", "src/arrietty/assets/hq_svc.py",
                 "src/arrietty/training/hq_svc.py", "src/arrietty/training/hq_svc_data.py", "src/arrietty/training/hq_svc_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
