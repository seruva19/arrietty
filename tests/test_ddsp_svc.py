"""Tests for the DDSP-SVC backend.

Pinned here: the release-5.0 tree imports with its unusable imports stubbed and without leaking or losing to another
`diffusion` package, the pitch and crop handling restated from upstream, and every downloaded file's digest. None of
it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "DDSPSVC"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.ddsp_svc_assets import CASCADE_PIN, CONTENTVEC, CONTENTVEC_WEIGHTS, RELEASE, VOCODER_PIN

    assert len(RELEASE[1]) == 40 and len(CONTENTVEC[1]) == 40
    for size, sha in (CASCADE_PIN, VOCODER_PIN, CONTENTVEC_WEIGHTS[1:]):
        assert size > 10_000_000 and len(sha) == 64


def test_vendored_files_preserve_upstream_provenance_and_exact_local_patches() -> None:
    upstream = {
        "ddsp/vocoder.py": "52e8628a306c72880ab15177945f425ae5e421cb7dbeb3a996e201c90f5020c4",
        "diffusion/vocoder.py": "f5d7b27f876384a88e4a6dab16fc32fb62c95c05f8aeaa90404b85781332b1fc",
        "diffusion/diffusion.py": "86c5c2fa79a7d07de73a18a7924e311373f52cc5bdadb7937a0b354173a74dcb",
        "nsf_hifigan/models.py": "05e6956a16716b26f9caa1c80e57f52b96cd6cb4aec5faa479e7567731bdd756",
        "nsf_hifigan/utils.py": "1316a7e508473651a982cf3e8b3b8eef9e06b64c268ae26901855b368a863d05",
    }
    local = {
        "ddsp/vocoder.py": "62e3535865ff977e770677f7a148bffcfdf274af0c7d5d80ef2d0fbfe5363a97",
        "diffusion/vocoder.py": "1ca170c698f301ccc9c5fc9d452242daf4f484287e1ab973951fdc08eec116c5",
        "diffusion/diffusion.py": upstream["diffusion/diffusion.py"],
        "nsf_hifigan/models.py": "90185de59652ef91ac2bfa3ca40a1abb2b3671ef3c6e2db1c57367192bdd8c8d",
        "nsf_hifigan/utils.py": "02927ccdb51b5c53c3f0065d728a8548ff20c98830a026469f5241a54e16ad03",
    }
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    for name, sha in upstream.items():
        assert f"| `{name}` | `{sha}` |" in notice, name
    for name, sha in local.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
        if sha != upstream.get(name):
            assert f"| `{name}` | `{sha}` |" in notice, name
    assert not (VENDOR / "encoder" / "rmvpe").exists()
    vocoder = (VENDOR / "ddsp/vocoder.py").read_text(encoding="utf-8")
    assert vocoder.count("weights_only=True") == 3


def _config(**section):
    from arrietty.config_ddsp_svc import DDSPSVCConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="ddsp-svc-5.0"),
                           dataset=SimpleNamespace(manifest_csv=None), ddsp_svc=DDSPSVCConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_ddsp_svc import validate_ddsp_svc_config

    validate_ddsp_svc_config(_config())
    with pytest.raises(ConfigError, match="no licence"):
        validate_ddsp_svc_config(_config(f0_extractor="rmvpe"))
    with pytest.raises(ConfigError, match="k_step"):
        validate_ddsp_svc_config(_config(k_step=101))
    with pytest.raises(ConfigError, match="method"):
        validate_ddsp_svc_config(_config(method="euler"))
    with pytest.raises(ConfigError, match="k_step // speedup >= 2"):
        validate_ddsp_svc_config(_config(k_step=10, speedup=10, method="dpm-solver"))
    with pytest.raises(ConfigError, match="k_step // speedup >= 2"):
        validate_ddsp_svc_config(_config(k_step=19, speedup=10, method="dpm-solver"))
    validate_ddsp_svc_config(_config(k_step=20, speedup=10, method="dpm-solver"))
    validate_ddsp_svc_config(_config(k_step=0, speedup=10, method="dpm-solver"))
    validate_ddsp_svc_config(_config(k_step=10, speedup=1, method="dpm-solver"))

    diffusion = (VENDOR / "diffusion/diffusion.py").read_text(encoding="utf-8")
    assert "steps = t // infer_speedup" in diffusion
    assert 'order=2' in diffusion
    assert 'method="multistep"' in diffusion


def test_the_tree_imports_despite_a_regular_diffusion_package_and_leaks_nothing(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    for name in ("gin", "einops", "local_attention", "torchcrepe", "pyworld", "resampy", "transformers", "sklearn", "librosa"):
        pytest.importorskip(name)
    from arrietty.training import ddsp_svc_runtime as runtime

    # a regular package called `diffusion`, as some environments have, must not win over the vendored directory
    impostor = types.ModuleType("diffusion")
    impostor.__file__ = str(tmp_path / "diffusion" / "__init__.py")
    sys.modules["diffusion"] = impostor
    try:
        runtime._LOADED.clear()
        upstream = runtime.load_vendor(VENDOR)
        assert upstream.Unit2WavFast.__module__ == "diffusion.vocoder"
        assert sys.modules["diffusion"] is impostor
    finally:
        del sys.modules["diffusion"]
    assert "fairseq" not in sys.modules and "parselmouth" not in sys.modules and "ddsp" not in sys.modules

    # the samplers are imported lazily inside inference; they must resolve while the tree is activated
    import importlib

    with runtime.activated(upstream):
        assert importlib.import_module("diffusion.dpm_solver_pytorch").DPM_Solver
        assert importlib.import_module("diffusion.uni_pc").UniPC
    assert "diffusion.dpm_solver_pytorch" not in sys.modules


def test_unvoiced_pitch_is_filled_by_linear_interpolation() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.ddsp_svc_data import interpolate_unvoiced

    f0 = np.array([0.0, 200.0, 0.0, 0.0, 260.0, 0.0])
    assert interpolate_unvoiced(f0).tolist() == [200.0, 200.0, 220.0, 240.0, 260.0, 260.0]
    assert interpolate_unvoiced(np.zeros(3)).tolist() == [0.0, 0.0, 0.0]


def test_an_augmented_crop_scales_pitch_and_reports_the_shift() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_svc_data import sample_crop

    frames = 400
    clip = {"seconds": frames * 512 / 44100, "keyshift": 12.0,
            "mel": torch.zeros(frames, 128), "aug_mel": torch.ones(frames, 128), "units": torch.zeros(frames, 768),
            "f0": torch.full((frames,), 110.0), "volume": torch.zeros(frames), "aug_volume": torch.ones(frames)}
    seen = set()
    rng = random.Random(0)
    for _ in range(40):
        crop = sample_crop(clip, 2.0, rng)
        assert crop is not None and crop["units"].shape[0] == int(2.0 / (512 / 44100))
        augmented = float(crop["aug_shift"]) == 12.0
        seen.add(augmented)
        assert float(crop["f0"][0]) == pytest.approx(220.0 if augmented else 110.0)
        assert float(crop["mel"].mean()) == (1.0 if augmented else 0.0)
    assert seen == {True, False}


def test_segments_are_joined_with_upstreams_linear_crossfade() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.ddsp_svc import _cross_fade

    joined = _cross_fade(np.ones(10), np.zeros(10), 6)
    assert joined.shape == (16,) and joined[:6].tolist() == [1.0] * 6 and joined[-6:].tolist() == [0.0] * 6
    assert joined[6] == 1.0 and joined[9] == 0.0


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import ddsp_svc as backend

    assert backend.READINESS["non_commercial"] is True
    assert backend_attribute("ddsp_svc", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/ddsp_svc.py", "src/arrietty/configs/ddsp_svc.py", "src/arrietty/assets/ddsp_svc.py",
                 "src/arrietty/training/ddsp_svc.py", "src/arrietty/training/ddsp_svc_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
