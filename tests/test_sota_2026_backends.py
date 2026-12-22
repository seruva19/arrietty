from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from arrietty import backend_licenses, backend_manifest
from arrietty.model_backends.registry import all_backend_ids
from arrietty.training import native_runner

NEW_2026_BACKEND_IDS = ("audio_omni", "open_qwen_music", "musicgen_stem", "stage")


def test_new_2026_backends_registered_and_licensed():
    ids = set(all_backend_ids())
    assert len(ids) == 172
    for bid in NEW_2026_BACKEND_IDS:
        assert bid in ids
        assert bid in backend_manifest.BACKEND_MANIFESTS
        assert bid in native_runner.DISPATCH
        lic = backend_licenses.BACKEND_LICENSES[bid]
        assert lic.non_commercial is True
        manifest = backend_manifest.BACKEND_MANIFESTS[bid]
        assert manifest.readiness.support == "limited"
        assert manifest.weights["supply_mode"] == "manual_download"


def test_new_2026_env_constraints_exist():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    from arrietty.backend_extras import extra_for_backend
    from arrietty.backend_install_policy import (
        backend_install_policy,
        resolve_profile_path,
    )

    repo_root = Path(__file__).resolve().parent.parent
    env_dir = repo_root / "environments"
    pyproject_extras = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    for bid in NEW_2026_BACKEND_IDS:
        path = env_dir / f"{bid}-uv.toml"
        assert path.is_file(), f"missing {path}"
        env_cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        constraints = env_cfg["constraint-dependencies"]
        assert constraints, f"empty constraint-dependencies in {path}"
        assert extra_for_backend(bid) == bid
        policy = backend_install_policy(bid)
        expected_profile = f"{bid.replace('_', '-')}-uv"
        assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
            bid, "uv", expected_profile, "profile",
        )
        assert resolve_profile_path(policy) == path.resolve()
        declared_extra = set(pyproject_extras[bid])
        assert "arrietty[foley_svc]" in declared_extra
        assert set(constraints) <= declared_extra, (
            f"{bid} extra is missing packages declared in {path.name}: {set(constraints) - declared_extra}"
        )
    from arrietty.training.optimization_capabilities import (
        optimization_capabilities,
        optimization_exclusion_reason,
    )

    oqm_opt = optimization_capabilities("open_qwen_music")
    assert backend_manifest.BACKEND_MANIFESTS["open_qwen_music"].optimization_capabilities is not None
    assert optimization_exclusion_reason("open_qwen_music") is None
    assert oqm_opt.frozen_int8 and oqm_opt.frozen_nf4 and oqm_opt.frozen_fp8_scaled
    assert "generate" in oqm_opt.frozen_quantization_modes
    assert "generate" in oqm_opt.phase_cpu_offload_modes
    assert not oqm_opt.transformer_block_swap_modes


def test_run_audio_omni_t2m_and_edit_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "Audio-Omni"
    pkg = repo / "audio_omni"
    pkg.mkdir(parents=True)
    ckpt_dir = tmp_path / "ao_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "Audio-Omni.json").write_text(json.dumps({"sample_rate": 16000}), encoding="utf-8")
    (ckpt_dir / "model.ckpt").write_bytes(b"stub")
    (ckpt_dir / "synchformer_state_dict.pth").write_bytes(b"stub")

    calls: list[tuple[str, dict]] = []

    class FakeAudioOmni:
        def __init__(self, config_path: str, ckpt_path: str, device: str = "cuda"):
            calls.append(("init", {"config_path": config_path, "ckpt_path": ckpt_path, "device": device}))
            self.sample_rate = 16000
            self.model = torch.nn.Linear(2, 2)

        def generate(self, task: str, prompt: str = "", **kw):
            calls.append(("generate", {"task": task, "prompt": prompt, **kw}))
            return torch.full((2, 800), 1600, dtype=torch.int16)

        def edit(self, task: str, source_audio: str, **kw):
            calls.append(("edit", {"task": task, "source_audio": source_audio, **kw}))
            return torch.full((2, 800), 3200, dtype=torch.int16)

    fake_ao = types.ModuleType("audio_omni")
    fake_api = types.ModuleType("audio_omni.api")
    fake_api.AudioOmni = FakeAudioOmni  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_omni", fake_ao)
    monkeypatch.setitem(sys.modules, "audio_omni.api", fake_api)

    out_t2m = tmp_path / "t2m.wav"
    args_t2m = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--prompt", "Warm jazz trio",
        "--device", "cpu", "--seed", "7", "--output", str(out_t2m),
    ])
    native_runner.run_audio_omni(args_t2m)
    assert out_t2m.is_file()
    data, sr = sf.read(out_t2m)
    assert sr == 16000 and data.shape == (800, 2)
    assert calls[1][0] == "generate" and calls[1][1]["task"] == "T2M"

    src_wav = tmp_path / "src.wav"
    sf.write(src_wav, np.zeros((400, 1), dtype=np.float32), 16000)
    out_edit = tmp_path / "edit.wav"
    args_edit = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--input", str(src_wav),
        "--prompt", "Remove applause", "--device", "cpu", "--output", str(out_edit),
    ])
    native_runner.run_audio_omni(args_edit)
    assert out_edit.is_file()
    assert calls[-1][0] == "edit" and calls[-1][1]["task"] == "Remove"
    assert calls[-1][1]["desc"] == "applause"


def test_run_open_qwen_music_subprocess_and_opt_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "Open-Qwen-Music"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "infer.py").write_text("# stub\n", encoding="utf-8")
    (repo / "configs" / "inference").mkdir(parents=True)
    (repo / "configs" / "inference" / "pipeline.yaml").write_text("seed: 0\n", encoding="utf-8")
    ckpt_dir = tmp_path / "oqm_ckpt"
    (ckpt_dir / "Qwen3-Embedding-0.6B").mkdir(parents=True)

    captured: dict[str, object] = {}

    def fake_run_subprocess(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["launcher_code"] = Path(cmd[1]).read_text(encoding="utf-8")
        prompts_path = Path(cmd[cmd.index("--prompts") + 1])
        row = json.loads(prompts_path.read_text(encoding="utf-8").strip())
        captured["row"] = row
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        sf.write(out_dir / "sample.wav", np.zeros((320, 2), dtype=np.float32), 48000)

    monkeypatch.setattr(native_runner, "_run_subprocess", fake_run_subprocess)
    out_wav = tmp_path / "oqm.wav"
    args = native_runner.build_parser().parse_args([
        "--backend", "open_qwen_music", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--prompt", "Bright synthwave",
        "--lyrics", "Neon lights tonight", "--device", "cpu", "--seed", "11",
        "--output", str(out_wav),
    ])
    native_runner.run_open_qwen_music(args)
    assert out_wav.is_file()
    assert sf.info(out_wav).samplerate == 48000
    assert captured["row"]["is_instrumental"] is False  # type: ignore[index]
    assert "--text-encoder" in captured["cmd"]  # type: ignore[operator]
    assert str(repo / "scripts" / "infer.py") in captured["cmd"]  # type: ignore[operator]
    assert "_install_nyquist_trim" in str(captured["launcher_code"])

    # Execute the emitted Nyquist-bin launcher against a stubbed Open-Qwen-Music module
    # to prove 481 -> 480 trimming works end-to-end without dropping STFTOutput metadata.
    import subprocess as sp
    import sys as _sys

    stub_pkg = tmp_path / "stub_pkg"
    inf_dir = stub_pkg / "open_qwen_music" / "render"
    inf_dir.mkdir(parents=True)
    (stub_pkg / "open_qwen_music" / "__init__.py").write_text("", encoding="utf-8")
    (inf_dir / "__init__.py").write_text("", encoding="utf-8")
    (inf_dir / "inference.py").write_text(
        "import dataclasses, torch\n"
        "@dataclasses.dataclass\n"
        "class STFTOutput:\n"
        "    spectrum: torch.Tensor\n"
        "    audio_lengths: object\n"
        "    spectrum_lengths: object\n"
        "    spectrum_mask: object\n"
        "    waveform_dtype: object\n"
        "class FakeRenderer:\n"
        "    def __init__(self):\n"
        "        self.refiner = lambda x: torch.ones((1, 2, 481, 10))\n"
        "    def _refine(self, spectrum, use_refiner=True):\n"
        "        return spectrum\n",
        encoding="utf-8",
    )
    stub_target = tmp_path / "stub_infer.py"
    stub_target.write_text(
        "import torch\n"
        "from open_qwen_music.render import inference as inf\n"
        "r = inf.FakeRenderer()\n"
        "base = inf.STFTOutput(torch.zeros((1, 2, 480, 10)), [160], [10], None, torch.float32)\n"
        "res = r._refine(base, use_refiner=True)\n"
        "assert isinstance(res, inf.STFTOutput)\n"
        "assert tuple(res.spectrum.shape) == (1, 2, 480, 10)\n"
        "assert res.audio_lengths == [160]\n"
        "assert r._refine(base, use_refiner=False) is base\n"
        "r.refiner = None\n"
        "assert r._refine(base, use_refiner=True) is base\n"
        "r.refiner = lambda x: torch.ones((1, 2, 257, 10))\n"
        "other = inf.STFTOutput(torch.zeros((1, 2, 256, 10)), [80], [10], None, torch.float32)\n"
        "other_res = r._refine(other, use_refiner=True)\n"
        "assert tuple(other_res.spectrum.shape) == (1, 2, 257, 10)\n",
        encoding="utf-8",
    )
    launcher = tmp_path / "oqm_launch_test.py"
    launcher.write_text(str(captured["launcher_code"]), encoding="utf-8")
    import os as _os
    env = {**_os.environ, "PYTHONPATH": str(stub_pkg)}
    proc = sp.run([_sys.executable, str(launcher), str(stub_target)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    bad_args = native_runner.build_parser().parse_args([
        "--backend", "open_qwen_music", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--output", str(tmp_path / "bad.wav"),
        "--block-swap-count", "2",
    ])
    with pytest.raises(ValueError, match="block swapping"):
        native_runner.run_open_qwen_music(bad_args)


def test_run_musicgen_stem_local_stems_and_mix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "audiocraft"
    repo.mkdir()
    ckpt_dir = tmp_path / "mg_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "state_dict.bin").write_bytes(b"lm")
    for stem in ("bass", "drums", "other"):
        (ckpt_dir / f"compression_state_dict_{stem}.bin").write_bytes(b"c")

    created: dict[str, object] = {}

    class FakeMultiStemCompressionModel:
        def __init__(self, sources, models):
            self.sources = sources
            self.models = models

    class FakeMusicGenStem:
        def __init__(self, name, compression_model, lm):
            created["name"] = name
            self.sample_rate = 32000
            self.lm = lm
            self.compression_model = compression_model

        def set_generation_params(self, **kw):
            created["params"] = kw

        def generate(self, descriptions, progress=False):
            return {
                "bass": torch.full((1, 1, 640), 0.2),
                "drums": torch.full((1, 1, 640), 0.3),
                "other": torch.full((1, 1, 640), 0.7),
            }

    ac_mod = types.ModuleType("audiocraft")
    ac_models = types.ModuleType("audiocraft.models")
    ac_encodec = types.ModuleType("audiocraft.models.encodec")
    ac_loaders = types.ModuleType("audiocraft.models.loaders")
    ac_mgstem = types.ModuleType("audiocraft.models.musicgenstem")
    ac_encodec.MultiStemCompressionModel = FakeMultiStemCompressionModel  # type: ignore[attr-defined]
    ac_loaders.load_lm_model = lambda *_a, **_kw: torch.nn.Linear(2, 2)  # type: ignore[attr-defined]
    ac_loaders.load_compression_model = lambda **_kw: object()  # type: ignore[attr-defined]
    ac_mgstem.MusicGenStem = FakeMusicGenStem  # type: ignore[attr-defined]
    for name, mod in (
        ("audiocraft", ac_mod),
        ("audiocraft.models", ac_models),
        ("audiocraft.models.encodec", ac_encodec),
        ("audiocraft.models.loaders", ac_loaders),
        ("audiocraft.models.musicgenstem", ac_mgstem),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    out_wav = tmp_path / "stem.wav"
    args = native_runner.build_parser().parse_args([
        "--backend", "musicgen_stem", "--variant", "musicgen_stem_7cb",
        "--checkpoint", str(ckpt_dir), "--upstream-source", str(repo),
        "--prompt", "Funk groove", "--device", "cpu", "--output", str(out_wav),
    ])
    native_runner.run_musicgen_stem(args)
    assert created["name"] == "facebook/musicgen-stem-7cb"
    assert out_wav.is_file()
    for stem in ("bass", "drums", "other"):
        assert (tmp_path / f"stem_{stem}.wav").is_file()
    mix, sr = sf.read(out_wav)
    assert sr == 32000 and mix.shape == (640,)
    assert float(np.max(np.abs(mix))) == pytest.approx(1.0, abs=1e-4)

    partial_dir = tmp_path / "mg_partial"
    partial_dir.mkdir()
    (partial_dir / "state_dict.bin").write_bytes(b"lm")
    partial_args = native_runner.build_parser().parse_args([
        "--backend", "musicgen_stem", "--variant", "musicgen_stem_6cb",
        "--checkpoint", str(partial_dir), "--upstream-source", str(repo),
        "--prompt", "Funk groove", "--device", "cpu", "--output", str(tmp_path / "p.wav"),
    ])
    with pytest.raises(FileNotFoundError, match="compression_state_dict_bass.bin"):
        native_runner.run_musicgen_stem(partial_args)


def test_xformers_sdpa_shim_keeps_valid_module_spec(monkeypatch: pytest.MonkeyPatch):
    import importlib.util

    monkeypatch.delitem(sys.modules, "xformers", raising=False)
    monkeypatch.delitem(sys.modules, "xformers.ops", raising=False)
    orig_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package=None):
        if name == "xformers":
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    native_runner._install_xformers_sdpa_shim()
    assert sys.modules["xformers"].__spec__ is not None
    assert sys.modules["xformers.ops"].__spec__ is not None
    monkeypatch.setattr(importlib.util, "find_spec", orig_find_spec)
    spec = importlib.util.find_spec("xformers")
    assert spec is not None and spec.name == "xformers"


def test_run_stage_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "stage"
    (repo / "src").mkdir(parents=True)
    ckpt_dir = tmp_path / "stage_ckpt"
    ckpt_dir.mkdir()
    ckpt_file = ckpt_dir / "stage-drums.safetensors"
    ckpt_file.write_bytes(b"sft")
    src_wav = tmp_path / "ctx.wav"
    sf.write(src_wav, np.zeros((320, 1), dtype=np.float32), 32000)

    seen: dict[str, object] = {}

    class FakeStageModel:
        device = torch.device("cpu")
        lm = torch.nn.Linear(2, 2)

        def generate(self, **kw):
            seen["generate_kw"] = kw
            return torch.zeros((1, 1, 640))

    stage_pkg = types.ModuleType("stage")
    stage_loader = types.ModuleType("stage.loader")
    stage_utils = types.ModuleType("stage.utils")
    stage_audio = types.ModuleType("stage.utils.audio")
    stage_loader.load_model = lambda path, device=None: (seen.__setitem__("ckpt", Path(path)), FakeStageModel())[1]  # type: ignore[attr-defined]
    stage_audio.load_audio = lambda _p, sample_rate=32000, stereo=False: torch.zeros((1, 1, 320))  # type: ignore[attr-defined]
    stage_audio.save_audio = lambda audio, path, sample_rate=32000: sf.write(str(path), audio.squeeze().numpy(), sample_rate)  # type: ignore[attr-defined]
    for name, mod in (
        ("stage", stage_pkg),
        ("stage.loader", stage_loader),
        ("stage.utils", stage_utils),
        ("stage.utils.audio", stage_audio),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    out_wav = tmp_path / "stage_out.wav"
    args = native_runner.build_parser().parse_args([
        "--backend", "stage", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--input", str(src_wav),
        "--prompt", "Tight snare groove", "--device", "cpu", "--output", str(out_wav),
    ])
    monkeypatch.setenv("MPLBACKEND", "QtAgg")
    native_runner.run_stage(args)
    import os as _os
    assert _os.environ["MPLBACKEND"] == "Agg"
    assert seen["ckpt"] == ckpt_file
    assert out_wav.is_file()
    assert seen["generate_kw"]["context"] is not None  # type: ignore[index]
    assert seen["generate_kw"]["description"] == ["Tight snare groove"]  # type: ignore[index]


def _make_fake_audio_omni_module_tree():
    """Minimal nn.Module hierarchy mirroring Audio-Omni (DiT + pretransform + conditioners)."""

    class _RecordingModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Non-bf16-representable sentinel detects lossy bf16 -> fp32 round-trips.
            self.weight = torch.nn.Parameter(torch.full((2, 2), 1.0001234, dtype=torch.float32))
            self.to_calls: list[tuple[str | None, torch.dtype | None]] = []

        def to(self, *args, **kwargs):  # type: ignore[override]
            dev = kwargs.get("device")
            dt = kwargs.get("dtype")
            if args and isinstance(args[0], (torch.device, str)):
                dev = args[0]
            elif args and isinstance(args[0], torch.dtype):
                dt = args[0]
            self.to_calls.append((str(dev) if dev is not None else None, dt))
            if dt is not None:
                self.weight.data = self.weight.data.to(dtype=dt)
            return self

    class _FakeConditionerWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conditioners = torch.nn.ModuleDict(
                {
                    "omni_prompt": _RecordingModule(),
                    "sync_feature": _RecordingModule(),
                    "audio_input_prompt": _RecordingModule(),
                }
            )

        def to(self, *args, **kwargs):  # type: ignore[override]
            for mod in self.conditioners.values():
                mod.to(*args, **kwargs)
            return self

    class _FakeInner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _RecordingModule()
            self.pretransform = _RecordingModule()
            self.conditioner = _FakeConditionerWrapper()

        def to(self, *args, **kwargs):  # type: ignore[override]
            self.model.to(*args, **kwargs)
            self.pretransform.to(*args, **kwargs)
            self.conditioner.to(*args, **kwargs)
            return self

    return _FakeInner()


def test_audio_omni_dtype_resolution_rules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ARRIETTY_AUDIO_OMNI_DTYPE", raising=False)
    assert native_runner._resolve_audio_omni_dtype(torch, "cpu", "auto") is None

    # 24 GB Ada/Ampere (L4) -> bf16
    monkeypatch.setattr(
        native_runner,
        "_cuda_device_vram_and_capability",
        lambda _t, _d: (24 * 1024**3, (8, 9)),
    )
    assert native_runner._resolve_audio_omni_dtype(torch, "cuda", "auto") == torch.bfloat16
    assert native_runner._resolve_audio_omni_dtype(torch, "cuda", "fp32") is None

    # 16 GB Turing (T4 sm_75) -> fp16 (never software-emulated bf16)
    monkeypatch.setattr(
        native_runner,
        "_cuda_device_vram_and_capability",
        lambda _t, _d: (16 * 1024**3, (7, 5)),
    )
    assert native_runner._resolve_audio_omni_dtype(torch, "cuda", "auto") == torch.float16
    assert native_runner._resolve_audio_omni_dtype(torch, "cuda", "bf16") == torch.float16

    # 40 GB A100 / 96 GB G4 -> preserve native fp32 unless overridden
    monkeypatch.setattr(
        native_runner,
        "_cuda_device_vram_and_capability",
        lambda _t, _d: (40 * 1024**3, (8, 0)),
    )
    assert native_runner._resolve_audio_omni_dtype(torch, "cuda", "auto") is None
    assert native_runner._resolve_audio_omni_dtype(torch, "cuda", "bf16") == torch.bfloat16
    monkeypatch.setenv("ARRIETTY_AUDIO_OMNI_DTYPE", "fp16")
    assert native_runner._resolve_audio_omni_dtype(torch, "cuda", "auto") == torch.float16


def test_run_audio_omni_auto_bf16_and_oom_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "Audio-Omni"
    (repo / "audio_omni" / "data").mkdir(parents=True)
    (repo / "audio_omni" / "data" / "vocab.txt").write_text("a\nb\n", encoding="utf-8")
    ckpt_dir = tmp_path / "ao_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "Audio-Omni.json").write_text(json.dumps({"sample_rate": 16000}), encoding="utf-8")
    (ckpt_dir / "model.ckpt").write_bytes(b"stub")

    events: list[dict[str, object]] = []
    created_models: list[object] = []
    oom_first_cuda = {"flag": False}

    class FakeAudioOmni:
        def __init__(self, config_path: str, ckpt_path: str, device: str = "cuda"):
            events.append({"init_device": device, "cwd": Path.cwd()})
            if oom_first_cuda["flag"] and str(device).startswith("cuda"):
                oom_first_cuda["flag"] = False
                raise RuntimeError("CUDA out of memory. Tried to allocate 22.00 GiB")
            self.device = torch.device(device)
            self.sample_rate = 16000
            self.model = _make_fake_audio_omni_module_tree()
            created_models.append(self)

        def generate(self, task: str, prompt: str = "", **kw):
            events.append({"generate_device": str(self.device), "task": task})
            return torch.full((2, 400), 1000, dtype=torch.int16)

    fake_ao = types.ModuleType("audio_omni")
    fake_api = types.ModuleType("audio_omni.api")
    fake_api.AudioOmni = FakeAudioOmni  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_omni", fake_ao)
    monkeypatch.setitem(sys.modules, "audio_omni.api", fake_api)
    monkeypatch.delenv("ARRIETTY_AUDIO_OMNI_DTYPE", raising=False)
    # Prevent torch.amp.autocast("cuda") from requiring real CUDA hardware in CPU test runs.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Case 1: 24 GB L4 -> CPU-staged init, DiT + omni_prompt in bf16, pretransform + aux conditioners in fp32.
    monkeypatch.setattr(
        native_runner,
        "_cuda_device_vram_and_capability",
        lambda _t, _d: (24 * 1024**3, (8, 9)),
    )
    out_l4 = tmp_path / "l4_bf16.wav"
    args_l4 = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--prompt", "Warm jazz trio",
        "--device", "cuda", "--seed", "7", "--output", str(out_l4),
    ])
    native_runner.run_audio_omni(args_l4)
    assert out_l4.is_file()
    assert events[0]["init_device"] == "cpu"
    assert events[0]["cwd"] == repo.resolve()
    assert events[1]["generate_device"] == "cuda"
    m_l4 = created_models[-1]
    assert m_l4.model.model.weight.dtype == torch.bfloat16  # type: ignore[attr-defined]
    assert m_l4.model.conditioner.conditioners["omni_prompt"].weight.dtype == torch.bfloat16  # type: ignore[attr-defined]
    assert m_l4.model.pretransform.weight.dtype == torch.float32  # type: ignore[attr-defined]
    assert m_l4.model.conditioner.conditioners["sync_feature"].weight.dtype == torch.float32  # type: ignore[attr-defined]
    assert m_l4.model.conditioner.conditioners["audio_input_prompt"].weight.dtype == torch.float32  # type: ignore[attr-defined]
    # Verify fp32-sensitive modules were NEVER rounded through bf16 (exact float32 sentinel preserved).
    expected_fp32 = torch.full((2, 2), 1.0001234, dtype=torch.float32)
    assert torch.equal(m_l4.model.pretransform.weight.data, expected_fp32)  # type: ignore[attr-defined]
    assert torch.equal(m_l4.model.conditioner.conditioners["sync_feature"].weight.data, expected_fp32)  # type: ignore[attr-defined]
    assert torch.equal(m_l4.model.conditioner.conditioners["audio_input_prompt"].weight.data, expected_fp32)  # type: ignore[attr-defined]
    assert all(dt is None for _, dt in m_l4.model.pretransform.to_calls)  # type: ignore[attr-defined]
    assert all(dt is None for _, dt in m_l4.model.conditioner.conditioners["sync_feature"].to_calls)  # type: ignore[attr-defined]

    # Case 2: 40 GB A100 -> direct native fp32 init preserved.
    events.clear()
    monkeypatch.setattr(
        native_runner,
        "_cuda_device_vram_and_capability",
        lambda _t, _d: (40 * 1024**3, (8, 0)),
    )
    out_a100 = tmp_path / "a100_fp32.wav"
    args_a100 = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--prompt", "Warm jazz trio",
        "--device", "cuda", "--seed", "7", "--output", str(out_a100),
    ])
    native_runner.run_audio_omni(args_a100)
    assert out_a100.is_file()
    assert events[0]["init_device"] == "cuda"
    m_a100 = created_models[-1]
    assert m_a100.model.model.weight.dtype == torch.float32  # type: ignore[attr-defined]

    # Case 3: 40 GB A100 hits CUDA OOM on native load -> failed allocation is released BEFORE retry.
    import weakref

    events.clear()
    oom_first_cuda["flag"] = True
    failed_sentinel_ref: dict[str, object] = {}

    class _SentinelAlloc:
        pass

    orig_init = FakeAudioOmni.__init__

    def _init_with_sentinel(self, config_path: str, ckpt_path: str, device: str = "cuda"):
        if oom_first_cuda["flag"] and str(device).startswith("cuda"):
            sentinel = _SentinelAlloc()
            failed_sentinel_ref["ref"] = weakref.ref(sentinel)
            self._partial_alloc = sentinel
            oom_first_cuda["flag"] = False
            events.append({"init_device": device, "cwd": Path.cwd()})
            raise RuntimeError("CUDA out of memory. Tried to allocate 22.00 GiB")
        if "ref" in failed_sentinel_ref:
            # Must already be GC'd before CPU-staged retry starts.
            failed_sentinel_ref["alive_at_retry"] = failed_sentinel_ref["ref"]() is not None  # type: ignore[operator]
        return orig_init(self, config_path, ckpt_path, device=device)

    monkeypatch.setattr(FakeAudioOmni, "__init__", _init_with_sentinel)
    out_oom = tmp_path / "oom_fallback.wav"
    args_oom = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo), "--prompt", "Warm jazz trio",
        "--device", "cuda", "--seed", "7", "--output", str(out_oom),
    ])
    native_runner.run_audio_omni(args_oom)
    assert out_oom.is_file()
    assert [e["init_device"] for e in events if "init_device" in e] == ["cuda", "cpu"]
    assert failed_sentinel_ref.get("alive_at_retry") is False
    m_oom = created_models[-1]
    assert m_oom.model.model.weight.dtype == torch.bfloat16  # type: ignore[attr-defined]
    assert m_oom.model.pretransform.weight.dtype == torch.float32  # type: ignore[attr-defined]
    assert torch.equal(m_oom.model.pretransform.weight.data, expected_fp32)  # type: ignore[attr-defined]
    assert str(m_oom.device) == "cuda"  # type: ignore[attr-defined]


def test_cuda_device_vram_respects_current_device():
    """Unindexed 'cuda' must probe torch.cuda.current_device() on multi-GPU hosts."""
    probed_indices: list[int] = []

    class _FakeProps:
        total_memory = 24 * 1024**3
        major = 8
        minor = 9

    fake_cuda = types.SimpleNamespace(
        current_device=lambda: 2,
        get_device_properties=lambda idx: (probed_indices.append(idx), _FakeProps())[1],
    )
    fake_torch = types.SimpleNamespace(device=torch.device, cuda=fake_cuda)
    vram, cap = native_runner._cuda_device_vram_and_capability(fake_torch, "cuda")
    assert probed_indices == [2]
    assert vram == 24 * 1024**3 and cap == (8, 9)


def test_p1_and_p2_runner_guards_and_bf16_soundfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # P2.1: bfloat16 tensor converts cleanly to float32 soundfile array.
    bf16_arr = native_runner._to_soundfile_array(torch.full((2, 16), 0.25, dtype=torch.bfloat16))
    assert bf16_arr.dtype == np.float32 and bf16_arr.shape == (16, 2)

    # P1.3: Audio-Omni rejects missing or unsupported --input before touching weights/upstream.
    missing_in = tmp_path / "does_not_exist.wav"
    args_ao_missing = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(tmp_path / "no_ckpt"),
        "--input", str(missing_in), "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(FileNotFoundError, match="Audio-Omni input file not found"):
        native_runner.run_audio_omni(args_ao_missing)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    args_ao_bad = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(tmp_path / "no_ckpt"),
        "--input", str(bad_ext), "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(ValueError, match="Unsupported Audio-Omni input format"):
        native_runner.run_audio_omni(args_ao_bad)

    # P1.3: STAGE rejects missing, unsupported-format, and corrupt audio inputs before loading weights.
    args_stage_missing = native_runner.build_parser().parse_args([
        "--backend", "stage", "--checkpoint", str(tmp_path / "no_ckpt"),
        "--input", str(missing_in), "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(FileNotFoundError, match="STAGE conditioning input file not found"):
        native_runner.run_stage(args_stage_missing)

    args_stage_bad_ext = native_runner.build_parser().parse_args([
        "--backend", "stage", "--checkpoint", str(tmp_path / "no_ckpt"),
        "--input", str(bad_ext), "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(ValueError, match="Unsupported STAGE conditioning audio format"):
        native_runner.run_stage(args_stage_bad_ext)

    stage_repo = tmp_path / "stage_guard_repo"
    (stage_repo / "src").mkdir(parents=True)
    stage_ckpt = tmp_path / "stage_guard.safetensors"
    stage_ckpt.write_bytes(b"sft")
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"not a real wav")
    stage_load_model_called: list[str] = []
    stage_pkg = types.ModuleType("stage")
    stage_loader = types.ModuleType("stage.loader")
    stage_utils = types.ModuleType("stage.utils")
    stage_audio = types.ModuleType("stage.utils.audio")
    stage_loader.load_model = lambda path, device=None: stage_load_model_called.append(str(path))  # type: ignore[attr-defined]
    stage_audio.load_audio = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("decode failed"))  # type: ignore[attr-defined]
    stage_audio.save_audio = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    for name, mod in (
        ("stage", stage_pkg),
        ("stage.loader", stage_loader),
        ("stage.utils", stage_utils),
        ("stage.utils.audio", stage_audio),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    args_stage_corrupt = native_runner.build_parser().parse_args([
        "--backend", "stage", "--checkpoint", str(stage_ckpt),
        "--upstream-source", str(stage_repo), "--input", str(corrupt_wav),
        "--device", "cpu", "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(ValueError, match="Unsupported or unreadable STAGE conditioning audio"):
        native_runner.run_stage(args_stage_corrupt)
    assert not stage_load_model_called

    # P1.3 & P1.5: MusicGen-Stem rejects missing, unreadable/unsupported, and oversized (>=15s) conditioning audio.
    args_mg_missing = native_runner.build_parser().parse_args([
        "--backend", "musicgen_stem", "--checkpoint", str(tmp_path / "no_ckpt"),
        "--input", str(missing_in), "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(FileNotFoundError, match="MusicGen-Stem conditioning input file not found"):
        native_runner.run_musicgen_stem(args_mg_missing)

    args_mg_bad = native_runner.build_parser().parse_args([
        "--backend", "musicgen_stem", "--checkpoint", str(tmp_path / "no_ckpt"),
        "--input", str(bad_ext), "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(ValueError, match="Unsupported or unreadable MusicGen-Stem conditioning audio"):
        native_runner.run_musicgen_stem(args_mg_bad)

    long_wav = tmp_path / "too_long.wav"
    sf.write(long_wav, np.zeros((16 * 16000, 1), dtype=np.float32), 16000)
    args_mg_long = native_runner.build_parser().parse_args([
        "--backend", "musicgen_stem", "--checkpoint", str(tmp_path / "no_ckpt"),
        "--input", str(long_wav), "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(ValueError, match="shorter than generation duration"):
        native_runner.run_musicgen_stem(args_mg_long)

    # P1.2: MusicGen-Stem rejects nonexistent local checkpoint path instead of triggering get_pretrained().
    repo_ac = tmp_path / "audiocraft"
    repo_ac.mkdir()
    called_pretrained: list[str] = []

    class _GuardMusicGenStem:
        @classmethod
        def get_pretrained(cls, name, device=None):
            called_pretrained.append(name)
            raise AssertionError("get_pretrained must not be called for nonexistent local path")

    ac_mod = types.ModuleType("audiocraft")
    ac_models = types.ModuleType("audiocraft.models")
    ac_encodec = types.ModuleType("audiocraft.models.encodec")
    ac_loaders = types.ModuleType("audiocraft.models.loaders")
    ac_mgstem = types.ModuleType("audiocraft.models.musicgenstem")
    ac_encodec.MultiStemCompressionModel = object  # type: ignore[attr-defined]
    ac_loaders.load_lm_model = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    ac_loaders.load_compression_model = lambda **_kw: None  # type: ignore[attr-defined]
    ac_mgstem.MusicGenStem = _GuardMusicGenStem  # type: ignore[attr-defined]
    for name, mod in (
        ("audiocraft", ac_mod),
        ("audiocraft.models", ac_models),
        ("audiocraft.models.encodec", ac_encodec),
        ("audiocraft.models.loaders", ac_loaders),
        ("audiocraft.models.musicgenstem", ac_mgstem),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    args_mg_nonexistent = native_runner.build_parser().parse_args([
        "--backend", "musicgen_stem", "--checkpoint", str(tmp_path / "never_existed" / "ckpt"),
        "--upstream-source", str(repo_ac), "--device", "cpu", "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(FileNotFoundError, match="local checkpoint path not found"):
        native_runner.run_musicgen_stem(args_mg_nonexistent)
    assert not called_pretrained

    # P1.2 edge case: nonexistent child inside a complete checkpoint directory must NOT silently load parent.
    complete_parent = tmp_path / "mg_complete_parent"
    complete_parent.mkdir()
    for fname in (
        "state_dict.bin",
        "compression_state_dict_bass.bin",
        "compression_state_dict_drums.bin",
        "compression_state_dict_other.bin",
    ):
        (complete_parent / fname).write_bytes(b"ok")
    args_mg_missing_child = native_runner.build_parser().parse_args([
        "--backend", "musicgen_stem", "--checkpoint", str(complete_parent / "missing_child.bin"),
        "--upstream-source", str(repo_ac), "--device", "cpu", "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(FileNotFoundError, match="local checkpoint path not found"):
        native_runner.run_musicgen_stem(args_mg_missing_child)

    # P1.4: Open-Qwen-Music resolves relative --upstream-source and OPEN_QWEN_MUSIC_TEXT_ENCODER to absolute paths.
    rel_root = tmp_path / "rel_workspace"
    rel_repo = rel_root / "models" / "Open-Qwen-Music"
    (rel_repo / "scripts").mkdir(parents=True)
    (rel_repo / "scripts" / "infer.py").write_text("# stub\n", encoding="utf-8")
    (rel_repo / "configs" / "inference").mkdir(parents=True)
    (rel_repo / "configs" / "inference" / "pipeline.yaml").write_text("seed: 0\n", encoding="utf-8")
    rel_te = rel_root / "models" / "te"
    rel_te.mkdir(parents=True)
    oqm_ckpt = rel_root / "ckpt"
    oqm_ckpt.mkdir()
    captured_oqm: dict[str, object] = {}

    def _capture_sub(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
        captured_oqm["cmd"] = cmd
        captured_oqm["cwd"] = cwd
        captured_oqm["pypath"] = env["PYTHONPATH"]
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        sf.write(out_dir / "res.wav", np.zeros((160, 2), dtype=np.float32), 48000)

    monkeypatch.chdir(rel_root)
    monkeypatch.setenv("OPEN_QWEN_MUSIC_TEXT_ENCODER", "models/te")
    monkeypatch.setattr(native_runner, "_run_subprocess", _capture_sub)
    args_oqm_rel = native_runner.build_parser().parse_args([
        "--backend", "open_qwen_music", "--checkpoint", "ckpt",
        "--upstream-source", "models/Open-Qwen-Music", "--device", "cpu",
        "--output", str(tmp_path / "oqm_rel.wav"),
    ])
    native_runner.run_open_qwen_music(args_oqm_rel)
    assert Path(captured_oqm["cwd"]).is_absolute()  # type: ignore[arg-type]
    assert Path(captured_oqm["cmd"][2]).is_absolute()  # type: ignore[index]
    te_idx = captured_oqm["cmd"].index("--text-encoder") + 1  # type: ignore[union-attr]
    assert Path(captured_oqm["cmd"][te_idx]).is_absolute()  # type: ignore[index]
    assert str(rel_repo.resolve()) in str(captured_oqm["pypath"])

    # P2.3: Explicit --dtype fp32 does NOT silently downgrade on CUDA OOM.
    ao_repo = tmp_path / "ao_fp32"
    ao_repo.mkdir()
    ao_ckpt = tmp_path / "ao_fp32_ckpt"
    ao_ckpt.mkdir()
    (ao_ckpt / "Audio-Omni.json").write_text("{}", encoding="utf-8")
    (ao_ckpt / "model.ckpt").write_bytes(b"x")
    fp32_attempts: list[str] = []

    class _OomAudioOmni:
        def __init__(self, config_path: str, ckpt_path: str, device: str = "cuda"):
            fp32_attempts.append(device)
            raise RuntimeError("CUDA out of memory")

    fake_ao = types.ModuleType("audio_omni")
    fake_api = types.ModuleType("audio_omni.api")
    fake_api.AudioOmni = _OomAudioOmni  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_omni", fake_ao)
    monkeypatch.setitem(sys.modules, "audio_omni.api", fake_api)
    monkeypatch.delenv("ARRIETTY_AUDIO_OMNI_DTYPE", raising=False)
    args_fp32 = native_runner.build_parser().parse_args([
        "--backend", "audio_omni", "--checkpoint", str(ao_ckpt),
        "--upstream-source", str(ao_repo), "--device", "cuda",
        "--dtype", "fp32", "--output", str(tmp_path / "fp32_fail.wav"),
    ])
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        native_runner.run_audio_omni(args_fp32)
    assert fp32_attempts == ["cuda"]
