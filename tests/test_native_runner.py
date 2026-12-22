from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch

from arrietty.config import ConfigError
from arrietty.config_audio_midi import FOLEY_SVC_VARIANTS, OPEN_GENERATION_VARIANTS
from arrietty.training import foley_svc, native_runner


def test_supported_backends_cover_foley_svc_and_open_generation() -> None:
    expected = set(FOLEY_SVC_VARIANTS) | set(OPEN_GENERATION_VARIANTS)
    assert native_runner.SUPPORTED_BACKENDS == expected


@pytest.mark.parametrize("backend", sorted(native_runner.SUPPORTED_BACKENDS))
def test_native_preflight_defaults_to_builtin_runner(backend: str, tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    config = SimpleNamespace(
        trainer=SimpleNamespace(backend=backend),
        audio_midi=SimpleNamespace(native_runner=None, native_checkpoint=ckpt),
    )
    runner, resolved_ckpt = foley_svc.native_preflight(config)
    assert runner == native_runner.default_native_runner_path()
    assert resolved_ckpt == ckpt.resolve()


def test_native_preflight_preserves_custom_runner_and_rejects_non_python(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    custom = tmp_path / "custom_runner.py"
    custom.write_text("# custom\n", encoding="utf-8")
    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="mmaudio"),
        audio_midi=SimpleNamespace(native_runner=custom, native_checkpoint=ckpt),
    )
    runner, _ = foley_svc.native_preflight(config)
    assert runner == custom.resolve()

    bad = tmp_path / "runner.sh"
    bad.write_text("#!/bin/sh\n", encoding="utf-8")
    bad_config = SimpleNamespace(
        trainer=SimpleNamespace(backend="mmaudio"),
        audio_midi=SimpleNamespace(native_runner=bad, native_checkpoint=ckpt),
    )
    with pytest.raises(ConfigError, match="local Python file"):
        foley_svc.native_preflight(bad_config)


def test_find_upstream_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = tmp_path / "explicit_repo"
    explicit.mkdir()
    env_root = tmp_path / "env_upstreams"
    (env_root / "Auffusion").mkdir(parents=True)
    ckpt_root = tmp_path / "work" / "checkpoints" / "auffusion"
    ckpt_root.mkdir(parents=True)
    (tmp_path / "work" / "_upstream" / "Auffusion").mkdir(parents=True)

    monkeypatch.setenv("ARRIETTY_UPSTREAM_ROOT", str(env_root))

    assert native_runner._find_upstream("Auffusion", upstream_source=explicit, checkpoint=ckpt_root) == explicit
    assert native_runner._find_upstream("Auffusion", checkpoint=ckpt_root) == env_root / "Auffusion"

    monkeypatch.delenv("ARRIETTY_UPSTREAM_ROOT")
    assert native_runner._find_upstream("Auffusion", checkpoint=ckpt_root) == tmp_path / "work" / "_upstream" / "Auffusion"

    with pytest.raises(FileNotFoundError, match="MissingRepo"):
        native_runner._find_upstream("MissingRepo", checkpoint=ckpt_root)


def test_copy_audio_as_wav_handles_wav_and_flac(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 0.1, sr // 10, endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2 * np.pi * 440.0 * t)

    src_wav = tmp_path / "in.wav"
    sf.write(src_wav, wave, sr)
    dst_wav = tmp_path / "out_from_wav.wav"
    native_runner._copy_audio_as_wav(src_wav, dst_wav)
    assert dst_wav.read_bytes() == src_wav.read_bytes()

    src_flac = tmp_path / "in.flac"
    sf.write(src_flac, wave, sr, format="FLAC")
    dst_flac = tmp_path / "out_from_flac.wav"
    native_runner._copy_audio_as_wav(src_flac, dst_flac)
    loaded, loaded_sr = sf.read(dst_flac)
    assert loaded_sr == sr
    assert loaded.shape == wave.shape


def test_xformers_sdpa_shim_matches_pytorch_sdpa(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "xformers", raising=False)
    monkeypatch.delitem(sys.modules, "xformers.ops", raising=False)

    native_runner._install_xformers_sdpa_shim()
    import xformers.ops as xops  # type: ignore[import-not-found]

    q = torch.randn(2, 5, 4, 8)
    k = torch.randn(2, 5, 4, 8)
    v = torch.randn(2, 5, 4, 8)
    out = xops.memory_efficient_attention(q, k, v, attn_bias=xops.LowerTriangularMask())
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    ).transpose(1, 2)
    assert out.shape == (2, 5, 4, 8)
    assert torch.allclose(out, ref, atol=1e-5)
    assert xops.unbind is torch.unbind


def test_resolve_thinksound_model_ckpt_respects_explicit_file(tmp_path: Path) -> None:
    light = tmp_path / "thinksound_light.ckpt"
    full = tmp_path / "thinksound.ckpt"
    light.write_bytes(b"light")
    full.write_bytes(b"full")

    assert native_runner._resolve_thinksound_model_ckpt(full) == full
    assert native_runner._resolve_thinksound_model_ckpt(light) == light

    assert native_runner._resolve_thinksound_model_ckpt(tmp_path) == light
    light.unlink()
    assert native_runner._resolve_thinksound_model_ckpt(tmp_path) == full


def test_thinksound_sitecustomize_torch_patches_survive_missing_transformers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import types

    ckpt_file = tmp_path / "thinksound_light.ckpt"
    ckpt_file.write_bytes(b"stub")

    calls: dict[str, object] = {}

    def fake_set_default_device(dev: object) -> None:
        calls["sdd"] = dev

    def fake_load(f: object, *args: object, **kwargs: object) -> dict[str, object]:
        calls["map_location"] = kwargs.get("map_location")
        return {
            "state_dict": {
                "diffusion.layer.weight": "w1",
                "other.unused": "w2",
            }
        }

    fake_torch = types.ModuleType("torch")
    fake_torch.device = torch.device  # type: ignore[attr-defined]
    fake_torch.Tensor = torch.Tensor  # type: ignore[attr-defined]
    fake_torch.set_default_device = fake_set_default_device  # type: ignore[attr-defined]
    fake_torch.load = fake_load  # type: ignore[attr-defined]

    monkeypatch.setenv("ARRIETTY_THINKSOUND_CPU_INIT", "1")
    monkeypatch.setenv("ARRIETTY_THINKSOUND_CPU_LOAD", "1")
    monkeypatch.setenv("ARRIETTY_THINKSOUND_MODEL_CKPT", os.path.realpath(str(ckpt_file)))

    with mock.patch.dict(
        sys.modules,
        {"torch": fake_torch, "transformers": None, "wandb": None},
        clear=False,
    ):
        exec(native_runner._build_thinksound_sitecustomize(), {})
        assert "wandb" in sys.modules
        assert "wandb.sdk.wandb_run" in sys.modules

    fake_torch.set_default_device("cuda:0")
    assert "sdd" not in calls
    fake_torch.set_default_device("cpu")
    assert calls["sdd"] == "cpu"

    loaded = fake_torch.load(ckpt_file)
    assert calls["map_location"] == "cpu"
    assert loaded == {"layer.weight": "w1"}


def test_extract_torch_module_handles_direct_dict_and_attr() -> None:
    net = torch.nn.Linear(4, 4)
    assert native_runner._extract_torch_module(net, ("unet",)) is net
    assert native_runner._extract_torch_module({"foley_model": net}, ("foley_model",)) is net
    assert native_runner._extract_torch_module(SimpleNamespace(lm=net), ("lm",)) is net
    assert native_runner._extract_torch_module(SimpleNamespace(other=123), ("lm",)) is None


@pytest.mark.parametrize(
    "backend",
    ["mmaudio", "thinksound", "jam_0_5", "make_an_audio_2", "so_vits_svc", "foleyworld", "omniaudio_360"],
)
def test_subprocess_native_runners_reject_strict_optimization_request(backend: str, tmp_path: Path) -> None:
    args = native_runner.build_parser().parse_args([
        "--backend", backend,
        "--checkpoint", str(tmp_path),
        "--output", str(tmp_path / "out.wav"),
        "--quantization-mode", "nf4",
    ])
    with pytest.raises(RuntimeError, match="cannot be applied"):
        native_runner.DISPATCH[backend](args)


def test_mmt_passes_optimization_env_to_subprocess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "mmt_repo"
    (repo / "mmt").mkdir(parents=True)
    captured: dict[str, object] = {}

    def fake_run_subprocess(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
        captured["cmd"] = cmd
        captured["env"] = env

    monkeypatch.setattr(native_runner, "_run_subprocess", fake_run_subprocess)
    args = native_runner.build_parser().parse_args([
        "--backend", "mmt",
        "--checkpoint", str(tmp_path),
        "--upstream-source", str(repo),
        "--output", str(tmp_path / "out.mid"),
        "--quantization-mode", "nf4",
        "--block-swap-count", "2",
    ])
    native_runner.run_mmt(args)
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["ARRIETTY_OPT_QUANTIZATION_MODE"] == "nf4"
    assert env["ARRIETTY_OPT_BLOCK_SWAP_COUNT"] == "2"
    assert env["ARRIETTY_OPT_Q_FAIL"] == "1"
    script = str(captured["cmd"][2])
    assert "optimize_loaded_model" in script
    assert "map_location='cpu'" in script
    assert "del state" in script


def test_mmt_subprocess_actually_quantizes_and_releases_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("torchao")
    import json
    import torch

    repo = tmp_path / "mmt_repo"
    mmt_pkg = repo / "mmt"
    mmt_pkg.mkdir(parents=True)
    xt_pkg = mmt_pkg / "x_transformers"
    xt_pkg.mkdir()
    (xt_pkg / "__init__.py").write_text("class Decoder:\n    pass\n", encoding="utf-8")
    (xt_pkg / "autoregressive_wrapper.py").write_text("", encoding="utf-8")
    (mmt_pkg / "music_x_transformers.py").write_text(
        "import torch\n"
        "from torch import nn\n"
        "class MusicXTransformer(nn.Module):\n"
        "    def __init__(self, **_kwargs):\n"
        "        super().__init__()\n"
        "        self.proj = nn.Linear(4, 4)\n"
        "    def generate(self, tgt_start, *_args, **_kwargs):\n"
        "        assert 'state' not in globals()\n"
        "        assert (\n"
        "            type(self.proj).__name__ != 'Linear'\n"
        "            or type(self.proj.weight).__name__ != 'Parameter'\n"
        "            or type(self.proj.weight.data).__name__ != 'Tensor'\n"
        "        ), 'expected frozen int8 quantization on MMT model'\n"
        "        return torch.zeros((1, 2, 6), dtype=torch.long, device=tgt_start.device)\n",
        encoding="utf-8",
    )
    (mmt_pkg / "representation.py").write_text(
        "class _FakeMusic:\n"
        "    def write(self, path):\n"
        "        open(path, 'wb').write(b'MThd')\n"
        "    write_midi = write\n"
        "def get_encoding():\n"
        "    return {'type_code_map': {'start-of-song': 0, 'end-of-song': 1}}\n"
        "def load_encoding(_p):\n"
        "    return get_encoding()\n"
        "def decode(_arr, _enc):\n"
        "    return _FakeMusic()\n",
        encoding="utf-8",
    )
    ckpt_dir = tmp_path / "ckpt"
    (ckpt_dir / "checkpoints").mkdir(parents=True)
    (ckpt_dir / "train-args.json").write_text(json.dumps({"dim": 4, "layers": 1, "heads": 1}), encoding="utf-8")
    state = torch.nn.Linear(4, 4).state_dict()
    torch.save({"proj.weight": state["weight"], "proj.bias": state["bias"]}, ckpt_dir / "checkpoints" / "best_model.pt")
    out_mid = tmp_path / "out.mid"
    args = native_runner.build_parser().parse_args([
        "--backend", "mmt",
        "--checkpoint", str(ckpt_dir),
        "--upstream-source", str(repo),
        "--device", "cpu",
        "--output", str(out_mid),
        "--quantization-mode", "int8",
    ])
    native_runner.run_mmt(args)
    assert out_mid.is_file()
    assert out_mid.read_bytes() == b"MThd"
