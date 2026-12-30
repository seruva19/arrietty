"""Unit tests for the GroovaMusic backend manifest and native runner."""
from __future__ import annotations

import argparse
import json
import sys
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from arrietty.backend_manifest import BACKEND_MANIFESTS
from arrietty.configs.audio_midi import AUDIO_INPUT
from arrietty.data.subtractive_pairs import _EXPLICIT_AUDIO_CONDITIONED_TEXT_BACKENDS
from arrietty.training.native_runner import DISPATCH, _resolve_groovamusic_root, run_groovamusic
from arrietty.training.open_generation import _native_render


def test_groovamusic_manifest_and_env_profile() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = BACKEND_MANIFESTS["groovamusic"]
    assert manifest.license.status == "non_commercial"
    assert manifest.license.non_commercial is True
    assert manifest.license.gated is False
    assert manifest.readiness.support == "limited"
    assert manifest.install_policy.profile == "groovamusic-uv"
    assert manifest.install_policy.installer == "uv"
    assert manifest.config_spec.section == "audio_midi"
    assert "groovamusic" not in AUDIO_INPUT
    assert "groovamusic" not in _EXPLICIT_AUDIO_CONDITIONED_TEXT_BACKENDS
    assert tuple(manifest.card["dataset"]["optional_columns"]) == ("lyrics",)
    assert "groovamusic" in DISPATCH
    assert (root / "environments" / "groovamusic-uv.toml").is_file()
    example_yaml = root / "configs" / "groovamusic" / "example.yaml"
    assert example_yaml.is_file()
    yaml_text = example_yaml.read_text(encoding="utf-8")
    assert "precompute_cache_dir: ../../cache/precompute" in yaml_text
    assert ".dev" not in yaml_text and ":\\" not in yaml_text


def test_resolve_groovamusic_root_variants(tmp_path: Path) -> None:
    (tmp_path / "groova").mkdir()
    (tmp_path / "msvae").mkdir()
    weights = tmp_path / "groova" / "model.safetensors"
    weights.write_bytes(b"")

    assert _resolve_groovamusic_root(tmp_path) == tmp_path.resolve()
    assert _resolve_groovamusic_root(tmp_path / "groova") == tmp_path.resolve()
    assert _resolve_groovamusic_root(weights) == tmp_path.resolve()

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="groova/ and msvae/"):
        _resolve_groovamusic_root(empty)


@pytest.mark.parametrize("phase_offload", ["none", "stage"])
def test_run_groovamusic_streams_safetensors_and_writes_48k_stereo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase_offload: str
) -> None:
    torch = pytest.importorskip("torch")

    ckpt = tmp_path / "ckpt"
    (ckpt / "groova").mkdir(parents=True)
    (ckpt / "msvae").mkdir(parents=True)
    (ckpt / "groova" / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "groova" / "model.safetensors").write_bytes(b"stub")
    (ckpt / "groova" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (ckpt / "groova" / "tokenizer_config.json").write_text(
        json.dumps({"groova_special_tokens": {"lyrics_start_token": 1}}),
        encoding="utf-8",
    )
    (ckpt / "msvae" / "bigvgan_v2_48khz_25hz_base_vae64.json").write_text("{}", encoding="utf-8")
    (ckpt / "msvae" / "model.safetensors").write_bytes(b"stub")

    captured: dict[str, object] = {}

    class _FakeConfig:
        @classmethod
        def model_validate_json(cls, _raw: str) -> "_FakeConfig":
            return cls()

    class _FakeTokenizer:
        @classmethod
        def from_file(cls, _path: str) -> "_FakeTokenizer":
            return cls()

    class _FakeMsvaeDecoder:
        sample_rate = 48000

        def __init__(self, path: Path, device: object) -> None:
            captured["msvae_path"] = Path(path)
            captured["msvae_device"] = str(device)

        def to(self, _dtype: object) -> "_FakeMsvaeDecoder":
            return self

        def decode(self, latents: torch.Tensor) -> torch.Tensor:
            captured["decoded_latents_shape"] = tuple(latents.shape)
            return torch.full((1, 2, 480), 0.25, dtype=torch.float32)

    class _FakeGroovaModel(torch.nn.Module):
        DEFAULT_MAX_LEN = 2500

        def __init__(self, config, tokenizer, msvae, special_token_ids, device) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.msvae = msvae
            self.device = device
            self.feat_decoder = types.SimpleNamespace(estimator=torch.nn.Identity())

        def generate(self, **kwargs) -> torch.Tensor:
            captured["generate_kwargs"] = kwargs
            captured["loaded_weight"] = self.weight.detach().cpu().tolist()
            latents = torch.ones((1, 64, 4), dtype=torch.float32)
            return self.msvae.decode(latents)

    class _FakeSafeOpen:
        def __init__(self, path: str, framework: str = "pt", device: str = "cpu") -> None:
            captured["safe_open_path"] = Path(path)
            captured["safe_open_device"] = device

        def __enter__(self) -> "_FakeSafeOpen":
            return self

        def __exit__(self, *exc) -> None:
            return None

        def keys(self) -> list[str]:
            return ["weight"]

        def get_tensor(self, key: str) -> torch.Tensor:
            assert key == "weight"
            return torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

    groova_pkg = types.ModuleType("groova")
    groova_codec = types.ModuleType("groova.codec")
    groova_decoder = types.ModuleType("groova.codec.decoder")
    groova_decoder.MsvaeDecoder = _FakeMsvaeDecoder
    groova_config = types.ModuleType("groova.config")
    groova_config.GroovaConfig = _FakeConfig
    groova_model_pkg = types.ModuleType("groova.model")
    groova_model_mod = types.ModuleType("groova.model.groova")
    groova_model_mod.GroovaModel = _FakeGroovaModel
    tokenizers_mod = types.ModuleType("tokenizers")
    tokenizers_mod.Tokenizer = _FakeTokenizer
    safetensors_mod = types.ModuleType("safetensors")
    safetensors_mod.safe_open = _FakeSafeOpen

    for name, mod in {
        "groova": groova_pkg,
        "groova.codec": groova_codec,
        "groova.codec.decoder": groova_decoder,
        "groova.config": groova_config,
        "groova.model": groova_model_pkg,
        "groova.model.groova": groova_model_mod,
        "tokenizers": tokenizers_mod,
        "safetensors": safetensors_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setenv("ARRIETTY_GROOVAMUSIC_MAX_LEN", "32")
    monkeypatch.setenv("ARRIETTY_GROOVAMUSIC_STEPS", "12")
    monkeypatch.setenv("ARRIETTY_GROOVAMUSIC_COT", "1")
    out_wav = tmp_path / "out" / f"song-{phase_offload}.wav"

    args = argparse.Namespace(
        backend="groovamusic",
        variant="groovamusic_producer_3b",
        checkpoint=str(ckpt),
        prompt="Warm jazz piano",
        lyrics="[verse]\nCity lights",
        input="",
        reference_audio="",
        upstream_source="",
        quantization_mode="none",
        phase_offload_mode=phase_offload,
        allow_unsupported_quantization=False,
        seed="7",
        device="cpu",
        dtype="fp32",
        output=str(out_wav),
    )
    run_groovamusic(args)

    audio, sr = sf.read(str(out_wav))
    assert sr == 48000
    assert audio.shape == (480, 2)
    assert np.allclose(audio, 0.25, atol=1e-4)
    assert captured["loaded_weight"] == [1.0, 2.0, 3.0, 4.0]
    assert captured["safe_open_device"] == "cpu"
    assert captured["generate_kwargs"]["cot"] is True
    assert captured["generate_kwargs"]["max_len"] == 32
    assert captured["generate_kwargs"]["inference_timesteps"] == 12
    assert captured["generate_kwargs"]["seed"] == 7


def _setup_fake_groovamusic_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    weight_tensor,
    decode_output,
    sample_rate: int = 48000,
    on_msvae_init=None,
    on_model_init=None,
) -> tuple[Path, Path]:
    torch = pytest.importorskip("torch")

    ckpt = tmp_path / "ckpt"
    (ckpt / "groova").mkdir(parents=True)
    (ckpt / "msvae").mkdir(parents=True)
    (ckpt / "groova" / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "groova" / "model.safetensors").write_bytes(b"stub")
    (ckpt / "groova" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (ckpt / "groova" / "tokenizer_config.json").write_text(
        json.dumps({"groova_special_tokens": {"lyrics_start_token": 1}}),
        encoding="utf-8",
    )
    (ckpt / "msvae" / "bigvgan_v2_48khz_25hz_base_vae64.json").write_text("{}", encoding="utf-8")
    (ckpt / "msvae" / "model.safetensors").write_bytes(b"stub")

    class _FakeConfig:
        @classmethod
        def model_validate_json(cls, _raw: str) -> "_FakeConfig":
            return cls()

    class _FakeTokenizer:
        @classmethod
        def from_file(cls, _path: str) -> "_FakeTokenizer":
            return cls()

    class _FakeMsvaeDecoder:
        def __init__(self, _path: Path, _device: object) -> None:
            if on_msvae_init is not None:
                on_msvae_init()

        def to(self, _dtype: object) -> "_FakeMsvaeDecoder":
            return self

        def decode(self, _latents: torch.Tensor) -> torch.Tensor:
            return decode_output

    _FakeMsvaeDecoder.sample_rate = sample_rate

    class _FakeGroovaModel(torch.nn.Module):
        DEFAULT_MAX_LEN = 2500

        def __init__(self, _config, _tokenizer, msvae, special_token_ids, device) -> None:
            super().__init__()
            _ = special_token_ids
            self.proj = torch.nn.Linear(4, 4, bias=False)
            self.msvae = msvae
            self.device = device
            self.feat_decoder = types.SimpleNamespace(estimator=torch.nn.Identity())
            if on_model_init is not None:
                on_model_init(self)

        def generate(self, **_kwargs) -> torch.Tensor:
            latents = torch.ones((1, 64, 4), dtype=torch.float32)
            return self.msvae.decode(latents)

    class _FakeSafeOpen:
        def __init__(self, _path: str, framework: str = "pt", device: str = "cpu") -> None:
            pass

        def __enter__(self) -> "_FakeSafeOpen":
            return self

        def __exit__(self, *exc) -> None:
            return None

        def keys(self) -> list[str]:
            return ["proj.weight"]

        def get_tensor(self, _key: str) -> torch.Tensor:
            return weight_tensor

    groova_pkg = types.ModuleType("groova")
    groova_codec = types.ModuleType("groova.codec")
    groova_decoder = types.ModuleType("groova.codec.decoder")
    groova_decoder.MsvaeDecoder = _FakeMsvaeDecoder
    groova_config = types.ModuleType("groova.config")
    groova_config.GroovaConfig = _FakeConfig
    groova_model_pkg = types.ModuleType("groova.model")
    groova_model_mod = types.ModuleType("groova.model.groova")
    groova_model_mod.GroovaModel = _FakeGroovaModel
    tokenizers_mod = types.ModuleType("tokenizers")
    tokenizers_mod.Tokenizer = _FakeTokenizer
    safetensors_mod = types.ModuleType("safetensors")
    safetensors_mod.safe_open = _FakeSafeOpen

    for name, mod in {
        "groova": groova_pkg,
        "groova.codec": groova_codec,
        "groova.codec.decoder": groova_decoder,
        "groova.config": groova_config,
        "groova.model": groova_model_pkg,
        "groova.model.groova": groova_model_mod,
        "tokenizers": tokenizers_mod,
        "safetensors": safetensors_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    return ckpt, tmp_path / "out.wav"


def test_run_groovamusic_phase_offload_releases_model_and_quantizes_via_shared_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    state: dict[str, object] = {}

    def _on_model_init(model: object) -> None:
        state["model_ref"] = weakref.ref(model)

    def _on_msvae_init() -> None:
        ref = state["model_ref"]
        assert callable(ref)
        state["model_alive_at_msvae_init"] = ref() is not None

    ckpt, out_wav = _setup_fake_groovamusic_env(
        tmp_path,
        monkeypatch,
        weight_tensor=torch.eye(4, dtype=torch.float32),
        decode_output=torch.full((1, 2, 480), 0.1, dtype=torch.float32),
        on_model_init=_on_model_init,
        on_msvae_init=_on_msvae_init,
    )
    args = argparse.Namespace(
        backend="groovamusic",
        variant="groovamusic_producer_3b",
        checkpoint=str(ckpt),
        prompt="Soul groove",
        lyrics="[verse]\nLine",
        input="",
        reference_audio="",
        upstream_source="",
        quantization_mode="fp8_scaled",
        phase_offload_mode="stage",
        allow_unsupported_quantization=False,
        seed="42",
        device="cpu",
        dtype="fp32",
        output=str(out_wav),
    )
    run_groovamusic(args)
    assert out_wav.is_file()
    assert state["model_alive_at_msvae_init"] is False


def test_run_groovamusic_rejects_weight_shape_mismatch_and_mono_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")

    # 1. Shape mismatch must fail instead of silently broadcasting via copy_.
    ckpt_bad, out_bad = _setup_fake_groovamusic_env(
        tmp_path / "shape",
        monkeypatch,
        weight_tensor=torch.ones((1,), dtype=torch.float32),
        decode_output=torch.full((1, 2, 480), 0.1, dtype=torch.float32),
    )
    base_args = dict(
        backend="groovamusic",
        variant="groovamusic_producer_3b",
        checkpoint=str(ckpt_bad),
        prompt="Soul groove",
        lyrics="[verse]\nLine",
        input="",
        reference_audio="",
        upstream_source="",
        quantization_mode="none",
        phase_offload_mode="none",
        allow_unsupported_quantization=False,
        seed="42",
        device="cpu",
        dtype="fp32",
        output=str(out_bad),
    )
    with pytest.raises(RuntimeError, match="Shape mismatch"):
        run_groovamusic(argparse.Namespace(**base_args))

    # 2. Mono output must fail instead of silently writing mono.
    ckpt_mono, out_mono = _setup_fake_groovamusic_env(
        tmp_path / "mono",
        monkeypatch,
        weight_tensor=torch.eye(4, dtype=torch.float32),
        decode_output=torch.full((1, 1, 480), 0.1, dtype=torch.float32),
    )
    with pytest.raises(RuntimeError, match="48 kHz stereo"):
        run_groovamusic(argparse.Namespace(**{**base_args, "checkpoint": str(ckpt_mono), "output": str(out_mono)}))


def test_groovamusic_native_render_forwards_explicit_precision_as_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty.training.native_runner import default_native_runner_path

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    captured_cmd: list[str] = []

    def _fake_preflight(_config):
        return default_native_runner_path(), ckpt

    def _fake_run(command, **_kwargs):
        captured_cmd.extend(command)
        out_path = Path(command[command.index("--output") + 1])
        sf.write(str(out_path), np.zeros((480, 2), dtype=np.float32), 48000)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("arrietty.training.open_generation.native_preflight", _fake_preflight)
    monkeypatch.setattr("arrietty.training.open_generation.subprocess.run", _fake_run)

    cfg = types.SimpleNamespace(
        trainer=types.SimpleNamespace(
            backend="groovamusic",
            model_variant="groovamusic_producer_3b",
            device="cuda",
            precision="fp32",
            quantization_mode="none",
            phase_offload_mode="none",
            block_swap_count=0,
            block_swap_resident_blocks=-1,
            block_swap_resident_fraction=1.0,
            quantization_fail_if_unsupported=True,
            block_swap_fail_if_unsupported=True,
        ),
        eval=types.SimpleNamespace(seed=42),
        audio_midi=types.SimpleNamespace(
            prompt="Soul groove",
            lyrics="[verse]\nLine",
            reference_audio=None,
            midi_path=None,
            source_audio=None,
            upstream_source=None,
        ),
    )
    _audio, sr = _native_render(cfg, tmp_path, symbolic=False)
    assert sr == 48000
    assert "--dtype" in captured_cmd
    assert captured_cmd[captured_cmd.index("--dtype") + 1] == "fp32"
