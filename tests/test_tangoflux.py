"""TangoFlux clip loading, strict weights, guidance validation, and asset provenance tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "TangoFlux"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.tangoflux_assets import FILES, REPOS, TEXT_ENCODER_REPO

    assert set(REPOS) == set(FILES) == {"tangoflux", "tangoflux-base"}
    for repo_id, revision in (*REPOS.values(), TEXT_ENCODER_REPO):
        assert len(revision) == 40, repo_id
    for files in FILES.values():
        assert all(size > 100_000_000 and len(sha) == 64 for size, sha in files.values())
    # both releases ship the same VAE bytes
    assert FILES["tangoflux"]["vae.safetensors"] == FILES["tangoflux-base"]["vae.safetensors"]


def test_vendored_model_is_the_reviewed_copy() -> None:
    digest = hashlib.sha256((VENDOR / "tangoflux" / "model.py").read_bytes()).hexdigest()
    assert digest == "0c7bd8110954118ffc2c059a0711f67fdbba6ed6a1e65d7978e488216170bdeb"
    assert "Stability AI Community License" in (VENDOR / "Notice").read_text(encoding="utf-8")


def test_the_model_config_is_the_released_one() -> None:
    from arrietty.config_tangoflux import AUDIO_SEQ_LEN, MODEL_CONFIG

    assert MODEL_CONFIG == {
        "num_layers": 6, "num_single_layers": 18, "in_channels": 64, "attention_head_dim": 128,
        "joint_attention_dim": 1024, "num_attention_heads": 8, "audio_seq_len": 645, "max_duration": 30,
        "uncondition": False, "text_encoder_name": "google/flan-t5-large",
    }
    assert AUDIO_SEQ_LEN == 645


def _config(**section):
    from arrietty.config_tangoflux import TangoFluxConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="tangoflux"),
                           dataset=SimpleNamespace(manifest_csv=None), tangoflux=TangoFluxConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_tangoflux import validate_tangoflux_config

    validate_tangoflux_config(_config())
    with pytest.raises(ConfigError, match="above 1"):
        validate_tangoflux_config(_config(guidance_scale=1.0))
    with pytest.raises(ConfigError, match="seconds"):
        validate_tangoflux_config(_config(seconds=31.0))
    bad = _config()
    bad.trainer.model_variant = "tangoflux-large"
    with pytest.raises(ConfigError, match="variant"):
        validate_tangoflux_config(bad)


def test_clips_are_read_as_upstream_reads_them(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("torchaudio")
    from arrietty.training.tangoflux_data import read_clip

    mono = tmp_path / "mono.wav"
    signal = (0.1 * np.sin(np.arange(22050 * 2) / 7)).astype(np.float32)  # 2 s, quiet: must not be normalised
    sf.write(str(mono), signal, 22050)
    waveform, duration = read_clip(mono)
    assert tuple(waveform.shape) == (2, 44100 * 30)
    assert duration == pytest.approx(2.0)
    assert float(waveform.abs().max()) < 0.11
    assert float(waveform[:, 44100 * 2 + 100:].abs().max()) == 0.0
    assert bool((waveform[0] == waveform[1]).all())

    long = tmp_path / "long.wav"
    sf.write(str(long), np.zeros((44100 * 40, 2), dtype=np.float32), 44100)
    waveform, duration = read_clip(long)
    assert tuple(waveform.shape) == (2, 44100 * 30) and duration == 30.0


def test_a_checkpoint_missing_anything_but_the_tied_embedding_is_refused(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from arrietty.training.tangoflux_runtime import load_weights

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(2, 2)
            self.text_encoder = torch.nn.Module()
            self.text_encoder.encoder = torch.nn.Module()
            self.text_encoder.encoder.embed_tokens = torch.nn.Embedding(3, 2)

    variant = tmp_path / "tangoflux"
    variant.mkdir()
    config = SimpleNamespace(trainer=SimpleNamespace(checkpoints_dir=tmp_path, model_variant="tangoflux"))
    model = Tiny()
    save_file({"fc.weight": torch.zeros(2, 2), "fc.bias": torch.zeros(2)}, str(variant / "tangoflux.safetensors"))
    assert load_weights(model, config)["missing_tied"] == 1
    save_file({"fc.weight": torch.zeros(2, 2)}, str(variant / "tangoflux.safetensors"))
    with pytest.raises(ConfigError, match="does not match"):
        load_weights(Tiny(), config)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import tangoflux as backend

    assert backend.ADAPTER_TARGETS == "to_q,to_k,to_v,to_out.0"
    assert backend.READINESS["non_commercial"] is True
    assert backend_attribute("tangoflux", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/tangoflux.py", "src/arrietty/configs/tangoflux.py", "src/arrietty/assets/tangoflux.py",
                 "src/arrietty/training/tangoflux.py", "src/arrietty/training/tangoflux_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
