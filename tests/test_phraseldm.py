from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.training import phraseldm as runtime
from arrietty.training.phraseldm import TARGETS, _base_identity, _encode_midi, _source, diffusion_loss


def test_adapter_metadata_and_tensor_integrity_gate(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    identity = "a" * 64
    metadata = {
        "backend": "phraseldm", "variant": "uncond", "base_sha256": identity,
        "target_modules": list(TARGETS),
    }
    (adapter / "arrietty.json").write_text(json.dumps(metadata), encoding="utf-8")
    peft_config = {"peft_type": "LORA", "target_modules": list(TARGETS), "modules_to_save": None,
                   "bias": "none", "r": 8, "lora_alpha": 16}
    (adapter / "adapter_config.json").write_text(json.dumps(peft_config), encoding="utf-8")
    weights = adapter / "adapter_model.safetensors"
    safetensors.save_file({"ldm.lora_A.weight": torch.ones(2, 2), "ldm.lora_B.weight": torch.ones(2, 2)}, weights)
    runtime._validate_adapter(adapter, variant="uncond", base_sha256=identity)
    for key, value, expected in (
        ("backend", "other", "backend mismatch"),
        ("variant", "lencond", "selected base model"),
        ("base_sha256", "b" * 64, "selected base model"),
        ("target_modules", ["to_q"], "target modules"),
    ):
        changed = dict(metadata, **{key: value})
        (adapter / "arrietty.json").write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ConfigError, match=expected):
            runtime._validate_adapter(adapter, variant="uncond", base_sha256=identity)
    (adapter / "arrietty.json").write_text(json.dumps(metadata), encoding="utf-8")
    (adapter / "adapter_config.json").write_text(
        json.dumps(dict(peft_config, target_modules=["to_q"])), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="PEFT adapter targets"):
        runtime._validate_adapter(adapter, variant="uncond", base_sha256=identity)
    (adapter / "adapter_config.json").write_text(
        json.dumps(dict(peft_config, r="invalid")), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="rank and alpha"):
        runtime._validate_adapter(adapter, variant="uncond", base_sha256=identity)
    (adapter / "adapter_config.json").write_text(json.dumps(peft_config), encoding="utf-8")
    safetensors.save_file({"ldm.lora_A.weight": torch.ones(2, 2)}, weights)
    with pytest.raises(ConfigError, match="complete LoRA tensor pair"):
        runtime._validate_adapter(adapter, variant="uncond", base_sha256=identity)
    safetensors.save_file({"ldm.lora_A.weight": torch.ones(2, 2), "ldm.lora_B.weight": torch.full((2, 2), float("nan"))}, weights)
    with pytest.raises(ConfigError, match="nonfinite"):
        runtime._validate_adapter(adapter, variant="uncond", base_sha256=identity)
    weights.write_bytes(b"not a safetensors file")
    with pytest.raises(ConfigError, match="safetensors are invalid"):
        runtime._validate_adapter(adapter, variant="uncond", base_sha256=identity)


def _payload(tmp_path, *, mode="train", variant="uncond"):
    return {
        "project_name": "phrase-test", "output_dir": str(tmp_path / "output"), "run_mode": mode,
        "dataset": {"manifest_csv": str(tmp_path / "latents.csv")},
        "trainer": {"backend": "phraseldm", "model_variant": variant,
                    "checkpoints_dir": str(tmp_path / "checkpoints"), "auto_download_checkpoints": False},
        "phraseldm": {"source_dir": str(tmp_path / "source"), "model_dir": str(tmp_path / "model"),
                      "vae_dir": str(tmp_path / "vae"), "tokenizer_dir": str(tmp_path / "tokenizer")},
    }


def test_config_round_trip_and_local_asset_gate(tmp_path):
    config = RunConfig.from_dict(_payload(tmp_path))
    assert config.phraseldm.model_dir == tmp_path / "model"
    assert config.to_dict()["phraseldm"]["model_dir"] == str(tmp_path / "model")
    assert config.trainer.auto_download_checkpoints is False
    payload = _payload(tmp_path)
    payload["phraseldm"]["model_dir"] = None
    with pytest.raises(ConfigError, match="model_dir"):
        RunConfig.from_dict(payload)


def test_section_conditioning_fails_closed(tmp_path):
    with pytest.raises(ConfigError, match="token IDs are not reproducible"):
        RunConfig.from_dict(_payload(tmp_path, variant="seccond"))


def test_source_and_checkpoint_fail_closed_before_import(tmp_path):
    config = RunConfig.from_dict(_payload(tmp_path))
    with pytest.raises(ConfigError, match="source mismatch"):
        _source(config)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"test")
    assert len(_base_identity(model_dir)) == 64
    (model_dir / "pytorch_model.bin").write_bytes(b"pickle")
    with pytest.raises(ConfigError, match="pickle"):
        _base_identity(model_dir)


def test_checkpoint_latent_scale_must_match(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_payload(tmp_path))
    class FakeModel:
        @classmethod
        def from_pretrained(cls, path):
            return SimpleNamespace(scale_factor=0.5)
    monkeypatch.setattr(runtime, "_source", lambda config: (FakeModel, None))
    monkeypatch.setattr(runtime, "_base_identity", lambda path: "a" * 64)
    with pytest.raises(ConfigError, match="scale_factor"):
        runtime._load(config)


def test_midi_to_four_latents_per_bar_matches_upstream_contract(tmp_path):
    torch = pytest.importorskip("torch")
    calls = []
    class Track:
        def __init__(self, tokens):
            self.tokens = tokens
        def to_remiz_seq(self):
            return self.tokens
    class MultiTrack:
        @classmethod
        def from_midi(cls, path):
            return SimpleNamespace(bars=[
                SimpleNamespace(tracks={0: Track(["i-0", "p-60"]), 1: Track(["i-1", "p-64"])}),
                SimpleNamespace(tracks={0: Track(["i-0", "p-62"])}),
            ])
    class VAE:
        def encode_batch(self, phrases, do_sample):
            calls.append((phrases, do_sample))
            return torch.full((4, 64), float(len(calls)))
    latents = _encode_midi(tmp_path / "song.mid", VAE(), MultiTrack)
    assert latents.shape == (8, 64)
    assert calls == [
        (["i-0 p-60", "i-1 p-64", "[INST]", "b-1"], False),
        (["i-0 p-62", "[INST]", "[INST]", "b-1"], False),
    ]
    assert latents[0, 0] == 1 and latents[4, 0] == 2


def test_diffusion_loss_scales_latents_and_reaches_lora_path():
    torch = pytest.importorskip("torch")
    class Scheduler:
        def add_noise(self, latent, noise, timesteps):
            assert torch.allclose(latent, torch.full_like(latent, 2.0))
            return latent + noise
    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(64, 64, bias=False)
        def forward(self, hidden, timesteps, **conditions):
            assert conditions["global_hidden_states"].shape == (1, 1, 128)
            return SimpleNamespace(sample=self.to_q(hidden.transpose(1, 2)).transpose(1, 2))
    model = SimpleNamespace(
        ldm=Denoiser(), noise_scheduler=Scheduler(), diffusion_steps=10,
        length_control=False, sec_control=False,
        model_config={"global_states_input_dim": 128, "cross_attention_input_dim": 128},
    )
    config = SimpleNamespace(phraseldm=SimpleNamespace(latent_scale=0.5))
    latent = torch.ones(1, 4, 64)
    noise = torch.zeros_like(latent)
    loss = diffusion_loss(model, latent, torch.tensor([4]), config,
                          noise=noise, timesteps=torch.tensor([0]))
    loss.backward()
    assert loss.isfinite()
    assert model.ldm.to_q.weight.grad is not None
    assert TARGETS == ("to_q", "to_k", "to_v", "to_out.0")
