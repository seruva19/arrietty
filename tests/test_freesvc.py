"""Tests for the FreeSVC backend.

Pinned here: every downloaded file's digest and the vendored copies; the tree imports under its own names without leaking
`models`, `mel_processing`, `losses` or `sys.path` entries, and builds the synthesiser with SPIN on transformers and a
TorchScript ECAPA2; the release pickle's OmegaConf objects load as inert stand-ins; SPIN's tensor renaming; and the data
path restated from upstream (harvest post-processing, pitch clipping, collate windows, weighted sampling). None of it
needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "FreeSVC"
RUNTIME_IMPORTS = ("torch", "torchaudio", "librosa", "omegaconf", "pyworld", "transformers", "scipy", "soundfile", "safetensors")


def _need_runtime() -> None:
    for name in RUNTIME_IMPORTS:
        pytest.importorskip(name)


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.freesvc_assets import CODE, ECAPA_PIN, ECAPA_REPO, MODEL_PIN, MODEL_REPO

    for repo in (CODE, MODEL_REPO, ECAPA_REPO):
        assert len(repo[1]) == 40
    for _, size, sha in (MODEL_PIN, ECAPA_PIN):
        assert size > 10_000_000 and len(sha) == 64


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    expected = {
        "LICENSE": "43fcfdbea442ef0263803ee0c2c131eebcd5c0557dbfaf59f0bd988b2f2d342e",
        "configs/common.yaml": "3901cb6d1b847caf88dcc2002ad2ddbc307e27d332bc6258ae473a2ba18abd59",
        "configs/config.yaml": "922af993a6bc34c9a014cea8910a89d8c85beb95645e037c1248ef0a395670bb",
        "configs/config-online-spin-language-emb.yaml": "e8f340c5c26d58228b344a04388b293ee35466a6fdbf1e827312ad27553b756b",
        "losses.py": "5aeaf0d53b0c04124f3e3550aec59b0200a6fa670a19078bacfc28ab2466b816",
        "mel_processing.py": "e303c9ef4fc7d87c1737abd0463b8ed880e7db1121f4ca26f98255395df42af3",
        "models/__init__.py": "b96748da81a139655981d715baeeb1789340ece447f1c17f0bf44d0c9d4a51a8",
        "models/commons.py": "fb911e1029b796ad6bdb4d3669e59845e94bdf14b8ec0611796d9ffbf85cb51b",
        "models/models.py": "06c736280ff3951b2633afea56c1cc952d9ee28cb4eb3f080eef8838baed07db",
        "models/modules.py": "a91f88548c562d43f99c8b147d1057d386142c52076f7264e0279dccb3358305",
        "models/so_vits_svc.py": "8a424a5e3d96a5f41cfd406c432e52f3e4aa34f9e390586b1457203f2c5122df",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    for absent in ("models/content_extractors.py", "models/speaker_encoders.py", "models/f0_predictor", "models/spin"):
        assert not (VENDOR / absent).exists(), absent
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()


def _config(variant="freesvc-g-0225000", **section):
    from arrietty.config_freesvc import FreeSVCConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), freesvc=FreeSVCConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_freesvc import validate_freesvc_config

    validate_freesvc_config(_config())
    with pytest.raises(ConfigError, match="max_frames"):
        validate_freesvc_config(_config(max_frames=129))
    with pytest.raises(ConfigError, match="language"):
        validate_freesvc_config(_config(language="korean"))
    with pytest.raises(ConfigError, match="key_shift"):
        validate_freesvc_config(_config(key_shift=30))
    with pytest.raises(ConfigError, match="pitch_factor"):
        validate_freesvc_config(_config(pitch_factor=3.0))
    with pytest.raises(ConfigError, match="variant"):
        validate_freesvc_config(_config(variant="freevc-24"))


def _asset_root(tmp_path: Path) -> Path:
    """A content config and a TorchScript stand-in for ECAPA2 (same call signature, 192-d output)."""
    import torch
    from transformers import HubertConfig

    from arrietty.freesvc_assets import CONTENT_CONFIG, ECAPA_TORCHSCRIPT, HUBERT_OVERRIDES

    class TinySpeaker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1, 192)

        def forward(self, x):
            return self.proj(x.reshape(x.shape[0], -1).mean(dim=1, keepdim=True))

    torch.jit.script(TinySpeaker()).save(str(tmp_path / ECAPA_TORCHSCRIPT))
    (tmp_path / CONTENT_CONFIG).write_text(json.dumps(HubertConfig(**HUBERT_OVERRIDES).to_dict()), encoding="utf-8")
    return tmp_path


def test_the_tree_imports_in_isolation_and_builds_the_synthesiser(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    _need_runtime()
    from arrietty.training import freesvc_runtime as runtime

    path_before = list(sys.path)
    runtime._LOADED.clear()
    upstream = runtime.load_vendor(VENDOR)
    assert sys.path == path_before
    for name in ("models", "models.models", "models.content_extractors", "mel_processing", "losses"):
        assert name not in sys.modules, name
    with pytest.raises(ConfigError, match="not vendored"):
        upstream.modules["models.speaker_encoders"].RawNet3SpeakerEncoder44k("cpu", None)
    hp = runtime.hparams(upstream)
    assert (hp.data.sampling_rate, hp.data.hop_length, hp.model.content_encoder_type, hp.model.spk_encoder_type) == (24000, 320, "spin", "ECAPA2SpeakerEncoder16k")
    assert hp.data.use_lang_emb and hp.data.num_langs == 11 and hp.model.post_content_encoder_type == "vits-encoder-with-uv-emb"
    model = runtime.build_generator(upstream, hp, _asset_root(tmp_path), None, torch.device("cpu"))
    counts = {part: sum(p.numel() for p in getattr(model, part).parameters()) for part in ("enc_p", "enc_q", "flow", "dec")}
    assert counts == {"enc_p": 7_081_728, "enc_q": 8_454_528, "flow": 8_294_016, "dec": 7_112_960}
    assert sum(p.numel() for p in model.c_model.parameters()) == 94_370_944
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 30_943_232
    assert model.gin_channels == 192
    discriminator = runtime.build_discriminator(upstream, hp, torch.device("cpu"))
    assert type(discriminator).__name__ == "MultiPeriodDiscriminator"


def test_release_pickle_loads_weights_only_with_inert_omegaconf(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    omegaconf = pytest.importorskip("omegaconf")
    from arrietty.freesvc_assets import load_release

    optim = {"param_groups": [{"betas": omegaconf.OmegaConf.create([0.8, 0.99]), "params": [0]}], "state": {}}
    torch.save({"model": {"enc_p.pre.weight": torch.ones(2)}, "optimizer": optim, "epoch": 14, "learning_rate": 2e-4}, tmp_path / "G.pth")
    with pytest.raises(Exception):
        torch.load(tmp_path / "G.pth", map_location="cpu", weights_only=True)
    loaded = load_release(tmp_path / "G.pth")
    assert torch.equal(loaded["model"]["enc_p.pre.weight"], torch.ones(2)) and loaded["epoch"] == 14
    betas = loaded["optimizer"]["param_groups"][0]["betas"]
    assert type(betas).__module__ == "omegaconf.listconfig" and not isinstance(betas, omegaconf.ListConfig)


def test_release_split_and_spin_renaming() -> None:
    from arrietty.freesvc_assets import hubert_name, split_release

    assert hubert_name("feature_extractor.conv_layers.0.0.weight") == "feature_extractor.conv_layers.0.conv.weight"
    assert hubert_name("feature_extractor.conv_layers.0.2.bias") == "feature_extractor.conv_layers.0.layer_norm.bias"
    assert hubert_name("feature_extractor.conv_layers.6.0.weight") == "feature_extractor.conv_layers.6.conv.weight"
    assert hubert_name("layer_norm.weight") == "feature_projection.layer_norm.weight"
    assert hubert_name("post_extract_proj.bias") == "feature_projection.projection.bias"
    assert hubert_name("encoder.pos_conv.0.weight_g") == "encoder.pos_conv_embed.conv.parametrizations.weight.original0"
    assert hubert_name("encoder.layers.11.self_attn.k_proj.weight") == "encoder.layers.11.attention.k_proj.weight"
    assert hubert_name("encoder.layers.3.self_attn_layer_norm.bias") == "encoder.layers.3.layer_norm.bias"
    assert hubert_name("encoder.layers.3.fc2.weight") == "encoder.layers.3.feed_forward.output_dense.weight"
    assert hubert_name("encoder.layers.3.final_layer_norm.weight") == "encoder.layers.3.final_layer_norm.weight"
    assert hubert_name("encoder.layer_norm.bias") == "encoder.layer_norm.bias"
    assert hubert_name("label_embs_concat") is None and hubert_name("mask_emb") is None
    state = {"enc_p.pre.weight": 1, "dec.conv_post.weight": 2, "speaker_encoder.speaker_encoder.conv_1.0.weight": 3,
             "c_model.model.encoder.model.encoder.layers.0.fc1.bias": 4, "c_model.model.encoder.model.label_embs_concat": 5,
             "c_model.model.pred_head.layers.0.weight": 6, "c_model.model.loss_module.codebook.weight": 7}
    synthesizer, speaker, content, dropped = split_release(state)
    assert set(synthesizer) == {"enc_p.pre.weight", "dec.conv_post.weight"} and speaker == {"conv_1.0.weight": 3}
    assert content == {"encoder.layers.0.feed_forward.intermediate_dense.bias": 4} and len(dropped) == 3
    with pytest.raises(RuntimeError, match="unexpected"):
        split_release({"emb_g.weight": 0})


def test_harvest_track_is_continuous_and_frame_aligned() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyworld")
    from arrietty.training.freesvc_runtime import harvest_f0

    rate = 24000
    t = np.arange(rate) / rate
    tone = sum(0.3 / k * np.sin(2 * np.pi * 220 * k * t) for k in range(1, 9))  # a harmonic tone, as a voice is
    audio = np.concatenate([tone, np.zeros(rate // 2), tone]).astype(np.float32)
    f0 = harvest_f0(audio)
    assert f0.shape == (len(audio) // 320,)
    assert (f0 > 0).all()  # unvoiced frames are interpolated, never zero
    assert abs(float(np.median(f0)) - 220) < 3


@pytest.mark.parametrize(
    ("voiced", "expected"),
    [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([100.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
        ([0.0, 100.0, 0.0], [100.0, 100.0, 100.0]),
        ([0.0, 0.0, 100.0], [100.0, 100.0, 100.0]),
        ([100.0, 0.0, 200.0], [100.0, 150.0, 200.0]),
    ],
)
def test_harvest_sparse_voiced_frames(monkeypatch, voiced, expected) -> None:
    import numpy as np

    from arrietty.training.freesvc_runtime import harvest_f0

    def harvest(wav, *, fs, f0_floor, f0_ceil, frame_period):
        assert wav.shape == (960,) and fs == 24000 and frame_period == pytest.approx(1000 * 320 / 24000)
        assert f0_floor < f0_ceil
        return np.array(voiced), np.arange(3) * 320 / 24000

    def stonemask(wav, f0, timestamps, sampling_rate):
        assert wav.shape == (960,) and len(timestamps) == 3 and sampling_rate == 24000
        return f0

    monkeypatch.setitem(sys.modules, "pyworld", SimpleNamespace(harvest=harvest, stonemask=stonemask))
    result = harvest_f0(np.zeros(960), sampling_rate=24000, hop=320)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5)


def test_pitch_frames_and_collate_windows() -> None:
    torch = pytest.importorskip("torch")
    _need_runtime()
    from arrietty.training import freesvc_runtime as runtime
    from arrietty.training.freesvc_data import collate, pitch_frames, sampling_weights

    pitch = pitch_frames([100.0, 900.0, -5.0, 300.0], 4 * 320)
    assert pitch.shape == (1, 4) and pitch.tolist() == [[100.0, 800.0, 0.0, 300.0]]
    upstream = runtime.load_vendor(VENDOR)

    def clip(frames, speaker="v", language="english"):
        return {"spec": torch.arange(frames).float()[None].repeat(641, 1), "wav": torch.arange(frames * 320).float()[None] / 1e6,
                "pitch": torch.arange(frames).float()[None], "lang_id": 2, "speaker": speaker, "language": language}

    torch.manual_seed(0)
    batch = collate(upstream, [clip(300), clip(150)], 128, torch.device("cpu"))
    assert batch["spec"].shape == (2, 641, 128) and batch["y"].shape == (2, 1, 128 * 320) and batch["pitch"].shape == (2, 1, 128)
    assert torch.equal(batch["pitch"][:, 0], batch["spec"][:, 0])  # spectrogram and pitch share the window
    assert torch.allclose(batch["y"][:, 0, 0] * 1e6, batch["spec"][:, 0, 0] * 320)
    short = collate(upstream, [clip(60), clip(300)], 128, torch.device("cpu"))
    assert short["spec"].shape == (2, 641, 59)  # the shortest item sets the window
    weights = sampling_weights([clip(10, "a"), clip(10, "a"), clip(10, "b")])
    assert float(weights[2]) > float(weights[0])


def test_target_voice_choice() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.freesvc import target_voice

    voices = {"v": torch.ones(192)}
    spk, origin, name = target_voice(None, SimpleNamespace(reference_path=None, speaker=""), voices, None)
    assert origin == "adapter voice v" and name == "v" and float(spk[0]) == 1.0
    with pytest.raises(ConfigError, match="not one of"):
        target_voice(None, SimpleNamespace(reference_path=None, speaker="w"), voices, None)
    with pytest.raises(ConfigError, match="required"):
        target_voice(None, SimpleNamespace(reference_path=None, speaker=""), dict(voices, w=torch.zeros(192)), None)


def test_source_pitch_applies_clip_factor_and_key() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyworld")
    from arrietty.training.freesvc import source_pitch

    rate = 24000
    audio = sum(0.3 / k * np.sin(2 * np.pi * 200 * k * np.arange(rate) / rate) for k in range(1, 9)).astype(np.float32)
    base = source_pitch(audio, 0.0, 1.0)
    up = source_pitch(audio, 12.0, 0.5)
    assert base.shape == (1, 1, round(rate / 320))
    assert np.allclose(up.numpy(), base.numpy(), rtol=1e-5)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import freesvc as backend

    assert backend.READINESS["non_commercial"] is True
    assert "precision" in backend.RUNTIME_FLAGS["unsupported"]
    assert backend_attribute("freesvc", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/freesvc.py", "src/arrietty/configs/freesvc.py", "src/arrietty/assets/freesvc.py",
                 "src/arrietty/training/freesvc.py", "src/arrietty/training/freesvc_data.py", "src/arrietty/training/freesvc_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name


@pytest.mark.parametrize("batch_size", [1, 2])
def test_frozen_ecapa_keeps_scripted_batchnorm_and_dropout_in_eval(tmp_path: Path, batch_size: int) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from arrietty.freesvc_assets import ECAPA_TORCHSCRIPT
    from arrietty.training.freesvc_runtime import _encoder_classes

    class ScriptedSpeaker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input = torch.nn.Linear(1, 128)
            self.norm = torch.nn.BatchNorm1d(128)
            self.dropout = torch.nn.Dropout(0.75)
            self.output = torch.nn.Linear(128, 192)

        def forward(self, x):
            pooled = x.reshape(x.shape[0], -1).mean(dim=1, keepdim=True)
            return self.output(self.dropout(self.norm(self.input(pooled))))

    torch.jit.script(ScriptedSpeaker()).save(str(tmp_path / ECAPA_TORCHSCRIPT))
    _, speaker_class = _encoder_classes(tmp_path)
    speaker = speaker_class()
    for parameter in speaker.parameters():
        parameter.requires_grad_(False)  # SynthesizerTrn freezes this conditioning encoder.
    parent = torch.nn.Module()
    parent.add_module("speaker_encoder", speaker)
    parent.add_module("c_model", torch.nn.Dropout(0.5))
    parent.add_module("head", torch.nn.Linear(192, 1))
    discriminator = torch.nn.Linear(1, 1).train()
    before = {name: tensor.clone() for name, tensor in speaker.state_dict().items()}
    audio = torch.ones(batch_size, 1, 256)
    optimizer = torch.optim.AdamW(parent.head.parameters(), lr=0.01)
    head_before = parent.head.weight.detach().clone()

    assert not speaker.training and not speaker.model.training
    for mode in (True, False, True):
        assert parent.train(mode) is parent
        assert parent.training == parent.head.training == parent.c_model.training == mode
        assert discriminator.training
        assert not speaker.training and not speaker.model.norm.training and not speaker.model.dropout.training
        embedding = speaker(audio)
        assert embedding.shape == (batch_size, 192) and torch.isfinite(embedding).all()
        assert torch.equal(embedding, speaker(audio))  # Frozen dropout must not randomize conditioning.
        optimizer.zero_grad()
        parent.head(embedding).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parent.head.parameters())
        optimizer.step()
        assert all(p.grad is None for p in speaker.parameters())
        assert all(torch.equal(tensor, before[name]) for name, tensor in speaker.state_dict().items())
    assert not torch.equal(parent.head.weight, head_before)
