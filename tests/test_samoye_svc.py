"""Tests for the SaMoye-SVC backend.

Pinned here: every downloaded file's digest and the vendored copies; the tree imports under its own names without leaking
`vits`, `speaker`, `prepare` or `sys.path` entries, and builds without reading `best_model.pth.tar`; the release pickle's
OmegaConf objects load as inert stand-ins; Whisper's kept blocks; and the data path restated from upstream (peak
normalisation, stream alignment, windows, bucket sampler, collate, conversion chunks). None of it needs the checkpoints.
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
VENDOR = ROOT / "vendor" / "SaMoyeSVC"
RUNTIME_IMPORTS = ("torch", "librosa", "omegaconf", "fsspec", "pyworld", "transformers", "scipy", "soundfile", "tqdm")


def _need_runtime() -> None:
    for name in RUNTIME_IMPORTS:
        pytest.importorskip(name)


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.samoye_svc_assets import CODE, CREPE_PIN, HUBERT_PIN, MODEL_PIN, MODEL_REPO, WHISPER_PIN

    for repo in (CODE, MODEL_REPO):
        assert len(repo[1]) == 40
    for _, size, sha in (MODEL_PIN, WHISPER_PIN, HUBERT_PIN, CREPE_PIN):
        assert size > 10_000_000 and len(sha) == 64


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    expected = {
        "LICENSE": "53d436442f3860d16379daf86641e7394388b1cb7dcf35fb39d5564455d7adbc",
        "configs/sovits_spk_1700h.yaml": "11a2b9439d9278779b0b64297814de0f6805afb960089214b2d87c009debc2dc",
        "vits/models.py": "3da90cba320170ca1d0c5a0e2f936b2650cf7d5de3a75d382a025febc9800f52",
        "vits_decoder/generator.py": "1805210c5a0001272f8b2dc8ba0a7a91b58103e8f635cc6614f4f4ec8109a940",
        "vits_extend/stft_loss.py": "743e70bf3f8f2d81395dfa5f8bc8ec63b3cd8e15bdb2adcd262bf571520afa25",
        "whisper_svc/model.py": "fb31ba9d9e4edec4a109d5852dcf443500e81687b2cf64a087c5160fd4a9b9a9",
        "hubert/hubert_model.py": "7307a7eb35276967ce068b59044d58a5158c4112bd884dd3e568a8519f079537",
        "speaker/models/lstm.py": "edcd94b9969383cde2ffbc7539e6e2abc44c8ae8ad08df7ddb821366ad8bfd1d",
        "prepare/preprocess_speaker.py": "0880d45b30f4ab8f8f31ef9969333aea9cc8488c34252869335c1fceab91e470",
        "speaker_pretrain/config.json": "eb5d98438cb48e6fcc3c068f21d88bc3c9a5d8b5f3afb3203052a81f1b879647",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert not (VENDOR / "speaker_pretrain" / "best_model.pth.tar").exists()
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()


def _config(variant="samoye-spk-1700h-0020", **section):
    from arrietty.config_samoye_svc import SaMoyeSVCConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), samoye_svc=SaMoyeSVCConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_samoye_svc import validate_samoye_svc_config

    validate_samoye_svc_config(_config())
    with pytest.raises(ConfigError, match="max_frames"):
        validate_samoye_svc_config(_config(max_frames=150))
    with pytest.raises(ConfigError, match="key_shift"):
        validate_samoye_svc_config(_config(key_shift=30))
    with pytest.raises(ConfigError, match="variant"):
        validate_samoye_svc_config(_config(variant="sovits5.0"))


def test_the_tree_imports_in_isolation_and_builds_without_best_model() -> None:
    torch = pytest.importorskip("torch")
    _need_runtime()
    from arrietty.training import samoye_svc_runtime as runtime

    path_before = list(sys.path)
    runtime._LOADED.clear()
    upstream = runtime.load_vendor(VENDOR)
    assert sys.path == path_before
    for name in ("vits", "vits.models", "vits_decoder", "speaker", "prepare", "whisper_svc", "hubert"):
        assert name not in sys.modules, name
    assert upstream.models.SpkEncoderHelper is upstream.SpeakerEncoderHelper
    hp = runtime.hparams(upstream)
    generator = runtime.build_generator(upstream, hp, None, torch.device("cpu"))
    assert sum(p.numel() for p in generator.parameters()) == 39_012_852
    assert sum(v.numel() for v in generator.state_dict().values()) == 39_015_048  # with the NSF merge and anti-alias filter buffers
    assert sum(v.numel() for k, v in generator.state_dict().items() if k.startswith("spk_encoder_helper.")) == 9_504_768
    assert len(generator.state_dict()) == 1032
    discriminator = runtime.build_discriminator(upstream, hp, None, torch.device("cpu"))
    assert sum(p.numel() for p in discriminator.parameters()) == 23_460_708
    infer = runtime.build_generator(upstream, hp, generator.state_dict(), torch.device("cpu"), infer=True)
    assert set(infer.state_dict()) <= set(generator.state_dict())


def test_release_pickle_loads_weights_only_with_inert_omegaconf(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    omegaconf = pytest.importorskip("omegaconf")
    from arrietty.samoye_svc_assets import load_release

    optim = {"param_groups": [{"betas": omegaconf.OmegaConf.create([0.8, 0.99]), "params": [0]}], "state": {}}
    torch.save({"model_g": {"w": torch.ones(2)}, "model_d": {"v": torch.zeros(1)}, "optim_g": optim, "step": 3, "epoch": 1, "hp_str": "x"},
               tmp_path / "release.pt")
    with pytest.raises(Exception):
        torch.load(tmp_path / "release.pt", map_location="cpu", weights_only=True)
    loaded = load_release(tmp_path / "release.pt")
    assert torch.equal(loaded["model_g"]["w"], torch.ones(2)) and loaded["step"] == 3
    betas = loaded["optim_g"]["param_groups"][0]["betas"]
    assert type(betas).__module__ == "omegaconf.listconfig" and not isinstance(betas, omegaconf.ListConfig)


def test_whisper_keeps_the_first_24_encoder_blocks() -> None:
    from arrietty.samoye_svc_assets import whisper_encoder_state

    checkpoint = {"model_state_dict": {"encoder.conv1.weight": 1, "encoder.blocks.0.mlp.0.weight": 2, "encoder.blocks.23.attn.key.weight": 3,
                                       "encoder.blocks.24.attn.key.weight": 4, "encoder.blocks.31.mlp_ln.bias": 5, "encoder.ln_post.weight": 6,
                                       "decoder.token_embedding.weight": 7}}
    kept, dropped = whisper_encoder_state(checkpoint)
    assert set(kept) == {"conv1.weight", "blocks.0.mlp.0.weight", "blocks.23.attn.key.weight", "ln_post.weight"}
    assert len(dropped) == 3


def test_peak_normalisation_and_stream_alignment() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training.samoye_svc_data import align, normalised_int16

    wav = normalised_int16(np.array([0.0, -0.5, 0.25], dtype=np.float32))
    assert wav.dtype == np.int16 and int(wav[1]) == -19660
    with pytest.raises(ConfigError, match="silent"):
        normalised_int16(np.zeros(4, dtype=np.float32))
    aligned = align(np.ones(120, dtype=np.float32), np.ones((58, 256), dtype=np.float32), np.ones((61, 1280), dtype=np.float32),
                    torch.ones(513, 125), torch.ones(1, 125 * 320))
    assert aligned["frames"] == 114  # min(120 pitch, 116 - 2 HuBERT, 122 - 2 Whisper)
    assert aligned["ppg"].shape == (114, 1280) and aligned["spec"].shape == (513, 114) and aligned["wav"].shape == (1, 114 * 320)


def test_windows_collate_and_bucket_sampler() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.samoye_svc_data import bucket_batches, collate, sample_item

    def clip(frames, use):
        return {"frames": frames, "use": use, "spec": torch.arange(frames).float()[None].repeat(513, 1), "wav": torch.zeros(1, frames * 320),
                "ppg": torch.zeros(frames, 1280), "vec": torch.zeros(frames, 256), "pit": torch.arange(frames).float(), "mel": torch.zeros(50, 80),
                "speaker": "v"}

    item = sample_item(clip(600, 400), random.Random(1))
    assert item["ppg"].shape == (400, 1280) and item["wav"].shape == (1, 128_000)
    assert float(item["pit"][0]) == float(item["spec"][0, 0]) and float(item["pit"][0]) <= 199
    short = sample_item(clip(180, 179), random.Random(1))
    assert short["pit"].shape == (179,)  # a clip one frame longer than its window starts at 0
    batch = collate([short, item], torch.device("cpu"))
    assert batch["spec_l"].tolist() == [400, 179] and batch["ppg_l"].dtype == torch.float32
    assert batch["ppg"].shape == (2, 400, 1280) and batch["audio"].shape == (2, 1, 128_000) and len(batch["mels"]) == 2

    batches = bucket_batches([120, 200, 350, 400, 150], 2, epoch=1)
    assert sorted(sorted(b) for b in batches) == [[1, 1], [2, 3]]  # 120 and 150 never train
    assert bucket_batches([120, 150], 2, epoch=1) == []


def test_conversion_chunks_follow_svc_infer() -> None:
    from arrietty.training.samoye_svc import chunk_plan

    assert chunk_plan(2600) == [(0, 2510, 0, -3200), (2490, 2600, 3200, -1)]
    assert chunk_plan(1200) == [(0, 1200, 0, -1)]


def test_target_voice_choice() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.samoye_svc import target_voice

    voices = {"v": torch.ones(256)}
    spk, origin = target_voice(None, None, SimpleNamespace(reference_path=None, speaker=""), voices)
    assert origin == "adapter voice v" and float(spk[0]) == 1.0
    with pytest.raises(ConfigError, match="not one of"):
        target_voice(None, None, SimpleNamespace(reference_path=None, speaker="w"), voices)
    with pytest.raises(ConfigError, match="required"):
        target_voice(None, None, SimpleNamespace(reference_path=None, speaker=""), dict(voices, w=torch.zeros(256)))


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import samoye_svc as backend

    assert backend.READINESS["non_commercial"] is False
    assert backend_attribute("samoye_svc", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/samoye_svc.py", "src/arrietty/configs/samoye_svc.py", "src/arrietty/assets/samoye_svc.py",
                 "src/arrietty/training/samoye_svc.py", "src/arrietty/training/samoye_svc_data.py", "src/arrietty/training/samoye_svc_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
