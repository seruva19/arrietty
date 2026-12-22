"""Tests for the AnyAccomp backend.

Pinned here: the vendored tree imports without leaking its generic package names (`anyaccomp`, `models`) or losing to
installed ones, the restated decoder keeps the checkpoint's parameter names, the JSON5 configuration reads as upstream's
values, clip windowing and batching, config validation, and every downloaded file's digest. None of it needs the
checkpoints.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "AnyAccomp"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.anyaccomp_assets import CODE, FLOW, REPO, VOCODER, VQ

    assert len(REPO[1]) == 40 and len(CODE[1]) == 40
    for _, size, sha in (FLOW, VQ, VOCODER):
        assert size > 1_000_000 and len(sha) == 64


def test_vendored_files_are_the_upstream_copies() -> None:
    expected = {
        "LICENSE": "6d14f6df17ca2ef11a31cf2cab9a8845f816a8a2e5f0e25fe99b48c8015c2352",
        "anyaccomp/fmt_model.py": "9b1b214c5a2cac737db1561207c0714b17f869c33975a4b74d69de3de467806e",
        "anyaccomp/llama_nar.py": "af1e57271b210bc8fc58823ed1e673e80140ea7cc111555fd9b5c03499a8ad2b",
        "config/flow_matching.json": "55f58d291632453de8eb5802e332231840ea843d485ef324af9a6bafa30992ea",
        "config/vocoder.json": "3ac9c8b9e5d8c3463da6ecc67f7bc7fdee1bd0391e5d72271c9ad87ee4a7487f",
        "models/codec/coco/rep_coco_model.py": "9b799414f888081d258d31b09a3d737c10c8354b02c342bf90e3c2d96667ca36",
        "models/codec/amphion_codec/vocos.py": "9bedc07a7685161d0f5e916925bd19a3aa2809aa97de1c5bbc8fa508e7ea4712",
        "models/codec/melvqgan/melspec.py": "b4806cce4414549ade926cf5e63de20a22787e034374a5a4e13038b2eaab215c",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert not (VENDOR / "anyaccomp" / "inference_utils.py").exists() and not (VENDOR / "gradio_app.py").exists()


def test_json5_configuration_reads_upstream_values() -> None:
    from arrietty.config_anyaccomp import CHROMA_BINS, HOP_SIZE, N_FFT, N_MELS, SAMPLE_RATE
    from arrietty.training.anyaccomp_runtime import read_json5

    flow = read_json5(VENDOR / "config" / "flow_matching.json")
    vocoder = read_json5(VENDOR / "config" / "vocoder.json")
    fm = flow.model.flow_matching_transformer
    assert (fm.hidden_size, fm.num_layers, fm.num_heads, fm.vocab_size, fm.mel_dim) == (1024, 10, 16, 512, 128)
    assert fm.cfg_scale == 0.2 and fm.prompt_prob == 0.0 and fm.time_scheduler == "cos" and fm.sigma == 1e-5
    pre = flow.preprocess
    assert (pre.sample_rate, pre.hop_size, pre.n_fft, pre.num_mels) == (SAMPLE_RATE, HOP_SIZE, N_FFT, N_MELS)
    assert flow.model.coco.chromagram_dim == CHROMA_BINS and flow.model.coco.codebook_size == 512
    assert (vocoder.preprocess.hop_size, vocoder.preprocess.mel_mean, vocoder.preprocess.mel_var) == (HOP_SIZE, pre.mel_mean, pre.mel_var)


def _config(run_mode="generate", manifest=None, **section):
    from arrietty.config_anyaccomp import AnyAccompConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant="anyaccomp"),
                           dataset=SimpleNamespace(manifest_csv=manifest), anyaccomp=AnyAccompConfig(**section))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_anyaccomp import AnyAccompConfig, validate_anyaccomp_config

    validate_anyaccomp_config(_config())
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_anyaccomp_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="clip_seconds"):
        validate_anyaccomp_config(_config(clip_seconds=45.0))
    with pytest.raises(ConfigError, match="loss"):
        validate_anyaccomp_config(_config(loss="huber"))
    with pytest.raises(ConfigError, match="condition_path"):
        validate_anyaccomp_config(_config(condition_path=tmp_path / "missing.wav"))
    parsed = AnyAccompConfig.from_dict({"condition_path": "vocals.wav", "steps": "32", "write_mixture": False}, base_dir=tmp_path)
    assert parsed.condition_path == (tmp_path / "vocals.wav").resolve() or parsed.condition_path == tmp_path / "vocals.wav"
    assert parsed.steps == 32 and parsed.write_mixture is False and parsed.cfg_scale == 3.0


def test_windows_are_whole_frames_and_keep_a_long_remainder() -> None:
    from arrietty.training.anyaccomp_data import windows

    # 24 kHz, hop 480: 10 s = 500 frames; 25.3 s -> two 10 s clips and a 5.3 s remainder
    spans = windows(int(25.3 * 24000), 10.0)
    assert spans[:2] == [(0, 240000), (240000, 480000)] and spans[2][0] == 480000
    assert (spans[2][1] - spans[2][0]) % 480 == 0 and spans[2][1] <= int(25.3 * 24000)
    assert windows(int(22.9 * 24000), 10.0) == [(0, 240000), (240000, 480000)]  # 2.9 s remainder dropped
    assert windows(24000 * 2, 10.0) == []


def test_manifest_rows_need_both_stems(tmp_path: Path) -> None:
    from arrietty.training.anyaccomp_data import read_pairs

    (tmp_path / "v.wav").write_bytes(b"x")
    (tmp_path / "a.wav").write_bytes(b"x")
    manifest = tmp_path / "m.csv"
    manifest.write_text("vocal_path,accompaniment_path\nv.wav,a.wav\n", encoding="utf-8")
    pairs = read_pairs(_config(run_mode="train", manifest=manifest))
    assert pairs[0]["condition"] == (tmp_path / "v.wav").resolve() and pairs[0]["accompaniment"] == (tmp_path / "a.wav").resolve()
    manifest.write_text("vocal_path,accompaniment_path\nv.wav,missing.wav\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a file"):
        read_pairs(_config(run_mode="train", manifest=manifest))
    manifest.write_text("vocals,accompaniment_path\nv.wav,a.wav\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="lacks the columns"):
        read_pairs(_config(run_mode="train", manifest=manifest))


def test_collate_masks_padding() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.anyaccomp_data import collate

    clips = [{"mel": torch.ones(10, 128), "codes": torch.full((10,), 7)}, {"mel": torch.ones(6, 128), "codes": torch.full((6,), 3)}]
    batch = collate(clips, "cpu")
    assert batch["mel"].shape == (2, 10, 128) and float(batch["mel"][1, 6:].abs().sum()) == 0.0
    assert batch["mask"].tolist()[1] == [1.0] * 6 + [0.0] * 4 and batch["codes"][1, :6].tolist() == [3] * 6


def test_the_tree_imports_without_leaking_its_package_names(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    for name in ("einops", "librosa", "scipy", "torchaudio", "pyworld"):
        pytest.importorskip(name)
    from arrietty.training import anyaccomp_runtime as runtime

    impostor = types.ModuleType("models")
    impostor.__file__ = str(tmp_path / "models" / "__init__.py")
    sys.modules["models"] = impostor
    try:
        runtime._LOADED.clear()
        upstream = runtime.load_vendor(VENDOR)
        assert upstream.FlowMatchingTransformerConcat.__module__ == "anyaccomp.fmt_model"
        assert sys.modules["models"] is impostor and "anyaccomp" not in sys.modules and "anyaccomp.llama_nar" not in sys.modules
        with runtime.activated(upstream):
            assert sys.modules["models"] is not impostor
            flow = upstream.FlowMatchingTransformerConcat(cfg=upstream.flow_config.model.flow_matching_transformer)
            coco = upstream.CocoStyle(cfg=upstream.flow_config.model.coco, construct_only_for_quantizer=True)
        assert sys.modules["models"] is impostor
    finally:
        sys.modules.pop("models", None)
    names = set(flow.state_dict())
    # the checkpoint's names, read from the release under transformers 4.47.1
    for key in ("vocal_mel_proj.0.weight", "diff_estimator.layers.9.self_attn.o_proj.weight", "diff_estimator.layers.0.mlp.gate_proj.weight",
                "diff_estimator.layers.0.input_layernorm.to_weight.bias", "diff_estimator.norm.to_weight.weight",
                "diff_estimator.mel_out_mlp.2.bias", "repa_proj.4.weight"):
        assert key in names, key
    assert len(names) == 137 and sum(p.numel() for p in flow.parameters()) == 219_394_176
    assert not any(k.startswith(("decoder.", "chromagram_output_layer.")) for k in coco.state_dict())
    # a padded frame changes nothing on the valid frames: the key mask holds
    torch.manual_seed(0)
    x, t, codes = torch.randn(1, 12, 128), torch.rand(1), torch.randint(0, 512, (1, 12))
    mask = torch.ones(1, 12)
    with torch.no_grad():
        cond = flow.vocal_mel_proj(codes)
        full = flow.diff_estimator(x[:, :8], t, mask[:, :8], cond[:, :8])
        mask[:, 8:] = 0
        padded = flow.diff_estimator(x, t, mask, cond)
    assert torch.allclose(full, padded[:, :8], atol=1e-5)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import anyaccomp as backend

    assert backend_attribute("anyaccomp", "READINESS") is backend.READINESS
    assert "CC BY 4.0" in backend.READINESS["terms"]


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/anyaccomp.py", "src/arrietty/configs/anyaccomp.py", "src/arrietty/assets/anyaccomp.py",
                 "src/arrietty/training/anyaccomp.py", "src/arrietty/training/anyaccomp_data.py", "src/arrietty/training/anyaccomp_runtime.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text and "PLACEHOLDER" not in text, name
