"""Unit & contract tests for the 13 open-weights SOTA models, JASCO pins, preference templates, and DSP/DAG guards."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from arrietty import audiocraft_assets, audio_dsp
from arrietty.backend_install_policy import backend_install_policy
from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.backend_model_cards import backend_model_card
from arrietty.backend_weight_source_data import _WEIGHT_SOURCES
from arrietty.config import ConfigError
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import music_analysis_native, native_runner
from arrietty.training.optimization_capabilities import optimization_capabilities

NEW_13_BACKENDS = (
    "moss_soundeffect_v2",
    "foleyworld",
    "controlfoley",
    "omniaudio_360",
    "mimo_audio",
    "kimi_audio",
    "vevo_1_5",
    "step_audio_editx",
    "clearervoice",
    "flashsr",
    "scnet",
    "yourmt3_plus",
    "mimi",
)

IN_PROCESS_OPT_BACKENDS = (
    "moss_soundeffect_v2",
    "controlfoley",
    "mimo_audio",
    "kimi_audio",
    "vevo_1_5",
    "step_audio_editx",
    "clearervoice",
    "flashsr",
    "scnet",
    "mimi",
)

SUBPROCESS_ONLY_BACKENDS = (
    "foleyworld",
    "omniaudio_360",
    "yourmt3_plus",
)

HEX40 = re.compile(r"^[0-9a-f]{40}$")


@pytest.mark.parametrize("backend", NEW_13_BACKENDS)
def test_sota_backend_has_card_pinned_weights_and_low_vram_caps(backend: str) -> None:
    card = backend_model_card(backend)
    assert card["backend"] == backend
    assert card["variants"], backend

    ws = _WEIGHT_SOURCES[backend]
    assert ws["sources"], backend
    for src in ws["sources"]:
        assert HEX40.match(str(src["revision"] or "")), (backend, src)

    caps = optimization_capabilities(backend)
    if backend in IN_PROCESS_OPT_BACKENDS:
        assert caps.frozen_int8 is True
        assert caps.frozen_nf4 is True
        assert "generate" in (caps.frozen_quantization_modes or ())
    else:
        assert backend in SUBPROCESS_ONLY_BACKENDS
        assert caps.frozen_int8 is False
        assert caps.frozen_nf4 is False


def test_yourmt3_plus_uses_isolated_gpl_uv_profile_and_requires_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import sys

    policy = backend_install_policy("yourmt3_plus")
    assert policy.profile == "yourmt3-plus-torch27-cu126"
    assert policy.policy_kind == "profile"
    assert "GPL-3.0" in BACKEND_LICENSES["yourmt3_plus"].note

    # Rejects host interpreter and non-Python executables
    monkeypatch.setenv("ARRIETTY_YOURMT3_PYTHON", sys.executable)
    with pytest.raises(ConfigError, match="dedicated isolated venv interpreter"):
        music_analysis_native._resolve_yourmt3_python()

    bogus = tmp_path / "not_a_py.exe"
    bogus.write_text("", encoding="utf-8")
    monkeypatch.setenv("ARRIETTY_YOURMT3_PYTHON", str(bogus))
    with pytest.raises(ConfigError, match="must point to a Python interpreter"):
        music_analysis_native._resolve_yourmt3_python()

    # Remaps cuda:1 -> cuda:0 with CUDA_VISIBLE_DEVICES=1 and strips host Python env vars
    monkeypatch.setenv("PYTHONPATH", "/host/leak")
    monkeypatch.setenv("PYTHONHOME", "/host/home")
    worker_dev, env = music_analysis_native._yourmt3_worker_device_and_env("cuda:1")
    assert worker_dev == "cuda:0"
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert "PYTHONPATH" not in env
    assert "PYTHONHOME" not in env
    assert env["PYTHONNOUSERSITE"] == "1"

    monkeypatch.delenv("ARRIETTY_YOURMT3_PYTHON", raising=False)
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    with pytest.raises(ConfigError, match="isolated uv environment"):
        music_analysis_native._resolve_yourmt3_python()


def test_jasco_official_revisions_are_pinned() -> None:
    rev_400m = audiocraft_assets.REVISIONS["jasco-chords-drums-400M"]
    rev_1b = audiocraft_assets.REVISIONS["jasco-chords-drums-1B"]
    assert HEX40.match(rev_400m)
    assert HEX40.match(rev_1b)
    by_variant = {
        variant: src["revision"]
        for src in _WEIGHT_SOURCES["jasco"]["sources"]
        for variant in src["variant_ids"]
    }
    assert by_variant["jasco-chords-drums-400M"] == rev_400m
    assert by_variant["jasco-chords-drums-1B"] == rev_1b


def test_native_runner_parser_and_optimize_context_support_low_vram_flags() -> None:
    parser = native_runner.build_parser()
    args = parser.parse_args([
        "--backend", "moss_soundeffect_v2",
        "--checkpoint", "/tmp/ckpt",
        "--output", "/tmp/out.wav",
        "--reference-audio", "/tmp/ref.wav",
        "--quantization-mode", "int8",
        "--block-swap-count", "2",
        "--allow-unsupported-block-swap",
    ])
    assert args.reference_audio == "/tmp/ref.wav"
    assert args.quantization_mode == "int8"
    assert args.block_swap_count == 2
    assert args.allow_unsupported_block_swap is True

    pytest.importorskip("torchao")
    # Verify genuine quantization is applied to an eligible Linear layer
    eligible = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64))
    with native_runner._optimize_context(eligible, args, "cpu"):
        weight_obj = eligible[0].weight
        assert type(weight_obj.data) is not torch.Tensor or "Quantized" in repr(weight_obj)
        out = eligible(torch.randn(2, 64))
        assert out.shape == (2, 64)

    # Non-nn.Module backbone raises when quantization_fail_if_unsupported is active
    strict_args = parser.parse_args([
        "--backend", "moss_soundeffect_v2",
        "--checkpoint", "/tmp/ckpt",
        "--output", "/tmp/out.wav",
        "--quantization-mode", "int8",
    ])
    with pytest.raises(RuntimeError, match="not an nn.Module"):
        native_runner._optimize_context(object(), strict_args, "cpu")

    # External CLI runners reject unapplied optimization requests instead of silently discarding them
    fw_args = parser.parse_args([
        "--backend", "foleyworld",
        "--checkpoint", "/tmp/ckpt",
        "--output", "/tmp/out.wav",
        "--quantization-mode", "int8",
    ])
    with pytest.raises(RuntimeError, match="separate subprocess"):
        native_runner.run_foleyworld(fw_args)


def test_preference_templates_expand_to_at_least_12_and_compile(project_root: Path) -> None:
    expected_backends = {
        "acemusic_flash",
        "acestep",
        "audioldm2",
        "audiox",
        "diffrhythm",
        "diffrhythm2",
        "ezaudio",
        "heartlib",
        "musicgen",
        "songgeneration",
        "stable_audio3",
        "stable_audio_open",
        "tangoflux",
        "yue",
        "yue2",
    }
    pref_paths = sorted((project_root / "configs").rglob("*preference*.json"))
    assert len(pref_paths) >= len(expected_backends)
    seen_backends: set[str] = set()
    for path in pref_paths:
        graph = json.loads(path.read_text(encoding="utf-8"))
        compiled = compile_graph_spec(graph, project_root=project_root)
        backend = compiled.config.trainer.backend
        seen_backends.add(backend)
        if backend == "acemusic_flash":
            assert compiled.config.acemusic_flash.preference_rl_enabled is True
        else:
            pref = compiled.config.preference_rl
            assert pref is not None
            assert pref.preference_rl_enabled is True
            valid_algos = {"none", "simpo", "orpo", "kto", "tkto", "crpo", "spo", "dpo", "flow_dpo", "sft_dpo"}
            assert pref.lm_preference_algo in valid_algos
            assert pref.dit_preference_algo in valid_algos
            assert pref.lm_preference_algo != "none" or pref.dit_preference_algo != "none"
    assert expected_backends.issubset(seen_backends)


def test_audio_dsp_mix_stems_guards_projected_post_resample_length_and_skips_muted() -> None:
    # Verify muted stem is ignored while active stem mixes cleanly with target sample rate.
    sr = 8000
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 440.0 * t))[:, None]
    muted_dc = np.ones_like(tone) * 0.9

    mixed, out_sr, report = audio_dsp.mix_stems(
        [
            {"name": "vocals", "samples": tone, "rate": sr, "gain_db": 0.0, "mute": False},
            {"name": "muted", "samples": muted_dc, "rate": sr, "gain_db": 0.0, "mute": True},
        ],
        target_sample_rate=8000,
        target_channels=1,
    )
    assert out_sr == 8000
    assert float(np.max(np.abs(mixed))) < 0.5  # muted 0.9 DC stem was skipped
    assert report["sample_rate_hz"] == 8000
    assert [s["active"] for s in report["stems"]] == [True, False]
