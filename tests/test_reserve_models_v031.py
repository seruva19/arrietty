"""Contract and runtime tests for the additional v0.3.1 backends (165 total)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.backend_manifest import BACKEND_MANIFESTS
from arrietty.config_base import ConfigError
from arrietty.configs.audio_midi import STEMS
from arrietty.configs.io import load_run_config
from arrietty.configs.music_captioning import MAX_AUDIO_SECONDS, window_defaults
from arrietty.graph_compile import compile_graph_spec
from arrietty.model_backends.registry import all_backend_ids
from arrietty.training.audio_midi import _bands, deformer_preflight, generate_audio_midi
from arrietty.training.native_runner import DISPATCH, SUPPORTED_BACKENDS

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTENDED_SIX = (
    "deformer",
    "xcodec2",
    "stable_audio_open_small",
    "audio_flamingo_3",
    "qwen3_omni_30b",
    "prismaudio",
)


def test_catalog_reaches_165_with_all_six_extended_backends() -> None:
    ids = all_backend_ids()
    assert len(ids) == 172
    assert len(BACKEND_MANIFESTS) == 172
    for backend in EXTENDED_SIX:
        assert backend in ids
        assert backend in BACKEND_MANIFESTS


@pytest.mark.parametrize(
    ("backend", "status", "non_commercial", "gated"),
    [
        ("deformer", "non_commercial", True, True),
        ("xcodec2", "non_commercial", True, False),
        ("stable_audio_open_small", "conditional", False, True),
        ("audio_flamingo_3", "non_commercial", True, False),
        ("qwen3_omni_30b", "standard", False, False),
        ("prismaudio", "conditional", True, True),
    ],
)
def test_extended_backend_license_and_gating_flags(
    backend: str,
    status: str,
    non_commercial: bool,
    gated: bool,
) -> None:
    lic = BACKEND_LICENSES[backend]
    assert lic.status == status
    assert lic.non_commercial is non_commercial
    assert lic.gated is gated


def test_deformer_12_stems_cpu_separation_and_additivity(tmp_path: Path) -> None:
    expected_stems = (
        "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
        "wind", "pitched_perc", "keys", "sitar", "sfx", "strings",
    )
    assert STEMS["deformer"] == expected_stems

    rng = np.random.default_rng(7)
    audio = (rng.standard_normal((8000, 2)) * 0.1).astype(np.float32)
    stems = _bands(audio, 16000, expected_stems)
    assert set(stems) == set(expected_stems)
    assert float(np.max(np.abs(sum(stems.values()) - audio))) < 1e-4

    src_wav = tmp_path / "mix.wav"
    sf.write(src_wav, audio, 16000)
    cfg = load_run_config(REPO_ROOT / "configs" / "deformer" / "example.yaml")
    cfg.audio_midi.engine = "cpu"
    cfg.audio_midi.source_audio = src_wav
    cfg.eval.audio_output = tmp_path / "out" / "deformer.wav"

    generate_audio_midi(
        cfg,
        run_dir=tmp_path / "run",
        log_event=lambda *_a, **_kw: None,
        update_metrics=lambda *_a, **_kw: None,
    )
    for stem in expected_stems:
        stem_path = tmp_path / "out" / f"{stem}.wav"
        assert stem_path.is_file(), f"Missing stem WAV: {stem}"
    assert (tmp_path / "out" / "deformer.wav").is_file()


def test_deformer_preflight_requires_gated_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    def _missing(*_a, **_kw):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _missing)
    cfg = load_run_config(REPO_ROOT / "configs" / "deformer" / "example.yaml")
    cfg.trainer.checkpoints_dir = tmp_path / "empty_ckpt"
    cfg.audio_midi.native_checkpoint = None
    with pytest.raises(ConfigError, match="DeFormer is gated"):
        deformer_preflight(cfg)


def test_deformer_12stem_mixback_chain_compiles() -> None:
    chain_path = REPO_ROOT / "configs" / "deformer" / "workflow-chain-deformer-12stem-mixback.json"
    graph = json.loads(chain_path.read_text(encoding="utf-8"))
    compiled = compile_graph_spec(graph, project_root=REPO_ROOT)
    assert compiled is not None
    deformer_edges = [edge for edge in graph["edges"] if edge["source"] == "stems-inference"]
    edge_sources = {edge["source_port"] for edge in deformer_edges}
    edge_targets = {edge["target_port"] for edge in deformer_edges}
    assert edge_sources == set(STEMS["deformer"])
    assert edge_targets == set(STEMS["deformer"])


def test_xcodec2_native_requires_local_snapshot(tmp_path: Path) -> None:
    src_wav = tmp_path / "clip.wav"
    sf.write(src_wav, np.zeros((1600, 1), dtype=np.float32), 16000)
    cfg = load_run_config(REPO_ROOT / "configs" / "xcodec2" / "example.yaml")
    cfg.audio_midi.engine = "native"
    cfg.audio_midi.source_audio = src_wav
    cfg.audio_midi.native_checkpoint = tmp_path / "missing_xcodec2"
    with pytest.raises(ConfigError, match="xcodec2-hf"):
        generate_audio_midi(
            cfg,
            run_dir=tmp_path / "run",
            log_event=lambda *_a, **_kw: None,
            update_metrics=lambda *_a, **_kw: None,
        )


def test_native_runner_registers_stable_audio_open_small_and_prismaudio() -> None:
    assert "stable_audio_open_small" in SUPPORTED_BACKENDS
    assert "prismaudio" in SUPPORTED_BACKENDS
    assert callable(DISPATCH["stable_audio_open_small"])
    assert callable(DISPATCH["prismaudio"])

    args = SimpleNamespace(
        backend="prismaudio",
        variant="prismaudio_base",
        checkpoint="missing",
        prompt="rain",
        input="",
        upstream_source="",
        quantization_mode="none",
        block_swap_count=0,
        block_swap_resident_blocks=-1,
        block_swap_resident_fraction=1.0,
        allow_unsupported_quantization=False,
        allow_unsupported_block_swap=False,
        seed="42",
        device="cpu",
        output="out.wav",
    )
    with pytest.raises(RuntimeError, match="input video file"):
        DISPATCH["prismaudio"](args)


def test_captioner_window_defaults_for_af3_and_qwen3_omni() -> None:
    assert MAX_AUDIO_SECONDS["audio_flamingo_3"] == 600
    assert window_defaults("audio_flamingo_3") == {
        "window_sec": 600.0,
        "hop_sec": 600.0,
        "full_song_mode": True,
    }
    assert window_defaults("qwen3_omni_30b")["full_song_mode"] is True


def test_deformer_preflight_rejects_config_only_and_wrong_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    def _missing(*_a, **_kw):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _missing)
    cfg = load_run_config(REPO_ROOT / "configs" / "deformer" / "example.yaml")
    cfg.trainer.model_variant = "deformer_m"

    config_only = tmp_path / "config_only"
    config_only.mkdir()
    (config_only / "config.json").write_text("{}", encoding="utf-8")
    cfg.trainer.checkpoints_dir = config_only
    cfg.audio_midi.native_checkpoint = None
    with pytest.raises(ConfigError, match="DeFormer is gated"):
        deformer_preflight(cfg)

    wrong_dir = tmp_path / "wrong_variant"
    wrong_dir.mkdir()
    wrong_pt = wrong_dir / "deformer_s.pt"
    wrong_pt.write_bytes(b"stub")
    cfg.trainer.checkpoints_dir = wrong_dir
    with pytest.raises(ConfigError, match="DeFormer is gated"):
        deformer_preflight(cfg)
    cfg.audio_midi.native_checkpoint = wrong_pt
    with pytest.raises(ConfigError, match="DeFormer is gated"):
        deformer_preflight(cfg)

    good_pt = wrong_dir / "deformer_m.pt"
    good_pt.write_bytes(b"stub")
    cfg.audio_midi.native_checkpoint = None
    assert Path(deformer_preflight(cfg)) == good_pt


def test_deformer_native_uses_separator_and_load_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    import torch

    calls: dict[str, object] = {}

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    class _FakeSeparator:
        def __init__(self, model) -> None:
            calls["separator_model"] = model

        def separate(self, wav, sr: int):
            calls["separate_args"] = (tuple(wav.shape), sr)
            return {name: torch.zeros_like(wav) for name in STEMS["deformer"]}

    def _fake_load_model(ckpt_path: str, device: str = "cpu"):
        calls["load_model"] = (ckpt_path, device)
        return _FakeModel()

    fake_pkg = types.ModuleType("deformer")
    fake_pkg.load_model = _fake_load_model
    fake_pkg.Separator = _FakeSeparator
    monkeypatch.setitem(sys.modules, "deformer", fake_pkg)

    ckpt_pt = tmp_path / "deformer_m.pt"
    ckpt_pt.write_bytes(b"stub")
    src_wav = tmp_path / "mix.wav"
    sf.write(src_wav, np.zeros((4000, 2), dtype=np.float32), 22050)

    cfg = load_run_config(REPO_ROOT / "configs" / "deformer" / "example.yaml")
    cfg.trainer.device = "cpu"
    cfg.trainer.model_variant = "deformer_m"
    cfg.audio_midi.engine = "native"
    cfg.audio_midi.native_checkpoint = ckpt_pt
    cfg.audio_midi.source_audio = src_wav
    cfg.eval.audio_output = tmp_path / "out" / "deformer.wav"

    generate_audio_midi(
        cfg,
        run_dir=tmp_path / "run",
        log_event=lambda *_a, **_kw: None,
        update_metrics=lambda *_a, **_kw: None,
    )
    assert calls["load_model"] == (str(ckpt_pt), "cpu")
    assert calls["separate_args"] == ((2, 4000), 22050)
    assert (tmp_path / "out" / "sitar.wav").is_file()


def test_xcodec2_native_uses_audio_keyword_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    import transformers

    captured: dict[str, object] = {}

    class _FakeExtractor:
        sampling_rate = 16000

        @classmethod
        def from_pretrained(cls, *_a, **_kw):
            return cls()

        def __call__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            assert "audio" in kwargs
            assert "raw_audio" not in kwargs
            return {"input_values": torch.zeros((1, 1600), dtype=torch.float32)}

    class _FakeXcodec2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(1, 1)

        @classmethod
        def from_pretrained(cls, *_a, **_kw):
            return cls()

        def forward(self, **_kw):
            return SimpleNamespace(audio_values=torch.zeros((1, 1, 1600), dtype=torch.float32))

    monkeypatch.setattr(transformers, "AutoFeatureExtractor", _FakeExtractor)
    monkeypatch.setattr(transformers, "Xcodec2Model", _FakeXcodec2, raising=False)

    ckpt_dir = tmp_path / "xcodec2-hf"
    ckpt_dir.mkdir()
    src_wav = tmp_path / "clip.wav"
    sf.write(src_wav, np.zeros((1600, 1), dtype=np.float32), 16000)

    cfg = load_run_config(REPO_ROOT / "configs" / "xcodec2" / "example.yaml")
    cfg.trainer.device = "cpu"
    cfg.audio_midi.engine = "native"
    cfg.audio_midi.native_checkpoint = ckpt_dir
    cfg.audio_midi.source_audio = src_wav
    cfg.eval.audio_output = tmp_path / "out" / "xcodec2.wav"

    generate_audio_midi(
        cfg,
        run_dir=tmp_path / "run",
        log_event=lambda *_a, **_kw: None,
        update_metrics=lambda *_a, **_kw: None,
    )
    assert "audio" in captured["kwargs"]
    assert (tmp_path / "out" / "xcodec2.wav").is_file()


def test_qwen3_omni_captioner_builds_audio_only_message(tmp_path: Path) -> None:
    import torch

    from arrietty.training.music_captioning_native import NativeCaptioner

    wav_path = tmp_path / "clip.wav"
    sf.write(wav_path, np.zeros((16000, 1), dtype=np.float32), 16000)

    seen: dict[str, object] = {}

    class _FakeProcessor:
        feature_extractor = SimpleNamespace(sampling_rate=16000, n_samples=480000)

        def apply_chat_template(self, message, **_kw):
            seen["message"] = message
            return "<audio>"

        def __call__(self, *, text, audio, return_tensors, **extra):
            seen["extra"] = extra
            return {"input_ids": torch.tensor([[1, 2]]), "input_features": torch.zeros((1, 4))}

    cap = NativeCaptioner.__new__(NativeCaptioner)
    cap.backend = "qwen3_omni_30b"
    cap.variant = "qwen3_omni_30b_captioner"
    cap.processor = _FakeProcessor()
    cap.device = torch.device("cpu")
    cap.dtype = torch.float32

    window = SimpleNamespace(start=0, end=16000, times={})
    cap._inputs(wav_path, window)
    assert seen["message"] == [{"role": "user", "content": [{"type": "audio"}]}]


def test_run_prismaudio_invokes_official_demo_sh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrietty.training import native_runner

    repo = tmp_path / "ThinkSound"
    demo_sh = repo / "scripts" / "PrismAudio" / "demo.sh"
    demo_sh.parent.mkdir(parents=True)
    demo_sh.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")
    out_wav = tmp_path / "out.wav"

    invoked: dict[str, object] = {}

    def _fake_subproc(cmd, *, cwd, env):
        invoked["cmd"] = cmd
        invoked["cwd"] = cwd
        res_dir = Path(cwd) / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        sf.write(res_dir / "demo.wav", np.zeros((1600, 1), dtype=np.float32), 16000)

    monkeypatch.setattr(native_runner.shutil, "which", lambda name: "/usr/bin/bash" if name == "bash" else None)
    monkeypatch.setattr(native_runner, "_run_subprocess", _fake_subproc)

    args = SimpleNamespace(
        backend="prismaudio",
        variant="prismaudio_base",
        checkpoint=str(tmp_path / "ckpts"),
        prompt="Semantic: rain footsteps",
        input=str(video),
        upstream_source=str(repo),
        quantization_mode="none",
        block_swap_count=0,
        block_swap_resident_blocks=-1,
        block_swap_resident_fraction=1.0,
        allow_unsupported_quantization=False,
        allow_unsupported_block_swap=False,
        seed="42",
        device="cpu",
        output=str(out_wav),
    )
    DISPATCH["prismaudio"](args)
    assert invoked["cmd"] == ["/usr/bin/bash", str(demo_sh), str(video.resolve()), "Semantic: rain footsteps"]
    assert Path(str(invoked["cwd"])) != repo
    assert out_wav.is_file()


def test_lalm_low_vram_question_repetition_penalty_and_training_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from arrietty.training import music_captioning_native as mcn

    # 1. Large LALMs keep load-time bnb quantization when shared quantization_mode is set
    cfg_qwen = SimpleNamespace(
        trainer=SimpleNamespace(backend="qwen3_omni_30b", device="cuda:0", quantization_mode="nf4"),
        music_captioning=SimpleNamespace(precision="bf16"),
    )
    assert mcn.caption_load_precision(cfg_qwen) == "nf4_4bit"

    # 2. _build_load_device_map switches to auto + max_memory when GPU VRAM is tight
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=40 * 1024**3)
    )
    dm = mcn._build_load_device_map("qwen3_omni_30b", "cuda:0", quantized=True)
    assert dm["device_map"] == "auto"
    assert "max_memory" in dm and "cpu" in dm["max_memory"]

    # 3. Custom question reaches qwen3_omni_30b chat message and generate() passes anti-repeat kwargs
    wav_path = tmp_path / "clip.wav"
    sf.write(wav_path, np.zeros((16000, 1), dtype=np.float32), 16000)
    seen: dict[str, object] = {}

    class _FakeProcessor:
        feature_extractor = SimpleNamespace(sampling_rate=16000, n_samples=480000)

        def apply_chat_template(self, message, **_kw):
            seen["message"] = message
            return "<audio>"

        def __call__(self, *, text, audio, return_tensors, **extra):
            return {"input_ids": torch.tensor([[1, 2]]), "input_features": torch.zeros((1, 4))}

    class _FakeModel:
        def generate(self, **kwargs):
            seen["gen_kwargs"] = kwargs
            return torch.tensor([[1, 2, 3]])

    cap = mcn.NativeCaptioner.__new__(mcn.NativeCaptioner)
    cap.backend = "qwen3_omni_30b"
    cap.variant = "qwen3_omni_30b_captioner"
    cap.question = "Describe tempo and instruments"
    cap.processor = _FakeProcessor()
    cap.tokenizer = SimpleNamespace(decode=lambda ids, **_kw: "ok")
    cap.model = _FakeModel()
    cap.device = torch.device("cpu")
    cap.dtype = torch.float32
    cap.max_tokens = 16
    window = SimpleNamespace(start=0, end=16000, times={})
    assert cap.annotate(wav_path, window) == "ok"
    assert seen["message"] == [
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Describe tempo and instruments"}]}
    ]
    assert seen["gen_kwargs"]["repetition_penalty"] == pytest.approx(1.15)
    assert seen["gen_kwargs"]["no_repeat_ngram_size"] == 4

    # 4. _train_loaded_captioner clamps unsafe LR, honors optimizer_type/scheduler/warmup/save_every
    param = torch.nn.Parameter(torch.ones(2, 2))
    dummy_model = torch.nn.Module()
    dummy_model.register_parameter("w", param)
    saved_dirs: list[Path] = []

    class _FakeTrainCaptioner:
        backend = "audio_flamingo_3"
        variant = "audio_flamingo_3_hf"
        model = dummy_model

        def loss(self, _path, _window, _target):
            return (param ** 2).mean()

        def save_adapter(self, dest: Path):
            saved_dirs.append(dest)
            dest.mkdir(parents=True, exist_ok=True)

    train_cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend="audio_flamingo_3",
            epochs=2,
            batch_size=1,
            gradient_accumulation=1,
            learning_rate=0.05,
            weight_decay=0.0,
            max_grad_norm=1.0,
            optimizer_type="sgd",
            scheduler_type="cosine",
            warmup_steps=1,
            save_every=1,
        ),
        music_captioning=SimpleNamespace(window_sec=30.0, hop_sec=25.0, full_song_mode=True),
    )
    recorded_lrs: list[float] = []
    dest = tmp_path / "out" / "final_adapter"
    mcn._train_loaded_captioner(
        train_cfg,
        [(wav_path, {"caption": "test"})],
        dest,
        lambda _e, _t, m: recorded_lrs.append(m["learning_rate"]),
        _FakeTrainCaptioner(),
    )
    assert len(recorded_lrs) == 2
    assert all(lr <= mcn.SAFE_NATIVE_LORA_MAX_LR + 1e-12 for lr in recorded_lrs)
    assert (tmp_path / "out" / "checkpoint-epoch-1" / mcn.ADAPTER_IDENTITY).is_file()
    assert (dest / mcn.ADAPTER_IDENTITY).is_file()


def test_textune_to_ascii_preserves_cyrillic_and_non_latin() -> None:
    from arrietty.training.textune_data import to_ascii

    assert to_ascii("Привет, мир!") == "Privet, mir!"
    assert to_ascii("音楽") == "音楽"
