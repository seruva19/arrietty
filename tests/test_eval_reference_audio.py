from __future__ import annotations

import wave
from pathlib import Path

import pytest


def _write_wav(path: Path, *, sample_rate: int = 16000, frames: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\0\0" * frames)


def test_eval_reference_audio_roundtrip(tmp_path: Path) -> None:
    from arrietty.config_run import RunConfig

    ref = tmp_path / "ref.wav"
    payload = {
        "project_name": "demo",
        "output_dir": str(tmp_path / "out"),
        "run_mode": "generate",
        "trainer": {
            "backend": "songbloom",
            "model_variant": "songbloom_full_150s",
            "checkpoints_dir": str(tmp_path / "ckpts"),
            "vendor_repo": str(tmp_path / "vendor"),
        },
        "eval": {
            "adapter_path": str(tmp_path / "adapter"),
            "style_prompt": "keep text",
            "reference_audio": "ref.wav",
        },
    }

    config = RunConfig.from_dict(payload, base_dir=tmp_path, validate=False)

    assert config.eval.style_prompt == "keep text"
    assert config.eval.reference_audio == ref.resolve()
    assert config.to_dict()["eval"]["style_prompt"] == "keep text"
    assert config.to_dict()["eval"]["reference_audio"] == str(ref.resolve())


def test_training_graph_sample_plan_keeps_text_and_separate_reference(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "songbloom")
    plan = next(node for node in graph["nodes"] if node["id"] == "sample-plan")
    plan["params"].update(
        {
            "style_prompt": "orchestral ballad",
            "reference_audio": "datasets/ref.wav",
            "lyrics": "[intro] [inst] [outro]",
        }
    )

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.eval.style_prompt == "orchestral ballad"
    assert config.eval.reference_audio == project_root / "datasets" / "ref.wav"


def test_inference_graph_prompt_keeps_text_and_separate_reference(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, "songbloom")
    prompt = next(node for node in graph["nodes"] if node["id"] == "generation-prompt")
    prompt["params"].update(style_prompt="warm strings", reference_audio="datasets/ref.wav")
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"].update(
        selected_checkpoint_path=str(project_root / "output" / "checkpoint"),
        selected_checkpoint_step=10,
    )

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.eval.style_prompt == "warm strings"
    assert config.eval.reference_audio == project_root / "datasets" / "ref.wav"


def test_unsupported_reference_audio_rejected_for_generate_and_train(tmp_path: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.config_run import RunConfig

    generate_payload = {
        "project_name": "demo",
        "output_dir": str(tmp_path / "out"),
        "run_mode": "generate",
        "trainer": {
            "backend": "musicgen",
            "model_variant": "musicgen-small",
            "checkpoints_dir": str(tmp_path / "ckpts"),
        },
        "eval": {
            "adapter_path": str(tmp_path / "adapter"),
            "style_prompt": "caption",
            "reference_audio": str(tmp_path / "ref.wav"),
        },
    }
    with pytest.raises(ConfigError, match=r"musicgen does not support eval\.reference_audio"):
        RunConfig.from_dict(generate_payload, base_dir=tmp_path, validate=True)

    train_payload = {
        "project_name": "demo",
        "output_dir": str(tmp_path / "out-train"),
        "trainer": {
            "backend": "musicgen",
            "model_variant": "musicgen-small",
            "checkpoints_dir": str(tmp_path / "ckpts"),
        },
        "dataset": {"manifest_csv": str(tmp_path / "manifest.csv")},
        "eval": {
            "style_prompt": "caption",
            "reference_audio": str(tmp_path / "ref.wav"),
        },
    }
    with pytest.raises(ConfigError, match=r"musicgen does not support eval\.reference_audio"):
        RunConfig.from_dict(train_payload, base_dir=tmp_path, validate=True)


def test_unknown_backend_hides_reference_audio() -> None:
    from arrietty.inference_capabilities import unsupported_prompt_fields

    hidden = unsupported_prompt_fields("unknown_backend", ["style_prompt", "reference_audio", "seed"])

    assert "reference_audio" in hidden
    assert "style_prompt" in hidden
    assert "seed" in hidden


def test_songbloom_loader_prefers_explicit_reference_and_errors_if_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import torch

    from arrietty.config import ConfigError
    from arrietty.training.songbloom_generate import _load_style_prompt
    import arrietty.training.songbloom_generate as songbloom_generate

    explicit = tmp_path / "explicit.wav"
    legacy = tmp_path / "legacy.wav"
    _write_wav(explicit)
    _write_wav(legacy)
    calls: list[str] = []

    def fake_load(path: str):
        calls.append(path)
        return torch.zeros(1, 16), 16000

    monkeypatch.setattr(songbloom_generate.torchaudio, "load", fake_load)

    prompt = _load_style_prompt(explicit, str(legacy), 16000, torch.device("cpu"))
    assert tuple(prompt.shape) == (1, 16)
    assert calls == [str(explicit)]

    with pytest.raises(ConfigError, match=r"SongBloom reference audio does not exist"):
        _load_style_prompt(tmp_path / "missing.wav", "plain text", 16000, torch.device("cpu"))


def test_songbloom_plain_text_legacy_fallback_still_returns_silence(tmp_path: Path) -> None:
    import torch

    from arrietty.training.songbloom_generate import _load_style_prompt

    prompt = _load_style_prompt(None, "plain text", 16000, torch.device("cpu"))

    assert tuple(prompt.shape) == (1, 16000)
    assert torch.count_nonzero(prompt).item() == 0


def test_post_train_preview_reference_fallback_is_songbloom_only(tmp_path: Path) -> None:
    from arrietty.config_run import RunConfig
    from arrietty.training.post_train_sample import build_post_train_sample_config

    manifest = tmp_path / "manifest.csv"
    audio = tmp_path / "row.wav"
    _write_wav(audio)
    manifest.write_text("audio_path,caption,lyrics\nrow.wav,text caption,row lyrics\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    (run_dir / "final_adapter").mkdir(parents=True)
    sample_dir = tmp_path / "samples"

    songbloom = RunConfig.from_dict(
        {
            "project_name": "sb",
            "output_dir": str(tmp_path / "out1"),
            "dataset": {"manifest_csv": str(manifest)},
            "trainer": {
                "backend": "songbloom",
                "model_variant": "songbloom_full_150s",
                "checkpoints_dir": str(tmp_path / "ckpts1"),
                "vendor_repo": str(tmp_path / "vendor1"),
            },
            "eval": {"style_prompt": "keep text"},
        },
        base_dir=tmp_path,
        validate=False,
    )
    compiled_songbloom = build_post_train_sample_config(songbloom, run_dir, sample_dir)
    assert compiled_songbloom.eval.style_prompt == "keep text"
    assert compiled_songbloom.eval.reference_audio == audio.resolve()

    diffrhythm2 = RunConfig.from_dict(
        {
            "project_name": "dr2",
            "output_dir": str(tmp_path / "out2"),
            "dataset": {"manifest_csv": str(manifest)},
            "trainer": {
                "backend": "diffrhythm2",
                "model_variant": "diffrhythm2",
                "checkpoints_dir": str(tmp_path / "ckpts2"),
                "vendor_repo": str(tmp_path / "vendor2"),
            },
            "eval": {"style_prompt": "keep text"},
        },
        base_dir=tmp_path,
        validate=False,
    )
    compiled_diffrhythm2 = build_post_train_sample_config(diffrhythm2, run_dir, sample_dir)
    assert compiled_diffrhythm2.eval.style_prompt == "keep text"
    assert compiled_diffrhythm2.eval.reference_audio is None


def test_audiocraft_musicgen_style_uses_eval_reference_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import torch
    import torchaudio

    from arrietty.config_run import RunConfig
    from arrietty.training.audiocraft import generate_audiocraft
    import arrietty.training.audiocraft as audiocraft

    ref = tmp_path / "ref.wav"
    _write_wav(ref)
    calls: list[object] = []

    class DummyModel:
        sample_rate = 32000

        def __init__(self):
            self.lm = type("LM", (), {"condition_provider": object(), "parameters": lambda self: iter([torch.zeros(1)])})()
            self.compression_model = type("CM", (), {"to": lambda self, device: self, "eval": lambda self: self})()

        def set_generation_params(self, **kwargs):
            calls.append(("set_generation_params", kwargs))

        def set_style_conditioner_params(self, **kwargs):
            calls.append(("set_style_conditioner_params", kwargs))

        def generate_with_chroma(self, prompts, reference, rate, progress=False):
            calls.append(("generate_with_chroma", prompts, tuple(reference.shape), rate, progress))
            return torch.zeros(1, 1, 8)

    monkeypatch.setattr(audiocraft, "load_audiocraft", lambda config, adapter=None: DummyModel())
    monkeypatch.setattr(audiocraft, "move_condition_provider", lambda provider, device: None)
    monkeypatch.setattr(audiocraft, "_move_audiocraft_model", lambda config, model, device, training: None)
    monkeypatch.setattr(torchaudio, "load", lambda path: (calls.append(("load", str(path))) or torch.zeros(1, 8), 16000))
    monkeypatch.setattr(torchaudio, "save", lambda *args, **kwargs: calls.append(("save", str(args[0]))))

    config = RunConfig.from_dict(
        {
            "project_name": "demo",
            "output_dir": str(tmp_path / "out"),
            "run_mode": "generate",
            "trainer": {
                "backend": "musicgen_style",
                "model_variant": "facebook/musicgen-style",
                "checkpoints_dir": str(tmp_path / "ckpts"),
                "device": "cpu",
                "precision": "fp32",
            },
            "eval": {
                "adapter_path": str(tmp_path / "adapter"),
                "style_prompt": "caption text",
                "reference_audio": str(ref),
                "audio_output": str(tmp_path / "generated.wav"),
            },
        },
        base_dir=tmp_path,
        validate=False,
    )

    generate_audiocraft(config, run_dir=tmp_path, log_event=lambda *args, **kwargs: None, update_metrics=lambda *args, **kwargs: None)

    assert ("load", str(ref)) in calls
    assert any(call[0] == "generate_with_chroma" for call in calls)


def test_diffrhythm_uses_reference_audio_wav_path_and_text_without_reference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import torch
    import torchaudio

    from arrietty.config_run import RunConfig
    from arrietty.training.diffrhythm import generate_diffrhythm
    import arrietty.training.diffrhythm as diffrhythm

    ref = tmp_path / "ref.wav"
    _write_wav(ref)
    calls: list[tuple] = []

    class DummyCFM:
        def __init__(self):
            self.transformer = object()
            self._param = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def parameters(self):
            yield self._param

        def to(self, device):
            return self

        def eval(self):
            return self

        def sample(self, **kwargs):
            calls.append(("sample", kwargs["style_prompt"].dtype))
            return (torch.zeros(1, 4, 4),), None

    class DummyModule:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(diffrhythm, "load_diffrhythm", lambda config, adapter=None: (DummyCFM(), object(), DummyModule(), DummyModule()))
    monkeypatch.setattr(diffrhythm, "_set_cfm_precision", lambda cfm, precision: None)

    class Ctx:
        def __enter__(self):
            class InferUtils:
                @staticmethod
                def decode_audio(latents, vae, chunked=False):
                    return [torch.zeros(2, 8)]

                @staticmethod
                def get_lrc_token(max_frames, lyrics, tokenizer, duration_seconds, device):
                    return torch.zeros(1, max_frames, dtype=torch.long), torch.zeros(1), max_frames, torch.zeros(1)

                @staticmethod
                def get_negative_style_prompt(device):
                    return torch.zeros(1)

                @staticmethod
                def get_style_prompt(muq, prompt=None, wav_path=None):
                    calls.append(("get_style_prompt", prompt, wav_path))
                    return torch.zeros(1)

            import sys
            module = type("M", (), {})()
            module.decode_audio = InferUtils.decode_audio
            module.get_lrc_token = InferUtils.get_lrc_token
            module.get_negative_style_prompt = InferUtils.get_negative_style_prompt
            module.get_style_prompt = InferUtils.get_style_prompt
            sys.modules["infer.infer_utils"] = module
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(diffrhythm, "source_context", lambda vendor_repo: Ctx())
    monkeypatch.setattr(torchaudio, "save", lambda *args, **kwargs: None)

    config = RunConfig.from_dict(
        {
            "project_name": "demo",
            "output_dir": str(tmp_path / "out"),
            "run_mode": "generate",
            "trainer": {
                "backend": "diffrhythm",
                "model_variant": "base",
                "checkpoints_dir": str(tmp_path / "ckpts"),
                "vendor_repo": str(tmp_path / "vendor"),
                "device": "cpu",
                "precision": "fp32",
            },
            "diffrhythm": {"duration_seconds": 1.0, "sample_steps": 2, "guidance_scale": 1.0},
            "eval": {
                "adapter_path": str(tmp_path / "adapter"),
                "lyrics": "[00:00.00] hi",
                "style_prompt": "caption text",
                "reference_audio": str(ref),
                "audio_output": str(tmp_path / "generated.wav"),
            },
        },
        base_dir=tmp_path,
        validate=False,
    )
    generate_diffrhythm(config, run_dir=tmp_path, log_event=lambda *args, **kwargs: None, update_metrics=lambda *args, **kwargs: None)
    assert ("get_style_prompt", None, str(ref)) in calls

    calls.clear()
    config.eval.reference_audio = None
    generate_diffrhythm(config, run_dir=tmp_path, log_event=lambda *args, **kwargs: None, update_metrics=lambda *args, **kwargs: None)
    assert ("get_style_prompt", "caption text", None) in calls


def test_diffrhythm2_generate_prefers_explicit_reference_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import torch

    from arrietty.config_run import RunConfig
    from arrietty.training.diffrhythm2_generate import generate_diffrhythm2
    import arrietty.training.diffrhythm2_generate as diffrhythm2_generate

    ref = tmp_path / "ref.wav"
    _write_wav(ref)
    calls: list[tuple] = []

    monkeypatch.setattr(diffrhythm2_generate, "expected_variant_dir", lambda checkpoints_dir, model_variant, backend: tmp_path)
    (tmp_path / "config.json").write_text('{"mel_dim": 4, "block_size": 4}', encoding="utf-8")

    class DummyCFM:
        def __init__(self, *args, **kwargs):
            self.transformer = type("Transformer", (), {"transformer_blocks": []})()

        def to(self, device):
            return self

        def load_state_dict(self, state):
            return None

        def eval(self):
            return self

        def sample_block_cache(self, **kwargs):
            return torch.zeros(1, 4, 4)

    class DummyDiT:
        def __init__(self, **kwargs):
            pass

    class DummyGenerator:
        def __init__(self, *args):
            self.h = type("H", (), {"sampling_rate": 24000})()

        def to(self, device):
            return self

        def decode_audio(self, latent, overlap=5, chunk_size=20):
            return torch.zeros(1, 1, 8)

    class DummyMuLan:
        def to(self, device):
            return self

    class DummyTokenizer:
        pass

    monkeypatch.setitem(__import__("sys").modules, "muq", type("M", (), {"MuQMuLan": object})())
    monkeypatch.setitem(__import__("sys").modules, "safetensors.torch", type("M", (), {"load_file": lambda self, path: {}})())
    monkeypatch.setitem(__import__("sys").modules, "diffrhythm2.cfm", type("M", (), {"CFM": DummyCFM})())
    monkeypatch.setitem(__import__("sys").modules, "diffrhythm2.backbones.dit", type("M", (), {"DiT": DummyDiT})())
    monkeypatch.setitem(__import__("sys").modules, "bigvgan.model", type("M", (), {"Generator": DummyGenerator})())
    from contextlib import nullcontext

    monkeypatch.setattr(diffrhythm2_generate, "optimize_loaded_model", lambda *a, **k: nullcontext())
    monkeypatch.setattr(diffrhythm2_generate, "freeze_module", lambda module: None)
    monkeypatch.setattr(diffrhythm2_generate, "apply_lora_adapters", lambda *args, **kwargs: ["q_proj"])
    monkeypatch.setattr(diffrhythm2_generate, "load_lora_state", lambda *args, **kwargs: None)
    monkeypatch.setattr(diffrhythm2_generate, "_load_local_muq", lambda MuQMuLan, path: DummyMuLan())
    monkeypatch.setattr(diffrhythm2_generate, "CNENTokenizer", lambda vendor_repo, g2p_path: DummyTokenizer())
    monkeypatch.setattr(diffrhythm2_generate, "_parse_lyrics", lambda tokenizer, lyrics: torch.zeros(4, dtype=torch.long))
    monkeypatch.setattr(diffrhythm2_generate, "_style_embedding", lambda mulan, value, device: (calls.append(("_style_embedding", value)) or torch.zeros(4)))
    from arrietty.training import runtime_io

    monkeypatch.setattr(runtime_io, "save_audio_tensor", lambda *args, **kwargs: None)

    config = RunConfig.from_dict(
        {
            "project_name": "demo",
            "output_dir": str(tmp_path / "out"),
            "run_mode": "generate",
            "trainer": {
                "backend": "diffrhythm2",
                "model_variant": "diffrhythm2",
                "checkpoints_dir": str(tmp_path / "ckpts"),
                "vendor_repo": str(tmp_path / "vendor"),
                "device": "cpu",
                "precision": "fp32",
            },
            "eval": {
                "adapter_path": str(tmp_path / "adapter"),
                "style_prompt": "caption text",
                "reference_audio": str(ref),
                "lyrics": "lyrics",
                "audio_output": str(tmp_path / "generated.wav"),
            },
        },
        base_dir=tmp_path,
        validate=False,
    )

    generate_diffrhythm2(config, run_dir=tmp_path, log_event=lambda *args, **kwargs: None, update_metrics=lambda *args, **kwargs: None)

    assert ("_style_embedding", ref) in calls


def test_diffrhythm2_training_preview_uses_explicit_eval_reference_without_regressing_dataset_rows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import torch

    from arrietty.config_run import RunConfig
    import arrietty.training.diffrhythm2 as diffrhythm2

    ref = tmp_path / "ref.wav"
    _write_wav(ref)
    calls: list[tuple] = []

    class DummyCFM:
        def __init__(self, *args, **kwargs):
            self.transformer = type("Transformer", (), {"transformer_blocks": []})()

        def to(self, device):
            return self

        def load_state_dict(self, state):
            return None

        def train(self):
            return self

        def sample_block_cache(self, **kwargs):
            return torch.zeros(1, 4, 4)

    class DummyDiT:
        def __init__(self, **kwargs):
            pass

    class DummyGenerator:
        def __init__(self, *args):
            self.h = type("H", (), {"sampling_rate": 24000})()

        def to(self, device):
            return self

        def decode_audio(self, latent, overlap=5, chunk_size=20):
            return torch.zeros(1, 1, 8)

    class DummyMuLan:
        def to(self, device):
            return self

    class DummyTokenizer:
        pass

    monkeypatch.setattr(diffrhythm2, "expected_variant_dir", lambda checkpoints_dir, model_variant, backend: tmp_path)
    (tmp_path / "config.json").write_text('{"mel_dim": 4, "block_size": 4}', encoding="utf-8")
    monkeypatch.setitem(__import__("sys").modules, "muq", type("M", (), {"MuQMuLan": object})())
    monkeypatch.setitem(__import__("sys").modules, "safetensors.torch", type("M", (), {"load_file": lambda self, path: {}})())
    monkeypatch.setitem(__import__("sys").modules, "diffrhythm2.cfm", type("M", (), {"CFM": DummyCFM})())
    monkeypatch.setitem(__import__("sys").modules, "diffrhythm2.backbones.dit", type("M", (), {"DiT": DummyDiT})())
    monkeypatch.setitem(__import__("sys").modules, "bigvgan.model", type("M", (), {"Generator": DummyGenerator})())
    monkeypatch.setattr(diffrhythm2, "freeze_module", lambda module: None)
    monkeypatch.setattr(diffrhythm2, "apply_lora_adapters", lambda *args, **kwargs: ["q_proj"])
    from contextlib import nullcontext

    monkeypatch.setattr(diffrhythm2, "optimize_loaded_model", lambda *a, **k: nullcontext())
    monkeypatch.setattr(diffrhythm2, "iter_trainable_parameters", lambda model: [torch.nn.Parameter(torch.zeros(1, requires_grad=True))])
    monkeypatch.setattr(diffrhythm2, "_optimizer", lambda config, params: torch.optim.Adam(params, lr=1e-3))
    monkeypatch.setattr(diffrhythm2, "get_scheduler", lambda *args, **kwargs: type("S", (), {"step": lambda self: None, "get_last_lr": lambda self: [1e-3]})())
    monkeypatch.setattr(diffrhythm2, "_load_local_muq", lambda MuQMuLan, path: DummyMuLan())
    monkeypatch.setattr(diffrhythm2, "CNENTokenizer", lambda vendor_repo, g2p_path: DummyTokenizer())
    monkeypatch.setattr(diffrhythm2, "_parse_lyrics", lambda tokenizer, lyrics: torch.zeros(4, dtype=torch.long))
    monkeypatch.setattr(diffrhythm2, "_style_embedding", lambda mulan, value, device: (calls.append(("_style_embedding", value)) or torch.zeros(4)))
    monkeypatch.setattr(diffrhythm2, "materialize_diffrhythm2_cache", lambda *args, **kwargs: {})
    monkeypatch.setattr(diffrhythm2, "_read_rows", lambda config: [diffrhythm2.DiffRhythm2Row(example_id="x", audio_path=tmp_path / "a.wav", lyrics="row lyrics", style_prompt="row style")])
    monkeypatch.setattr(diffrhythm2, "_load_waveform", lambda *args, **kwargs: torch.zeros(1, 8))
    monkeypatch.setattr(diffrhythm2, "_latent_target", lambda *args, **kwargs: torch.zeros(1, 4, 4))
    monkeypatch.setattr(diffrhythm2, "_predict_velocity", lambda *args, **kwargs: (torch.zeros(1, 4, 4, requires_grad=True), torch.zeros(1, 4, 4)))
    monkeypatch.setattr(diffrhythm2, "save_final_lora_adapter", lambda **kwargs: tmp_path / "final_adapter")
    monkeypatch.setattr(diffrhythm2, "save_lora_checkpoint", lambda **kwargs: None)
    monkeypatch.setattr(diffrhythm2.torchaudio, "save", lambda *args, **kwargs: calls.append(("torchaudio.save", str(args[0]))))

    config = RunConfig.from_dict(
        {
            "project_name": "demo",
            "output_dir": str(tmp_path / "out"),
            "dataset": {"manifest_csv": str(tmp_path / "manifest.csv")},
            "trainer": {
                "backend": "diffrhythm2",
                "model_variant": "diffrhythm2",
                "checkpoints_dir": str(tmp_path / "ckpts"),
                "vendor_repo": str(tmp_path / "vendor"),
                "device": "cpu",
                "precision": "fp32",
                "batch_size": 1,
                "epochs": 1,
                "gradient_accumulation": 1,
                "sample_every_n_epochs": 1,
            },
            "diffrhythm2": {"allow_experimental_logmel_targets": True, "max_secs": 1.0, "sample_steps": 2, "cfg_strength": 1.0},
            "eval": {"style_prompt": "explicit text", "reference_audio": str(ref), "lyrics": "explicit lyrics"},
        },
        base_dir=tmp_path,
        validate=False,
    )

    diffrhythm2.train_diffrhythm2_lora(config, run_dir=tmp_path, log_event=lambda *args, **kwargs: None, update_metrics=lambda *args, **kwargs: None)

    assert ("_style_embedding", ref) in calls
