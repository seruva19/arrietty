from __future__ import annotations

import sys
import wave
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError, RunConfig
import arrietty.training.diffrhythm2 as diffrhythm2
import arrietty.training.diffrhythm2_generate as diffrhythm2_generate
import arrietty.training.diffrhythm2_helpers as diffrhythm2_helpers
from arrietty.training.post_train_sample import build_post_train_sample_config


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(bytes(32))


def _noop(*_args, **_kwargs) -> None:
    pass


@pytest.fixture
def dr2_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.chdir(tmp_path)
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    monkeypatch.syspath_prepend(str(vendor))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    row_style = corpus / "row-style.wav"
    _write_wav(row_style)
    _write_wav(corpus / "training.wav")
    manifest = corpus / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption,lyrics\nrow,training.wav,row-style.wav,row lyrics\n",
        encoding="utf-8",
    )
    variant = tmp_path / "variant"
    variant.mkdir()
    (variant / "config.json").write_text('{"mel_dim": 4, "block_size": 4}', encoding="utf-8")
    state = SimpleNamespace(
        manifest=manifest,
        row_style=row_style.resolve(),
        audio=[],
        texts=[],
        styles=[],
        cache={
            "row": {
                "target_latent": torch.zeros(1, 4, 4),
                "text_tokens": torch.zeros(1, 4, dtype=torch.long),
                "style_prompt": torch.full((4,), 3.0),
            }
        },
    )

    class Model(nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()
            self.transformer = nn.Identity()
            self.transformer.transformer_blocks = nn.ModuleList()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def load_state_dict(self, _state):
            return None

        def sample_block_cache(self, **kwargs):
            state.styles.append(kwargs["style_prompt"].detach().clone())
            return torch.zeros(1, 4, 4)

    class Decoder:
        def __init__(self, *_args):
            self.h = SimpleNamespace(sampling_rate=24000)

        def to(self, _device):
            return self

        def decode_audio(self, *_args, **_kwargs):
            return torch.zeros(1, 1, 8)

    class MuLan:
        def to(self, _device):
            return self

        def __call__(self, *, wavs=None, texts=None):
            if wavs is not None:
                return torch.ones(1, 4)
            state.texts.append(list(texts))
            return torch.full((1, 4), 2.0)

    class Scheduler:
        def step(self):
            pass

        def get_last_lr(self):
            return [0.01]

    modules = {
        "muq": SimpleNamespace(MuQMuLan=object),
        "safetensors": ModuleType("safetensors"),
        "safetensors.torch": SimpleNamespace(load_file=lambda _path: {}),
        "diffrhythm2": ModuleType("diffrhythm2"),
        "diffrhythm2.cfm": SimpleNamespace(CFM=Model),
        "diffrhythm2.backbones": ModuleType("diffrhythm2.backbones"),
        "diffrhythm2.backbones.dit": SimpleNamespace(DiT=lambda **_kwargs: nn.Identity()),
        "bigvgan": ModuleType("bigvgan"),
        "bigvgan.model": SimpleNamespace(Generator=Decoder),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    mulan = MuLan()
    for module in (diffrhythm2, diffrhythm2_generate):
        monkeypatch.setattr(module, "expected_variant_dir", lambda *_args, **_kwargs: variant)
        monkeypatch.setattr(module, "freeze_module", lambda _model: None)
        monkeypatch.setattr(module, "apply_lora_adapters", lambda *_args, **_kwargs: ["q_proj"])
        monkeypatch.setattr(module, "_load_local_muq", lambda _class, _root: mulan)
        monkeypatch.setattr(module, "CNENTokenizer", lambda *_args: object())
        monkeypatch.setattr(module, "_parse_lyrics", lambda *_args: torch.zeros(4, dtype=torch.long))

    def load_audio(path):
        state.audio.append(Path(path).resolve())
        return torch.zeros(1, 16), 24000

    monkeypatch.setattr(diffrhythm2_helpers.torchaudio, "load", load_audio)
    monkeypatch.setattr(
        diffrhythm2_helpers.torchaudio.functional, "resample",
        lambda waveform, _old, _new: waveform,
    )
    monkeypatch.setattr(diffrhythm2_helpers.torchaudio, "save", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diffrhythm2_generate, "load_lora_state", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diffrhythm2, "optimize_loaded_model", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(diffrhythm2, "iter_trainable_parameters", lambda model: iter([model.weight]))
    monkeypatch.setattr(diffrhythm2, "_optimizer", lambda _config, params: torch.optim.SGD(params, lr=0.01))
    monkeypatch.setattr(diffrhythm2, "get_scheduler", lambda *_args, **_kwargs: Scheduler())
    monkeypatch.setattr(diffrhythm2, "materialize_diffrhythm2_cache", lambda *_args, **_kwargs: state.cache)
    monkeypatch.setattr(
        diffrhythm2, "_predict_velocity",
        lambda model, **_kwargs: (model.weight.view(1), torch.zeros(1)),
    )
    monkeypatch.setattr(diffrhythm2, "save_lora_checkpoint", lambda **_kwargs: None)
    monkeypatch.setattr(
        diffrhythm2, "save_final_lora_adapter", lambda **_kwargs: tmp_path / "run" / "final_adapter"
    )
    return state


def _dr2_config(
    tmp_path: Path,
    state: SimpleNamespace,
    *,
    style: str = "",
    reference: Path | None = None,
    lyrics: str = "[00:00.00]test lyrics",
    run_mode: str = "generate",
) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "dr2-reference-guards",
            "output_dir": str(tmp_path / "out"),
            "run_mode": run_mode,
            "dataset": {"manifest_csv": str(state.manifest), "max_duration": 1},
            "trainer": {
                "backend": "diffrhythm2",
                "model_variant": "diffrhythm2",
                "checkpoints_dir": str(tmp_path / "models"),
                "vendor_repo": str(tmp_path / "vendor"),
                "device": "cpu",
                "precision": "fp32",
                "batch_size": 1,
                "epochs": 1,
                "gradient_accumulation": 1,
                "sample_every_n_epochs": 1,
                "sample_subdir": "samples",
                "save_every": 0,
            },
            "diffrhythm2": {
                "allow_experimental_logmel_targets": True,
                "max_secs": 1.0,
                "sample_steps": 1,
                "cfg_strength": 1.0,
            },
            "eval": {
                "adapter_path": str(tmp_path / "adapter.pt"),
                "style_prompt": style,
                "reference_audio": str(reference) if reference is not None else None,
                "lyrics": lyrics,
                "prompt_id": "keep metadata",
                "duration_seconds": 1.0,
                "steps": 1,
                "audio_output": str(tmp_path / "generated.wav"),
            },
        },
        base_dir=tmp_path,
        validate=False,
    )


def _generate(config: RunConfig, tmp_path: Path) -> None:
    diffrhythm2_generate.generate_diffrhythm2(
        config, run_dir=tmp_path / "run", log_event=_noop, update_metrics=_noop,
    )


def _train(config: RunConfig, tmp_path: Path) -> None:
    diffrhythm2.train_diffrhythm2_lora(
        config, run_dir=tmp_path / "run", log_event=_noop, update_metrics=_noop,
    )


@pytest.mark.parametrize(
    "case",
    [
        "typed", "missing_text", "missing_with_legacy", "directory", "legacy_absolute",
        "legacy_relative", "text", "missing_legacy", "long_text",
    ],
)
def test_diffrhythm2_generation_routes_real_style_helper(
    tmp_path: Path, dr2_runtime: SimpleNamespace, case: str,
) -> None:
    explicit = tmp_path / "explicit.wav"
    legacy = tmp_path / "legacy.wav"
    missing = tmp_path / "missing.wav"
    _write_wav(explicit)
    _write_wav(legacy)
    cases = {
        "typed": (str(legacy), explicit, explicit),
        "missing_text": ("text cannot mask a missing reference", missing, None),
        "missing_with_legacy": (str(legacy), missing, None),
        "directory": ("text", tmp_path, None),
        "legacy_absolute": (str(legacy), None, legacy),
        "legacy_relative": ("legacy.wav", None, legacy),
        "text": ("bright synth", None, None),
        "missing_legacy": (str(missing), None, None),
        "long_text": ("warm strings " * 80, None, None),
    }
    style, reference, expected_audio = cases[case]
    config = _dr2_config(tmp_path, dr2_runtime, style=style, reference=reference)
    assert config.eval.style_prompt == style
    assert config.eval.reference_audio == (reference.resolve() if reference is not None else None)

    if case in {"missing_text", "missing_with_legacy", "directory", "missing_legacy"}:
        with pytest.raises(ConfigError, match=r"DiffRhythm2 (reference audio (does not exist|must be a non-empty audio file)|style reference is not a supported audio file)"):
            _generate(config, tmp_path)
        assert dr2_runtime.audio == []
        assert dr2_runtime.texts == []
        assert dr2_runtime.styles == []
        return

    _generate(config, tmp_path)
    if expected_audio is not None:
        assert dr2_runtime.audio == [expected_audio.resolve()]
        assert dr2_runtime.texts == []
        expected_value = 1.0
    else:
        assert dr2_runtime.audio == []
        assert dr2_runtime.texts == [[style]]
        expected_value = 2.0
    assert len(dr2_runtime.styles) == 1
    assert torch.equal(dr2_runtime.styles[0], torch.full((1, 4), expected_value))


@pytest.mark.parametrize("case", ["typed", "missing", "legacy", "text", "cached", "row"])
def test_diffrhythm2_live_preview_routes_or_reuses_conditioning(
    tmp_path: Path, dr2_runtime: SimpleNamespace, case: str,
) -> None:
    explicit = tmp_path / "explicit.wav"
    legacy = tmp_path / "legacy.wav"
    missing = tmp_path / "missing.wav"
    _write_wav(explicit)
    _write_wav(legacy)
    cases = {
        "typed": (str(legacy), explicit),
        "missing": ("text cannot mask a missing reference", missing),
        "legacy": (str(legacy), None),
        "text": ("preview text", None),
        "cached": ("", None),
        "row": ("", None),
    }
    style, reference = cases[case]
    if case == "row":
        del dr2_runtime.cache["row"]["style_prompt"]
    config = _dr2_config(tmp_path, dr2_runtime, style=style, reference=reference, run_mode="train")
    rows = diffrhythm2._read_rows(config)
    assert [row.style_prompt for row in rows] == [str(dr2_runtime.row_style)]

    if case == "missing":
        with pytest.raises(ConfigError, match=r"DiffRhythm2 reference audio (does not exist|must be a non-empty audio file)"):
            _train(config, tmp_path)
        assert dr2_runtime.audio == []
        assert dr2_runtime.texts == []
        assert dr2_runtime.styles == []
        return

    _train(config, tmp_path)
    expected_audio = {
        "typed": [explicit.resolve()],
        "legacy": [legacy.resolve()],
        "text": [],
        "cached": [],
        "row": [dr2_runtime.row_style, dr2_runtime.row_style],
    }[case]
    assert dr2_runtime.audio == expected_audio
    assert dr2_runtime.texts == ([[style]] if case == "text" else [])
    expected_value = {"typed": 1.0, "legacy": 1.0, "text": 2.0, "cached": 3.0, "row": 1.0}[case]
    assert len(dr2_runtime.styles) == 1
    assert torch.equal(dr2_runtime.styles[0], torch.full((1, 4), expected_value))


@pytest.mark.parametrize("with_reference", [False, True])
def test_non_songbloom_preview_keeps_explicit_conditioning_without_manifest_reference(
    tmp_path: Path, dr2_runtime: SimpleNamespace, with_reference: bool,
) -> None:
    explicit = tmp_path / "explicit.wav"
    _write_wav(explicit)
    reference = explicit if with_reference else None
    config = _dr2_config(
        tmp_path, dr2_runtime, style="explicit text", reference=reference,
        lyrics="explicit lyrics", run_mode="train",
    )
    adapter = tmp_path / "trained-adapter"
    preview = build_post_train_sample_config(
        config, tmp_path / "run", tmp_path / "run" / "samples", adapter_path=adapter,
    )
    expected_reference = explicit.resolve() if with_reference else None
    assert preview.run_mode == "generate"
    assert preview.eval.adapter_path == adapter
    assert preview.eval.reference_audio == expected_reference
    assert preview.eval.style_prompt == "explicit text"
    assert preview.eval.lyrics == "explicit lyrics"
    assert preview.eval.prompt_id == "keep metadata"
    assert config.eval.reference_audio == expected_reference

    _generate(preview, tmp_path)
    assert dr2_runtime.audio == ([explicit.resolve()] if with_reference else [])
    assert dr2_runtime.texts == ([] if with_reference else [["explicit text"]])


@pytest.fixture
def songbloom_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import arrietty.training.songbloom_generate as consumer

    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    row_audio = corpus / "row.wav"
    explicit = tmp_path / "explicit.wav"
    legacy = tmp_path / "legacy.wav"
    for path in (row_audio, explicit, legacy):
        _write_wav(path)
    manifest = corpus / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,lyrics\nrow.wav,manifest caption,row lyrics\n", encoding="utf-8",
    )
    state = SimpleNamespace(
        consumer=consumer, manifest=manifest, row_audio=row_audio.resolve(),
        explicit=explicit.resolve(), legacy=legacy.resolve(), audio=[],
    )

    def load_audio(path):
        state.audio.append(Path(path).resolve())
        return torch.zeros(1, 16), 16000

    monkeypatch.setattr(consumer.torchaudio, "load", load_audio)
    return state


def _songbloom_config(
    tmp_path: Path, manifest: Path | None, *, style: str, reference: Path | None = None,
) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "songbloom-reference-guards",
            "output_dir": str(tmp_path / "out"),
            "run_mode": "train",
            "dataset": {"manifest_csv": str(manifest) if manifest is not None else None},
            "trainer": {
                "backend": "songbloom",
                "model_variant": "songbloom_full_150s",
                "checkpoints_dir": str(tmp_path / "models"),
                "vendor_repo": str(tmp_path / "vendor"),
            },
            "eval": {
                "style_prompt": style,
                "reference_audio": str(reference) if reference is not None else None,
                "lyrics": "explicit lyrics",
                "prompt_id": "preview metadata",
                "seed": 23,
            },
        },
        base_dir=tmp_path,
        validate=False,
    )


def _songbloom_style(state: SimpleNamespace, preview: RunConfig) -> torch.Tensor:
    return state.consumer._load_style_prompt(
        preview.eval.reference_audio, preview.eval.style_prompt, 16000, torch.device("cpu"),
    )


@pytest.mark.parametrize(
    "case",
    [
        "typed", "missing_typed", "legacy_absolute", "legacy_relative", "text",
        "long_text", "missing_legacy", "directory", "empty",
    ],
)
def test_songbloom_preview_reference_priority_reaches_real_loader(
    tmp_path: Path, songbloom_case: SimpleNamespace, case: str,
) -> None:
    missing = tmp_path / "missing.wav"
    cases = {
        "typed": (str(songbloom_case.legacy), songbloom_case.explicit, songbloom_case.explicit),
        "missing_typed": (str(songbloom_case.legacy), missing, None),
        "legacy_absolute": (str(songbloom_case.legacy), None, songbloom_case.legacy),
        "legacy_relative": ("legacy.wav", None, songbloom_case.legacy),
        "text": ("keep this text", None, songbloom_case.row_audio),
        "long_text": ("orchestral " * 50, None, songbloom_case.row_audio),
        "missing_legacy": (str(missing), None, songbloom_case.row_audio),
        "directory": (str(tmp_path), None, songbloom_case.row_audio),
        "empty": ("", None, songbloom_case.row_audio),
    }
    style, reference, expected_audio = cases[case]
    config = _songbloom_config(tmp_path, songbloom_case.manifest, style=style, reference=reference)
    adapter = tmp_path / "adapter"
    preview = build_post_train_sample_config(
        config, tmp_path / "run", tmp_path / "samples", adapter_path=adapter,
    )
    if reference is not None:
        expected_reference = reference.resolve()
    elif case in {"legacy_absolute", "legacy_relative"}:
        expected_reference = None
    else:
        expected_reference = songbloom_case.row_audio
    assert preview.eval.adapter_path == adapter
    assert preview.eval.reference_audio == expected_reference
    assert preview.eval.style_prompt == (style or "manifest caption")
    assert preview.eval.lyrics == "explicit lyrics"
    assert preview.eval.prompt_id == "preview metadata"
    assert preview.eval.seed == 23
    assert config.eval.style_prompt == style
    assert config.eval.reference_audio == (reference.resolve() if reference is not None else None)

    if case == "missing_typed":
        with pytest.raises(ConfigError, match="SongBloom reference audio does not exist"):
            _songbloom_style(songbloom_case, preview)
        assert songbloom_case.audio == []
        return

    prompt = _songbloom_style(songbloom_case, preview)
    assert isinstance(prompt, torch.Tensor)
    assert songbloom_case.audio == [expected_audio.resolve()]


def test_songbloom_text_only_without_manifest_remains_text_only(
    tmp_path: Path, songbloom_case: SimpleNamespace,
) -> None:
    config = _songbloom_config(tmp_path, None, style="text only")
    preview = build_post_train_sample_config(
        config, tmp_path / "run", tmp_path / "samples", adapter_path=tmp_path / "adapter",
    )
    assert preview.eval.reference_audio is None
    assert preview.eval.style_prompt == "text only"
    assert preview.eval.lyrics == "explicit lyrics"
    prompt = _songbloom_style(songbloom_case, preview)
    assert tuple(prompt.shape) == (1, 16000)
    assert torch.count_nonzero(prompt).item() == 0
    assert songbloom_case.audio == []
