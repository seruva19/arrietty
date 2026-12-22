"""Tests for AudioGen, the AudioCraft family's text-to-sound member.

The tests cover its ten-second window, text-only conditioner, revision-pinned checkpoint,
and generation parameters.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig


def _payload(tmp_path: Path, **audiocraft) -> dict:
    manifest = tmp_path / "data.csv"
    manifest.write_text("audio_path,caption\n", encoding="utf-8")
    (tmp_path / "adapter").mkdir(exist_ok=True)
    return {
        "project_name": "audiogen",
        "output_dir": str(tmp_path / "out"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10},
        "trainer": {"backend": "audiogen", "model_variant": "audiogen-medium", "device": "cpu",
                    "checkpoints_dir": str(tmp_path / "models"), "vendor_repo": str(tmp_path / "vendor")},
        "eval": {"adapter_path": str(tmp_path / "adapter"), "audio_output": str(tmp_path / "sound.wav"),
                 "style_prompt": "a dog barking"},
        "audiocraft": audiocraft,
    }


def test_ten_seconds_is_the_limit(tmp_path: Path) -> None:
    assert RunConfig.from_dict(_payload(tmp_path, duration_seconds=10)).audiocraft.duration_seconds == 10
    with pytest.raises(ConfigError, match="between 0 and 10 seconds"):
        RunConfig.from_dict(_payload(tmp_path, duration_seconds=11))


def test_only_the_released_checkpoint_is_accepted(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["trainer"]["model_variant"] = "musicgen-style"
    with pytest.raises(ConfigError, match="not supported"):
        RunConfig.from_dict(payload)


def test_the_checkpoint_revision_is_pinned() -> None:
    from arrietty.audiocraft_assets import REPOS, REVISIONS
    from arrietty.training.audiocraft_runtime import REPOS as RUNTIME_REPOS

    assert REPOS["audiogen-medium"] == RUNTIME_REPOS["audiogen-medium"] == "facebook/audiogen-medium"
    assert len(REVISIONS["audiogen-medium"]) == 40


def test_the_conditioning_node_offers_a_caption_and_nothing_else(tmp_path: Path) -> None:
    from arrietty.model_backends import audiogen

    definitions = audiogen.build_node_definitions(tmp_path, {"audiogen_checkpoints": "c", "audiocraft_vendor": "v"})
    conditioning = str(definitions["audiogen_conditioning"])
    assert "caption_column" in conditioning
    assert "reference_audio" not in conditioning and "chords" not in conditioning
    assert audiogen.CLIP_WINDOW_OVERRIDES == {"max_duration": 10}


def test_readiness_is_declared_non_commercial() -> None:
    from arrietty.backend_facts import backend_attribute

    readiness = backend_attribute("audiogen", "READINESS")
    assert readiness["non_commercial"] is True and "CC-BY-NC-4.0" in readiness["terms"]


@pytest.mark.parametrize("with_adapter", [False, True])
def test_generation_sets_audiogen_parameters_not_jascos(tmp_path: Path, monkeypatch,
                                                         with_adapter: bool) -> None:
    torch = pytest.importorskip("torch")
    import arrietty.training.audiocraft as family

    calls: dict = {}
    saved: dict = {}

    class Module:
        def __init__(self):
            self.device = torch.device("cpu")

        def to(self, _device):
            self.device = _device
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(()), requires_grad=False)])

    class Autocast:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeAudioGen:
        sample_rate = 16_000
        lm = Module()
        compression_model = Module()
        device = torch.device("cuda:0")  # Simulates a recorded device that differs from active placement.
        autocast = Autocast(enabled=True, device_type="cuda", dtype=torch.float16)

        def set_generation_params(self, **kwargs):
            calls.update(kwargs)

        def generate(self, prompts, progress=False):
            calls["prompts"] = prompts
            return torch.zeros((1, 1, 16_000 * 10))

    model = FakeAudioGen()
    loaded: list[Path | None] = []
    def load(_config, adapter=None):
        loaded.append(adapter)
        return model
    from arrietty.training import runtime_io

    monkeypatch.setattr(family, "load_audiocraft", load)
    monkeypatch.setattr(family, "move_condition_provider", lambda _lm, _device: None)
    monkeypatch.setattr(runtime_io, "save_audio_tensor", lambda path, wav, rate, **_kw: saved.update(path=path, samples=wav.shape[-1], rate=rate))

    payload = _payload(tmp_path, duration_seconds=4, temperature=0.8, guidance_scale=2.5)
    if not with_adapter:
        payload["eval"]["adapter_path"] = None
    config = RunConfig.from_dict(payload)
    family.generate_audiocraft(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)

    assert calls == {"duration": 4.0, "top_k": 250, "top_p": 0.0, "temperature": 0.8, "cfg_coef": 2.5,
                     "prompts": ["a dog barking"]}
    assert (saved["samples"], saved["rate"]) == (16_000 * 4, 16_000)
    assert model.device == torch.device("cpu")
    assert model.autocast.kwargs == {"enabled": False}
    assert loaded == [config.eval.adapter_path]


def test_native_loader_requires_the_exact_local_audiogen_inventory(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training import audiocraft_runtime
    config = RunConfig.from_dict(_payload(tmp_path))
    checked = []
    monkeypatch.setattr(audiocraft_runtime, "verify_audiogen_assets", lambda root: checked.append(root))
    assert audiocraft_runtime.ensure_checkpoint(config) == config.trainer.checkpoints_dir / "audiogen-medium"
    assert checked == [config.trainer.checkpoints_dir / "audiogen-medium"]


def test_local_t5_loader_rejects_text_normalization_that_can_download_spacy_data() -> None:
    from arrietty.training.audiocraft_runtime import _validate_local_audiogen_conditioner

    class Section(dict):
        __getattr__ = dict.__getitem__

    cfg=Section(conditioners=Section(description=Section(
        model="t5",t5=Section(name="t5-large",normalize_text=False))))
    _validate_local_audiogen_conditioner(cfg)
    cfg.conditioners.description.t5["normalize_text"]=True
    with pytest.raises(ConfigError,match="normalization must remain disabled"):
        _validate_local_audiogen_conditioner(cfg)


def test_musicgen_style_requires_exact_local_assets(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training import audiocraft_runtime
    payload = _payload(tmp_path)
    payload["trainer"]["backend"] = "musicgen_style"
    payload["trainer"]["model_variant"] = "musicgen-style"
    config = RunConfig.from_dict(payload)
    checked = []
    monkeypatch.setattr(audiocraft_runtime, "verify_musicgen_style_assets", lambda root: checked.append(root))
    assert audiocraft_runtime.ensure_checkpoint(config) == config.trainer.checkpoints_dir / "musicgen-style"
    assert checked == [config.trainer.checkpoints_dir / "musicgen-style"]


def test_local_musicgen_style_conditioner_contract_rejects_hidden_download_routes() -> None:
    from arrietty.training.audiocraft_runtime import _validate_local_musicgen_style_conditioners

    class Section(dict):
        __getattr__ = dict.__getitem__

    cfg = Section(conditioners=Section(
        description=Section(model="t5", t5=Section(name="t5-base", finetune=False, normalize_text=False)),
        self_wav=Section(model="style", style=Section(model_name="mert")),
    ))
    _validate_local_musicgen_style_conditioners(cfg)
    cfg.conditioners.description.t5["name"] = "t5-large"
    with pytest.raises(ConfigError, match="unexpected text conditioner"):
        _validate_local_musicgen_style_conditioners(cfg)
    cfg.conditioners.description.t5["name"] = "t5-base"
    cfg.conditioners.self_wav.style["model_name"] = "encodec"
    with pytest.raises(ConfigError, match="unexpected style conditioner"):
        _validate_local_musicgen_style_conditioners(cfg)
