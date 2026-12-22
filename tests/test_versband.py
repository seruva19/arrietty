from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.config_versband import VersBandConfig, validate_versband_config
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph


def test_versband_training_template_compiles_staged_pipeline(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "versband"), project_root=tmp_path).config
    assert config.trainer.backend == "versband"
    assert config.trainer.model_variant == "accompband"
    assert config.versband.ae_warmup_epochs == 1
    assert config.versband.base_warmup_epochs == 1
    assert config.lora.target_modules == ["wq", "wk", "wv", "wk_y", "wv_y", "wo"]


def test_versband_inference_template_requires_reference(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "versband")
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    with pytest.raises(
        ConfigError, match="VersBand generation requires an existing Reference Vocal Audio path"
    ):
        compile_graph_spec(graph, project_root=tmp_path)


def test_versband_inference_reference_is_compiled_from_node(tmp_path: Path) -> None:
    import wave

    graph = _inference_template_graph(tmp_path, "versband")
    reference = tmp_path / "vocal.wav"
    with wave.open(str(reference), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24_000)
        output.writeframes(bytes(2 * 24_000))
    next(node for node in graph["nodes"] if node["id"] == "stems")["params"]["reference_audio_path"] = str(reference)
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.versband.inference_steps == 25
    assert config.versband.reference_audio_path == reference.resolve()
    assert config.versband.reference_audio_path.is_file()


def test_versband_contract_is_train_and_generate() -> None:
    from arrietty.model_backends.versband import RUNTIME_CONTRACT

    assert RUNTIME_CONTRACT["train"][2] == "train_versband_lora"
    assert RUNTIME_CONTRACT["generate"][2] == "generate_versband"


def test_versband_training_disables_recomputation_for_stateful_moe() -> None:
    from arrietty.training.versband import _training_optimization_config, train_versband_lora

    config = SimpleNamespace(trainer=SimpleNamespace(gradient_checkpointing=True, block_swap_count=0))
    log = []
    effective = _training_optimization_config(config, lambda *args: log.append(args))
    assert effective.trainer.gradient_checkpointing is False
    assert config.trainer.gradient_checkpointing is True

    config.trainer.block_swap_count = 1
    with pytest.raises(ConfigError, match="MoE changes state"):
        _training_optimization_config(config, lambda *args: log.append(args))
    with pytest.raises(ConfigError, match="MoE changes state"):
        train_versband_lora(config, run_dir=Path("unused"), log_event=lambda *_: None, update_metrics=lambda *_: None)
    config.trainer.block_swap_fail_if_unsupported = False
    effective = _training_optimization_config(config, lambda *args: log.append(args))
    assert effective.trainer.block_swap_count == 0
    assert effective.trainer.block_swap_resident_blocks == -1
    assert effective.trainer.block_swap_resident_fraction == 1.0
    assert config.trainer.block_swap_count == 1
    assert log[-1][0] == "warning"


def test_versband_manifest_is_required_for_training_and_reference_for_generation(
    tmp_path: Path,
) -> None:
    vendor = tmp_path / "vendor"
    reference = tmp_path / "vocal.wav"
    reference.touch()
    manifest = tmp_path / "manifest.csv"
    manifest.touch()

    def config(*, run_mode: str, manifest_csv: Path | None, reference_audio_path: Path | None):
        return SimpleNamespace(
            run_mode=run_mode,
            trainer=SimpleNamespace(vendor_repo=vendor),
            dataset=SimpleNamespace(manifest_csv=manifest_csv),
            versband=VersBandConfig(reference_audio_path=reference_audio_path),
        )

    with pytest.raises(ConfigError, match="training requires dataset.manifest_csv"):
        validate_versband_config(
            config(run_mode="train", manifest_csv=None, reference_audio_path=None)
        )

    validate_versband_config(
        config(run_mode="train", manifest_csv=manifest, reference_audio_path=None)
    )
    validate_versband_config(
        config(run_mode="generate", manifest_csv=None, reference_audio_path=reference)
    )
    validate_versband_config(
        config(run_mode="generate", manifest_csv=manifest, reference_audio_path=reference)
    )

    with pytest.raises(ConfigError, match="existing Reference Vocal Audio path"):
        validate_versband_config(
            config(run_mode="generate", manifest_csv=None, reference_audio_path=None)
        )
    with pytest.raises(ConfigError, match="existing Reference Vocal Audio path"):
        validate_versband_config(
            config(
                run_mode="generate",
                manifest_csv=manifest,
                reference_audio_path=tmp_path / "missing.wav",
            )
        )


def test_versband_adapter_targets_real_upstream_attention_names() -> None:
    source = (Path(__file__).resolve().parents[1] / "vendor/VersBand/ldm/modules/diffusionmodules/flag_large_dit_moe.py").read_text(encoding="utf-8")
    for name in ("wq", "wk", "wv", "wk_y", "wv_y", "wo"):
        assert f"self.{name} = nn.Linear" in source


def test_versband_generation_uses_official_sampler_wrapper() -> None:
    source = (
        Path(__file__).resolve().parents[1] / "src/arrietty/training/versband.py"
    ).read_text(encoding="utf-8")
    assert "from ldm.models.diffusion.cfm1_audio_sampler import CFMSampler" in source
    assert "model.sample_cfg(" not in source


def test_versband_mel_matches_pinned_upstream_oracle() -> None:
    import pytest

    pytest.importorskip("librosa")
    import torch

    from arrietty.training.versband_data import _mel
    from arrietty.training.versband_runtime import source_context

    vendor = Path(__file__).resolve().parents[1] / "vendor" / "VersBand"
    time = torch.arange(24_000, dtype=torch.float32) / 24_000
    audio = 0.2 * torch.sin(2 * torch.pi * 220 * time)
    hparams = {
        "fft_size": 1280,
        "audio_num_mel_bins": 80,
        "audio_sample_rate": 24_000,
        "hop_size": 320,
        "win_size": 1280,
        "fmin": 0,
        "fmax": 8_000,
    }
    with source_context(vendor):
        from preprocess.NAT_mel import MelNet

        expected = MelNet(hparams)(audio.unsqueeze(0)).squeeze(0)

    actual = _mel(audio)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_versband_four_second_mel_matches_vocoder_duration() -> None:
    import pytest

    pytest.importorskip("librosa")
    import torch

    from arrietty.training.versband_data import HOP_LENGTH, SAMPLE_RATE, _mel

    audio = torch.zeros(4 * SAMPLE_RATE)
    frames = _mel(audio).shape[-1]
    assert frames == 300
    assert frames * HOP_LENGTH == 4 * SAMPLE_RATE


def test_versband_mel_preserves_odd_frame_count() -> None:
    import pytest

    pytest.importorskip("librosa")
    import torch

    from arrietty.training.versband_data import HOP_LENGTH, _mel

    assert _mel(torch.zeros(301 * HOP_LENGTH)).shape[-1] == 301


def test_flash_attn_import_shim_keeps_optimized_symbol_absent(monkeypatch) -> None:
    import sys

    from arrietty.training import versband_runtime

    monkeypatch.setattr(versband_runtime.importlib.util, "find_spec", lambda _name: None)
    installed = versband_runtime._install_flash_attn_import_shim()
    try:
        assert installed == ("flash_attn.bert_padding", "flash_attn")
        assert not hasattr(sys.modules["flash_attn"], "flash_attn_func")
        assert hasattr(sys.modules["flash_attn.bert_padding"], "unpad_input")
    finally:
        for name in installed:
            sys.modules.pop(name, None)


def test_scipy_kaiser_compatibility_is_scoped() -> None:
    import scipy.signal

    from arrietty.training.versband_runtime import source_context

    original = getattr(scipy.signal, "kaiser", None)
    if original is not None:
        delattr(scipy.signal, "kaiser")
    try:
        with source_context(Path(".")):
            assert scipy.signal.kaiser is scipy.signal.windows.kaiser
        assert not hasattr(scipy.signal, "kaiser")
    finally:
        if original is not None:
            scipy.signal.kaiser = original
