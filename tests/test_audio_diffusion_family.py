from __future__ import annotations

import csv
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_templates import _template_graph
from arrietty.training.audio_diffusion_data import AudioDiffusionDataset
from arrietty.training.audio_diffusion import _float_waveform
from arrietty.training.audio_diffusion_runtime import _install_tango_diffusers_compat, _install_tango_scheduler_compat, _json_ready, _legacy_mel, _legacy_pad_center, _patch_audioldm2_language_model, patch_audioldm2_gradient_checkpointing, tango_import_context


@pytest.mark.parametrize("backend", ["audioldm", "audioldm2"])
@pytest.mark.parametrize("device,precision,expected", [
    ("cuda", "fp32", "float32"), ("cuda", "bf16", "bfloat16"),
    ("cuda", "fp16", "float16"), ("cpu", "bf16", "float32"),
])
def test_audio_diffusion_loading_respects_requested_precision(
    tmp_path, monkeypatch, backend, device, precision, expected,
) -> None:
    import torch
    from arrietty.training import audio_diffusion_runtime as runtime

    captured = {}
    def load(*_args, **kwargs):
        captured.update(kwargs)
        captured["source"] = _args[0]
        return SimpleNamespace(language_model=SimpleNamespace())
    pipeline = SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        AudioLDMPipeline=pipeline, AudioLDM2Pipeline=pipeline,
    ))
    monkeypatch.setattr(runtime, "_patch_audioldm2_language_model", lambda _model: None)
    monkeypatch.setattr(runtime, "verify_audioldm_assets", lambda *_args: None)
    monkeypatch.setattr(runtime, "verify_audioldm2_assets", lambda *_args: None)
    config = SimpleNamespace(trainer=SimpleNamespace(
        backend=backend, checkpoints_dir=tmp_path, device=device, precision=precision,
        model_variant="audioldm-s-full-v2" if backend == "audioldm" else "audioldm2-full",
    ))
    runtime._load_diffusers(config)
    assert captured["torch_dtype"] == getattr(torch, expected)
    assert captured["local_files_only"] is True
    assert captured["use_safetensors"] is True
    assert captured["source"] == tmp_path / config.trainer.model_variant


def test_audioldm_large_uses_local_verified_binary_weights(tmp_path, monkeypatch) -> None:
    import torch
    from arrietty.training import audio_diffusion_runtime as runtime

    captured = {}
    pipeline = SimpleNamespace(from_pretrained=lambda *_args, **kwargs: captured.update(kwargs) or object())
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        AudioLDMPipeline=pipeline, AudioLDM2Pipeline=pipeline,
    ))
    monkeypatch.setattr(runtime, "verify_audioldm_assets", lambda *_args: None)
    config = SimpleNamespace(trainer=SimpleNamespace(
        backend="audioldm", checkpoints_dir=tmp_path, device="cpu", precision="fp32",
        model_variant="audioldm-l-full",
    ))
    runtime._load_diffusers(config)
    assert captured == {
        "cache_dir": str(tmp_path / "hf_cache"), "torch_dtype": torch.float32,
        "local_files_only": True, "use_safetensors": False,
    }


@pytest.mark.parametrize("backend", ["audioldm", "audioldm2", "tango", "tango2"])
def test_audio_diffusion_templates_have_real_runtime_contract(tmp_path: Path, backend: str) -> None:
    graph = _template_graph(tmp_path, backend)
    types = {node["type"] for node in graph["nodes"]}
    assert {f"{backend}_conditioning", f"{backend}_sampling", f"trainer_{backend}"} <= types
    module = __import__(f"arrietty.model_backends.{backend}", fromlist=["RUNTIME_CONTRACT"])
    assert module.RUNTIME_CONTRACT["train"][2] == "train_audio_diffusion_lora"
    assert module.RUNTIME_CONTRACT["generate"][2] == "generate_audio_diffusion"


def test_audio_diffusion_dataset_reads_audio_and_caption(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 1600)
    manifest = tmp_path / "data.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path", "caption"])
        writer.writeheader(); writer.writerow({"audio_path": "clip.wav", "caption": "clean piano"})
    config = _config(tmp_path, manifest, "audioldm")
    item = AudioDiffusionDataset(config)[0]
    assert item["caption"] == "clean piano"
    assert tuple(item["fbank"].shape) == (1024, 64)


def test_dpo_is_limited_to_tango2(tmp_path: Path) -> None:
    payload = _payload(tmp_path, tmp_path / "data.csv", "audioldm")
    payload["audio_diffusion"] = {"objective": "dpo"}
    with pytest.raises(ConfigError, match="only for Tango 2"):
        RunConfig.from_dict(payload)


def test_audioldm_loss_uses_pipeline_class_conditioning() -> None:
    source = Path("src/arrietty/training/audio_diffusion.py").read_text(encoding="utf-8")
    assert "encoder_hidden_states=None, class_labels=prompt" in source


def test_audio_diffusion_peft_metadata_is_json_ready() -> None:
    assert _json_ready({"targets": {"to_v", "to_q"}, "layers": (1, 2)}) == {
        "targets": ["to_q", "to_v"], "layers": [1, 2],
    }


def test_audioldm2_transformers5_generation_compatibility() -> None:
    class LegacyLanguageModel:
        pass

    model = LegacyLanguageModel()
    assert _patch_audioldm2_language_model(model)
    assert callable(model._update_model_kwargs_for_generation)
    assert not _patch_audioldm2_language_model(model)


def test_audioldm2_checkpoint_call_inserts_new_diffusers_argument() -> None:
    calls = []

    class Transformer2DModel:
        pass

    class Block:
        def _gradient_checkpointing_func(self, function, *args, **kwargs):
            calls.append(args)

    block = Block()
    unet = type("UNet", (), {"modules": lambda self: [block]})()
    assert patch_audioldm2_gradient_checkpointing(unet) == 1
    block._gradient_checkpointing_func(Transformer2DModel(), *range(7))
    assert calls == [(0, 1, 2, 3, None, 4, 5, 6)]


def test_tango_legacy_randn_tensor_import_is_scoped() -> None:
    import diffusers.utils

    original = getattr(diffusers.utils, "randn_tensor", None)
    if original is not None: delattr(diffusers.utils, "randn_tensor")
    try:
        patched = _install_tango_diffusers_compat()
        assert patched is diffusers.utils
        assert callable(diffusers.utils.randn_tensor)
        delattr(diffusers.utils, "randn_tensor")
    finally:
        if original is not None: diffusers.utils.randn_tensor = original


def test_tango_legacy_librosa_pad_center_accepts_positional_size() -> None:
    calls = []
    def keyword_only(data, *, size, **kwargs):
        calls.append((data, size, kwargs)); return "padded"
    assert _legacy_pad_center(keyword_only, "audio", 4, axis=-1) == "padded"
    assert calls == [("audio", 4, {"axis": -1})]


def test_tango_legacy_librosa_mel_accepts_positional_fields() -> None:
    calls = []
    def keyword_only(**kwargs):
        calls.append(kwargs); return "mel"
    assert _legacy_mel(keyword_only, 16000, 1024, 64, 0, 8000, norm="slaney") == "mel"
    assert calls == [{"norm": "slaney", "sr": 16000, "n_fft": 1024, "n_mels": 64, "fmin": 0, "fmax": 8000}]


def test_tango_removed_sd21_scheduler_has_local_fallback() -> None:
    from diffusers import DDPMScheduler

    state = _install_tango_scheduler_compat()
    try:
        scheduler = DDPMScheduler.from_pretrained("stabilityai/stable-diffusion-2-1", subfolder="scheduler")
        assert scheduler.config.prediction_type == "v_prediction"
        assert scheduler.config.beta_schedule == "scaled_linear"
        assert scheduler.config.num_train_timesteps == 1000
    finally:
        assert state is not None
        setattr(state[0], "from_pretrained", state[1])


def test_tango_runtime_resolves_vendor_unet_config() -> None:
    source = Path("src/arrietty/training/audio_diffusion_runtime.py").read_text(encoding="utf-8")
    assert '(vendor / unet_config).resolve()' in source


def test_audio_diffusion_output_honors_sampler_duration() -> None:
    source = Path("src/arrietty/training/audio_diffusion.py").read_text(encoding="utf-8")
    assert "config.audio_diffusion.duration_seconds * 16_000" in source


def test_tango_pcm_waveform_is_scaled_before_float_write() -> None:
    import numpy as np

    result = _float_waveform(np.asarray([-32768, 0, 32767], dtype=np.int16))
    assert result.dtype == np.float32
    assert np.allclose(result, [-1.0, 0.0, 32767 / 32768])


def test_tango2_runtime_selects_its_official_subpackage() -> None:
    source = Path("src/arrietty/training/audio_diffusion_runtime.py").read_text(encoding="utf-8")
    assert 'vendor / "tango2" if backend == "tango2" else vendor' in source


def _config(root: Path, manifest: Path, backend: str) -> RunConfig:
    return RunConfig.from_dict(_payload(root, manifest, backend))


def _payload(root: Path, manifest: Path, backend: str) -> dict:
    variants = {"audioldm": "audioldm-s-full-v2", "audioldm2": "audioldm2-music-665k",
                "tango": "tango", "tango2": "tango2"}
    trainer = {"backend": backend, "model_variant": variants[backend], "checkpoints_dir": str(root / "models")}
    if backend.startswith("tango"):
        trainer["vendor_repo"] = str(root / "vendor")
    return {"project_name": "audio-test", "output_dir": str(root / "output"),
            "dataset": {"manifest_csv": str(manifest), "max_duration": 10}, "trainer": trainer}


def test_tango_patch_registry_declares_a_fixed_order() -> None:
    from arrietty.training.tango_patches import PATCH_IDS, TANGO_PATCHES

    assert isinstance(TANGO_PATCHES, tuple)
    assert PATCH_IDS == (
        "diffusers.randn_tensor", "librosa.pad_center", "librosa.filters_mel", "diffusers.sd21_scheduler",
        "clap.save_p",
    )
    assert all(patch.reason and callable(patch.needed) and callable(patch.apply) for patch in TANGO_PATCHES)
    assert {patch.patch_id for patch in TANGO_PATCHES if patch.required} == {
        "diffusers.randn_tensor", "diffusers.sd21_scheduler", "clap.save_p",
    }


def test_tango_import_context_records_applied_and_skipped_ids(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training import tango_patches as patches

    order: list[str] = []
    registry = (
        patches.TangoPatch("a.first", "r", True, lambda: True, lambda: _recorder(order, "undo:a.first", "apply:a.first")),
        patches.TangoPatch("b.skipped", "r", False, lambda: False, lambda: (_ for _ in ()).throw(AssertionError)),
        patches.TangoPatch("c.last", "r", False, lambda: True, lambda: _recorder(order, "undo:c.last", "apply:c.last")),
    )
    monkeypatch.setattr(patches, "TANGO_PATCHES", registry)
    with patches.tango_import_context(tmp_path) as record:
        assert record.applied == ["a.first", "c.last"]
        assert record.skipped == ["b.skipped"]
        assert record.nested_entries == 0
        assert str(tmp_path.resolve()) in sys.path
        assert patches.last_patch_record() is record
    assert order == ["apply:a.first", "apply:c.last", "undo:c.last", "undo:a.first"]
    assert str(tmp_path.resolve()) not in sys.path
    assert record.as_dict() == {"applied": ["a.first", "c.last"], "skipped": ["b.skipped"], "nested_entries": 0}


def test_tango_import_context_is_reentrant_and_patches_once(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training import tango_patches as patches

    order: list[str] = []
    registry = (
        patches.TangoPatch("only", "r", True, lambda: True, lambda: _recorder(order, "undo", "apply")),
    )
    monkeypatch.setattr(patches, "TANGO_PATCHES", registry)
    with patches.tango_import_context(tmp_path) as outer:
        with patches.tango_import_context(tmp_path) as inner:
            assert inner is outer
            assert order == ["apply"]
        assert order == ["apply"], "nested exit must not revert the outer patches"
        assert outer.nested_entries == 1
    assert order == ["apply", "undo"]


def test_tango_patch_undo_failures_are_collected_not_skipped() -> None:
    from arrietty.training.tango_patches import revert_tango_patches

    order: list[str] = []

    def failing() -> None:
        order.append("boom")
        raise RuntimeError("undo exploded")

    stack = [("first", lambda: order.append("first")), ("second", failing), ("third", lambda: order.append("third"))]
    with pytest.raises(RuntimeError, match="second"):
        revert_tango_patches(stack)
    assert order == ["third", "boom", "first"]


def _recorder(order: list[str], undo_label: str, apply_label: str):
    order.append(apply_label)
    return lambda: order.append(undo_label)


def test_audio_diffusion_runtime_reexports_the_patch_registry() -> None:
    from arrietty.training import tango_patches

    assert tango_import_context is tango_patches.tango_import_context
    assert _install_tango_diffusers_compat is tango_patches._install_tango_diffusers_compat
    assert _install_tango_scheduler_compat is tango_patches._install_tango_scheduler_compat
    assert _legacy_mel is tango_patches._legacy_mel and _legacy_pad_center is tango_patches._legacy_pad_center
    from arrietty.training.audio_diffusion_runtime import _install_tango_librosa_compat

    assert _install_tango_librosa_compat is tango_patches._install_tango_librosa_compat


@pytest.mark.parametrize("device,empty_cache_calls", [("cpu", 0), ("cuda:0", 1)])
def test_tango_precompute_offload_moves_components_and_clears_cuda_cache(monkeypatch, device, empty_cache_calls):
    import torch
    from arrietty.training.audio_diffusion_tango import offload_tango_components

    moves = []
    cache_calls = []
    class Component:
        def __init__(self, name):
            self.name = name
        def to(self, target):
            moves.append((self.name, target))

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_calls.append(True))
    trainer = SimpleNamespace(offload_after_precompute=True, precompute_vae_latents=True,
                              precompute_conditioning_embeddings=True, device=device)
    bundle = SimpleNamespace(vae=Component("vae"), stft=Component("stft"),
                             model=SimpleNamespace(text_encoder=Component("text_encoder")))
    offload_tango_components(SimpleNamespace(trainer=trainer), bundle)
    assert moves == [("vae", "cpu"), ("stft", "cpu"), ("text_encoder", "cpu")]
    assert len(cache_calls) == empty_cache_calls
