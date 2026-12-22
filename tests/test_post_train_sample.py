from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.training.post_train_sample import _adapter_path, build_post_train_sample_config
from arrietty.training.runtime_state import ManagedRun, RunRecord


@pytest.mark.parametrize("backend", ["diffrhythm2", "funmusic", "muse", "tria", "midigpt", "moonbeam"])
def test_post_train_adapter_discovery_includes_native_sampling_backends(
    tmp_path: Path, backend: str,
) -> None:
    final = tmp_path / "final_adapter"
    final.mkdir()
    config = SimpleNamespace(trainer=SimpleNamespace(backend=backend))

    assert _adapter_path(config, tmp_path) == final


def test_diffrhythm2_adapter_discovery_falls_back_to_latest_checkpoint(tmp_path: Path) -> None:
    for step in (1, 12):
        checkpoint = tmp_path / "checkpoints" / f"step-{step:06d}" / "lora.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"adapter")
    config = SimpleNamespace(trainer=SimpleNamespace(backend="diffrhythm2"))

    assert _adapter_path(config, tmp_path) == (
        tmp_path / "checkpoints" / "step-000012" / "lora.pt"
    )


def test_post_train_sample_uses_final_adapter(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption,lyrics\na.wav,dreamy synth,hello world\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "sample", "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10},
        "trainer": {"backend": "songbloom", "checkpoints_dir": str(tmp_path / "models"), "model_variant": "songbloom_full_150s"},
    })
    run_dir = tmp_path / "run"
    (run_dir / "final_adapter").mkdir(parents=True)
    generated = build_post_train_sample_config(config, run_dir, run_dir / "samples")
    assert generated.run_mode == "generate"
    assert generated.eval.adapter_path == run_dir / "final_adapter"
    assert generated.eval.style_prompt == "dreamy synth"
    assert generated.eval.reference_audio == (tmp_path / "a.wav").resolve()
    assert generated.eval.lyrics == "[intro] [inst] [outro]"
    assert generated.eval.steps == 1


def test_audiox_default_post_train_sample_uses_saved_adapter_and_preserves_generation_contract(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption\nfixture.wav,task-authored electronic pulse\n",
        encoding="utf-8",
    )
    checkpoints = tmp_path / "released-assets"
    config = RunConfig.from_dict({
        "project_name": "audiox-post-sample",
        "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10},
        "trainer": {
            "backend": "audiox",
            "model_variant": "audiox-base",
            "checkpoints_dir": str(checkpoints),
            "precision": "fp32",
        },
        "lora": {"target_modules": ["self_attn.to_qkv"]},
        "audiox": {
            "prompt": "configured AudioX prompt",
            "conditioning_seconds": 10,
            "steps": 4,
            "cfg_scale": 3.5,
            "sampler_type": "dpmpp-3m-sde",
            "sigma_min": 0.3,
            "sigma_max": 500,
        },
        "eval": {
            "adapter_path": None,
            "compare_base": True,
            "compare_base_once": True,
            "duration_seconds": 7,
            "steps": 3,
        },
    }, validate=False)
    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)
    sample_dir = run_dir / "samples"

    generated = build_post_train_sample_config(config, run_dir, sample_dir)

    assert generated.run_mode == "generate"
    assert generated.eval.adapter_path == adapter
    assert generated.eval.audio_output == sample_dir
    assert generated.eval.compare_base is True
    assert generated.eval.compare_base_once is True
    assert generated.eval.duration_seconds == 7
    assert generated.eval.steps == 3
    assert generated.audiox == config.audiox
    assert generated.trainer.checkpoints_dir == checkpoints


def test_rift_svc_post_train_sample_uses_custom_manifest_source_and_speaker(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "voice.wav"
    source.write_bytes(b"fixture")
    manifest = corpus / "manifest.csv"
    manifest.write_text("recording,performer\nvoice.wav,alto\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "rift-post-sample",
        "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {
            "backend": "rift_svc", "model_variant": "rift-svc-v3-512-8",
            "checkpoints_dir": str(tmp_path / "models"),
        },
        "rift_svc": {"audio_column": "recording", "speaker_column": "performer"},
    }, validate=False)
    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"spk2idx": {"alto": 0}}), encoding="utf-8",
    )

    generated = build_post_train_sample_config(config, run_dir, run_dir / "samples")

    assert generated.rift_svc.source_path == source.resolve()
    assert generated.rift_svc.speaker == "alto"
    assert generated.eval.adapter_path == adapter


def test_rift_svc_post_train_sample_preserves_explicit_source_and_rejects_unknown_speaker(
    tmp_path: Path,
) -> None:
    manifest_source = tmp_path / "manifest.wav"
    manifest_source.write_bytes(b"manifest")
    explicit_source = tmp_path / "explicit.wav"
    explicit_source.write_bytes(b"explicit")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,speaker\nmanifest.wav,manifest-voice\n", encoding="utf-8")
    base = {
        "project_name": "rift-explicit-sample", "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {
            "backend": "rift_svc", "model_variant": "rift-svc-v3-512-8",
            "checkpoints_dir": str(tmp_path / "models"),
        },
    }
    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"spk2idx": {"explicit-voice": 0, "manifest-voice": 1}}), encoding="utf-8",
    )
    configured = RunConfig.from_dict({
        **base, "rift_svc": {"source_path": str(explicit_source), "speaker": "explicit-voice"},
    }, validate=False)

    generated = build_post_train_sample_config(configured, run_dir, run_dir / "samples")
    assert generated.rift_svc.source_path == explicit_source.resolve()
    assert generated.rift_svc.speaker == "explicit-voice"

    invalid = RunConfig.from_dict({
        **base, "rift_svc": {"source_path": str(explicit_source), "speaker": "unknown"},
    }, validate=False)
    with pytest.raises(ConfigError, match="not one of the trained speakers"):
        build_post_train_sample_config(invalid, run_dir, run_dir / "samples")


def test_rift_svc_comparison_routes_released_base_and_full_state_adapter(tmp_path: Path, monkeypatch) -> None:
    from threading import Event

    from arrietty.training import runtime_execute

    source = tmp_path / "source.wav"
    source.write_bytes(b"fixture")
    adapter = tmp_path / "adapter"
    config = RunConfig.from_dict({
        "project_name": "rift-compare", "output_dir": str(tmp_path / "runs"), "run_mode": "generate",
        "trainer": {
            "backend": "rift_svc", "model_variant": "rift-svc-v3-512-8",
            "checkpoints_dir": str(tmp_path / "models"),
        },
        "rift_svc": {"source_path": str(source), "speaker": "alto", "steps": 32},
        "eval": {"adapter_path": str(adapter), "compare_base": True, "seed": 17},
    }, validate=False)
    record = SimpleNamespace(output_dir=tmp_path / "run", sample_dir=tmp_path / "run" / "samples")
    managed = SimpleNamespace(record=record, stop_event=Event())
    seen = []
    monkeypatch.setattr(runtime_execute, "_execute_single_generate", lambda _managed, variant: seen.append(variant))
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime_execute, "_execute_comparison", lambda *_args: pytest.fail("generic zero-adapter path used"))

    runtime_execute._execute_generate(managed, config)

    assert [item.eval.adapter_path for item in seen] == [None, adapter]
    assert [item.rift_svc.speaker for item in seen] == ["", "alto"]
    assert [item.eval.audio_output.name for item in seen] == ["base", "trained"]
    assert all(item.rift_svc.source_path == source.resolve() for item in seen)
    assert all(item.rift_svc.steps == 32 and item.eval.seed == 17 for item in seen)
    assert all(not item.eval.compare_base for item in seen)


@pytest.mark.parametrize(
    "backend",
    [
        "diffsinger",
        "gansynth",
        "jukebox",
        "mulacover",
        "musegran",
        "musicon_gen",
        "nsynth",
        "phraseldm",
        "rule_guided_music",
        "ultimate_drums",
        "vidmuse",
    ],
)
def test_native_final_adapter_backends_build_default_post_train_sample_config(
    tmp_path: Path, backend: str,
) -> None:
    manifest = tmp_path / f"{backend}.csv"
    manifest.write_text(
        "audio_path,caption\nfixture.wav,task-authored test fixture\n",
        encoding="utf-8",
    )
    checkpoints = tmp_path / "released-assets" / backend
    config = RunConfig.from_dict({
        "project_name": f"{backend}-post-sample",
        "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10},
        "trainer": {
            "backend": backend,
            "model_variant": f"{backend}-test-variant",
            "checkpoints_dir": str(checkpoints),
            "precision": "fp32",
        },
        "eval": {
            "adapter_path": None,
            "compare_base": True,
            "compare_base_once": True,
            "duration_seconds": 6,
            "steps": 2,
        },
    }, validate=False)
    backend_section = getattr(config, backend)
    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)

    generated = build_post_train_sample_config(config, run_dir, run_dir / "samples")

    assert generated.run_mode == "generate"
    assert generated.eval.adapter_path == adapter
    assert generated.eval.compare_base is True
    assert generated.eval.compare_base_once is True
    assert generated.eval.duration_seconds == 6
    assert generated.eval.steps == 2
    assert generated.trainer.checkpoints_dir == checkpoints
    assert getattr(generated, backend) == backend_section


def test_moonbeam_post_train_sample_uses_native_final_adapter_and_prompt(tmp_path: Path) -> None:
    midi = tmp_path / "prompt.mid"
    midi.write_bytes(b"MThd")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path\nprompt.mid\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "moonbeam-sample",
        "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {
            "backend": "moonbeam", "model_variant": "moonbeam-309m",
            "checkpoints_dir": str(tmp_path / "models"),
        },
        "moonbeam": {"prompt_midi": str(midi), "generation_mode": "continuation"},
    }, validate=False)
    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        '{"backend":"moonbeam","variant":"moonbeam-309m"}', encoding="utf-8"
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"saved adapter")
    sample_dir = run_dir / "samples"

    generated = build_post_train_sample_config(config, run_dir, sample_dir)

    assert generated.run_mode == "generate"
    assert generated.eval.adapter_path == adapter
    assert generated.eval.audio_output == sample_dir
    assert generated.moonbeam.prompt_midi == midi
    assert (generated.eval.adapter_path / "adapter_config.json").is_file()
    assert (generated.eval.adapter_path / "adapter_model.safetensors").is_file()


@pytest.mark.parametrize("backend,section", [("tria", "tria")])
def test_native_post_train_sample_binds_discovered_adapter_to_backend_section(
    tmp_path: Path, backend: str, section: str,
) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption,lyrics\na.wav,test,[Instrumental]\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "native-sample",
        "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": backend, "model_variant": "test",
                    "checkpoints_dir": str(tmp_path / "models")},
    }, validate=False)
    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)

    generated = build_post_train_sample_config(config, run_dir, run_dir / "samples")

    assert generated.eval.adapter_path == adapter
    assert getattr(generated, section).adapter_path == adapter
    assert generated.tria.output_wav == run_dir / "samples/tria.wav"


def test_midigpt_post_train_sample_uses_real_manifest_conditioning(tmp_path: Path) -> None:
    midi = tmp_path / "fixture.mid"
    midi.write_bytes(b"MThd")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path,caption\nfixture.mid,test\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "midigpt-sample", "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": "midigpt", "model_variant": "midigpt-yellow-small",
                    "checkpoints_dir": str(tmp_path / "models")},
    }, validate=False)
    run_dir = tmp_path / "run"; adapter = run_dir / "final_adapter"; adapter.mkdir(parents=True)

    generated = build_post_train_sample_config(config, run_dir, run_dir / "samples")

    assert generated.eval.adapter_path == adapter
    assert generated.midigpt.adapter_path == adapter
    assert generated.midigpt.input_midi == midi.resolve()
    assert generated.midigpt.output_midi == run_dir / "samples/midigpt.mid"


@pytest.mark.parametrize("value", ["", "missing.mid"])
def test_midigpt_post_train_sample_rejects_missing_manifest_conditioning(
    tmp_path: Path, value: str,
) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"midi_path\n{value}\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "midigpt-sample", "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": "midigpt", "model_variant": "midigpt-yellow-small",
                    "checkpoints_dir": str(tmp_path / "models")},
    }, validate=False)
    run_dir = tmp_path / "run"; (run_dir / "final_adapter").mkdir(parents=True)

    with pytest.raises(ConfigError, match="existing MIDI"):
        build_post_train_sample_config(config, run_dir, run_dir / "samples")


def test_minimax_music3_post_train_sample_uses_final_adapter(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,audio_path,caption\nsmoke,a.wav,ambient piano\n", encoding="utf-8")
    config = RunConfig.from_dict({
        "project_name": "music3-sample",
        "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10},
        "trainer": {
            "backend": "minimax_music3",
            "model_variant": "music3",
            "checkpoints_dir": str(tmp_path / "models"),
        },
        "minimax_music3": {
            "dit_path": str(tmp_path / "dit.safetensors"),
            "dav_decoder_path": str(tmp_path / "dav.safetensors"),
            "dav_encoder_path": str(tmp_path / "dav.pth"),
        },
    })
    run_dir = tmp_path / "run"
    (run_dir / "final_adapter").mkdir(parents=True)

    generated = build_post_train_sample_config(config, run_dir, run_dir / "samples")

    assert generated.eval.adapter_path == run_dir / "final_adapter"


def test_checkpoint_evaluator_discovers_each_numbered_adapter_once(tmp_path: Path) -> None:
    from arrietty.training.checkpoint_evaluation import _saved_checkpoint_paths

    run_dir = tmp_path / "run"
    for step in (1, 7):
        root = run_dir / "checkpoints" / f"step-{step:06d}"
        for branch in ("transformer", "transformer2"):
            adapter = root / branch
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter")

    assert _saved_checkpoint_paths(run_dir) == [
        run_dir / "checkpoints" / "step-000001",
        run_dir / "checkpoints" / "step-000007",
    ]


def test_checkpoint_evaluator_discovers_lightning_step_files(tmp_path: Path) -> None:
    from arrietty.training.checkpoint_evaluation import _checkpoint_label, _saved_checkpoint_paths

    run_dir = tmp_path / "run"
    checkpoint = run_dir / "stable_audio3" / "lora" / "epoch=0-step=1.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    assert _saved_checkpoint_paths(run_dir) == [checkpoint]
    assert _checkpoint_label(checkpoint, 1) == "step-0001"


def test_checkpoint_evaluator_discovers_huggingface_checkpoint_directories(tmp_path: Path) -> None:
    from arrietty.training.checkpoint_evaluation import _checkpoint_label, _saved_checkpoint_paths

    run_dir = tmp_path / "run"
    checkpoint = run_dir / "adapter" / "checkpoint-42"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")

    assert _saved_checkpoint_paths(run_dir) == [checkpoint]
    assert _checkpoint_label(checkpoint, 1) == "checkpoint-0042"


def test_checkpoint_evaluator_renders_every_adapter_and_base_once(tmp_path: Path) -> None:
    from arrietty.training.checkpoint_evaluation import evaluate_saved_checkpoints

    run_dir = tmp_path / "run"
    for epoch in (1, 2):
        checkpoint = run_dir / "checkpoints" / f"epoch-{epoch:04d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
        (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
    config = RunConfig.from_dict({
        "project_name": "checkpoint-review",
        "output_dir": str(tmp_path / "output"),
        "run_mode": "generate",
        "trainer": {"backend": "musicgen", "model_variant": "musicgen-small", "checkpoints_dir": str(tmp_path / "models")},
        "eval": {"adapter_path": str(run_dir / "unused"), "seed": 10, "seeds_per_prompt": 2, "evaluate_saved_checkpoints": True, "compare_base": True, "compare_base_once": True},
    })
    record = RunRecord(
        run_id="review", project_name=config.project_name, model_variant=config.trainer.model_variant,
        config_path=run_dir / "config.yaml", output_dir=run_dir, sample_dir=run_dir / "samples",
        dataset_json=run_dir / "dataset.json", tensor_dir=run_dir / "tensors",
    )
    managed = ManagedRun(record=record, capture_system_stats=False)
    generated: list[RunConfig] = []

    assert evaluate_saved_checkpoints(managed, config, lambda _managed, item: generated.append(item))
    assert [item.eval.checkpoint_step for item in generated] == [1, 1, 2, 2]
    assert [item.eval.seed for item in generated] == [10, 11, 10, 11]
    assert [item.eval.compare_base for item in generated] == [True, True, False, False]
    assert [item.eval.adapter_path for item in generated] == [
        run_dir / "checkpoints" / "epoch-0001",
        run_dir / "checkpoints" / "epoch-0001",
        run_dir / "checkpoints" / "epoch-0002",
        run_dir / "checkpoints" / "epoch-0002",
    ]


def test_checkpoint_evaluator_honors_epoch_sample_cadence(tmp_path: Path) -> None:
    from arrietty.training.checkpoint_evaluation import evaluate_saved_checkpoints

    run_dir = tmp_path / "run"
    for epoch in (1, 2, 3, 4):
        checkpoint = run_dir / "checkpoints" / f"epoch-{epoch:04d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
        (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
    config = RunConfig.from_dict({
        "project_name": "cadence-review", "output_dir": str(tmp_path / "output"), "run_mode": "generate",
        "trainer": {
            "backend": "musicgen", "model_variant": "musicgen-small",
            "checkpoints_dir": str(tmp_path / "models"), "sample_every_n_epochs": 2,
        },
        "eval": {
            "adapter_path": str(run_dir / "unused"), "evaluate_saved_checkpoints": True,
            "compare_base": False,
        },
    })
    record = RunRecord(
        run_id="cadence", project_name=config.project_name, model_variant=config.trainer.model_variant,
        config_path=run_dir / "config.yaml", output_dir=run_dir, sample_dir=run_dir / "samples",
        dataset_json=run_dir / "dataset.json", tensor_dir=run_dir / "tensors",
    )
    generated: list[RunConfig] = []

    assert evaluate_saved_checkpoints(
        ManagedRun(record=record, capture_system_stats=False), config,
        lambda _managed, item: generated.append(item),
    )
    assert [item.eval.checkpoint_step for item in generated] == [2, 4]
