from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from arrietty.checkpoint_catalog import SONGGEN_XCODEC_FILE
from arrietty.config import ConfigError, RunConfig
from arrietty.training.songgen_runtime import (
    _cache_key,
    _validate_dual_track_manifest,
    materialize_preprocessed_dataset,
    prepare_songgen_source,
)


def _config(tmp_path: Path) -> RunConfig:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption,lyrics\nclip.wav,dream pop,a short lyric\n", encoding="utf-8")
    return RunConfig.from_dict({
        "project_name": "songgen-test", "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 30},
        "trainer": {"backend": "songgen", "model_variant": "mixed_pro", "vendor_repo": str(tmp_path / "vendor"), "checkpoints_dir": str(tmp_path / "models")},
        "songgen": {"caption_column": "caption", "lyrics_column": "lyrics"},
    })


def test_songgen_config_rejects_long_clips(tmp_path: Path) -> None:
    config = _config(tmp_path).to_dict()
    config["dataset"]["max_duration"] = 31
    with pytest.raises(ConfigError, match="at most 30 seconds"):
        RunConfig.from_dict(config)


def test_songgen_rejects_unsupported_classifier_free_guidance(tmp_path: Path) -> None:
    config = _config(tmp_path).to_dict()
    config["songgen"]["guidance_scale"] = 3.0
    with pytest.raises(ConfigError, match="does not implement classifier-free guidance"):
        RunConfig.from_dict(config)


def test_songgen_dual_config_requires_distinct_stem_columns(tmp_path: Path) -> None:
    config = _config(tmp_path).to_dict()
    config["trainer"]["model_variant"] = "interleaving_A_V"
    config["songgen"]["vocal_audio_column"] = "stem_path"
    config["songgen"]["accompaniment_audio_column"] = "stem_path"
    with pytest.raises(ConfigError, match="vocal and accompaniment columns must be distinct"):
        RunConfig.from_dict(config)


def test_prepare_songgen_source_places_xcodec_at_upstream_path(tmp_path: Path) -> None:
    config = _config(tmp_path)
    vendor = config.trainer.vendor_repo
    checkpoints = config.trainer.checkpoints_dir
    assert vendor is not None and checkpoints is not None
    (vendor / "songgen").mkdir(parents=True)
    (vendor / "songgen" / "__init__.py").write_text("", encoding="utf-8")
    variant = checkpoints / "mixed_pro"
    variant.mkdir(parents=True)
    (variant / "config.json").write_text("{}", encoding="utf-8")
    codec = checkpoints / "xcodec" / SONGGEN_XCODEC_FILE
    codec.parent.mkdir(parents=True)
    codec.write_bytes(b"codec")
    resolved_vendor, resolved_variant = prepare_songgen_source(config)
    assert resolved_vendor == vendor
    assert resolved_variant == variant
    expected = vendor / "songgen" / "xcodec_wrapper" / "xcodec_infer" / "ckpts" / "general_more" / SONGGEN_XCODEC_FILE
    assert expected.read_bytes() == b"codec"


def test_songgen_template_exposes_dual_track_columns(project_root: Path) -> None:
    from arrietty.graph_templates import _template_graph
    graph = _template_graph(project_root, "songgen")
    node = next(item for item in graph["nodes"] if item["type"] == "songgen_conditioning")
    assert node["params"]["vocal_audio_column"] == "vocal_audio_path"
    assert node["params"]["accompaniment_audio_column"] == "accompaniment_audio_path"


def test_songgen_dual_preprocessing_requires_stem_columns(tmp_path: Path) -> None:
    payload = _config(tmp_path).to_dict()
    payload["trainer"]["model_variant"] = "interleaving_A_V"
    config = RunConfig.from_dict(payload)
    with pytest.raises(ConfigError, match="require explicit vocal and accompaniment columns"):
        materialize_preprocessed_dataset(config, log_event=lambda *args: None)


def test_songgen_dual_preprocessing_rejects_empty_stem_path(tmp_path: Path) -> None:
    payload = _config(tmp_path).to_dict()
    payload["trainer"]["model_variant"] = "interleaving_A_V"
    config = RunConfig.from_dict(payload)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,lyrics,vocal_audio_path,accompaniment_audio_path\n"
        "clip.wav,dream pop,a short lyric,vocal.wav,\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="row 2 requires explicit stem paths.*accompaniment_audio_path"):
        materialize_preprocessed_dataset(config, log_event=lambda *args: None)


def test_songgen_dual_preprocessing_rejects_missing_stem_file(tmp_path: Path) -> None:
    payload = _config(tmp_path).to_dict()
    payload["trainer"]["model_variant"] = "interleaving_A_V"
    config = RunConfig.from_dict(payload)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,lyrics,vocal_audio_path,accompaniment_audio_path\n"
        "clip.wav,dream pop,a short lyric,vocal.wav,accompaniment.wav\n",
        encoding="utf-8",
    )
    (tmp_path / "vocal.wav").write_bytes(b"audio")
    with pytest.raises(ConfigError, match="accompaniment_audio_path does not exist"):
        materialize_preprocessed_dataset(config, log_event=lambda *args: None)


def test_songgen_dual_manifest_accepts_two_explicit_stems(tmp_path: Path) -> None:
    payload = _config(tmp_path).to_dict()
    payload["trainer"]["model_variant"] = "interleaving_A_V"
    config = RunConfig.from_dict(payload)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,lyrics,vocal_audio_path,accompaniment_audio_path\n"
        "clip.wav,dream pop,a short lyric,vocal.wav,accompaniment.wav\n",
        encoding="utf-8",
    )
    (tmp_path / "vocal.wav").write_bytes(b"vocal")
    (tmp_path / "accompaniment.wav").write_bytes(b"accompaniment")

    _validate_dual_track_manifest(config, manifest)


def test_songgen_preprocessor_uses_neutral_runtime_entry() -> None:
    source = (Path(__file__).parents[1] / "src" / "arrietty" / "training" / "songgen_runtime.py").read_text(
        encoding="utf-8"
    )
    assert "runtime_entry_path()" in source
    assert '"songgen-preprocess"' in source
    assert '"-m", "arrietty.training.songgen_preprocess_entry"' not in source


def test_songgen_training_freezes_everything_before_lora_injection() -> None:
    source = (Path(__file__).parents[1] / "src" / "arrietty" / "training" / "songgen.py").read_text(
        encoding="utf-8"
    )
    freeze = source.index("model.requires_grad_(False)")
    inject = source.index("model.decoder = get_peft_model")
    assert freeze < inject


class _GeneratedSongGen:
    def __init__(self, generated):
        self.generated = generated
        self.calls: list[dict] = []
        self.config = SimpleNamespace(sampling_rate=16_000)
        self.decoder = SimpleNamespace(config=SimpleNamespace(num_codebooks=8))

    def to(self, _device):
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.generated


def _generation_config(tmp_path: Path, *, variant: str, duration: float, max_tokens: int) -> RunConfig:
    payload = _config(tmp_path).to_dict()
    payload["trainer"]["model_variant"] = variant
    payload["songgen"].update({"duration_seconds": duration, "max_new_tokens": max_tokens})
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    payload["eval"].update({"adapter_path": str(adapter), "audio_output": str(tmp_path / "sample.wav")})
    return RunConfig.from_dict(payload)


def _mock_generation(monkeypatch, model: _GeneratedSongGen):
    from arrietty.training import songgen as runtime
    import soundfile

    writes: list[tuple[Path, np.ndarray, int]] = []
    monkeypatch.setattr(runtime, "load_songgen_model", lambda config, adapter: (model, "checkpoint", None))
    monkeypatch.setattr(runtime, "import_songgen", lambda: object())
    monkeypatch.setattr(runtime, "build_songgen_text_inputs", lambda *args, **kwargs: {"input_ids": torch.ones(1, 1)})
    monkeypatch.setattr(soundfile, "write", lambda path, audio, rate: writes.append((Path(path), np.array(audio), rate)))
    return runtime, writes


def test_songgen_mixed_duration_sets_delayed_token_window_and_crops_audio(tmp_path: Path, monkeypatch) -> None:
    config = _generation_config(tmp_path, variant="mixed_pro", duration=2.0, max_tokens=500)
    model = _GeneratedSongGen(torch.zeros(1, 1, 40_000))
    runtime, writes = _mock_generation(monkeypatch, model)
    metrics = []

    runtime.generate_songgen(config, run_dir=tmp_path, log_event=lambda *args: None, update_metrics=lambda *args: metrics.append(args))

    call = model.calls[0]
    assert call["min_new_tokens"] == call["max_new_tokens"] == 107  # 100 codec frames + 7 delayed frames
    assert call["guidance_scale"] == config.songgen.guidance_scale
    assert len(writes) == 1
    assert writes[0][1].shape == (32_000,)
    assert metrics[0][2]["duration_seconds"] == 2.0


def test_songgen_dual_duration_accounts_for_interleaving_and_never_pads(tmp_path: Path, monkeypatch) -> None:
    config = _generation_config(tmp_path, variant="interleaving_A_V", duration=2.0, max_tokens=180)
    stems = (torch.ones(1, 25_000, 1), torch.ones(1, 25_000, 1))
    model = _GeneratedSongGen(stems)
    runtime, writes = _mock_generation(monkeypatch, model)
    metrics = []

    runtime.generate_songgen(config, run_dir=tmp_path, log_event=lambda *args: None, update_metrics=lambda *args: metrics.append(args))

    call = model.calls[0]
    assert call["min_new_tokens"] == call["max_new_tokens"] == 180  # hard ceiling below 2 * (100 + 7)
    assert call["guidance_scale"] == config.songgen.guidance_scale
    assert [audio.shape for _path, audio, _rate in writes] == [(25_000,), (25_000,), (25_000,)]
    assert metrics[0][2]["duration_seconds"] == 25_000 / 16_000


def test_songgen_cache_key_tracks_resolved_audio_across_manifests(tmp_path: Path) -> None:
    first_root, second_root = tmp_path / "first", tmp_path / "second"
    first_root.mkdir(); second_root.mkdir()
    first = _config(first_root)
    second = _config(second_root)
    assert first.dataset.manifest_csv is not None and second.dataset.manifest_csv is not None
    (first_root / "clip.wav").write_bytes(b"same audio")
    (second_root / "clip.wav").write_bytes(b"same audio")
    assert _cache_key(first) != _cache_key(second)

    shared_manifest = f"audio_path,caption,lyrics\n{first_root / 'clip.wav'},dream pop,a short lyric\n"
    first.dataset.manifest_csv.write_text(shared_manifest, encoding="utf-8")
    second.dataset.manifest_csv.write_text(shared_manifest, encoding="utf-8")
    assert _cache_key(first) == _cache_key(second)
