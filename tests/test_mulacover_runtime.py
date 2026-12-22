from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from arrietty import mulacover_assets as assets
from arrietty.config_base import ConfigError
from arrietty.config_io import load_run_config
from arrietty.config_mulacover import MODEL_VARIANT, MuLaCoverConfig, validate_mulacover_config
from arrietty.mulacover_assets import (
    HEARTCODEC_FILES,
    MULACOVER_FILES,
    QWEN_FILES,
    asset_paths,
    missing_mulacover_assets,
    validate_mulacover_assets,
)
from arrietty.training import mulacover as runtime


def test_low_memory_training_preset_exposes_cpu_phases_and_full_block_swap() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_run_config(root / "configs" / "mulacover" / "low-memory.yaml")
    assert config.run_mode == "train"
    assert config.trainer.quantization_mode == "convrot8"
    assert config.trainer.block_swap_count == 31
    assert config.mulacover.token_source == "heartcodec_encoder"
    assert config.mulacover.codec_device == "cpu"
    assert config.mulacover.qwen_device == "cpu"
    assert config.mulacover.transcriptor_device == "cpu"


def test_low_memory_inference_preset_loads_adapter_and_cpu_phases() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_run_config(root / "configs" / "mulacover" / "low-memory-inference.yaml")
    assert config.run_mode == "generate"
    assert config.eval.adapter_path == root / "output" / "node-mulacover-low-memory" / "final_adapter"
    assert config.trainer.quantization_mode == "convrot8"
    assert config.trainer.block_swap_count == 31
    assert config.mulacover.cfg_scale == 1.0
    assert config.mulacover.max_audio_length_ms == 8000
    assert config.mulacover.codec_device == "cpu"
    assert config.mulacover.qwen_device == "cpu"


def _config(section: MuLaCoverConfig, *, run_mode: str = "generate", root: Path | None = None) -> SimpleNamespace:
    root = root or Path.cwd()
    return SimpleNamespace(
        run_mode=run_mode,
        mulacover=section,
        eval=SimpleNamespace(adapter_path=None, compare_base=False, seed=19, audio_output=None),
        trainer=SimpleNamespace(
            model_variant=MODEL_VARIANT,
            device="cpu",
            precision="fp32",
            auto_download_checkpoints=False,
            quantization_mode="none",
            block_swap_count=0,
            phase_offload_mode="none",
            optimizer_type="adamw",
            num_workers=0,
            gradient_checkpointing=False,
            offload_encoder=False,
            precompute_vae_latents=False,
            precompute_conditioning_embeddings=False,
        ),
        dataset=SimpleNamespace(manifest_csv=root / "train.csv"),
        lora=SimpleNamespace(
            target_modules=["q_proj", "k_proj", "v_proj", "output_proj"],
            bias="none",
        ),
    )


def test_mulacover_config_preserves_literal_text_and_resolves_paths(tmp_path: Path) -> None:
    tags_file = tmp_path / "inputs/tags.txt"
    tags_file.parent.mkdir()
    tags_file.write_text("topic:[File]", encoding="utf-8")
    section = MuLaCoverConfig.from_dict(
        {
            "source_dir": "vendor/MuLaCover",
            "checkpoint_root": "checkpoints/mulacover",
            "conditioning_mode": "midi",
            "melody_midi": "inputs/melody.mid",
            "chord_midi": "inputs/chords.mid",
            "lyrics": "[Verse]\nA literal lyric",
            "tags": "inputs/tags.txt",
        },
        base_dir=tmp_path,
    )
    assert section.source_dir == (tmp_path / "vendor/MuLaCover").resolve()
    assert section.melody_midi == (tmp_path / "inputs/melody.mid").resolve()
    assert section.lyrics == "[Verse]\nA literal lyric"
    assert section.tags == str(tags_file.resolve())


def test_mulacover_accepts_training_contract_and_rejects_mixed_generation(tmp_path: Path) -> None:
    section = MuLaCoverConfig(
        source_dir=tmp_path / "source",
        checkpoint_root=tmp_path / "ckpt",
        conditioning_mode="reference_audio",
        ref_audio=tmp_path / "reference.wav",
        melody_midi=tmp_path / "melody.mid",
    )
    with pytest.raises(ConfigError, match="mutually exclusive"):
        validate_mulacover_config(_config(section))
    section.melody_midi = None
    section.token_source = "exact"
    section.conditioning_source = "midi"
    validate_mulacover_config(_config(section, run_mode="train", root=tmp_path))
    config = _config(section)
    config.trainer.auto_download_checkpoints = True
    with pytest.raises(ConfigError, match="disable auto_download_checkpoints"):
        validate_mulacover_config(config)


def test_mulacover_allows_empty_tags_for_upstream_zero_style(tmp_path: Path) -> None:
    section = MuLaCoverConfig(
        source_dir=tmp_path / "source",
        checkpoint_root=tmp_path / "ckpt",
        conditioning_mode="midi",
        melody_midi=tmp_path / "melody.mid",
        chord_midi=tmp_path / "chord.mid",
        lyrics="[Instrumental]",
        tags="",
    )
    validate_mulacover_config(_config(section))


def _write_asset_tree(root: Path) -> None:
    paths = asset_paths(root)
    for key in ("mulacover", "codec", "qwen"):
        paths[key].mkdir(parents=True)
    for name in MULACOVER_FILES:
        path = paths["mulacover"] / name
        if path.suffix == ".json":
            path.write_text("{}", encoding="utf-8")
        else:
            path.write_bytes(b"safe")
    for name in HEARTCODEC_FILES:
        path = paths["codec"] / name
        if path.suffix == ".json":
            path.write_text("{}", encoding="utf-8")
        else:
            path.write_bytes(b"safe")
    for name in QWEN_FILES:
        path = paths["qwen"] / name
        path.write_text("{}", encoding="utf-8") if path.suffix == ".json" else path.write_bytes(b"safe")
    mula_shards = [name for name in MULACOVER_FILES if name.endswith(".safetensors")]
    codec_shards = [name for name in HEARTCODEC_FILES if name.endswith(".safetensors")]
    (paths["mulacover"] / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"layer.{i}": name for i, name in enumerate(mula_shards)}}),
        encoding="utf-8",
    )
    (paths["codec"] / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"layer.{i}": name for i, name in enumerate(codec_shards)}}),
        encoding="utf-8",
    )


def test_mulacover_assets_validate_fixed_shards_and_optional_transcriptor(tmp_path: Path) -> None:
    _write_asset_tree(tmp_path)
    assert validate_mulacover_assets(tmp_path)["mulacover"] == tmp_path.resolve() / "MuLaCover"
    missing = missing_mulacover_assets(tmp_path, require_transcriptor=True)
    assert "SymbolicTranscriptor/yourmt3/last.ckpt" in missing

    index = tmp_path / "MuLaCover/model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"bad": "../escape.safetensors"}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="Unsafe shard reference"):
        validate_mulacover_assets(tmp_path)


def test_mulacover_checksum_verification_uses_pinned_manifest(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "MuLaCover"
    model.mkdir()
    payload = model / "tiny.safetensors"
    payload.write_bytes(b"checkpoint")
    digest = hashlib.sha256(b"checkpoint").hexdigest()
    (model / "SHA256SUMS").write_text(f"{digest}  tiny.safetensors\n", encoding="utf-8")
    monkeypatch.setattr(assets, "MULACOVER_SHA256", {"tiny.safetensors": digest})
    assets.verify_mulacover_checksums(model)
    payload.write_bytes(b"modified")
    with pytest.raises(ConfigError, match="SHA-256 mismatch"):
        assets.verify_mulacover_checksums(model)


def test_generate_mulacover_uses_official_pipeline_contract(tmp_path: Path, monkeypatch) -> None:
    melody = tmp_path / "melody.mid"
    chord = tmp_path / "chord.mid"
    melody.write_bytes(b"MThd")
    chord.write_bytes(b"MThd")
    section = MuLaCoverConfig(
        source_dir=tmp_path / "source",
        checkpoint_root=tmp_path / "ckpt",
        conditioning_mode="midi",
        melody_midi=melody,
        chord_midi=chord,
        lyrics="[Verse]\nTest",
        tags="topic:[Test]; genre:[rock]",
        max_audio_length_ms=800,
        lazy_load=True,
    )
    config = _config(section)
    calls: dict[str, object] = {}

    class Pipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["load"] = (path, kwargs)
            return cls()

        def __call__(self, inputs, **kwargs):
            calls["generate"] = (inputs, kwargs)
            with wave.open(str(kwargs["save_path"]), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                wav.writeframes(b"\0\0" * 441)

    monkeypatch.setattr(runtime, "validate_mulacover_assets", lambda *a, **k: {})
    monkeypatch.setattr(runtime, "_pipeline_class", lambda _source: Pipeline)
    metrics: list[dict[str, float]] = []
    runtime.generate_mulacover(
        config,
        run_dir=tmp_path / "run",
        log_event=lambda *_args, **_kwargs: None,
        update_metrics=lambda _step, _total, values: metrics.append(values),
    )

    loaded_path, load_kwargs = calls["load"]
    inputs, generate_kwargs = calls["generate"]
    assert loaded_path == str(section.checkpoint_root)
    assert load_kwargs["lazy_load"] is True
    assert {name: str(device) for name, device in load_kwargs["device"].items()} == {
        "mulacover": "cpu", "codec": "cpu", "qwen": "cpu", "transcriptor": "cpu",
    }
    assert inputs["melody_midi"] == str(melody.resolve())
    assert inputs["chord_midi"] == str(chord.resolve())
    assert generate_kwargs["topk"] == 250
    assert generate_kwargs["max_audio_length_ms"] == 800
    assert metrics == [{"output_bytes": float((tmp_path / "run" / "generated.wav").stat().st_size)}]


@pytest.mark.parametrize("with_adapter", [False, True])
def test_generate_mulacover_prepares_cache_before_cpu_staged_swap(
    tmp_path: Path, monkeypatch, with_adapter: bool,
) -> None:
    from arrietty.training import block_swap

    (tmp_path / "melody.mid").write_bytes(b"MThd")
    (tmp_path / "chord.mid").write_bytes(b"MThd")
    section = MuLaCoverConfig(
        source_dir=tmp_path / "source", checkpoint_root=tmp_path / "ckpt",
        conditioning_mode="midi", melody_midi=tmp_path / "melody.mid",
        chord_midi=tmp_path / "chord.mid", model_device="cuda:0",
        codec_device="cpu", qwen_device="cpu", cfg_scale=1.5,
    )
    config = _config(section)
    config.trainer.quantization_mode = "convrot8"
    config.trainer.block_swap_count = 2
    config.eval.adapter_path = tmp_path / "adapter" if with_adapter else None
    calls: list[str] = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(2)])
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

        def setup_caches(self, batch_size):
            assert batch_size == 2
            self.backbone.layers[0].register_buffer("kv_cache", torch.zeros(1))
            calls.append("cache")

    model = Model()

    class Pipeline:
        def __init__(self, devices):
            self.devices = dict(devices)
            self.mulacover = model
            self._cache_batch_size = None

        @classmethod
        def from_pretrained(cls, _path, *, device, **_kwargs):
            assert device["mulacover"].type == "cpu"
            calls.append("load_cpu")
            return cls(device)

        def __call__(self, _inputs, **kwargs):
            assert self.devices["mulacover"] == torch.device("cuda:0")
            assert self._cache_batch_size == 2
            calls.append("generate")
            with wave.open(str(kwargs["save_path"]), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                wav.writeframes(b"\0\0" * 441)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _seed: None)
    monkeypatch.setattr(runtime, "validate_mulacover_assets", lambda *_a, **_k: {})
    monkeypatch.setattr(runtime, "_pipeline_class", lambda _source: Pipeline)
    monkeypatch.setattr(runtime, "_inject_adapter", lambda *_a: calls.append("adapter"))
    def quantize(current_model, *_args, **_kwargs):
        if not with_adapter:
            assert all(not parameter.requires_grad for parameter in current_model.parameters())
        calls.append("quantize")

    monkeypatch.setattr(runtime, "quantize_frozen_linears", quantize)
    monkeypatch.setattr(runtime, "_separate_shared_rotary_caches", lambda _model: calls.append("rope"))
    monkeypatch.setattr(runtime, "_move_model_without_swapped_blocks", lambda *_a: calls.append("place"))

    def install(_model, _blocks, _config, *, device, log_event):
        assert device == torch.device("cuda:0")
        assert hasattr(model.backbone.layers[0], "kv_cache")
        calls.append("install")
        return object()

    monkeypatch.setattr(block_swap, "install_transformer_block_swap", install)
    monkeypatch.setattr(block_swap, "remove_transformer_block_swap", lambda _model: calls.append("close"))
    runtime.generate_mulacover(
        config, run_dir=tmp_path / "run", log_event=lambda *_args: None,
        update_metrics=lambda *_args: None,
    )
    expected = ["load_cpu"] + (["adapter"] if with_adapter else [])
    assert calls == expected + ["quantize", "rope", "place", "cache", "install", "generate", "close"]


def test_mulacover_training_manifest_requires_declared_columns(tmp_path: Path) -> None:
    manifest = tmp_path / "train.csv"
    manifest.write_text("id,lyrics,tags\n1,hello,rock\n", encoding="utf-8")
    section = MuLaCoverConfig(
        source_dir=tmp_path / "source",
        checkpoint_root=tmp_path / "ckpt",
        token_source="exact",
        conditioning_source="midi",
    )
    config = _config(section, run_mode="train", root=tmp_path)
    with pytest.raises(ConfigError, match="missing columns"):
        runtime._read_training_rows(config)


def test_mulacover_training_writes_reloadable_lora(tmp_path: Path, monkeypatch) -> None:
    from arrietty.config_io import load_run_config

    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps([[index % 11 for index in range(8)] for _ in range(3)]), encoding="utf-8")
    melody, chord = tmp_path / "melody.mid", tmp_path / "chord.mid"
    melody.write_bytes(b"MThd")
    chord.write_bytes(b"MThd")
    manifest = tmp_path / "train.csv"
    manifest.write_text(
        "id,split,lyrics,tags,audio_tokens_path,melody_midi,chord_midi\n"
        f"one,train,[Verse] test,genre:[rock],{tokens.name},{melody.name},{chord.name}\n",
        encoding="utf-8",
    )
    config = load_run_config(Path(__file__).parents[1] / "configs/mulacover/example.yaml")
    config.dataset.manifest_csv = manifest
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.trainer.epochs = 1
    config.trainer.gradient_accumulation = 1
    config.trainer.warmup_steps = 0
    config.trainer.resume_from = None
    config.mulacover.source_dir = tmp_path / "source"
    config.mulacover.checkpoint_root = tmp_path / "checkpoints"
    config.mulacover.max_training_frames = 3

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(audio_num_codebooks=8)
            self.q_proj = torch.nn.Linear(2, 2, bias=False)

    model = TinyModel()

    class Pipeline:
        mulacover = model

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def preprocess(self, *_args, **_kwargs):
            return {
                "tokens": torch.zeros((1, 2, 9), dtype=torch.long),
                "tokens_mask": torch.ones((1, 2, 9), dtype=torch.bool),
                "pianoroll": torch.zeros((1, 2, 256)),
                "drum_pianoroll": torch.zeros((1, 2, 128)),
                "chord": torch.zeros((1, 2, 12)),
                "context_mask": torch.ones((1, 2), dtype=torch.bool),
                "qwen_embedding": torch.zeros((1, 4)),
                "qwen_indices": torch.tensor([0]),
                "muq_embedding": torch.zeros((1, 3)),
                "muq_indices": torch.tensor([1]),
            }

    monkeypatch.setattr(runtime, "validate_mulacover_assets", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(runtime, "_pipeline_class", lambda _source: Pipeline)

    def tiny_loss(current_model, **_kwargs):
        value = current_model.q_proj(torch.ones((1, 2)))
        return (value - 0.25).square().mean()

    monkeypatch.setattr(runtime, "teacher_forcing_loss", tiny_loss)
    run_dir = tmp_path / "run"
    metrics: list[dict[str, float]] = []
    runtime.train_mulacover_lora(
        config,
        run_dir=run_dir,
        log_event=lambda *_args, **_kwargs: None,
        update_metrics=lambda _step, _total, values: metrics.append(values),
    )
    adapter = run_dir / "final_adapter"
    assert (adapter / "lora.pt").is_file()
    metadata = json.loads((adapter / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["format"] == "arrietty-mulacover-lora-v1"
    assert metadata["target_modules"] == ["q_proj", "k_proj", "v_proj", "output_proj"]
    assert metrics and metrics[-1]["loss"] >= 0

    fresh = TinyModel()
    matched = runtime._inject_adapter(fresh, config, adapter)
    assert matched == ["q_proj"]


def test_block_swap_separates_shared_rotary_cache_without_changing_values() -> None:
    class Attention(torch.nn.Module):
        def __init__(self, rope):
            super().__init__()
            self.pos_embeddings = rope

    class Layer(torch.nn.Module):
        def __init__(self, rope):
            super().__init__()
            self.attn = Attention(rope)

    class Rope(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.arange(8))

    rope = Rope()
    backbone = SimpleNamespace(layers=[Layer(rope), Layer(rope), Layer(rope)])
    decoder_rope = Rope()
    decoder = SimpleNamespace(layers=[Layer(decoder_rope), Layer(decoder_rope)])
    model = SimpleNamespace(backbone=backbone, decoder=decoder)

    runtime._separate_shared_rotary_caches(model)

    for layers in (backbone.layers, decoder.layers):
        assert len({id(layer.attn.pos_embeddings) for layer in layers}) == len(layers)
        for layer in layers:
            assert torch.equal(layer.attn.pos_embeddings.cache, rope.cache)


def test_block_swap_initial_placement_skips_cpu_resident_layers() -> None:
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Linear(2, 2)
            self.backbone = torch.nn.Module()
            self.backbone.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(2)])

    model = Tiny()
    original = [*model.backbone.layers, *model.decoder.layers]
    runtime._move_model_without_swapped_blocks(model, (2, 3, 4), torch.device("meta"))

    assert model.embedding.weight.device.type == "meta"
    for index, layer in enumerate([*model.backbone.layers, *model.decoder.layers]):
        assert layer is original[index]
        assert layer.weight.device.type == ("cpu" if index >= 2 else "meta")


def test_heartcodec_compat_context_sets_ignore_mismatched_and_initted(monkeypatch) -> None:
    import sys
    from types import ModuleType

    captured: dict[str, object] = {}

    class FakeCodec(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("initted", torch.tensor([False]))

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            captured["kwargs"] = dict(kwargs)
            return cls()

    class FakePipeline:
        pass

    fake_mod = ModuleType("mulacover.fake_pipeline")
    fake_mod.HeartCodec = FakeCodec  # type: ignore[attr-defined]
    FakePipeline.__module__ = fake_mod.__name__
    monkeypatch.setitem(sys.modules, fake_mod.__name__, fake_mod)

    original = FakeCodec.__dict__["from_pretrained"]
    with runtime._heartcodec_compat_context(FakePipeline):
        codec = FakeCodec.from_pretrained("dummy")
        assert captured["kwargs"] == {"ignore_mismatched_sizes": True}
        assert bool(codec.initted.item()) is True
    assert FakeCodec.__dict__["from_pretrained"] is original
