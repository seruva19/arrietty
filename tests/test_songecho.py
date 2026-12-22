"""SongEcho residual conditioning, adapter loading, dropout, and asset-digest tests."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent


def test_the_window_is_upstreams_fixed_training_window() -> None:
    from arrietty.config_songecho import LATENT_FRAMES, MELODY_HOP, SAMPLE_RATE, WINDOW_SAMPLES, WINDOW_SECONDS

    assert WINDOW_SAMPLES == 2_097_152 and SAMPLE_RATE == 44_100
    assert WINDOW_SECONDS == pytest.approx(47.5544, abs=1e-4)
    assert LATENT_FRAMES == 1024
    # 4,097 frames: MuseControlLite's truncation to 4,097 is a no-op for this window
    assert WINDOW_SAMPLES // MELODY_HOP + 1 == 4097


def test_every_downloaded_file_is_pinned_by_digest() -> None:
    from arrietty.songecho_assets import BASE_CORROBORATING_MIRRORS, BASE_WEIGHTS, RELEASE, RELEASE_FILES

    assert len(RELEASE[1]) == 40
    for files in RELEASE_FILES.values():
        assert set(files) == {"adapters.safetensors", "melody_encoder.safetensors"}
        assert all(size > 1_000_000 and len(sha) == 64 for size, sha in files.values())
    assert len(BASE_WEIGHTS) == 4 and all(len(sha) == 64 for _, sha in BASE_WEIGHTS.values())
    assert len({repo for repo, _ in BASE_CORROBORATING_MIRRORS}) == 2


def test_a_base_that_does_not_match_the_digests_is_refused(tmp_path: Path) -> None:
    from arrietty.songecho_assets import BASE_DIR, BASE_WEIGHTS, verify_base

    for name, (size, _) in BASE_WEIGHTS.items():
        path = tmp_path / BASE_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * (1024 if size > 1024 else size))
    with pytest.raises(RuntimeError, match="pinned file"):
        verify_base(tmp_path)


def test_missing_lists_the_release_and_the_base(tmp_path: Path) -> None:
    from arrietty.songecho_assets import missing_songecho_checkpoints

    missing = missing_songecho_checkpoints(tmp_path, "songecho-base")
    assert "SongEcho_base/adapters.safetensors" in missing
    assert any(item.endswith("transformer/diffusion_pytorch_model.safetensors") for item in missing)


def test_source_is_user_provisioned_at_the_pinned_revision() -> None:
    from arrietty.vendor_assets import SONGECHO_SOURCE_FILES, VENDOR_SOURCES, bundled_vendor_source

    assert SONGECHO_SOURCE_FILES == {
        "MuseControlLite_attn_processor.py": "9731cf552a240abbc924d55138bd8ed2e3962507d8e041df72c693be550236cf",
        "melody_processing.py": "e368079f467a552f5306e14a45bce419e511c39c838e022b8d96f44d9a2a5665",
        "stable_audio_multi_cfg_pipe.py": "6e13d2ca60f477857d9c28912be46ec09845c61fa95af74b774966984cbf153e",
        "pipeline.py": "4d20debfc851be115bbe12022dbdee6eca9e43a59d4fcb2372d89bf3ee260974",
    }
    source = VENDOR_SOURCES["songecho"]
    assert source.repository == "https://huggingface.co/fundwotsai2001/Text-to-Music_control_family"
    assert source.revision == "5b01e10b009dc21a98294b848898426051b5a1a7"
    assert bundled_vendor_source("songecho") is None


def test_the_block_passes_the_unnormalised_stream_only_to_processors_that_take_it() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from arrietty.training.musecontrol_diffusers_compat import _block_forward

    seen: dict[str, object] = {}

    class Takes:
        def __call__(self, hidden_states, hidden_states_original=None, encoder_hidden_states=None,
                     encoder_hidden_states_con=None, attention_mask=None):
            seen["original"] = hidden_states_original
            seen["query"] = hidden_states
            return torch.zeros_like(hidden_states)

    class SelfAttention:
        def __call__(self, hidden_states, attention_mask=None, rotary_emb=None):
            return torch.zeros_like(hidden_states)

    class Stock:
        def __call__(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_con=None, attention_mask=None):
            return torch.zeros_like(hidden_states)

    class Attention(torch.nn.Module):
        def __init__(self, processor):
            super().__init__()
            self.processor = processor

        def forward(self, hidden_states, **kwargs):
            return self.processor(hidden_states, **kwargs)

    class Block(torch.nn.Module):
        def __init__(self, processor):
            super().__init__()
            self.norm1, self.norm2, self.norm3 = (torch.nn.LayerNorm(4) for _ in range(3))
            self.attn1 = Attention(SelfAttention())
            self.attn2 = Attention(processor)
            self.ff = torch.nn.Identity()

    x = torch.randn(1, 3, 4)
    _block_forward(Block(Takes()), x)
    # attn1 returns zeros, so the stream after self-attention is x itself - un-normalised
    assert torch.equal(seen["original"], x)
    assert not torch.allclose(seen["query"], x)
    _block_forward(Block(Stock()), x)  # a processor without the argument must not receive it


def _film(variant: str):
    torch = pytest.importorskip("torch")
    from arrietty.training.songecho_runtime import processor_class

    class Processor(torch.nn.Module):
        width = 3 if variant == "songecho-base" else 5
        def __init__(self, **kwargs):
            super().__init__()
            for name in ("con_proj", "hidden_proj", "proj_beta", "proj_gamma"):
                setattr(self, name, torch.nn.Linear(self.width, self.width, bias=False))
    class ZeroProcessor(Processor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            torch.nn.init.zeros_(self.proj_beta.weight)
            torch.nn.init.zeros_(self.proj_gamma.weight)
    class Encoder(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(width, 1))
        def forward(self, indices):
            return self.weight[None] * torch.ones(indices.shape[0], 1, indices.shape[-1])
    processors = SimpleNamespace()
    setattr(processors, f"StableAudioAttnProcessor2_0_echo_{'base' if variant == 'songecho-base' else 'large'}", Processor)
    setattr(processors, f"StableAudioAttnProcessor2_0_echo_{'base' if variant == 'songecho-base' else 'large'}_zero", ZeroProcessor)
    upstream = SimpleNamespace(processors=processors, melody=SimpleNamespace(
        MelodyEncoder_small=lambda: Encoder(384), MelodyEncoder=lambda: Encoder(768)))
    cls = processor_class(upstream, variant)
    film = {f"transformer_blocks.{i}.attn2.processor": cls(layer_id=str(i), hidden_size=768, name="n", cross_attention_dim=768)
            for i in range(2)}
    return torch, upstream, film


def test_adapters_load_strictly_and_round_trip(tmp_path: Path) -> None:
    torch, upstream, film = _film("songecho-base")
    from arrietty.training.songecho_runtime import adapter_state, build_melody_encoder, load_adapter, save_adapter

    encoder = build_melody_encoder(upstream, "songecho-base")
    save_adapter(tmp_path, film, encoder, {"backend": "songecho"})
    _, _, fresh = _film("songecho-base")
    assert load_adapter(tmp_path, fresh, build_melody_encoder(upstream, "songecho-base")) == 8
    for key, value in adapter_state(fresh).items():
        assert torch.equal(value, adapter_state(film)[key])

    from arrietty.training.songecho_runtime import load_adapter_state

    state = {k: v.detach().clone() for k, v in adapter_state(film).items()}
    state.pop(next(iter(state)))
    with pytest.raises(ConfigError, match="missing"):
        load_adapter_state(fresh, state, "partial")
    _, _, large = _film("songecho-large")
    with pytest.raises(ConfigError, match="other variant"):
        load_adapter_state(large, {k: v.detach().clone() for k, v in adapter_state(film).items()}, "base adapter")


def test_the_run_quality_gate_finds_the_release_layout(tmp_path: Path) -> None:
    torch, upstream, film = _film("songecho-base")
    from arrietty.adapter_quality import inspect_adapter_tree
    from arrietty.training.songecho_runtime import build_melody_encoder, save_adapter

    torch.manual_seed(0)
    save_adapter(tmp_path / "final_adapter", film, build_melody_encoder(upstream, "songecho-base"), {"backend": "songecho"})
    report = inspect_adapter_tree(tmp_path)
    names = sorted(Path(item["path"]).name for item in report["adapters"])
    assert names == ["adapters.safetensors", "melody_encoder.safetensors"]
    assert report["ok"], report


def test_training_previews_use_validated_song_or_explicit_melody(tmp_path: Path) -> None:
    from dataclasses import replace

    from arrietty.config import RunConfig
    from arrietty.training.post_train_sample import build_post_train_sample_config

    song = tmp_path / "training.wav"
    song.touch()
    melody = tmp_path / "melody.wav"
    melody.touch()
    manifest = tmp_path / "songs.csv"
    manifest.write_text("recording,description\ntraining.wav,bright music\n", encoding="utf-8")
    config = RunConfig.from_dict(
        {"project_name": "preview", "output_dir": str(tmp_path / "out"),
         "trainer": {"backend": "songecho", "model_variant": "songecho-base",
                     "checkpoints_dir": str(tmp_path / "models")},
         "dataset": {"manifest_csv": str(manifest)},
         "songecho": {"audio_column": "recording", "caption_column": "description", "condition_dropout": True}},
        base_dir=tmp_path, validate=False,
    )
    run = tmp_path / "run"
    (run / "final_adapter").mkdir(parents=True)
    sample = build_post_train_sample_config(config, run, run / "samples")
    assert sample.songecho.melody_path == song.resolve()
    assert sample.eval.adapter_path == run / "final_adapter"
    assert sample.songecho.condition_dropout is True and config.songecho.melody_path is None

    configured = replace(config, songecho=replace(config.songecho, melody_path=melody))
    assert build_post_train_sample_config(configured, run, run / "samples").songecho.melody_path == melody

    manifest.write_text("recording,description\nmissing.wav,bright music\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing or not a file"):
        build_post_train_sample_config(config, run, run / "samples")
    manifest.write_text("recording,description\ntraining.wav,\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="caption is empty"):
        build_post_train_sample_config(config, run, run / "samples")


def test_epoch_cadence_saves_real_release_layout_and_final(tmp_path: Path, monkeypatch) -> None:
    import json
    from contextlib import contextmanager

    torch, upstream, film = _film("songecho-base")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    from arrietty.config import RunConfig
    from arrietty.training import songecho
    from arrietty.training.artifact_index import build_artifact_index
    from arrietty.training.songecho_runtime import build_melody_encoder

    (tmp_path / "training.wav").touch()
    manifest = tmp_path / "songs.csv"
    manifest.write_text("audio_path,caption\ntraining.wav,bright music\n", encoding="utf-8")
    config = RunConfig.from_dict(
        {"project_name": "cadence", "output_dir": str(tmp_path / "out"),
         "trainer": {"backend": "songecho", "model_variant": "songecho-base", "device": "cpu",
                     "checkpoints_dir": str(tmp_path / "models"),
                     "precision": "fp32", "epochs": 3, "batch_size": 1, "gradient_accumulation": 1,
                     "learning_rate": 0.01, "warmup_steps": 0, "gradient_checkpointing": False, "save_every": 2},
         "dataset": {"manifest_csv": str(manifest)},
         "songecho": {"init": "release", "condition_dropout": False}},
        base_dir=tmp_path, validate=False,
    )
    encoder = build_melody_encoder(upstream, "songecho-base")
    pipe = SimpleNamespace(vae=SimpleNamespace(to=lambda *_: None), transformer=SimpleNamespace())
    corpus = [{"latents": torch.ones(2), "melody": torch.ones(8, 2, dtype=torch.long), "caption": "bright music"}]
    monkeypatch.setattr(songecho, "build_model", lambda *_args, **_kwargs: (upstream, pipe, film, encoder))
    monkeypatch.setattr(songecho, "load_adapter", lambda *_args: 8)
    monkeypatch.setattr(songecho, "prepare_corpus", lambda *_args: corpus)
    monkeypatch.setattr(songecho, "encode_melody", lambda module, indices: module(indices))
    parameters = [p for processor in film.values() for p in processor.parameters()] + list(encoder.parameters())
    monkeypatch.setattr(songecho, "diffusion_loss",
                        lambda _pipe, _latents, features, _captions, _device, _dtype:
                        sum(p.square().sum() for p in parameters) + features.square().mean())
    optimize, save = songecho.optimize_loaded_model, songecho.save_adapter
    session_active = []

    @contextmanager
    def tracked_session(*args, **kwargs):
        with optimize(*args, **kwargs):
            session_active.append(True)
            try:
                yield
            finally:
                session_active.pop()

    def tracked_save(*args, **kwargs):
        assert session_active
        return save(*args, **kwargs)

    monkeypatch.setattr(songecho, "optimize_loaded_model", tracked_session)
    monkeypatch.setattr(songecho, "save_adapter", tracked_save)
    steps = []
    run = tmp_path / "run"
    songecho.train_songecho(config, run_dir=run, log_event=lambda *_args: None,
                            update_metrics=lambda step, total, metrics: steps.append((step, total)))
    assert not session_active
    checkpoint = run / "checkpoints" / "epoch-0002"
    final = run / "final_adapter"
    assert steps == [(1, 3), (2, 3), (3, 3)]
    for directory in (checkpoint, final):
        assert {p.name for p in directory.iterdir()} == {
            "adapters.safetensors", "melody_encoder.safetensors", "adapter_config.json"}
    assert json.loads((checkpoint / "adapter_config.json").read_text()) == json.loads((final / "adapter_config.json").read_text())
    old, new = load_file(str(checkpoint / "adapters.safetensors")), load_file(str(final / "adapters.safetensors"))
    assert old.keys() == new.keys() and any(not torch.equal(old[k], new[k]) for k in old)
    index = build_artifact_index(run)
    assert ("adapter", "checkpoints/epoch-0002") in {(r["kind"], r["relative_path"]) for r in index["artifacts"]}
    assert ("adapter", "final_adapter") in {(r["kind"], r["relative_path"]) for r in index["artifacts"]}


def test_the_zero_start_leaves_the_frozen_model_unchanged() -> None:
    torch, upstream, _ = _film("songecho-base")
    from arrietty.training.songecho_runtime import processor_class

    zero = processor_class(upstream, "songecho-base", zero=True)(layer_id="0", hidden_size=768, name="n", cross_attention_dim=768)
    assert torch.count_nonzero(zero.proj_gamma.weight) == 0 and torch.count_nonzero(zero.proj_beta.weight) == 0


def test_melody_encoders_match_the_released_shapes() -> None:
    torch, upstream, _ = _film("songecho-base")
    from arrietty.training.songecho_runtime import build_melody_encoder, encode_melody

    indices = torch.randint(1, 129, (1, 8, 4097))
    assert tuple(encode_melody(build_melody_encoder(upstream, "songecho-base"), indices).shape) == (1, 384, 1024)
    assert tuple(encode_melody(build_melody_encoder(upstream, "songecho-large"), indices).shape) == (1, 768, 1024)


def test_the_condition_dropout_follows_upstreams_proportions() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.songecho_data import drop_conditions

    rng = random.Random(0)
    n = 4000
    features = torch.ones(n, 2, 1024)
    captions = drop_conditions(["c"] * n, features, rng)
    blank = sum(1 for i in range(n) if captions[i] == "" and features[i].sum() == 0)
    untouched = sum(1 for i in range(n) if captions[i] == "c" and features[i].sum() == 2 * 1024)
    # The span ends come out of rng.sample in either order, and upstream's slicing is kept: a reversed
    # "inside" span drops nothing, a reversed "outside" span drops everything. Hence:
    # both blank = 0.10 + 0.25 * 0.2 * 0.5 + 0.25 * 0.2 * (0.5 + 0.5 * 0.5) = 0.1625
    # untouched  = 0.40 + 0.25 * 0.8 * 0.5 * 0.5 = 0.45
    assert abs(blank / n - 0.1625) <= 0.03
    assert abs(untouched / n - 0.45) <= 0.03


def test_clips_become_one_stereo_window(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("torchaudio")
    from arrietty.config_songecho import WINDOW_SAMPLES
    from arrietty.training.songecho_data import prepare_clip

    source = tmp_path / "mono.wav"
    sf.write(str(source), (0.5 * np.sin(np.arange(22050) / 10)).astype(np.float32), 22050)
    audio = prepare_clip(source, tmp_path / "clip.wav", rng=None)
    assert tuple(audio.shape) == (2, WINDOW_SAMPLES)
    assert float(audio[:, 44100 + 10:].abs().max()) == 0.0  # one second at 44.1 kHz, then padding


def test_config_validation() -> None:
    from types import SimpleNamespace

    from arrietty.config_songecho import SongEchoConfig, validate_songecho_config

    def config(**section):
        return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="songecho-base"),
                               dataset=SimpleNamespace(manifest_csv=None), songecho=SongEchoConfig(**section))

    validate_songecho_config(config())
    with pytest.raises(ConfigError, match="init"):
        validate_songecho_config(config(init="lora"))
    with pytest.raises(ConfigError, match="seconds"):
        validate_songecho_config(config(seconds=60.0))
    bad_variant = config()
    bad_variant.trainer.model_variant = "songecho-xl"
    with pytest.raises(ConfigError, match="variant"):
        validate_songecho_config(bad_variant)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import songecho as backend

    assert backend.ADAPTER_TARGETS == "con_proj,hidden_proj,proj_gamma,proj_beta"
    assert backend_attribute("songecho", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/songecho.py", "src/arrietty/configs/songecho.py", "src/arrietty/assets/songecho.py",
                 "src/arrietty/training/songecho.py", "src/arrietty/training/songecho_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
