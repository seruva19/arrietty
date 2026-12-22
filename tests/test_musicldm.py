from __future__ import annotations

from pathlib import Path

import torch

from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.musicldm_assets import REVISION, download_musicldm_checkpoints, missing_musicldm_checkpoints
from arrietty.training.musicldm import _cached_batches, _mix_latents, _sample_cached_posterior


def test_musicldm_training_template_compiles_clean_room_lora(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "musicldm"), project_root=tmp_path).config
    assert config.trainer.backend == "musicldm"
    assert config.trainer.model_variant == "ircam-reach/musicldm"
    assert config.lora.target_modules == ["to_q", "to_k", "to_v", "to_out.0"]
    assert config.musicldm.latent_mixup_probability == 0.25


def test_musicldm_inference_template_compiles(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "musicldm")
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.musicldm.inference_steps == 100


def test_musicldm_contract_has_training_and_generation() -> None:
    from arrietty.model_backends.musicldm import RUNTIME_CONTRACT
    assert RUNTIME_CONTRACT["train"][2] == "train_musicldm_lora"
    assert RUNTIME_CONTRACT["generate"][2] == "generate_musicldm"


def test_musicldm_training_runs_backward_and_saves_inside_optimization_session(monkeypatch, tmp_path: Path) -> None:
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    from arrietty.training import musicldm

    events = []

    class UNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, noisy, *_args, **_kwargs):
            assert events == ["open"]
            return (noisy * self.weight,)

    unet = UNet()
    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=2),
                                set_timesteps=lambda *_args, **_kwargs: None,
                                add_noise=lambda latent, noise, _time: latent + noise)
    pipeline = SimpleNamespace(vae=torch.nn.Linear(1, 1), text_encoder=torch.nn.Linear(1, 1),
                               vocoder=torch.nn.Linear(1, 1), unet=unet, scheduler=scheduler)
    pipeline.vae.config = SimpleNamespace(scaling_factor=1.0)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=lambda **_kwargs: object(),
                                                              get_peft_model=lambda model, _lora: model))
    monkeypatch.setattr(musicldm, "load_pipeline", lambda *_args, **_kwargs: pipeline)
    monkeypatch.setattr(musicldm, "MusicLDMDataset", lambda _config: [object()])
    monkeypatch.setattr(musicldm, "_cached_batches", lambda *_args: [{"posterior_mean": torch.ones(1, 1),
        "posterior_logvar": torch.zeros(1, 1), "embeds": torch.ones(1, 1)}])
    monkeypatch.setattr(musicldm, "quantize_frozen_linears", lambda *_args, **_kwargs: None)

    @contextmanager
    def session(model, _config, **kwargs):
        assert model is unet and kwargs["mode"] == "train"
        events.append("open")
        try:
            yield
        finally:
            events.append("close")

    monkeypatch.setattr(musicldm, "optimize_loaded_model", session)
    monkeypatch.setattr(musicldm, "_save_adapter", lambda *_args: events.append("save"))
    config = SimpleNamespace(trainer=SimpleNamespace(device="cpu", precision="fp32", batch_size=1,
        num_workers=0, learning_rate=0.01, weight_decay=0.0, epochs=1, gradient_accumulation=1,
        max_grad_norm=1.0, save_every=0), lora=SimpleNamespace(rank=2, alpha=2, dropout=0.0,
        target_modules=["weight"]), musicldm=SimpleNamespace(latent_mixup_probability=0.0))
    musicldm.train_musicldm_lora(config, run_dir=tmp_path, log_event=lambda *_args: None,
                                 update_metrics=lambda *_args: None)
    assert events == ["open", "save", "close"]
    assert unet.weight.item() != 1.0


def test_musicldm_generation_keeps_adapter_weights_unquantized(monkeypatch, tmp_path: Path) -> None:
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    import soundfile
    from arrietty.training import musicldm

    events = []
    unet = torch.nn.Module()
    unet.base = torch.nn.Linear(2, 2)
    unet.lora_A = torch.nn.Linear(2, 1, bias=False)

    class Pipeline:
        vocoder = SimpleNamespace(config=SimpleNamespace(sampling_rate=8000))

        def __init__(self):
            self.unet = unet

        def to(self, _device):
            return self

        def __call__(self, *_args, **_kwargs):
            assert events == ["adapter", "open"]
            return SimpleNamespace(audios=[torch.zeros(8).numpy()])

    pipeline = Pipeline()
    def load_adapter(model, _path):
        events.append("adapter")
        return model

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=load_adapter)))
    monkeypatch.setattr(musicldm, "load_pipeline", lambda *_args, **_kwargs: pipeline)
    monkeypatch.setattr(musicldm, "adapter_dir", lambda path: path)
    monkeypatch.setattr(soundfile, "write", lambda *_args, **_kwargs: None)

    @contextmanager
    def session(model, _config, **kwargs):
        assert model is unet and kwargs["mode"] == "infer"
        assert not model.base.weight.requires_grad and model.lora_A.weight.requires_grad
        events.append("open")
        try:
            yield
        finally:
            events.append("close")

    monkeypatch.setattr(musicldm, "optimize_loaded_model", session)
    config = SimpleNamespace(trainer=SimpleNamespace(device="cpu", precision="fp32", quantization_mode="convrot8"),
        eval=SimpleNamespace(adapter_path=tmp_path, seed=1, style_prompt="piano", audio_output=tmp_path / "out.wav"),
        musicldm=SimpleNamespace(negative_prompt="", duration_seconds=1, inference_steps=1, guidance_scale=1.0))
    musicldm.generate_musicldm(config, run_dir=tmp_path, log_event=lambda *_args: None,
                               update_metrics=lambda *_args: None)
    assert events == ["adapter", "open", "close"]


def test_musicldm_latent_mixup_is_real(tmp_path: Path) -> None:
    config = compile_graph_spec(_template_graph(tmp_path, "musicldm"), project_root=tmp_path).config
    config.musicldm.latent_mixup_probability = 1.0
    torch.manual_seed(3); latents = torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4)
    mixed = _mix_latents(latents, config)
    assert mixed.shape == latents.shape
    assert not torch.equal(mixed, latents)


def test_musicldm_asset_layout(tmp_path: Path) -> None:
    assert "musicldm/model_index.json" in missing_musicldm_checkpoints(tmp_path)


def test_musicldm_asset_download_is_exact_and_revision_pinned(monkeypatch, tmp_path: Path) -> None:
    import hashlib
    import arrietty.musicldm_assets as assets
    source = tmp_path / "cache"; source.mkdir()
    (source / "config.json").write_bytes(b"config"); (source / "README.md").write_bytes(b"terms")
    pins={"README.md":(5,hashlib.sha256(b"terms").hexdigest()),"config.json":(6,hashlib.sha256(b"config").hexdigest())}; captured=[]
    monkeypatch.setattr(assets,"FILE_PINS",pins)
    monkeypatch.setattr(assets,"hf_hub_download",lambda **kwargs: captured.append(kwargs) or str(source/kwargs["filename"]))
    download_musicldm_checkpoints(tmp_path/"published")
    assert [row["filename"] for row in captured]==["README.md","config.json"]
    assert all(row["repo_id"]==assets.REPO_ID and row["revision"]==REVISION and row["repo_type"]=="model" for row in captured)
    assert not missing_musicldm_checkpoints(tmp_path/"published")
    provenance=__import__("json").loads((tmp_path/"published"/"musicldm"/assets.PROVENANCE_FILE).read_text())
    assert provenance["terms_evidence"]=={"file":"README.md","sha256":pins["README.md"][1]}


def test_musicldm_asset_download_refuses_foreign_existing_root(monkeypatch, tmp_path: Path) -> None:
    import arrietty.musicldm_assets as assets
    root=tmp_path/"checkpoints"/"musicldm"; root.mkdir(parents=True); (root/"foreign.txt").write_text("keep")
    monkeypatch.setattr(assets,"FILE_PINS",{"config.json":(1,"0"*64)})
    with __import__("pytest").raises(RuntimeError,match="incomplete or invalid"):
        download_musicldm_checkpoints(tmp_path/"checkpoints")
    assert (root/"foreign.txt").read_text()=="keep"


def test_musicldm_validation_rejects_linked_component(monkeypatch, tmp_path: Path) -> None:
    import hashlib
    import arrietty.musicldm_assets as assets
    outside=tmp_path/"outside"; outside.mkdir(); (outside/"config.json").write_bytes(b"x")
    root=tmp_path/"checkpoints"/"musicldm"; root.mkdir(parents=True)
    (root/"text_encoder").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(assets,"FILE_PINS",{"text_encoder/config.json":(1,hashlib.sha256(b"x").hexdigest())})
    assert missing_musicldm_checkpoints(tmp_path/"checkpoints")
    with __import__("pytest").raises(RuntimeError,match="linked"):
        assets.verify_musicldm_assets(root)


def test_musicldm_download_rejects_cache_hash_mismatch(monkeypatch, tmp_path: Path) -> None:
    import arrietty.musicldm_assets as assets
    cached=tmp_path/"cached"; cached.write_bytes(b"wrong")
    monkeypatch.setattr(assets,"FILE_PINS",{"config.json":(5,"0"*64)})
    monkeypatch.setattr(assets,"hf_hub_download",lambda **_kwargs:str(cached))
    with __import__("pytest").raises(RuntimeError,match="download mismatch"):
        download_musicldm_checkpoints(tmp_path/"checkpoints")
    assert not (tmp_path/"checkpoints"/"musicldm").exists()
    assert not list((tmp_path/"checkpoints").glob("*.partial"))


def test_musicldm_download_collision_preserves_foreign_winner(monkeypatch, tmp_path: Path) -> None:
    import hashlib
    import arrietty.musicldm_assets as assets
    cache=tmp_path/"cache"; cache.mkdir(); (cache/"config.json").write_bytes(b"x"); (cache/"README.md").write_bytes(b"terms")
    monkeypatch.setattr(assets,"FILE_PINS",{"README.md":(5,hashlib.sha256(b"terms").hexdigest()),"config.json":(1,hashlib.sha256(b"x").hexdigest())})
    monkeypatch.setattr(assets,"hf_hub_download",lambda **kwargs:str(cache/kwargs["filename"]))
    def collide(_source, target):
        target.mkdir(); (target/"foreign.txt").write_text("keep"); raise FileExistsError(target)
    monkeypatch.setattr(assets,"_rename_noreplace",collide)
    with __import__("pytest").raises(FileExistsError):download_musicldm_checkpoints(tmp_path/"checkpoints")
    assert (tmp_path/"checkpoints"/"musicldm"/"foreign.txt").read_text()=="keep"


def test_musicldm_marker_failure_cleans_owned_empty_stage(monkeypatch, tmp_path: Path) -> None:
    import arrietty.musicldm_assets as assets
    original=Path.write_text
    def fail_marker(path, *args, **kwargs):
        if path.name==assets.PROVENANCE_FILE:raise OSError("marker failure")
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"write_text",fail_marker)
    with __import__("pytest").raises(OSError,match="marker failure"):download_musicldm_checkpoints(tmp_path/"checkpoints")
    assert not list((tmp_path/"checkpoints").glob("*.partial"))


def test_musicldm_reparse_detection_works_without_path_is_junction(monkeypatch, tmp_path: Path) -> None:
    import stat
    from types import SimpleNamespace
    import arrietty.musicldm_assets as assets
    monkeypatch.setattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400,raising=False)
    monkeypatch.setattr(Path,"is_junction",None,raising=False)
    monkeypatch.setattr(assets.os,"lstat",lambda _path:SimpleNamespace(st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT))
    assert assets._is_link(tmp_path/"junction")


def test_musicldm_rejects_linked_higher_ancestor(tmp_path: Path) -> None:
    import arrietty.musicldm_assets as assets
    outside=tmp_path/"outside"; outside.mkdir()
    linked=tmp_path/"linked"; linked.symlink_to(outside,target_is_directory=True)
    with __import__("pytest").raises(RuntimeError,match="linked"):
        assets.download_musicldm_checkpoints(linked/"safe-child")


def test_musicldm_declared_feature_extractor_is_validated(tmp_path: Path) -> None:
    import json

    root = tmp_path / "musicldm"
    root.mkdir()
    (root / "model_index.json").write_text(
        json.dumps({"feature_extractor": ["transformers", "ClapFeatureExtractor"]}), encoding="utf-8",
    )

    assert "musicldm/feature_extractor/preprocessor_config.json" in missing_musicldm_checkpoints(tmp_path)


def test_musicldm_cached_posterior_samples_in_fp32(monkeypatch) -> None:
    monkeypatch.setattr(torch, "randn_like", lambda value: torch.ones_like(value))

    sampled = _sample_cached_posterior(
        torch.tensor([2.0]), torch.tensor([0.0]), device=torch.device("cpu"),
        dtype=torch.float32, scaling_factor=0.5,
    )

    assert sampled.dtype == torch.float32
    assert torch.equal(sampled, torch.tensor([1.5]))


def test_musicldm_precompute_toggles_are_independent(tmp_path: Path) -> None:
    from types import SimpleNamespace

    config = compile_graph_spec(_template_graph(tmp_path, "musicldm"), project_root=tmp_path).config
    config.trainer.checkpoints_dir = tmp_path / "checkpoints"
    config.trainer.precompute_cache_dir = tmp_path / "cache"
    config.trainer.precompute_vae_latents = False
    config.trainer.precompute_conditioning_embeddings = True
    dataset = [{"mel": torch.zeros(1, 4, 2), "caption": "piano", "source_sha256": "abc"}]

    class VAE:
        config = SimpleNamespace(scaling_factor=0.5)

        def encode(self, _mel):
            raise AssertionError("VAE must not run when only conditioning is cached")

    pipeline = SimpleNamespace(vae=VAE())
    pipeline._encode_prompt = lambda captions, _device, _count, _cfg: torch.ones(len(captions), 3)

    cached = _cached_batches(config, pipeline, dataset, torch.device("cpu"), torch.float32)

    assert cached is not None
    assert set(cached[0]) == {"caption", "mel", "embeds"}

    config.trainer.precompute_vae_latents = True
    config.trainer.precompute_conditioning_embeddings = False

    class PosteriorVAE:
        config = SimpleNamespace(scaling_factor=0.5)

        def encode(self, mel):
            shape = (mel.shape[0], 1, 2, 2)
            return SimpleNamespace(latent_dist=SimpleNamespace(mean=torch.zeros(shape), logvar=torch.zeros(shape)))

    pipeline.vae = PosteriorVAE()
    pipeline._encode_prompt = lambda *_args: (_ for _ in ()).throw(
        AssertionError("text encoder must not run when only VAE posterior is cached")
    )
    cached = _cached_batches(config, pipeline, dataset, torch.device("cpu"), torch.float32)

    assert cached is not None
    assert set(cached[0]) == {"caption", "posterior_mean", "posterior_logvar"}


def test_transformers5_clap_output_is_adapted_to_tensor_contract() -> None:
    from types import SimpleNamespace

    from arrietty.training.musicldm_runtime import _patch_clap_text_features

    tensor = object()
    encoder = SimpleNamespace(get_text_features=lambda *_args, **_kwargs: SimpleNamespace(pooler_output=tensor))
    _patch_clap_text_features(encoder)

    assert encoder.get_text_features("tokens") is tensor


def test_musicldm_pipeline_load_is_local_and_safetensors_only(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace
    from arrietty.training import musicldm_runtime

    captured = {}
    pipeline = SimpleNamespace(text_encoder=SimpleNamespace(get_text_features=lambda: None))
    monkeypatch.setattr(musicldm_runtime, "missing_musicldm_checkpoints", lambda _root: [])
    monkeypatch.setitem(__import__("sys").modules, "diffusers", SimpleNamespace(
        MusicLDMPipeline=SimpleNamespace(from_pretrained=lambda *args, **kwargs: captured.update(kwargs) or pipeline)
    ))
    config = SimpleNamespace(trainer=SimpleNamespace(checkpoints_dir=tmp_path))
    musicldm_runtime.load_pipeline(config)
    assert captured["local_files_only"] is True
    assert captured["use_safetensors"] is True
