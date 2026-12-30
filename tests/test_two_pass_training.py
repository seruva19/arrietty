"""Exercise both cache passes with local data and no model downloads."""
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from arrietty.config_base import ConfigError
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import open_generation
from arrietty.training.two_pass_cache import PrecomputeSpec, run_two_pass_cache


def training_config(backend, root):
    path = Path(__file__).parents[1] / "configs" / backend / "workflow-training.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    node = next(n for n in graph["nodes"] if n["type"] == "precompute_cache")
    node["params"].update(conditioning_embeddings=True, cache_dir=str(root / "cache"),
                          multi_crop_k=2, verify_vram_budget_gb="16")
    cfg = compile_graph_spec(graph, root).config
    assert cfg.trainer.precompute_conditioning_embeddings
    assert cfg.trainer.precompute_multi_crop_k == 2
    assert cfg.trainer.precompute_verify_vram_budget_gb == 16
    cfg.trainer.device = "cpu"
    cfg.trainer.epochs = 2
    return cfg


@pytest.mark.parametrize(
    "backend",
    [
        "melodyflow",
        "stable_audio_open_small",
        "auffusion",
        "open_qwen_music",
        "openbeats1",
        "groovamusic",
        "musicgen_stem",
        "stage",
    ],
)
def test_render_cache_reuse_and_source_identity(tmp_path, monkeypatch, backend):
    pytest.importorskip("torch")
    monkeypatch.setenv("ARRIETTY_ALLOW_SYNTHETIC_CPU_ENGINE", "1")
    cfg = training_config(backend, tmp_path)
    cfg.audio_midi.engine = "cpu"
    cfg.dataset.manifest_csv = tmp_path / "manifest.csv"
    cfg.dataset.manifest_csv.write_text("audio_path,caption,source_audio_path\ny.wav,piano,x.wav\n", encoding="utf-8")
    source = tmp_path / "x.wav"
    sf.write(source, np.zeros(4000), 16000)
    sf.write(tmp_path / "y.wav", np.ones(4000) / 2, 16000)
    render = Mock(wraps=open_generation._render)
    monkeypatch.setattr(open_generation, "_render", render)

    def train():
        metrics = Mock()
        open_generation.train_open_generation(cfg, run_dir=tmp_path, log_event=Mock(), update_metrics=metrics)
        assert metrics.call_count == 2

    train()
    assert render.call_count == 2
    train()
    assert render.call_count == 2
    if backend in {"melodyflow", "open_qwen_music", "musicgen_stem", "stage"}:
        sf.write(source, np.ones(4000) / 4, 16000)
        train()
        assert render.call_count == 4


def test_rebuild_decode_failure_releases_encoder(tmp_path):
    teardown = Mock()
    spec = PrecomputeSpec(tmp_path, "audiox", "test")
    run_two_pass_cache([{}], lambda row: 1, teardown, spec)
    load = Mock(side_effect=ValueError("invalid"))
    with pytest.raises(ConfigError, match="rebuilt"):
        run_two_pass_cache([{}], lambda row: 1, teardown, spec, load_fn=load)
    assert teardown.call_count == load.call_count == 2


@pytest.mark.parametrize("mode", ["latent", "mel", "audio"])
def test_lumina_cache_keeps_training_steps_and_skips_warm_encoders(tmp_path, monkeypatch, mode):
    torch = pytest.importorskip("torch")
    from arrietty.training import lumina_t2music as runtime

    cfg = training_config("lumina_t2music", tmp_path)
    cfg.lumina_t2music.data_mode = mode
    cfg.trainer.phase_offload_mode = "cpu"
    cfg.trainer.precision = "fp32"
    cfg.trainer.gradient_checkpointing = False
    cfg.trainer.batch_size = 1
    cfg.trainer.gradient_accumulation = 1
    cfg.trainer.save_every = 1
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.diffusion_model = torch.nn.Linear(1, 1, bias=False)
    model.first_stage_model = torch.nn.Identity()
    model.cond_stage_model = torch.nn.Identity()
    model.get_learned_conditioning = Mock(return_value=torch.ones(1, 1, 1))
    model.encode_first_stage = Mock(side_effect=lambda x: x)
    model.get_first_stage_encoding = lambda x: x
    model.apply_model = lambda x, t, cond: x * model.model.diffusion_model.weight[0, 0] * cond
    monkeypatch.setattr(runtime, "load_lumina_t2music_model", lambda config: model)
    monkeypatch.setattr(runtime, "inject_lora", lambda config, diffusion: object())
    monkeypatch.setattr(runtime, "load_manifest_examples", lambda config: [(torch.ones(20, 4), "piano")])
    monkeypatch.setattr(runtime, "save_adapter", lambda diffusion, peft, path: path)
    for _ in range(2):
        metrics = Mock()
        runtime.train_lumina_t2music(cfg, run_dir=tmp_path, log_event=Mock(), update_metrics=metrics)
        assert metrics.call_count == 2
        assert model.get_learned_conditioning.call_count == 2
        assert model.encode_first_stage.call_count == (0 if mode == "latent" else 2)


def test_tango_resamples_after_encoder_teardown(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from arrietty.training import tangoflux as runtime

    torch = pytest.importorskip("torch")
    cfg = training_config("tangoflux", tmp_path)
    cfg.trainer.precompute_multi_crop_k = 1
    cfg.trainer.precision = "fp32"
    cfg.trainer.gradient_checkpointing = False
    cfg.trainer.save_every = 1
    audio = tmp_path / "source.wav"
    audio.write_bytes(b"fixture")
    model = torch.nn.Module()
    model.text_encoder = torch.nn.Identity()
    model.encode_text = Mock(return_value=(torch.ones(1, 2, 4), torch.ones(1, 2, dtype=torch.bool)))
    model.encode_duration = lambda duration: torch.ones(1, 1, 4)
    model.fc = torch.nn.Identity()
    model.transformer = torch.nn.Linear(4, 4)
    model.noise_scheduler_copy = SimpleNamespace(
        config=SimpleNamespace(num_train_timesteps=1), sigmas=torch.zeros(1), timesteps=torch.ones(1),
    )
    draws = []

    def forward(hidden_states, **kwargs):
        assert not hasattr(model, "text_encoder")
        draws.append(hidden_states.detach().clone())
        return (hidden_states @ model.transformer.weight,)

    def save(transformer, destination):
        destination.mkdir(parents=True)
        (destination / "adapter_config.json").write_text("{}", encoding="utf-8")

    def inject(config, transformer):
        transformer.requires_grad_(True)
        return SimpleNamespace(save=save)

    model.transformer.forward = forward
    vae = Mock()
    vae.encode.return_value.latent_dist = SimpleNamespace(mean=torch.zeros(1, 4, 8), std=torch.ones(1, 4, 8))
    monkeypatch.setattr(runtime, "read_rows", lambda config: [dict(audio=audio, caption="piano")])
    monkeypatch.setattr(runtime, "read_clip", lambda path: (torch.zeros(2, 8), 1.0))
    monkeypatch.setattr(runtime, "load_vae", lambda config, device: vae)
    monkeypatch.setattr(runtime, "build_model", lambda config: model)
    monkeypatch.setattr(runtime, "load_weights", lambda model, config: {"tensors": 1})
    monkeypatch.setattr(runtime.music_flow, "native_requested", lambda config: True)
    monkeypatch.setattr(runtime.music_flow, "inject_native", inject)
    runtime.train_tangoflux_lora(cfg, run_dir=tmp_path, log_event=Mock(), update_metrics=Mock())
    assert len(draws) == 2 and not torch.equal(*draws)
    assert vae.encode.call_count == 1 and model.encode_text.call_count == 2


def test_audiox_reuses_structured_conditioning(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")
    from arrietty.training import audiox as runtime

    cfg = training_config("audiox", tmp_path)
    cfg.trainer.precompute_multi_crop_k = 1
    section = cfg.audiox
    source = tmp_path / "input.wav"
    source.write_bytes(b"fixture")
    cfg.dataset.manifest_csv = tmp_path / "manifest.csv"
    row = {section.target_audio_column: str(source), section.caption_column: "music",
           section.video_column: "", section.audio_condition_column: ""}
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.model = torch.nn.Linear(1, 1)
    model.get_base_model = lambda: model
    model.pretransform = torch.nn.Identity()
    model.pretransform.encode = Mock(side_effect=lambda wave: wave)
    model.conditioner = torch.nn.Identity()
    model.conditioner.forward = Mock(return_value={"prompt": [torch.ones(1), torch.ones(1, dtype=torch.bool)]})
    model.forward = lambda x, t, cond: x * model.model.model.weight[0, 0] * cond["prompt"][0]
    monkeypatch.setattr(runtime, "SAMPLE_SIZE", 32)
    monkeypatch.setattr(runtime, "empty_conditioning", lambda *a, **k: [{}])
    monkeypatch.setattr(runtime, "_assets", lambda config: {})
    monkeypatch.setattr(runtime, "_rows", lambda config: [row])
    monkeypatch.setattr(runtime, "_load_model", lambda *a: (model, None, torch.device("cpu")))
    monkeypatch.setattr(runtime, "_inject_lora", lambda *a: (model, []))
    monkeypatch.setattr(runtime, "_save_adapter", Mock())
    monkeypatch.setattr(runtime, "_adapter_metadata", Mock())
    monkeypatch.setattr(torchaudio, "load", lambda path: (torch.ones(2, 32), runtime.SAMPLE_RATE))
    metrics = Mock()
    runtime.train_audiox_lora(cfg, run_dir=tmp_path, log_event=Mock(), update_metrics=metrics)
    assert metrics.call_count == 2
    assert model.pretransform.encode.call_count == model.conditioner.forward.call_count == 1


def test_ezaudio_cached_cfg_selects_corresponding_mask(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from arrietty.training import ezaudio as runtime

    torch = pytest.importorskip("torch")
    cfg = training_config("ezaudio", tmp_path)
    cfg.trainer.precision = "fp32"
    cfg.trainer.precompute_multi_crop_k = 1
    cfg.trainer.precompute_allow_static_cache_with_aug = True
    cfg.trainer.gradient_checkpointing = True
    cfg.trainer.num_workers = 0
    source = tmp_path / "input.wav"
    source.write_bytes(b"fixture")
    model = torch.nn.Linear(1, 1)
    model.model = SimpleNamespace(in_blocks=[], mid_block=torch.nn.Identity(), out_blocks=[])
    model.save_pretrained = Mock()
    params = {"autoencoder": {"shift": 0, "scale": 1}, "text_encoder": {"cfg": 1, "max_length": 2}}
    masks = []

    def forward(noisy, t, text, context_mask, **kwargs):
        masks.append((text.item(), context_mask.item()))
        params["text_encoder"]["cfg"] = 0
        return noisy * model.weight[0, 0], torch.ones_like(noisy)

    model.forward = forward
    vae = torch.nn.Identity()
    vae.encoder = Mock(return_value=torch.ones(1, runtime.LATENT_CHANNELS, 500))
    vae.bottleneck = SimpleNamespace(encode=lambda x: x)
    scheduler = SimpleNamespace(add_noise=lambda z, n, t: z + n, get_velocity=lambda z, n, t: n)
    components = model, vae, None, torch.nn.Identity(), scheduler, params, torch.device("cpu")
    caption = Mock(return_value=(torch.tensor([[2.], [1.]]), torch.tensor([[True], [False]])))
    monkeypatch.setattr(runtime, "_assets", lambda config: {})
    monkeypatch.setattr(runtime, "_rows", lambda config: [(source, "song")])
    monkeypatch.setattr(runtime, "_load_components", lambda *a: components)
    monkeypatch.setattr(runtime, "_inject_lora", lambda *a: (model, []))
    monkeypatch.setattr(runtime, "_adapter_metadata", lambda *a: {})
    monkeypatch.setattr(runtime, "_audio", lambda *a, **k: torch.ones(1, 8))
    monkeypatch.setattr(runtime, "_caption", caption)
    runtime.train_ezaudio_lora(cfg, run_dir=tmp_path, log_event=Mock(), update_metrics=Mock())
    assert masks == [(1, False), (2, True)]
    assert vae.encoder.call_count == caption.call_count == 1


def test_mapping_identity_includes_nested_files(tmp_path):
    from arrietty.training.two_pass_cache import compute_shard_key

    spec = PrecomputeSpec(tmp_path, "audio", "v1")
    path = tmp_path / "source"
    path.write_bytes(b"a")
    base = dict(audio_path=None, caption="song")
    rows = [base, dict(base, extra={1: (path, tmp_path, b"x")}), dict(base, extra=2)]
    encode = Mock(side_effect=[1, 2, 3, 4])
    values, receipt = run_two_pass_cache(rows, encode, Mock(), spec)
    assert values == [1, 2, 3]
    assert compute_shard_key(None, "song", spec) in json.loads(receipt.manifest_path.read_bytes())["shards"]
    path.write_bytes(b"b")
    assert run_two_pass_cache(rows, encode, Mock(), spec)[0] == [1, 4, 3]


def test_interleaved_manifest_publication(tmp_path):
    spec = PrecomputeSpec(tmp_path, "audio", "v1")

    def encode(row):
        run_two_pass_cache(["second"], str, Mock(), spec)
        return row

    run_two_pass_cache(["first"], encode, Mock(), spec)
    values, receipt = run_two_pass_cache(["first", "second"], Mock(side_effect=AssertionError), Mock(), spec)
    assert receipt.hits == 2 and values == ["first", "second"]


@pytest.mark.parametrize("fmt", ["json", "pt"])
def test_decode_verified_bytes_only(tmp_path, monkeypatch, fmt):
    import torch
    from arrietty.training import two_pass_cache as cache

    path = tmp_path / f"data.{fmt}"

    def write(value):
        if fmt == "json":
            path.write_text(json.dumps(value))
        else:
            torch.save(value, path)

    write(1)
    record = cache._record(path, "key")
    reader = Path.read_bytes

    def replace_after_read(source):
        raw = reader(source)
        write(2)
        return raw

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    assert cache._load(path, "key", record, None) == 1
    with pytest.raises(ValueError):
        cache._load(path, "key", record, None)
    assert cache._load(path, "key", cache._record(path, "key"), lambda source: source) == path


def test_encoder_identity_and_audiox_target(tmp_path):
    import torch
    from arrietty.training import audiox, encoder_cache

    for value in (torch.tensor(1., dtype=torch.bfloat16), torch.ones(3, dtype=torch.bfloat16), torch.tensor(1j)):
        key = encoder_cache.identity(value)
        assert key[:2] == [str(value.dtype), list(value.shape)]
        assert key != encoder_cache.identity(value + 1)
    path = tmp_path / "target.wav"
    path.write_bytes(b"one")
    resolved = audiox._resolve_target(str(path), None)
    assert resolved == audiox._resolve_target(path.name, tmp_path / "manifest.csv") == path.resolve()
    before = encoder_cache.identity(resolved)
    path.write_bytes(b"two")
    assert before != encoder_cache.identity(resolved)
    with pytest.raises(ConfigError, match="requires dataset.manifest_csv"):
        audiox._resolve_target(path.name, None)


def test_native_directory_revision(tmp_path):
    nested = tmp_path / "sub"
    nested.mkdir()
    weights = nested / "weights"
    weights.write_bytes(b"a")
    before = open_generation._checkpoint_identity(tmp_path)
    (nested / "weights.part.1").touch()
    (nested / "__pycache__").mkdir()
    (nested / "__pycache__" / "ignored").touch()
    assert before == open_generation._checkpoint_identity(tmp_path)
    weights.write_bytes(b"new")
    assert before != open_generation._checkpoint_identity(tmp_path)


@pytest.mark.parametrize("field,value", [("repa_weight", 1), ("timestep_mode", "discrete"),
                                         ("num_timestep_buckets", 4), ("min_snr_gamma", 5)])
def test_auffusion_routes_flow_controls(tmp_path, monkeypatch, field, value):
    from arrietty.training import auffusion_flow

    config = training_config("auffusion", tmp_path)
    setattr(config.audio_diffusion, field, value)
    train = Mock()
    monkeypatch.setattr(auffusion_flow, "train", train)
    open_generation.train_open_generation(config, run_dir=tmp_path, log_event=Mock(), update_metrics=Mock())
    train.assert_called_once()


def test_rng_devices_cover_all_seeded_gpus(monkeypatch):
    import torch
    from arrietty.training.encoder_cache import rng_devices

    count = Mock(return_value=3)
    monkeypatch.setattr(torch.cuda, "device_count", count)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert rng_devices(torch.device("cuda:1")) == []
    count.assert_not_called()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert rng_devices(torch.device("cpu")) == []
    assert rng_devices(torch.device("cuda:1")) == [0, 1, 2]


def test_repa_large_and_tiny_gradients():
    import torch
    from arrietty.training.flow_losses import compute_repa_grad_cosine

    x = torch.ones(2, requires_grad=True)
    for scale, expected in [(1e30, -1), (1e-14, 0), (float("inf"), 0)]:
        loss = x.sum() * scale
        assert compute_repa_grad_cosine(loss, -loss, iter([x])) == pytest.approx(expected)
        assert x.grad is None


@pytest.mark.parametrize("ratio,gate", [(1e-200, 1), (1, 1e-200)])
def test_loraplus_rejects_underflow(ratio, gate):
    from arrietty.training.loraplus import optimizer_groups

    with pytest.raises(ConfigError, match="scaled"):
        optimizer_groups(None, 1e-200, ratio, gate)


@pytest.mark.parametrize("cached", [True, False])
def test_tango_dropout_preserves_duration_and_pools_null(monkeypatch, cached):
    import torch
    from arrietty.training.tangoflux import _flow_loss

    model = Mock(uncondition=True)
    model.fc.side_effect = lambda x: x
    model.encode_duration.return_value = torch.tensor([[[7.]]])
    model.transformer.return_value = (torch.zeros(1, 2, 1),)
    item = dict(states=torch.tensor([[8.], [9.]]), mask=torch.ones(2),
                null=torch.tensor([[3.], [6.]]), null_mask=torch.tensor([1, 0]))
    model.encode_text.side_effect = [(item[k][None], item[m][None]) for k, m in
                                     [("states", "mask"), ("null", "null_mask")]]
    monkeypatch.setattr(torch, "rand", lambda n, **kwargs: torch.zeros(n))
    flow = Mock(custom_loss=True)
    flow.draw.return_value = (torch.ones(1), torch.zeros(1, 2, 1))
    flow.loss.side_effect = lambda predict, *args, **kwargs: predict()
    _flow_loss(model, torch.zeros(1, 2, 1), ["text"], 1, flow, None, [item] if cached else None)
    inputs = model.transformer.call_args.kwargs
    assert inputs["pooled_projections"].tolist() == [[3.]]
    assert inputs["encoder_hidden_states"].flatten().tolist() == [3., 6., 7.]
    assert model.encode_text.call_count == (0 if cached else 2)


@pytest.mark.parametrize(
    "backend",
    [
        "riffusion",
        "ming_omni_tts",
        "m2ugen",
        "lada_band",
        "jukebox",
        "songecho",
        "llambada",
        "tria",
        "anyaccomp",
        "yingmusic_singer",
        "yingmusic_singer_v1",
        "musegran",
        "musicon_gen",
        "open_qwen_music",
        "openbeats1",
        "groovamusic",
        "musicgen_stem",
        "stage",
    ],
)
def test_expanded_dit_and_ar_backends_declare_and_compile_two_pass_cache(tmp_path, backend, bind_lada_codec):
    from arrietty.training.optimization_capabilities import optimization_capabilities, supports_precompute

    assert supports_precompute(backend) is True
    caps = optimization_capabilities(backend)
    path = Path(__file__).parents[1] / "configs" / backend / "workflow-training.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    node = next(n for n in graph["nodes"] if n["type"] == "precompute_cache")
    node["params"].update(
        vae_latents=bool(caps.precompute_vae_latents),
        conditioning_embeddings=bool(caps.precompute_conditioning_embeddings),
        cache_dir=str(tmp_path / "cache"),
        multi_crop_k=2,
    )
    if backend == "lada_band":
        bind_lada_codec(graph)
    if backend == "tria":
        src_dir = tmp_path / "tria_src"
        (src_dir / "tria" / "model").mkdir(parents=True)
        for rel in ("tria/__init__.py", "tria/model/tria.py"):
            (src_dir / rel).write_text("# stub\n", encoding="utf-8")
        ckpt = tmp_path / "model.pt"
        dac = tmp_path / "dac.pt"
        ckpt.write_bytes(b"stub")
        dac.write_bytes(b"stub")
        for n in graph["nodes"]:
            if n["type"] == "model_tria":
                n["params"].update(source_dir=str(src_dir), checkpoint_path=str(ckpt), dac_path=str(dac))
    cfg = compile_graph_spec(graph, tmp_path).config
    assert cfg.trainer.precompute_vae_latents is bool(caps.precompute_vae_latents)
    assert cfg.trainer.precompute_conditioning_embeddings is bool(caps.precompute_conditioning_embeddings)
    assert cfg.trainer.precompute_multi_crop_k == 2
