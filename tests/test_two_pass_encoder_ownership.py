"""Frozen encoder ownership and cache reuse through the native training loops."""

import ast
import json
import math
import sys
import weakref
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from arrietty.backend_manifest import BACKEND_MANIFESTS as manifests
from arrietty.config_base import ConfigError
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import encoder_cache, lora_utils
from arrietty.training import optimization_capabilities as caps
from arrietty.training.two_pass_cache import CacheBuildReceipt

MATRIX = {
    "riffusion": (True, True),
    "ming_omni_tts": (True, False),
    "m2ugen": (False, True),
    "lada_band": (False, True),
    "jukebox": (True, False),
}
CONTROLS = ("vae_latents", "conditioning_embeddings")
EXCLUSIONS = {
    "audio_only_unconditional": "dance_diffusion gansynth musika versband",
    "output_projection_only": "controlfoley hunyuanvideo_foley moss_soundeffect_v2",
    "external_subprocess_or_jax": "foleyworld funmusic jam_0_5 magenta_rt make_an_audio_2 mmaudio omniaudio_360 prismaudio thinksound",
}


def require(backend):
    obj = caps.optimization_capabilities(backend)
    expected = MATRIX[backend]
    assert (obj.precompute_vae_latents, obj.precompute_conditioning_embeddings) == expected, (
        f"{backend} missing precompute capabilities {expected}"
    )
    assert caps.supports_precompute(backend)


def workflow(backend):
    path = Path(__file__).parents[1] / "configs" / backend / "workflow-training.json"
    graph = json.loads(path.read_text(encoding="utf8"))
    (node,) = [n for n in graph["nodes"] if n["type"] == "precompute_cache"]
    return graph, node


@pytest.mark.parametrize("backend", MATRIX)
def test_disabled_and_connected(backend):
    graph, node = workflow(backend)
    assert all(node["params"][key] is False for key in CONTROLS)
    assert (
        dict(source=node["id"], source_port="cache", target="trainer", target_port="precompute_cache") in graph["edges"]
    )


@pytest.mark.parametrize("backend", MATRIX)
def test_matrix(backend):
    require(backend)


@pytest.mark.parametrize("backend", MATRIX)
def test_visibility(backend):
    _, node = workflow(backend)
    visible = tuple(k not in node.get("hidden_fields", []) for k in CONTROLS)
    assert visible == MATRIX[backend], f"{backend} precompute visibility must match capabilities"
    assert set(node.get("hidden_fields", [])) == set(caps.precompute_hidden_fields(backend))


def test_cohort():
    assert hasattr(caps, "audit_precompute_cohort"), "Missing manifest precompute audit"
    groups = ("Music & Song Generation", "Sound Effects & Foley")
    assert caps.PRECOMPUTE_COHORT_GROUPS == groups
    cohort = {k for k, m in manifests.items() if m.card["task"]["group"] in groups}
    supported = {
        k
        for k, m in manifests.items()
        if (o := m.optimization_capabilities) and (o.precompute_vae_latents or o.precompute_conditioning_embeddings)
    }
    excluded = {k: reason for reason, ids in EXCLUSIONS.items() for k in ids.split()}
    assert len(cohort) == 69 and len(supported & cohort) == 53 and len(supported) == 55
    assert supported - cohort == {"yingmusic_singer", "yingmusic_singer_v1"}
    assert cohort - supported == excluded.keys()
    assert caps.BACKEND_PRECOMPUTE_EXCLUSIONS == {
        k: m.precompute_exclusion for k, m in manifests.items() if m.precompute_exclusion
    }
    for k in cohort:
        assert caps.precompute_exclusion_reason(k) == manifests[k].precompute_exclusion == excluded.get(k)
    audit = caps.audit_precompute_cohort()
    assert audit == dict(
        cohort_total=69,
        supported=sorted(supported & cohort),
        excluded=excluded,
        unaccounted=[],
        overlap=[],
        total_precompute_all_groups=55,
    )
    with pytest.raises((ValueError, ConfigError)):
        replace(manifests["riffusion"], precompute_exclusion="audio_only_unconditional")
    with pytest.raises((ValueError, ConfigError)):
        replace(manifests["gansynth"], precompute_exclusion="bad")
    tree = ast.parse(Path(caps.__file__).read_text(encoding="utf8"))
    for node in ast.walk(tree):
        # A scalar comparison in VRAM profile selection is unrelated to the cache registry.
        registry = isinstance(node, (ast.List, ast.Set, ast.Tuple, ast.Dict))
        helper = isinstance(node, ast.FunctionDef) and "precompute" in node.name
        if registry or helper:
            for literal in ast.walk(node):
                if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                    assert not set(literal.value.split()).intersection(manifests), literal.value


def setup(backend, flags, tmp_path, patch, trainer, bind=None):
    if any(flags):
        require(backend)
    graph, node = workflow(backend)
    if bind:
        bind(graph)
    node["params"].update(dict(zip(CONTROLS, flags, strict=True)), cache_dir=str(tmp_path / "cache"), multi_crop_k=1)
    cfg = compile_graph_spec(graph, tmp_path).config
    t = cfg.trainer
    assert (t.precompute_vae_latents, t.precompute_conditioning_embeddings) == flags
    assert t.precompute_multi_crop_k == 1
    t.device, t.precision, t.num_workers = "cpu", "fp32", 0
    t.epochs, t.batch_size, t.gradient_accumulation, t.warmup_steps = 2, 1, 1, 0
    cfg.eval.seed = 42
    cfg.dataset.manifest_csv = tmp_path / "rows.csv"
    torch.manual_seed(42)
    patch.setattr(sys.modules[trainer.__module__], "optimize_loaded_model", lambda *a, **kw: nullcontext())
    gradients = []

    def optimizer(model, *args, **kw):
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            p.register_hook(lambda grad: gradients.append(grad.detach().norm().item()))
        return torch.optim.SGD(params, lr=0.001)

    patch.setattr(lora_utils, "configured_optimizer", optimizer)
    report = encoder_cache.EncoderCache._report
    receipts = []

    def observe(cache):
        receipts.append(cache.receipt)
        report(cache)

    patch.setattr(encoder_cache.EncoderCache, "_report", observe)

    def run(hit=False, *, empty=False):
        logs, losses = [], []
        gradients.clear()
        receipts.clear()
        trainer(
            cfg,
            run_dir=tmp_path,
            log_event=lambda *a: logs.append(a),
            update_metrics=lambda i, n, m: losses.append(m["loss"]),
        )
        assert len(losses) >= 2 and all(map(math.isfinite, losses))
        assert gradients and all(map(math.isfinite, gradients)) and max(gradients) > 0
        if not any(flags):
            assert not receipts
        elif empty:
            assert all(r.total_items == 0 for r in receipts)
        else:
            assert receipts
            for r in receipts:
                assert isinstance(r, CacheBuildReceipt) and r.backend_id == backend
                assert (r.total_items, r.hits, r.misses) == (1, int(hit), int(not hit))
                assert r.disk_bytes > 0 and r.manifest_path.is_file()
                assert any(a[1] == "precompute" and a[3] == r.as_dict() for a in logs)

    return cfg, run


def audio_row(cfg, section, caption="strings"):
    path = cfg.dataset.manifest_csv.parent / "clip.wav"
    if not path.exists():
        path.write_bytes(b"audio")
    cfg.dataset.manifest_csv.write_text(
        f"{section.audio_column},{section.caption_column}\nclip.wav,{caption}\n", encoding="utf8"
    )
    return path


OFF = (False, False)


@pytest.mark.parametrize("flags", [OFF, (True, False), (False, True), (True, True)])
def test_riffusion(tmp_path, monkeypatch, flags):
    from arrietty.training import riffusion as train, riffusion_data as data

    cfg, run = setup("riffusion", flags, tmp_path, monkeypatch, train.train_riffusion_lora)
    path = audio_row(cfg, cfg.riffusion)
    counts = Counter()
    draws = []

    class VAE(nn.Module):
        config = NS(scaling_factor=2.0)

        def encode(self, x):
            counts["vae"] += 1
            mean = torch.full_like(x, 5.0)
            std = torch.full_like(x, 0.2)
            return NS(latent_dist=NS(mean=mean, std=std, sample=lambda: mean + std * torch.randn_like(std)))

    class Clip(nn.Module):
        def forward(self, ids):
            counts["clip"] += 1
            return (ids.float().unsqueeze(-1),)

    def load(*a, **k):
        unet = nn.Linear(1, 1, bias=False)
        pipe = NS(unet=unet, vae=VAE(), text_encoder=Clip(), tokenizer=None)
        refs = [weakref.ref(pipe.vae), weakref.ref(pipe.text_encoder)]

        def forward(x, t, encoder_hidden_states):
            for attr, ref, active in zip(("vae", "text_encoder"), refs, flags, strict=True):
                if active:
                    assert getattr(pipe, attr, None) is None and ref() is None
            assert encoder_hidden_states.eq(7).all()
            return NS(sample=x * unet.weight)

        def noise(z, eps, t):
            assert 9.0 < z.mean() < 11.0
            draws.append(z.clone())
            return z + eps

        unet.forward = forward
        unet.save_pretrained = lambda *a: None
        pipe.scheduler = NS(config=NS(num_train_timesteps=4), add_noise=noise)
        return pipe, tmp_path

    monkeypatch.setitem(sys.modules, "peft", NS(LoraConfig=NS, get_peft_model=lambda m, c: m))
    monkeypatch.setattr(train, "_load_pipeline", load)
    monkeypatch.setattr(train, "_adapter_metadata", lambda *a: None)
    monkeypatch.setattr(train, "_unet_blocks", lambda m: ())
    monkeypatch.setattr(data, "SpectrogramCodec", lambda *a, **k: None)
    monkeypatch.setattr(
        data.RiffusionManifestDataset,
        "__getitem__",
        lambda self, i: dict(
            pixel_values=torch.ones(3, 4, 4), input_ids=torch.tensor([7]), attention_mask=torch.ones(1)
        ),
    )

    def check(hit=False):
        counts.clear()
        draws.clear()
        run(hit)
        assert len(draws) == 2 and not torch.equal(*draws)
        for key, active in zip(("vae", "clip"), flags, strict=True):
            assert counts[key] == (int(not hit) if active else 2)

    check()
    if any(flags):
        check(True)
    if all(flags):
        path.write_bytes(b"other")
        check()
        cfg.riffusion.stereo = True
        check()
        for field in (
            "image_width",
            "num_frequencies",
            "sample_rate",
            "step_size_ms",
            "window_duration_ms",
            "padded_duration_ms",
            "min_frequency",
            "max_frequency",
            "power_for_image",
        ):
            setattr(cfg.riffusion, field, getattr(cfg.riffusion, field) + (0.01 if field == "power_for_image" else 8))
            check()
        audio_row(cfg, cfg.riffusion, "brass")
        check()


@pytest.mark.parametrize("cached", [False, True])
def test_ming(tmp_path, monkeypatch, cached):
    from arrietty.training import ming_omni_tts as train, ming_omni_tts_data as data, ming_omni_tts_runtime as runtime

    cfg, run = setup("ming_omni_tts", (cached, False), tmp_path, monkeypatch, train.train_ming_omni_tts)
    path = audio_row(cfg, cfg.ming_omni_tts)
    moments = torch.cat([torch.ones(1, 8, 64), torch.full((1, 8, 64), -0.7)], dim=-1)
    encoder = Mock(return_value=(moments, None))
    draws = []
    fixed = []

    def load(*a):
        m = nn.Module()
        m.model = nn.Linear(1, 1, bias=False)
        m.audio = NS(encoder=encoder)
        return m, NS(encode=lambda text: [len(text)]), list(m.parameters())

    sample = runtime.sample_latent

    def draw(stats, generator=None):
        torch.testing.assert_close(stats, moments[0])
        value = sample(stats, generator)
        (draws if generator is None else fixed).append(value.clone())
        return value

    def loss(model, ids, z, **kw):
        assert ids and (not cached or getattr(model, "audio", None) is None)
        value = (model.model.weight - z).square().mean()
        return dict(loss=value, flow=value, stop=value * 0)

    monkeypatch.setattr(train, "load_ming", load)
    monkeypatch.setattr(data, "load_wave", lambda *a: torch.ones(1, 2 * runtime.WAVE_ALIGN))
    monkeypatch.setattr(runtime, "sample_latent", draw)
    monkeypatch.setattr(runtime, "sequence_loss", loss)
    monkeypatch.setattr(runtime, "adapter_state", lambda m: m.model.state_dict())

    def check(hit=False):
        draws.clear()
        fixed.clear()
        encoder.reset_mock()
        run(hit)
        assert encoder.call_count == int(not hit)
        assert len(draws) == 2 and not torch.equal(*draws)
        assert len(fixed) == 2 and torch.equal(*fixed)

    check()
    if cached:
        check(True)
        path.write_bytes(b"other")
        check()
        audio_row(cfg, cfg.ming_omni_tts, "piano")
        check()


@pytest.mark.parametrize("cached", [False, True])
def test_m2ugen(tmp_path, monkeypatch, cached):
    from arrietty.training import m2ugen as train

    cfg, run = setup("m2ugen", (False, cached), tmp_path, monkeypatch, train.train_m2ugen_lora)
    rows = [dict(caption="strings"), dict(caption="")]
    decoder = True
    calls = []
    seen = []

    def load(*a, music, **kw):
        model = nn.Module()
        model.llama = nn.Linear(1, 1, bias=False)
        model.music = model.processor = object() if music and decoder else None

        def encode(captions):
            calls.extend(captions)
            return torch.tensor([[len(captions[0])]], dtype=torch.float)

        def loss(tokens, labels, captions, targets):
            assert model.music is model.processor is None
            if captions[0] and decoder:
                assert targets.device == model.llama.weight.device
                assert targets.item() == len(captions[0])
                seen.append(captions[0])
            else:
                assert targets is None
            w = model.llama.weight.sum()
            return w.square(), w * 0

        model.caption_target, model.loss = encode, loss
        return model, None

    monkeypatch.setattr(train, "load_m2ugen", load)
    monkeypatch.setattr(train, "read_rows", lambda c: rows)
    monkeypatch.setattr(train, "build_examples", lambda tok, rows, n: [dict(r, tokens=[1], labels=[1]) for r in rows])
    monkeypatch.setattr(train, "attach_lora", lambda m, c: m.requires_grad_(True))
    monkeypatch.setattr(train, "_save", lambda *a: None)
    run()
    assert calls == ["strings"] and seen == ["strings"] * 2
    if cached:
        run(True)
        assert calls == ["strings"] and seen == ["strings"] * 4
        rows[0]["caption"] = "bass"
        run()
        assert calls == ["strings", "bass"]
    decoder = False
    run(empty=True)
    rows.pop(0)
    decoder = True
    run(empty=True)
    assert len(calls) == (2 if cached else 1)


@pytest.mark.parametrize("cached", [False, True])
def test_lada(tmp_path, monkeypatch, bind_lada_codec, cached):
    from arrietty.training import lada_band as train, lada_band_audio as audio

    cfg, run = setup("lada_band", (False, cached), tmp_path, monkeypatch, train.train_lada_band_lora, bind_lada_codec)
    section = cfg.lada_band
    section.adapter_kind = "lora"
    section.condition_dropout = 0.5
    source = tmp_path / "v.wav"
    source.write_bytes(b"vocal")
    (tmp_path / "a.wav").write_bytes(b"music")
    prefix = tmp_path / "prefix.pt"
    torch.save(torch.ones(768), prefix)
    cfg.dataset.manifest_csv.write_text(
        f"{section.vocal_column},{section.accompaniment_column},{section.text_embedding_column}\nv.wav,a.wav,prefix.pt\n",
        encoding="utf8",
    )
    token_path = tmp_path / "ids.pt"
    torch.save(torch.arange(int(section.duration_seconds * 25) + 1000), token_path)
    codec = Mock(return_value=token_path)

    def prepare(config, rows, **kw):
        return [
            dict(row, vocal_tokens_path=audio.codec_call(row), accompaniment_tokens_path=token_path) for row in rows
        ]

    preparation = Mock(side_effect=prepare)
    for mod in (train, audio):
        monkeypatch.setattr(mod, "codec_call", codec)
        monkeypatch.setattr(mod, "prepare_training_rows", preparation)
    monkeypatch.setattr(train, "load_predictor", lambda c: nn.Linear(1, 1, bias=False))
    monkeypatch.setattr(train, "inject_lora", lambda *a: None)
    monkeypatch.setattr(train, "_save_training_adapter", lambda *a: None)
    drop = Mock(wraps=train.apply_condition_dropout)
    monkeypatch.setattr(train, "apply_condition_dropout", drop)
    windows = []

    def loss(model, batch, *a, **kw):
        windows.append(batch["vocal_ids"][0, 0].item())
        value = model.weight.square().mean()
        return value, value, value

    monkeypatch.setattr(train, "_batch_loss", loss)

    def check(hit=False):
        for spy in (drop, preparation, codec):
            spy.reset_mock()
        windows.clear()
        run(hit)
        assert preparation.call_count == codec.call_count == int(not hit)
        assert len(set(windows)) == 2 and drop.call_count == 2
        for call in drop.call_args_list:
            assert call.args[1] == 0.5 and call.args[0][0, 0].equal(torch.load(prefix, weights_only=True))

    check()
    if cached:
        check(True)
        source.write_bytes(b"other")
        check()
        torch.save(torch.full((768,), 2.0), prefix)
        check()


@pytest.mark.parametrize("cached", [False, True])
def test_jukebox(tmp_path, monkeypatch, cached):
    from arrietty.training import (
        jukebox as train,
        jukebox_data as data,
        jukebox_lora as lora,
        jukebox_runtime as runtime,
    )

    cfg, run = setup("jukebox", (cached, False), tmp_path, monkeypatch, train.train_jukebox_lora)
    source = tmp_path / "clip.wav"
    source.write_bytes(b"clip")
    cache = tmp_path / "clip.pt"
    codes = torch.arange(6144) % 2048
    cond = torch.arange(data.CONDITIONING_TOKENS)

    def save():
        data.save_level2_cache(cache, codes=codes, conditioning=cond, source_audio=source)

    save()
    cfg.dataset.manifest_csv.write_text(f"{cfg.jukebox.cache_column}\nclip.pt\n", encoding="utf8")

    def load(*a, **k):
        m = nn.Linear(1, 1, bias=False)
        m.prior = NS(transformer=NS(_attn_mods=[]))
        return NS(prior=m, prior_sha256="0" * 64)

    monkeypatch.setattr(runtime, "load_released_jukebox", load)
    monkeypatch.setattr(lora, "apply_jukebox_lora", lambda *a, **k: ["weight"])
    monkeypatch.setattr(lora, "validate_jukebox_model", lambda *a: None)
    monkeypatch.setattr(lora, "save_jukebox_adapter", lambda m, path, **kw: path)
    modes = []

    def loss(model, x, y):
        assert x.equal(codes[None]) and y.equal(cond[None])
        modes.append(model.training)
        return model.weight.square().mean(), dict(bpd=0.0, prime_loss=0.0)

    monkeypatch.setattr(train, "jukebox_prior_loss", loss)
    run()
    assert modes == [False, True, True, False]
    if cached:
        modes.clear()
        run(True)
        assert modes == [False, True, True, False]
        import hashlib

        dataset = data.JukeboxCodeDataset(cfg.dataset.manifest_csv, cache_column=cfg.jukebox.cache_column)
        raw = cache.read_bytes()
        key, payload = next(dataset.verified_rows())
        codes[0] = 42
        save()
        assert payload["codes"][0].item() == 0
        assert key == (("jukebox-cache-bytes", str(cache), len(raw), hashlib.sha256(raw).hexdigest()), source)
        assert next(dataset.verified_rows())[0] != key
        run()
        source.write_bytes(b"different")
        run()
        for key in ("vqvae_sha256", "source_audio_sha256"):
            save()
            payload = torch.load(cache, weights_only=True)
            payload[key] = "invalid"
            torch.save(payload, cache)
            with pytest.raises(ConfigError):
                run()
