"""Offline acceptance contracts for trainer policies, cache integrity and evaluation."""

import gc
import hashlib
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from torch import nn

from arrietty.backend_manifest import BACKEND_MANIFESTS
from arrietty.config import ConfigError, RunConfig
from arrietty.configs import music_policies as policies
from arrietty.configs.training import LoraConfig, TrainerConfig
from arrietty.graph_catalog import _builtin_node_type_map
from arrietty.training import flow_losses, music_flow, peft_native as peft, rewards

ROOT = Path(__file__).resolve().parents[1]
CACHE = "arrietty.training.two_pass_cache"


def _require(owner, name):
    value = getattr(owner, name, None)
    assert value is not None, f"Missing {owner.__name__}.{name}"
    return value


def _signature(fn, *names):
    missing = set(names) - inspect.signature(fn).parameters.keys()
    assert not missing, f"{fn.__qualname__} missing parameters {sorted(missing)}"
    return fn


def _reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ConfigError as exc:
        return str(exc)
    raise AssertionError(f"{fn.__qualname__} accepted unsupported configuration")


def _cache(name):
    assert importlib.util.find_spec(CACHE) is not None, f"Missing {CACHE} required for {name}"
    return _require(importlib.import_module(CACHE), name)


def test_core_imports_without_ml_packages():
    code = """
import importlib, importlib.util, pkgutil, sys
sys.path.insert(0, sys.argv[1])
blocked = {'torch', 'torchaudio', 'peft', 'transformers', 'diffusers'}
assert not blocked.intersection(sys.modules)
class Block:
    def find_spec(self, fullname, *args):
        if fullname.partition('.')[0] in blocked:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Block())
import arrietty.cli, arrietty.api, arrietty.graph, arrietty.configs
for entry in pkgutil.walk_packages(arrietty.configs.__path__, 'arrietty.configs.'):
    importlib.import_module(entry.name)
assert importlib.util.find_spec(sys.argv[2]) is not None, 'Missing ' + sys.argv[2]
importlib.import_module(sys.argv[2])
assert not blocked.intersection(sys.modules)
"""
    result = subprocess.run([sys.executable, "-EB", "-c", code, str(ROOT / "src"), CACHE],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def _spec(path, **options):
    cls = _cache("PrecomputeSpec")
    values = dict(cache_dir=path, backend_id="audiox", encoder_revision="r1")
    values.update(options)
    return _signature(cls, *values)(**values)


def test_precompute_spec(tmp_path):
    spec = _spec(tmp_path)
    assert spec.__dataclass_params__.frozen and not hasattr(spec, "__dict__")
    assert (spec.dtype, spec.sample_rate, spec.max_duration_sec) == ("fp32", 44100, 0)
    assert spec.reuse and spec.deterministic_crops and not spec.rebuild
    assert (spec.multi_crop_k, spec.allow_static_cache_with_aug, spec.verify_vram_budget_gb) == (1, False, 0)
    for field, value in [("backend_id", ""), ("encoder_revision", ""), ("multi_crop_k", True),
                         ("multi_crop_k", 0), ("multi_crop_k", 1.5), ("sample_rate", 0),
                         ("max_duration_sec", -1), ("max_duration_sec", float("nan")),
                         ("verify_vram_budget_gb", 8)]:
        _reject(_spec, tmp_path, **{field: value})


def test_shard_identity(tmp_path):
    key = _signature(_cache("compute_shard_key"), "crop_index", "extra")
    spec = _spec(tmp_path)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"abc")
    stamp = audio.stat().st_mtime_ns
    original = key(audio, "song", spec)
    assert re.fullmatch("[0-9a-f]{64}", original)
    assert key(audio, "song", spec) == original
    for field, value in dict(backend_id="ezaudio", encoder_revision="r2", sample_rate=16000,
                             max_duration_sec=3, deterministic_crops=False, dtype="fp16",
                             augmentation_signature="noise", multi_crop_k=2).items():
        assert key(audio, "song", replace(spec, **{field: value})) != original, field
    assert key(audio, "other", spec) != original
    assert key(audio, "song", spec, extra={"source": "other"}) != original
    multi = replace(spec, multi_crop_k=2)
    assert key(audio, "song", multi, crop_index=1) != key(audio, "song", multi)
    audio.write_bytes(b"xyz")
    os.utime(audio, ns=(stamp, stamp))
    assert key(audio, "song", spec) != original


@pytest.mark.parametrize("flag", ["dynamic_waveform_augmentations", "stochastic_vae_sampling"])
def test_cache_augmentation(tmp_path, flag):
    check = _signature(_cache("validate_cache_augmentation_compatibility"), flag)
    spec = _spec(tmp_path)
    _reject(check, spec, **{flag: True})
    check(replace(spec, allow_static_cache_with_aug=True), **{flag: True})
    check(replace(spec, multi_crop_k=2), **{flag: True})
    encode = Mock()
    _reject(_signature(_cache("run_two_pass_cache"), flag), [{}], encode, lambda: None, spec, **{flag: True})
    encode.assert_not_called()


def _run(path, encode, teardown=lambda: None, **options):
    run = _signature(_cache("run_two_pass_cache"), "device", "dynamic_waveform_augmentations")
    spec = _spec(path, **options)
    return run([dict(audio_path=None, caption="song")], encode, teardown, spec,
               device="cpu", dynamic_waveform_augmentations=spec.multi_crop_k > 1)


def test_distinct_crops(tmp_path):
    derive = _cache("derive_crop_seed")
    select = _signature(_cache("select_crop_variant"), "epoch", "step")
    seeds = [derive("a" * 64, i) for i in range(3)]
    assert len(set(seeds)) == 3 and all(0 <= seed < 2**32 for seed in seeds)
    assert seeds == [derive("a" * 64, i) for i in range(3)]

    def encode(row, *, crop_index, seed):
        return {"index": crop_index, "seed": seed}

    (variants,), _ = _run(tmp_path, encode, multi_crop_k=3)
    assert [v["index"] for v in variants] == [0, 1, 2]
    assert len({v["seed"] for v in variants}) == 3
    assert _run(tmp_path, encode, multi_crop_k=3, rebuild=True)[0] == [variants]
    for epoch in range(5):
        assert select(variants, epoch=epoch, step=1) == variants[(epoch + 1) % 3]


def test_atomic_cache_hit_and_repair(tmp_path, monkeypatch):
    moves = []
    original = os.replace

    def publish(src, dst, **kwargs):
        moves.append((Path(src), Path(dst)))
        return original(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", publish)
    calls = []

    def encode(row):
        calls.append(row)
        return {"value": 7}

    items, receipt = _run(tmp_path, encode)
    assert items == [{"value": 7}]
    assert (receipt.total_items, receipt.hits, receipt.misses) == (1, 0, 1)
    assert receipt.manifest_path == tmp_path / "two_pass_manifest.json"
    manifest = json.loads(receipt.manifest_path.read_text(encoding="utf-8"))
    assert manifest["format_version"] == 1
    (temp, shard), = [(a, b) for a, b in moves if b.suffix in {".pt", ".json", ".safetensors"}
                      and b != receipt.manifest_path]
    assert temp.parent == shard.parent == tmp_path
    assert re.search(rf"\.part\.{os.getpid()}\.[\da-fA-F-]+$", temp.name)
    assert not temp.exists()
    data = shard.read_bytes()

    def records(obj):
        if isinstance(obj, dict):
            if "sha256" in obj:
                yield obj
            obj = list(obj.values())
        if isinstance(obj, list):
            for item in obj:
                yield from records(item)

    record, = records(manifest)
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["bytes"] == len(data) and record["format"] == shard.suffix[1:]
    assert re.fullmatch("[a-f0-9]{64}", record["identity_key"])
    cached, hit = _run(tmp_path, encode)
    assert (cached, hit.hits, hit.misses, len(calls)) == (items, 1, 0, 1)
    shard.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    repaired, miss = _run(tmp_path, encode)
    assert (repaired, miss.hits, miss.misses, len(calls)) == (items, 0, 1, 2)
    assert _run(tmp_path, encode)[1].hits == 1


def test_cache_cleanup_on_error(tmp_path, monkeypatch):
    from arrietty import workspace_controls

    _cache("run_two_pass_cache")
    teardown, collect, flush = Mock(), Mock(), Mock()
    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(workspace_controls, "flush_vram", flush)
    module = importlib.import_module(CACHE)
    if hasattr(module, "flush_vram"):
        monkeypatch.setattr(module, "flush_vram", flush)

    def fail(row):
        raise RuntimeError("encoder stopped")

    with pytest.raises(RuntimeError, match="encoder stopped"):
        _run(tmp_path, fail, teardown)
    teardown.assert_called_once_with()
    collect.assert_called()
    flush.assert_any_call(load_torch=False)


def test_cache_budget(tmp_path):
    _, cpu = _run(tmp_path, lambda row: {"x": 1}, verify_vram_budget_gb=16)
    assert isinstance(cpu, _cache("CacheBuildReceipt"))
    assert cpu.pass1_peak_vram_mb is cpu.pass2_peak_vram_mb is None
    assert cpu.fits_16gb_budget is cpu.fits_24gb_budget is None and not cpu.budget_exceeded
    assert cpu.as_dict()["pass1_peak_vram_mb"] is None
    for budget, limit in [(16, 15360), (24, 23552)]:
        for first, second, fits in [(1, limit - 0.1, True), (1, limit, False), (limit, 1, False)]:
            receipt = replace(cpu, pass1_peak_vram_mb=first)
            updated = _signature(_require(type(receipt), "with_pass2_vram"), "verify_vram_budget_gb")(
                receipt, second, verify_vram_budget_gb=budget)
            assert getattr(updated, f"fits_{budget}gb_budget") is fits
            assert updated.budget_exceeded is (not fits)


def _flags(manifest):
    caps = manifest.optimization_capabilities
    return (caps.precompute_vae_latents, caps.precompute_conditioning_embeddings) if caps else (False, False)


@pytest.mark.parametrize("backend", ["tangoflux", "lumina_t2music", "ezaudio", "audiox",
                                     "auffusion", "stable_audio_open_small", "melodyflow", "funmusic"])
def test_precompute_capabilities(backend):
    assert _flags(BACKEND_MANIFESTS[backend]) == (
        backend in {"tangoflux", "lumina_t2music", "ezaudio", "audiox"}, backend != "funmusic")


def test_precompute_cohort():
    cohort = [m for m in BACKEND_MANIFESTS.values()
              if m.card["task"]["group"] in {"Music & Song Generation", "Sound Effects & Foley"}]
    assert len(cohort) == 69
    assert sum(any(_flags(m)) for m in cohort) == 38


def test_cache_config(tmp_path):
    settings = dict(precompute_multi_crop_k=3, precompute_allow_static_cache_with_aug=True,
                    precompute_verify_vram_budget_gb=24)
    _signature(TrainerConfig, *settings)
    cfg = TrainerConfig.from_dict(dict(settings, checkpoints_dir="."), base_dir=tmp_path)
    assert all(getattr(cfg, key) == value for key, value in settings.items())
    _reject(replace, cfg, precompute_multi_crop_k=0)
    _reject(replace, cfg, precompute_verify_vram_budget_gb=12)


def _model(*names):
    model = nn.Module()
    for name in names:
        parent = model
        *parts, leaf = name.split(".")
        for part in parts:
            if not hasattr(parent, part):
                parent.add_module(part, nn.Module())
            parent = getattr(parent, part)
        parent.register_parameter(leaf, nn.Parameter(torch.ones(3)))
    return model


def _groups(model, **kwargs):
    fn = _signature(peft.optimizer_groups, *kwargs)
    groups = fn(model, 0.01, 4, 2, **kwargs)
    return groups


@pytest.mark.parametrize("factor", ["lora_B.default.weight", "lora_B.weight", "lora_B", "lora_b.weight"])
def test_loraplus_b_factor_and_positional_gate(factor):
    model = _model("proj.lora_A", "proj." + factor, "block.visit_gates")
    groups = _groups(model)
    assert [g["lr"] for g in groups] == pytest.approx([0.01, 0.04, 0.02])
    assert [list(map(id, g["params"])) for g in groups] == [[id(p)] for p in model.parameters()]
    assert [g.get("group_name") for g in groups] == ["slow", "fast", "gate"]


def test_custom_roles():
    role = _signature(_require(peft, "_classify_adapter_param"), "role_overrides", "scope")
    assert role("proj.up.weight") == "slow"
    overrides = {"proj.up.weight": "fast"}
    assert role("proj.up.weight", role_overrides=overrides) == "fast"
    _reject(role, "x", role_overrides={"x": "unknown"})
    _reject(role, "x", scope="unknown")
    model = _model("proj.down.weight", "proj.up.weight")
    slow, fast = _groups(model, role_overrides=overrides)
    assert slow["params"][0] is model.proj.down.weight
    assert fast["params"][0] is model.proj.up.weight and fast["lr"] == 0.04


def test_loraplus_scope():
    model = _model("lora_A", "lora_B", "dora.magnitude", "xs.core", "kron_B", "hada_B1", "hada_B2")
    for options in ({}, {"scope": "all_b_factors"}):
        slow, fast = _groups(model, **options)
        for name, param in model.named_parameters():
            expected = fast if name == "lora_B" or (options and name != "lora_A") else slow
            assert any(p is param for p in expected["params"]), name
        assert [slow.get("group_name"), fast.get("group_name")] == ["slow", "fast"]


def test_embedding_learning_rate():
    model = _model("lora_A", "lora_B", "embed_tokens.lora_B.weight", "lora_embedding_B.default", "visit_gates")
    groups = _groups(model, lr_embedding=0.005)
    assert [g["group_name"] for g in groups] == ["slow", "fast", "embedding", "gate"]
    assert groups[2]["lr"] == 0.005
    assert set(groups[2]["params"]) == {model.embed_tokens.lora_B.weight, model.lora_embedding_B.default}
    assert set(_groups(model)[1]["params"]) == {model.lora_B, *groups[2]["params"]}
    _reject(peft.optimizer_groups, _model("lora_B"), 0.01, 4, lr_embedding=0.005)


@pytest.mark.parametrize("kind", ["slow_only", "oft"])
def test_fail_closed_without_fast_parameters(kind):
    model = peft.OFTLinear(nn.Linear(4, 4), rank=2, alpha=2) if kind == "oft" else _model("lora_A")
    assert any(p.requires_grad for p in model.parameters())
    _reject(peft.optimizer_groups, model, 0.01, 2)


@pytest.mark.parametrize("ratio", [1, 4])
def test_optimizer_summary(ratio):
    summary = _signature(_require(peft, "summarize_optimizer_groups"), "learning_rate", "loraplus_ratio")
    model = _model("lora_A", "lora_B", "visit_gates")
    groups = peft.optimizer_groups(model, 0.01, ratio)
    if ratio == 1:
        assert list(map(id, groups)) == list(map(id, model.parameters()))
    for source in ([groups, model] if ratio == 1 else [groups]):
        info = summary(source, learning_rate=0.01, loraplus_ratio=ratio)
        json.dumps(info, allow_nan=False)
        assert info["loraplus_ratio"] == ratio and info["loraplus_scope"] == "lora_ab"
        assert {"group_lrs", "fallback_reason", "loraplus_lr_embedding"} <= info.keys()
        roles = ["slow", "fast", "embedding", "gate"]
        counts = [info[r + "_tensor_count"] for r in roles]
        assert sum(counts) == 3
        assert [info[r + "_param_count"] for r in roles] == [3 * n for n in counts]
        if ratio != 1:
            assert counts == [1, 1, 0, 1]
            assert info["group_lrs"]["fast"] == 0.04


@pytest.mark.parametrize("key,value", [("loraplus_lr_ratio", 4), ("loraplus_lr_embedding", 0.002)])
def test_non_lora_backend_rejects_loraplus(key, value):
    path = ROOT / "configs/rvc/example.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert RunConfig.from_dict(data, base_dir=path.parent).trainer.backend == "rvc"
    _signature(LoraConfig, key)
    data.setdefault("lora", {})[key] = value
    reason = _reject(RunConfig.from_dict, data, base_dir=path.parent)
    assert re.search(r"lora(?:plus|\+|_plus)", reason, re.I), reason
    _signature(LoraConfig, "loraplus_fail_if_unsupported")
    data["lora"]["loraplus_fail_if_unsupported"] = False
    RunConfig.from_dict(data, base_dir=path.parent)


AXES = ("audiobox_pq", "audiobox_pc", "audiobox_ce", "audiobox_cu", "audiobox_music")
VALUES = {"PQ": 2.0, "PC": 10.0, "CE": 4.0, "CU": 6.0}


def _wave(seconds=1):
    return torch.zeros(2, rewards.dsp.RATE * seconds)


def _axes():
    assert _require(policies, "AUDIOBOX_AXIS_REWARDS") == AXES


def test_neural_rewards():
    assert rewards.NEURAL_REWARDS == policies.NEURAL_REWARDS == ("audiobox", "clap", "whisper_wer", "tunejury")


def test_auto_neural_no_duplicate(monkeypatch):
    _axes()
    monkeypatch.setattr(rewards, "find_spec", lambda package: None)
    monkeypatch.setattr(rewards, "_load", Mock(side_effect=AssertionError("unexpected load")))
    hook = Mock(return_value=VALUES)
    cfg = rewards.RewardConfig(("audiobox_pq", "clap"), reward_auto_neural=True)
    result, = rewards.score_audio_candidates([_wave()], cfg, hooks={"audiobox": hook, "clap": lambda *a: 1})
    assert set(result.breakdown) == {"audiobox_pq", "clap"}
    hook.assert_called_once()


def test_single_family_guard():
    _axes()
    names = ("audiobox_pq", "audiobox_ce")
    assert "family" in _reject(rewards.RewardConfig, names).lower()
    rewards.RewardConfig(names, unsafe_single_reward=True)
    family = _require(policies, "reward_family")
    assert {family(name) for name in AXES} == {"audiobox"}
    assert family("tunejury_full") == family("tunejury") == "tunejury"


def test_audiobox_shared_predictor(monkeypatch):
    _axes()
    predictor = Mock(return_value=VALUES)
    load = Mock(return_value=predictor)
    monkeypatch.setattr(rewards, "_load", load)
    names = ("audiobox", *AXES)
    assert all(rewards.PACKAGES.get(name) == ("audiobox_aesthetics",) for name in names)
    results = rewards.score_audio_candidates([_wave(), _wave()], rewards.RewardConfig(names, unsafe_single_reward=True))
    load.assert_called_once()
    assert load.call_args.args[0] == "audiobox" and predictor.call_count == len(results) == 2
    for result in results:
        for axis, value in VALUES.items():
            key = "audiobox_" + axis.lower()
            assert result.diagnostics[key] == result.breakdown[key] == value
        assert result.breakdown["audiobox_music"] == 4
        assert result.breakdown["audiobox"] == 5.5


def test_scalar_audiobox():
    cfg = rewards.RewardConfig(("audiobox",), unsafe_single_reward=True)
    result, = rewards.score_audio_candidates([_wave()], cfg, hooks={"audiobox": lambda wave: 2})
    assert result.breakdown["audiobox"] == 2


def test_scalar_axis_rejected():
    _axes()
    cfg = rewards.RewardConfig(("audiobox_pq",), unsafe_single_reward=True)
    _reject(rewards.score_audio_candidates, [_wave()], cfg, hooks={"audiobox": lambda wave: 2})


def test_chunked_axis_scoring():
    _signature(rewards.RewardConfig, "audiobox_chunk_seconds")
    cfg = rewards.RewardConfig(AXES, unsafe_single_reward=True, audiobox_chunk_seconds=2)
    chunks = []

    def score(wave):
        chunks.append(wave.shape[-1])
        return {key: value * len(chunks) for key, value in VALUES.items()}

    result, = rewards.score_audio_candidates([_wave(5)], cfg, hooks={"audiobox": score})
    assert chunks == [rewards.dsp.RATE * n for n in (2, 2, 1)]
    for axis, value in VALUES.items():
        assert result.diagnostics["audiobox_" + axis.lower()] == pytest.approx(value * 1.8)
    assert result.breakdown["audiobox_music"] == pytest.approx(7.2)


@pytest.mark.parametrize("train,evaluation,blind,status", [
    ((), (), False, "not_applicable"),
    (("clap",), (), False, "not_evaluated"),
    (("clap",), (), True, "blind_ab_planned"),
    (("clap",), ("clap",), False, "circular_proxy_warning"),
    (("audiobox_pq",), ("audiobox_music",), False, "circular_proxy_warning"),
    (("audiobox_pq",), ("audiobox_music",), True, "blind_ab_planned"),
    (("audiobox_pq",), ("audiobox_music", "clap"), False, "independent"),
])
def test_independence(train, evaluation, blind, status):
    check = _signature(_require(rewards, "validate_eval_reward_independence"),
                       "blind_ab_planned", "strict_benchmark", "allow_circular_eval")
    report = check(train, evaluation, blind_ab_planned=blind)
    assert report["status"] == status
    if blind and evaluation:
        assert report["circular_automated_eval"] is True
    args = dict(blind_ab_planned=blind, strict_benchmark=True)
    if status == "independent":
        assert check(train, evaluation, **args)["status"] == status
    else:
        _reject(check, train, evaluation, **args)
        allowed = check(train, evaluation, **args, allow_circular_eval=True)
        assert allowed["status"] == status and allowed["allowed_override"] is True


def test_held_out_scorer(monkeypatch):
    score = _signature(_require(rewards, "score_eval_audio_candidates"), "hooks")
    _signature(rewards.RewardConfig, "eval_reward_components")
    cfg = rewards.RewardConfig(("dsp_loudness", "clap"), eval_reward_components=("audiobox_pq",))
    hook = Mock(return_value=VALUES)
    monkeypatch.setattr(rewards, "_load", Mock(side_effect=AssertionError("unexpected load")))
    (result,), report = score([_wave()], cfg, hooks={"audiobox": hook})
    hook.assert_called_once()
    assert result.breakdown == {"audiobox_pq": 2}
    assert report["status"] == "independent"


def test_ab_report_independence(tmp_path):
    import soundfile as sf
    from arrietty.training import ab_report

    generate = ab_report.generate_base_vs_best_report
    direct = "eval_independence" in inspect.signature(generate).parameters
    if not direct:
        _signature(generate, "train_rewards", "eval_rewards")
    report = {"status": "circular_proxy_warning", "circular_automated_eval": True}
    args = dict(eval_independence=report) if direct else dict(train_rewards=("clap",), eval_rewards=("clap",))
    paths = [tmp_path / f"{freq}.wav" for freq in (220, 880)]
    for path, freq in zip(paths, (220, 880)):
        sf.write(path, (0.2 * torch.sin(torch.arange(48000) * (2 * torch.pi * freq / 48000))).numpy(), 48000)
    pair = ab_report.ABSamplePair(prompt="tone", seed=1, base_audio=paths[0], candidate_audio=paths[1])
    generate([pair], tmp_path, **args)
    payload = json.loads((tmp_path / "ab_report.json").read_text(encoding="utf-8"))
    assert payload["eval_independence"]["status"] == report["status"]
    html = (tmp_path / "ab_report.html").read_text(encoding="utf-8")
    assert re.search(r">[^<]*circular[ _-]+proxy[ _-]+warning[^<]*<", html, re.I)


def test_reward_extras():
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert not any("audiobox" in dep.lower() for dep in project["dependencies"])
    extras = project["optional-dependencies"]
    assert extras.get("rewards_audiobox") == ["audiobox-aesthetics>=0.0.4"]
    assert extras.get("rewards_commercial") == ["arrietty[rewards_audiobox]"]


def test_reward_notices():
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    _, heading, tail = notices.partition("## Optional reward dependencies")
    assert heading, "Missing optional reward dependencies section"
    section = tail.partition("\n## ")[0].lower()
    for token in ("audiobox-aesthetics", "cc-by-4.0", "wavlm", "unilm", "mit"):
        assert token in section


MODES = ["constant", "haste_stop", "cosine_decay"]


@pytest.mark.parametrize("mode,stop,expected", [
    ("constant", 0.5, [3, 3, 3, 3, 3, 3]),
    ("haste_stop", 0.5, [3, 3, 0, 0, 0, 0]),
    ("haste_stop", 1, [3, 3, 3, 3, 0, 0]),
    ("cosine_decay", 0.5, [3, 3, 3, 2, 1, 1]),
    ("cosine_decay", 1, [3, 3, 3, 3, 1, 1]),
])
def test_repa_schedule(mode, stop, expected):
    cls = _signature(_require(flow_losses, "RepaSchedule"), "mode", "max_weight", "stop_fraction", "min_weight")
    schedule = cls(4, mode=mode, max_weight=3, stop_fraction=stop, min_weight=1)
    for step, value in enumerate(expected):
        assert schedule.weight_at(step) == pytest.approx(value)
        assert schedule.is_active(step) is (value > 0)


def test_repa_validation():
    cls = _signature(_require(flow_losses, "RepaSchedule"), "mode", "max_weight", "min_weight", "stop_fraction")
    _reject(cls, 4, mode="cosine_decay", max_weight=1, min_weight=2)
    for total in (False, 0, 1.5):
        _reject(cls, total)
    for kwargs in (dict(mode="unknown"), dict(stop_fraction=0), dict(stop_fraction=1.1),
                   dict(max_weight=float("nan")), dict(min_weight=-1)):
        _reject(cls, 4, **kwargs)
    assert not cls(4).is_active(0)


@pytest.mark.parametrize("dispersive", [False, True])
def test_flash_stopped_repa_skips_teacher(dispersive, monkeypatch):
    from arrietty.training import acemusic_flash_dit as dit

    schedule = _signature(_require(flow_losses, "RepaSchedule"), "mode", "max_weight", "stop_fraction")(
        4, mode="haste_stop", max_weight=1, stop_fraction=0.5)
    assert schedule.weight_at(1) == 1 and schedule.weight_at(2) == 0
    section = SimpleNamespace(dit_max_audio_frames=4, dit_timestep_sampling="logit_normal",
                              dit_continuation_prob=0, ag_repa_weight=1, dispersive_weight=float(dispersive))
    sample = dict(latents=torch.zeros(4, 128), music_tokens=torch.arange(4),
                  prompt_h=torch.zeros(1, 2, 4), lyric_h=torch.zeros(1, 1, 4))
    calls = []

    def model(x, *args, return_hidden=False, **kwargs):
        calls.append(return_hidden)
        return (x, x) if return_hidden else x

    model.ag_projector = nn.Identity()
    teacher = Mock(side_effect=AssertionError("teacher used after stop"))
    monkeypatch.setattr(dit.losses, "teacher_features", Mock(side_effect=AssertionError("teacher features used")))
    monkeypatch.setattr(dit.losses, "ag_repa_loss", Mock(side_effect=AssertionError("alignment used")))
    pooled = [] if dispersive else None
    options = {}
    if "repa_weight" in inspect.signature(dit.flow_loss).parameters:
        options["repa_weight"] = schedule.weight_at(2)
    else:
        section.ag_repa_weight = schedule.weight_at(2)
    loss = dit.flow_loss(model, torch.zeros(1, 128), sample, section, pooled=pooled,
                         teacher_callback=teacher, **options)
    assert torch.isfinite(loss) and calls == [dispersive]
    if dispersive:
        assert len(pooled) == 1
    teacher.assert_not_called()


def _flow(weight=2):
    cls = _signature(policies.FlowOptions, "repa_weight", "repa_schedule_mode", "repa_stop_fraction")
    section = cls(repa_weight=weight, repa_schedule_mode="haste_stop", repa_stop_fraction=0.5)
    flow = music_flow.FlowTraining(SimpleNamespace(), nn.Linear(4, 4), section)
    _require(type(flow), "set_total_steps")(flow, 4)
    _signature(flow.loss, "step", "repa_loss_fn")
    return flow


def _loss(flow, step, **kwargs):
    return flow.loss(lambda: torch.ones(2, 4), torch.zeros(2, 4), torch.tensor([0.2, 0.8]), step=step, **kwargs)


def test_flow_repa_callback():
    flow = _flow()
    callback = Mock(return_value=torch.tensor(3.0))
    assert flow.is_repa_active(1) and flow.repa_weight_at(1) == 2
    active = _loss(flow, 1, repa_loss_fn=callback)
    callback.assert_called_once_with()
    assert not flow.is_repa_active(2) and flow.repa_weight_at(2) == 0
    stopped = _loss(flow, 2, repa_loss_fn=callback)
    assert (active - stopped).item() == pytest.approx(6)
    _loss(_flow(0), 0, repa_loss_fn=callback)
    callback.assert_called_once_with()


def test_flow_requires_alignment():
    flow = _flow()
    assert "repa_loss_fn" in _reject(_loss, flow, 0)
    assert torch.isfinite(_loss(flow, 2))


@pytest.mark.parametrize("case,expected", [
    ("aligned", 1), ("opposing", -1), ("disjoint", 0), ("detached", 0),
    ("partial", 0.5), ("zero", 0), ("frozen", 0),
])
def test_gradient_cosine(case, expected):
    cosine = _require(flow_losses, "compute_repa_grad_cosine")
    a, b, c, unused = [nn.Parameter(torch.tensor(1.0)) for _ in range(4)]
    a.grad = torch.tensor(7.0)
    params = [a, unused, b, c]
    velocity = a + b
    alignment = dict(aligned=velocity * 2, opposing=-velocity, disjoint=c * 2,
                     detached=velocity.detach(), partial=b + c, zero=0 * a, frozen=velocity)[case]
    if case == "frozen":
        params = [nn.Parameter(torch.ones(1), requires_grad=False)]
    assert cosine(velocity, alignment, iter(params)) == pytest.approx(expected, abs=1e-6)
    assert a.grad.item() == 7 and all(p.grad is None for p in (unused, b, c))
    velocity.backward()
    assert a.grad.item() == 8


@pytest.mark.parametrize("node,key,kind,default,attributes", [
    ("precompute_cache", "multi_crop_k", "number", 1, dict(min=1, step=1, section="Artifacts")),
    ("precompute_cache", "allow_static_cache_with_aug", "boolean", False, dict(section="Compatibility")),
    ("precompute_cache", "verify_vram_budget_gb", "select", 0, dict(options=["0", "16", "24"], section="Memory")),
    ("optimizer", "loraplus_scope", "select", "lora_ab", dict(options=["lora_ab", "all_b_factors"])),
    ("optimizer", "loraplus_lr_embedding", "number", 0, {}),
    ("optimizer", "loraplus_fail_if_unsupported", "boolean", True, {}),
    ("acemusic_flash_peft", "ag_repa_schedule", "select", "constant", dict(options=MODES)),
    ("acemusic_flash_peft", "ag_repa_grad_cos_every", "integer", 0, dict(step=1)),
    ("music_flow", "repa_schedule_mode", "select", "constant", dict(options=MODES)),
    ("music_flow", "repa_grad_cos_every", "integer", 0, dict(step=1)),
])
def test_studio_policy(node, key, kind, default, attributes):
    fields = {field["key"]: field for field in _builtin_node_type_map(ROOT)[node]["fields"]}
    assert key in fields, f"Missing Studio field {node}.{key}"
    field = fields[key]
    assert field["kind"] in ({"number", "integer"} if kind == "integer" else {kind})
    if key == "verify_vram_budget_gb":
        assert str(field["default"]) == "0"
    else:
        assert field["default"] == default
    for name, value in attributes.items():
        actual = field.get(name)
        if name == "options":
            actual = list(map(str, actual))
        assert actual == value
