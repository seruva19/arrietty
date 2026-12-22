from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.generation_capabilities import (
    GENERATION_ADAPTER_POLICIES,
    generation_adapter_policy,
)
from arrietty.model_backends.registry import all_backend_ids


BASE_COMPARISON_VARIANTS = {
    "acestep": ("turbo",),
    "anticipatory": ("music-small-800k",),
    "audioldm": ("audioldm-s-full-v2",),
    "audioldm2": ("audioldm2-full",),
    "chatmusician": ("chatmusician",),
    "coconet": ("coconet-64layers-128filters",),
    "dance_diffusion": ("maestro-150k",),
    "diffrhythm": ("diffrhythm-1_2",),
    "diffrhythm2": ("diffrhythm2",),
    "diffsinger": ("opencpop-midi-b-e2e",),
    "fluxmusic": ("small",),
    "funmusic": ("InspireMusic-Base",),
    "giantmusic": ("giantmusic-medium",),
    "heartlib": ("heartmula_3b",),
    "llambada": ("llambada-v0.1",),
    "melodyt5": ("melodyt5-base",),
    "midi_llm": ("midi-llm-1b",),
    "minimax_music3": ("music3",),
    "mupt": ("mupt-190m",),
    "muse": ("Muse-0.6b",),
    "musemorphose": ("musemorphose-base",),
    "musicldm": ("ircam-reach/musicldm",),
    "musicon_gen": ("musicongen",),
    "mustango": ("mustango",),
    "notagen": ("notagen-small",),
    "openmusic": ("qa_mdt",),
    "orpheus": ("orpheus-medium",),
    "pop2piano": ("pop2piano-base",),
    "riffusion": ("riffusion-base",),
    "rule_guided_music": ("dit-rotary-xl-8",),
    "seedvc": ("seedvc-xlsr-tiny",),
    "shao": ("shao_v1",),
    "songbloom": ("songbloom_full_150s",),
    "songcomposer": ("songcomposer-sft",),
    "songgen": ("mixed_pro",),
    "songgeneration": ("songgeneration_base",),
    "sonicmaster": ("sonicmaster",),
    "spectrogram_diffusion": ("music-spectrogram-diffusion",),
    "stable_audio_open": ("stabilityai/stable-audio-open-1.0",),
    "stable_audio3": ("small-music-base",),
    "tango": ("tango",),
    "tango2": ("tango2",),
    "text2score": ("text2score-finetune",),
    "textune": ("textune-base",),
    "themetransformer": ("themetransformer-ep2311",),
    "tunesformer": ("tunesformer-base",),
    "vampnet": ("vampnet-base",),
    "versband": ("accompband",),
    "vidmuse": ("vidmuse",),
    "yue": ("yue_base",),
}

OPTIONAL_BASE_VARIANTS = {
    **BASE_COMPARISON_VARIANTS,
    "arranger": ("arranger-lmd-bilstm", "arranger-bach-bilstm"),
    "aria": ("medium-gen", "medium-base"),
    "anyaccomp": ("anyaccomp",),
    "composers_assistant": ("composers-assistant-2.1-infill", "composers-assistant-2.1-infill-small", "composers-assistant-1.1.3-infill"),
    "ddsp_piano": ("v2",),
    "ddsp_svc": ("ddsp-svc-5.0",),
    "espnet_svs": ("visinger2-ace-opencpop-40singer",),
    "fish_diffusion": ("fish-diffusion-content-vec-v1",),
    "freesvc": ("freesvc-g-0225000",),
    "gansynth": ("all_instruments",),
    "hq_svc": ("hq-svc-250k",),
    "jukebox": ("1b_lyrics",),
    "lada_band": ("lada-band-1b",),
    "m2ugen": ("m2ugen-musicgen-medium",),
    "magenta_rnn": ("performance-rnn-dynamics", "performance-rnn", "melody-rnn-basic", "melody-rnn-lookback"),
    "midi_ddsp": ("urmp",),
    "midigpt": ("midigpt-yellow-small", "midigpt-yellow-medium"),
    "mlp_singer": ("mlp-singer-csd",),
    "ming_omni_tts": ("ming-omni-tts-0.5b",),
    "moonbeam": ("moonbeam-309m", "moonbeam-839m"),
    "musecoco": ("musecoco-1billion",),
    "music_transformer": ("piano-transformer-unconditional", "piano-transformer-melody"),
    "musicvae": ("musicvae-cat-mel-2bar-big", "groovae-2bar-humanize"),
    "nnsvs": ("nnsvs-canon-premium-v1",),
    "notochord": ("lakh",),
    "nsynth": ("baseline_nfft_1024",),
    "phraseldm": ("uncond", "lencond"),
    "prompt_singer": ("prompt-singer-flant5-large",),
    "rave": ("organ_archive_b512_r48000", "organ_archive_b2048_r48000", "voice_multi_b2048_r48000"),
    "rift_svc": ("rift-svc-v3-512-8", "rift-svc-v3-768-12", "rift-svc-v3-1024-16"),
    "rvc": ("rvc-v2-40k",),
    "samoye_svc": ("samoye-spk-1700h-0020",),
    "songecho": ("songecho-base", "songecho-large"),
    "stylesinger": ("stylesinger-zh",),
    "tangoflux": ("tangoflux", "tangoflux-base"),
    "tcsinger": ("tcsinger-zh-en",),
    "yingmusic_singer": ("yingmusic-singer-plus",),
    "yingmusic_singer_v1": ("yingmusic-singer-v1",),
    "musika": ("misc", "techno", "misc-small"),
}
OPTIONAL_CASES = [
    (backend, variant)
    for backend, variants in OPTIONAL_BASE_VARIANTS.items()
    for variant in variants
]

REQUIRED_VARIANTS = {"musecontrollite": "musecontrollite-stable-audio-open-1.0"}


def _generation_config(tmp_path: Path, backend: str, variant: str) -> RunConfig:
    """A complete RunConfig with concrete generation paths, without validation side effects."""
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    source = tmp_path / "source.wav"
    source.touch(exist_ok=True)
    config = RunConfig.from_dict({
        "run_mode": "generate",
        "project_name": f"policy-{backend}-{variant}",
        "output_dir": str(tmp_path / "runs"),
        "trainer": {
            "backend": backend,
            "model_variant": variant,
            "checkpoints_dir": str(checkpoints),
            "device": "cpu",
            "precision": "fp32",
        },
        "eval": {"adapter_path": None, "audio_output": str(tmp_path / "generated.wav")},
        "dataset": {"manifest_csv": None, "dataset_json": None, "yue_jsonl": None},
    }, validate=False)
    return config


def test_generation_adapter_policy_is_exhaustive_for_registry():
    assert set(GENERATION_ADAPTER_POLICIES) == set(all_backend_ids())
    assert set(GENERATION_ADAPTER_POLICIES.values()) == {"optional-base", "required", "branch-specific"}


@pytest.mark.parametrize("backend,variant", OPTIONAL_CASES)
def test_audited_native_variant_helper_accepts_base_generation_contract(tmp_path, backend, variant):
    config = _generation_config(tmp_path, backend, variant)
    assert generation_adapter_policy(backend) == "optional-base"
    config._validate_generation_adapter_policy("optional-base")


@pytest.mark.parametrize("backend,variant", OPTIONAL_CASES)
def test_audited_native_variant_is_wired_through_common_generate_validation(tmp_path, backend, variant):
    config = _generation_config(tmp_path, backend, variant)
    try:
        config._validate_generate()
    except ConfigError as exc:
        # Backend-specific source/conditioning checks run after the common gate.
        # They may legitimately reject this minimal fixture; the gate may not.
        assert "eval.adapter_path is required for run_mode=generate" not in str(exc)


@pytest.mark.parametrize("backend,variant", sorted(REQUIRED_VARIANTS.items()))
def test_required_adapter_contract_rejects_missing_adapter_on_common_route(tmp_path, backend, variant):
    config = _generation_config(tmp_path, backend, variant)
    with pytest.raises(ConfigError, match="eval.adapter_path is required"):
        config._validate_generate()


def test_yue2_base_accepts_no_adapter_and_rejects_all_adapter_paths(tmp_path):
    config = _generation_config(tmp_path, "yue2", "yue2-7b")
    config.yue2.generation_mode = "base"
    config._validate_generation_adapter_policy("branch-specific")
    config.eval.ar_adapter_path = tmp_path / "ar"
    with pytest.raises(ConfigError, match="must not set"):
        config._validate_generation_adapter_policy("branch-specific")


def test_yue2_adapter_mode_requires_generic_or_branch_adapter(tmp_path):
    config = _generation_config(tmp_path, "yue2", "yue2-7b")
    config.yue2.generation_mode = "adapter"
    with pytest.raises(ConfigError, match="eval.adapter_path is required"):
        config._validate_generation_adapter_policy("branch-specific")
    config.eval.nar_adapter_path = tmp_path / "nar"
    config._validate_generation_adapter_policy("branch-specific")


def test_policy_validation_does_not_import_ml_packages(tmp_path, monkeypatch):
    import builtins

    original_import = builtins.__import__
    forbidden = {"torch", "transformers", "peft", "torchaudio"}

    def guarded_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in forbidden:
            raise AssertionError(f"policy validation imported ML package {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    config = _generation_config(tmp_path, "rave", "organ_archive_b512_r48000")
    try:
        config._validate_generate()
    except ConfigError as exc:
        assert "eval.adapter_path is required for run_mode=generate" not in str(exc)


def test_unknown_backend_uses_normal_config_error(tmp_path):
    config = _generation_config(tmp_path, "unknown_backend", "unknown-variant")
    with pytest.raises(ConfigError, match="not a registered training backend"):
        config._validate_generate()

@pytest.mark.parametrize("backend", sorted(BASE_COMPARISON_VARIANTS))
def test_base_comparison_routes_match_grid(tmp_path, monkeypatch, backend):
    from threading import Event
    from types import SimpleNamespace
    from arrietty.training import adapter_baseline, evaluation_grid_runtime as grid, runtime_execute as runtime

    config = _generation_config(tmp_path, backend, BASE_COMPARISON_VARIANTS[backend][0])
    config.eval.compare_base = True
    config.eval.seed = 13
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=tmp_path, sample_dir=tmp_path), stop_event=Event())
    renders = []
    monkeypatch.setattr(runtime, "_execute_single_generate", lambda managed, cfg: renders.append(cfg))
    monkeypatch.setattr(runtime, "emit_run_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(adapter_baseline, "materialize_zero_adapter", lambda *a: pytest.fail("unexpected zero adapter"))
    runtime._execute_generate(managed, config)
    assert len(renders) == 1 and not renders[0].eval.compare_base and renders[0].eval.adapter_path is None
    renders.clear()
    selected = tmp_path / "trained"
    config.eval.adapter_path = selected
    if backend == "rule_guided_music":
        config.rule_guided_music.adapter_path = selected
    if backend == "minimax_music3":
        config.minimax_music3.ar_adapter_path = selected / "ar"
    runtime._execute_generate(managed, config)
    base, adapted = renders
    request = SimpleNamespace(variant="base", checkpoint_path=selected)
    branch = grid._branch(config, request)
    branch.eval.adapter_path = grid._adapter_for(config, request, tmp_path / "placeholder")
    assert adapted.eval.adapter_path == selected
    assert base.eval.seed == adapted.eval.seed == 13
    if backend == "stable_audio3":
        assert base.stable_audio3.lora_strength == branch.stable_audio3.lora_strength == 0
        assert base.eval.adapter_path == branch.eval.adapter_path == selected
    else:
        assert runtime._generic_selected_adapter(base) is None
        assert runtime._generic_selected_adapter(branch) is None
