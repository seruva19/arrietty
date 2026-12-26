from __future__ import annotations

from dataclasses import asdict
from typing import Any


def run_config_to_dict(config: Any) -> dict[str, Any]:
    from arrietty.configs.acemusic_flash import OPTIONAL_FIELDS, OPTIONS, PEFT_FIELDS

    from arrietty.configs.music_policies import MUSIC_POLICIES
    from arrietty.configs.training import LoraConfig

    from arrietty.configs.music_policies import FLOW_BACKENDS, VENDOR_BRIDGES, FlowOptions, HostPreparation

    data = asdict(config)
    for backend in VENDOR_BRIDGES:
        for key, default in asdict(HostPreparation()).items():
            if data[backend].get(key) == default:
                data[backend].pop(key, None)
    flow_defaults = asdict(FlowOptions())
    for backend in FLOW_BACKENDS | {"audio_diffusion"}:
        for key, default in flow_defaults.items():
            if data[backend].get(key) == default:
                data[backend].pop(key, None)
    if not data["diffrhythm2"]["music_vae_encoder_path"]:
        del data["diffrhythm2"]["music_vae_encoder_path"]
    for key, default in (("precompute_multi_crop_k", 1), ("precompute_allow_static_cache_with_aug", False),
                         ("precompute_verify_vram_budget_gb", 0), ("iterative_dpo_cache_dir", None),
                         ("iterative_dpo_phase_isolation", True)):
        if data["trainer"].get(key) == default:
            data["trainer"].pop(key, None)
    for key, default in (
        ("audio_verifiable_mir_enabled", False),
        ("audio_target_lufs", -14.0),
        ("audio_max_true_peak_dbtp", -1.0),
        ("audio_min_phase_corr", 0.0),
        ("audio_max_vocal_per", 1.0),
        ("audio_vocal_per_provenance", "asr_transcript"),
    ):
        if data["quality"].get(key) == default:
            data["quality"].pop(key, None)
    # Omit inactive policies so old configs retain their compact serialized shape.
    for name in MUSIC_POLICIES:
        section = data[name]
        if section is None:
            del data[name]
            continue
        for key, value in section.items():
            if key == "multilora_slots":
                section[key] = [{**slot, "adapter_path": str(slot["adapter_path"])} for slot in value]
            elif key in ("reward_components", "eval_reward_components"):
                section[key] = list(value)
            elif key.endswith(("_path", "_dir")) and value:
                section[key] = str(value)
    legacy = {"rank", "alpha", "dropout", "bias", "target_modules", "attention_type"}
    for key, default in asdict(LoraConfig()).items():
        if key not in legacy and data["lora"][key] == default:
            del data["lora"][key]
    flash = data["acemusic_flash"]
    flash.pop("_project_root")
    flash.pop("_peft_explicit")
    explicit_targets = flash.pop("_targets_explicit")
    flash.pop("_lm_backend_explicit")
    flash.pop("_source_manifest")
    flash.pop("_native_render")
    if (config.trainer.backend == "acemusic_flash" and not explicit_targets
            and flash["training_target"] in ("dit", "both")
            and data["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]):
        data["lora"].pop("target_modules")
    if config.acemusic_flash.peft_enabled:
        flash["exclude_patterns"] = list(flash["exclude_patterns"])
        # Preserve the complete schema for an explicitly attached all-default policy.
        if config.acemusic_flash.has_peft_overrides and flash["optimizer_type"] == "inherit":
            del flash["optimizer_type"]
    else:
        for key in PEFT_FIELDS:
            del flash[key]
    for key in OPTIONAL_FIELDS:
        if flash.get(key) == OPTIONS[key].default:
            flash.pop(key, None)
    for key in ("reward_components", "eval_reward_components"):
        if key in flash:
            flash[key] = list(flash[key])
    if flash.get("fisher_rank_map"):
        flash["fisher_rank_map"] = str(flash["fisher_rank_map"])
    slots = flash.pop("multilora_slots")
    if slots:
        flash["multilora_slots"] = [{**slot, "adapter_path": str(slot["adapter_path"])} for slot in slots]
    if config.acestep.src_audio is not None:
        data["acestep"]["src_audio"] = str(config.acestep.src_audio)
    _acestep_edit_defaults = {
        "task_type": "text2music",
        "src_audio": None,
        "repainting_start": 0.0,
        "repainting_end": -1.0,
        "instruction": "",
        "repaint_mode": "balanced",
        "repaint_strength": 0.5,
        "steering_slots_json": "",
    }
    for _key, _default in _acestep_edit_defaults.items():
        if data["acestep"].get(_key) == _default:
            data["acestep"].pop(_key, None)
    data["output_dir"] = str(config.output_dir)
    data["run_mode"] = config.run_mode
    data["source_path"] = str(config.source_path) if config.source_path else None
    data["eval"].pop("_output_bound", None)
    data["eval"].pop("_requested_audio_output", None)
    for key, default in (
        ("search_mode", "none"),
        ("search_candidates", 1),
        ("search_total_nfe_budget", 0),
        ("search_step_scale", 0.35),
        ("search_proposal_mode", "variance_preserving"),
        ("search_verifier_fallback", True),
    ):
        if data["eval"].get(key) == default:
            data["eval"].pop(key, None)
    if config.eval.prompt_suite is None:
        data["eval"].pop("prompt_suite", None)
        data["eval"].pop("prompt_suite_base_dir", None)
    else:
        data["eval"]["prompt_suite"] = config.eval.prompt_suite.to_dict()
        data["eval"]["prompt_suite_base_dir"] = (
            str(config.eval.prompt_suite_base_dir) if config.eval.prompt_suite_base_dir is not None else None
        )
    for key in ("adapter_path", "ar_adapter_path", "nar_adapter_path", "reference_audio", "audio_output"):
        value = getattr(config.eval, key)
        if key == "audio_output" and getattr(config.eval, "_output_bound", False):
            value = config.eval._requested_audio_output
        data["eval"][key] = str(value) if value else None
    for key in ("manifest_csv", "dataset_json", "yue_jsonl", "tensor_dir", "audio_dir"):
        value = getattr(config.dataset, key)
        data["dataset"][key] = str(value) if value else None
    for key in ("vendor_repo", "checkpoints_dir", "resume_from", "precompute_cache_dir", "iterative_dpo_cache_dir"):
        if key not in data["trainer"] and getattr(config.trainer, key) is None:
            continue
        value = getattr(config.trainer, key)
        data["trainer"][key] = str(value) if value else None
    path_fields = {
        "music_captioning": ("source_audio", "native_checkpoint"),
        "audio_midi": (
            "source_audio", "source_video", "native_runner", "midi_path",
            "soundfont", "upstream_source", "native_checkpoint",
            "reference_audio", "score_path", "reference_score", "codec_path", "native_training_input",
        ),
        "songbloom": ("pos_model_path",),
        "yue": ("tokenizer_model", "mmap_dir", "data_cache_dir", "model_cache_dir", "audio_prompt_path"),
        "yue2": ("cache_dir", "ar_manifest_csv", "nar_manifest_csv"),
        "mulacover": (
            "source_dir", "checkpoint_root", "heartcodec_source_dir", "heartcodec_encoder_dir",
            "ref_audio", "melody_midi", "chord_midi",
            "drum_midi", "symbolic_save_dir", "output_audio",
        ),
        "funmusic": ("config_path", "checkpoint_path"),
        "muse": ("train_jsonl", "validation_jsonl", "mucodec_repo", "decoder_python"),
        "minimax_music3": ("dit_path", "dav_decoder_path", "dav_encoder_path", "rvq_encoder_path", "ar_adapter_path"),
        "versband": ("reference_audio_path", "ae_checkpoint_path", "base_checkpoint_path", "vocoder_path"),
        "vidmuse": ("video_path", "audiocraft_vendor"),
        "notagen": ("soundfont_path",),
        "midi_llm": ("soundfont_path",),
        "mupt": ("soundfont_path",),
        "musemorphose": ("soundfont_path", "vocab_path"),
        "riffusion": ("soundfont_path",),
        "pop2piano": ("source_audio", "soundfont_path"),
        "anticipatory": ("soundfont_path", "source_midi_path"),
        "dance_diffusion": ("variation_source",),
        "spectrogram_diffusion": ("midi_source",),
        "vampnet": ("variation_source",),
        "coconet": ("midi_source", "soundfont_path"),
        "seedvc": ("reference_audio", "source_audio"),
        "themetransformer": ("theme_midi",),
        "text2score": ("soundfont_path",),
        "sonicmaster": ("source_audio",),
        "orpheus": ("prime_midi", "soundfont_path"),
        "giantmusic": ("prime_midi", "soundfont_path"),
        "chatmusician": ("soundfont_path",),
        "llambada": ("vocal_path",),
        "songcomposer": ("soundfont_path",),
        "songecho": ("melody_path",),
        "mlp_singer": ("midi_path", "lyrics_path"),
        "ddsp_svc": ("source_path",),
        "composers_assistant": ("midi_path", "soundfont_path"),
        "stylesinger": ("reference_path",),
        "magenta_rt": ("input_audio", "style_audio", "midi_path"),
        "anyaccomp": ("condition_path",),
        "lada_band": (
            "vocal_path", "vocal_tokens_path", "text_embedding_path", "reference_embedding_path",
            "codec_component_root",
        ),
        "yingmusic_singer": ("melody_path", "reference_path"),
        "yingmusic_singer_v1": ("melody_path", "reference_path"),
        "ddsp_timbre": ("source_path",),
        "midi_ddsp": ("midi_path",),
        "ddsp_piano": ("midi_path",),
        "prompt_singer": ("melody_path",),
        "musecoco": ("soundfont_path",),
        "rift_svc": ("source_path",),
        "hq_svc": ("source_path", "reference_path"),
        "samoye_svc": ("source_path", "reference_path"),
        "freesvc": ("source_path", "reference_path"),
        "fish_diffusion": ("source_path",),
        "rave": ("source_path",),
        "rvc": ("source_path",),
        "nnsvs": ("score_path",),
        "magenta_rnn": ("primer_midi", "soundfont_path"),
        "notochord": ("primer_midi", "soundfont_path"),
        "midigpt": ("source_dir", "checkpoint_path", "input_midi", "output_midi", "adapter_path"),
        "tria": ("source_dir", "checkpoint_path", "dac_path", "rhythm_wav", "timbre_wav", "output_wav", "adapter_path"),
        "aria": ("prompt_midi", "soundfont_path"),
        "moonbeam": (
            "prompt_midi", "conditional_adapter_path", "indexed_tokens_path", "chord_midi", "soundfont_path",
        ),
        "diffsinger": ("source_dir", "raw_data_dir", "acoustic_checkpoint", "pitch_checkpoint",
                       "vocoder_checkpoint", "vocoder_config", "input_json"),
        "folkrnn": ("checkpoint_path", "abc_corpus_path", "adapter_path", "output_path"),
        "ezaudio": ("source_dir", "asset_manifest", "model_checkpoint", "model_config", "vae_checkpoint", "vae_config", "text_encoder_snapshot", "init_audio"),
        "deepafx_st": ("source_path", "checkpoint_path", "asset_manifest", "paired_manifest_csv", "source_wav_path", "reference_wav_path", "adapter_path", "output_path"),
        "ultimate_drums": ("source_dir", "checkpoint_path", "condition_midi", "output_midi", "adapter_path"),
        "phraseldm": ("source_dir", "model_dir", "vae_dir", "tokenizer_dir", "soundfont_path"),
        "rule_guided_music": ("source_dir", "vae_checkpoint", "diffusion_checkpoint", "train_csv", "test_csv", "adapter_path"),
        "music_transformer": ("primer_midi", "melody_midi", "soundfont_path"),
        "arranger": ("midi_path", "soundfont_path"),
        "musicvae": ("input_midi", "input_midi_end", "soundfont_path"),
        "tcsinger": ("reference_path",),
    }
    for section, keys in path_fields.items():
        for key in keys:
            value = getattr(getattr(config, section), key)
            data[section][key] = str(value) if value else None
    for section in ("songgeneration", "diffrhythm2", "heartlib", "shao", "stable_audio3", "acemusic_flash"):
        for key, value in data[section].items():
            if (key.endswith("_dir") or key.endswith("_path")) and value is not None:
                data[section][key] = str(getattr(getattr(config, section), key))
    return data
