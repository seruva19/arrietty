from __future__ import annotations

from typing import Any


def songgeneration_description_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "description_column",
            "label": "Description Column",
            "kind": "string",
            "section": "Conditioning",
            "default": "descriptions",
        },
        {
            "key": "fallback_caption_column",
            "label": "Fallback Caption",
            "kind": "string",
            "section": "Conditioning",
            "default": "caption",
        },
        {
            "key": "normalize_case",
            "label": "Lowercase",
            "kind": "boolean",
            "section": "Conditioning",
            "default": True,
        },
    ]


def songgeneration_prompt_audio_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "prompt_audio_column",
            "label": "Prompt Audio Column",
            "kind": "string",
            "section": "Prompt",
            "default": "prompt_audio_path",
        },
        {
            "key": "auto_prompt_column",
            "label": "Auto Prompt Column",
            "kind": "string",
            "section": "Prompt",
            "default": "auto_prompt_audio_type",
        },
        {
            "key": "prompt_seconds",
            "label": "Prompt Seconds",
            "kind": "number",
            "section": "Prompt",
            "default": 10.0,
        },
    ]


def songgeneration_output_mode_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "generate_type",
            "label": "Generate Type",
            "kind": "select",
            "section": "Sampling",
            "default": "mixed",
            "options": ["mixed", "vocal", "bgm", "separate"],
        },
        {
            "key": "use_flash_attn",
            "label": "Flash Attention",
            "kind": "boolean",
            "section": "Sampling",
            "default": True,
        },
        {
            "key": "low_mem",
            "label": "Low Memory",
            "kind": "boolean",
            "section": "Sampling",
            "default": False,
        },
    ]


def diffrhythm2_style_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "style_prompt_column",
            "label": "Style Prompt Column",
            "kind": "string",
            "section": "Style",
            "default": "style_prompt",
        },
        {
            "key": "lyrics_path_column",
            "label": "Lyrics Path Column",
            "kind": "string",
            "section": "Style",
            "default": "lyrics",
        },
        {
            "key": "max_secs",
            "label": "Max Seconds",
            "kind": "number",
            "section": "Style",
            "default": 210.0,
        },
        {
            "key": "music_vae_encoder_path",
            "label": "Music VAE Encoder",
            "kind": "path",
            "section": "Training Safety",
            "default": "",
            "help": "Trusted TorchScript encoder for 24 kHz mono audio. Return [1, frames, mel_dim] latents.",
        },
        {
            "key": "allow_experimental_logmel_targets",
            "label": "Allow Experimental Log-Mel Targets",
            "kind": "boolean",
            "section": "Training Safety",
            "default": False,
            "help": "Only enable experimental log-mel targets when no compatible encoder is attached.",
        },
    ]


def diffrhythm2_sampler_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "cfg_strength",
            "label": "CFG Strength",
            "kind": "number",
            "section": "Sampler",
            "default": 2.0,
        },
        {
            "key": "sample_steps",
            "label": "Sample Steps",
            "kind": "number",
            "section": "Sampler",
            "default": 16,
        },
        {
            "key": "fake_stereo",
            "label": "Fake Stereo",
            "kind": "boolean",
            "section": "Sampler",
            "default": True,
        },
    ]


def heartlib_tags_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "tags_column",
            "label": "Tags Column",
            "kind": "string",
            "section": "Tags",
            "default": "tags",
        },
        {
            "key": "lyrics_column",
            "label": "Lyrics Column",
            "kind": "string",
            "section": "Tags",
            "default": "lyrics",
        },
        {
            "key": "version",
            "label": "Version",
            "kind": "select",
            "section": "Tags",
            "default": "3B",
            "options": ["3B", "7B"],
        },
    ]


def heartlib_sampling_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "max_audio_length_ms",
            "label": "Max Audio Length",
            "kind": "number",
            "section": "Sampling",
            "default": 120000,
        },
        {
            "key": "temperature",
            "label": "Temperature",
            "kind": "number",
            "section": "Sampling",
            "default": 1.0,
        },
        {
            "key": "topk",
            "label": "Top K",
            "kind": "number",
            "section": "Sampling",
            "default": 50,
        },
        {
            "key": "cfg_scale",
            "label": "CFG Scale",
            "kind": "number",
            "section": "Sampling",
            "default": 1.5,
        },
    ]


def shao_tags_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "tags_column",
            "label": "Tags Column",
            "kind": "string",
            "section": "Tags",
            "default": "tags",
        },
        {
            "key": "caption_column",
            "label": "Caption Column",
            "kind": "string",
            "section": "Tags",
            "default": "caption",
        },
    ]


def shao_sampling_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "temperature",
            "label": "Temperature",
            "kind": "number",
            "section": "Sampling",
            "default": 1.0,
        },
        {
            "key": "topk",
            "label": "Top K",
            "kind": "number",
            "section": "Sampling",
            "default": 50,
        },
        {
            "key": "max_audio_seconds",
            "label": "Max Audio Seconds",
            "kind": "number",
            "section": "Sampling",
            "default": 18.0,
        },
    ]


def stable_audio3_prompt_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "prompt_column",
            "label": "Prompt Column",
            "kind": "string",
            "section": "Prompt",
            "default": "caption",
        },
        {
            "key": "fallback_prompt_column",
            "label": "Fallback Prompt",
            "kind": "string",
            "section": "Prompt",
            "default": "title",
        },
        {
            "key": "normalize_case",
            "label": "Lowercase",
            "kind": "boolean",
            "section": "Prompt",
            "default": False,
        },
    ]


def stable_audio3_lora_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "adapter_type",
            "label": "Adapter Type",
            "kind": "select",
            "section": "LoRA",
            "default": "dora-rows",
            "options": [
                "lora",
                "dora",
                "dora-rows",
                "dora-cols",
                "bora",
                "lora-xs",
                "dora-rows-xs",
                "dora-cols-xs",
                "bora-xs",
            ],
        },
        {
            "key": "base_precision",
            "label": "Base Precision",
            "kind": "select",
            "section": "Memory",
            "default": "bf16",
            "options": ["bf16", "bfloat16", "fp16", "float16"],
        },
        {
            "key": "steps",
            "label": "Steps",
            "kind": "number",
            "section": "Loop",
            "default": 1000,
        },
        {
            "key": "demo_every",
            "label": "Demo Every",
            "kind": "number",
            "section": "Loop",
            "default": 500,
        },
        {
            "key": "seed",
            "label": "Seed",
            "kind": "number",
            "section": "Loop",
            "default": 42,
        },
        {
            "key": "exclude_modules",
            "label": "Exclude Modules",
            "kind": "string",
            "section": "Targeting",
            "default": "seconds_total",
        },
        {
            "key": "svd_bases_path",
            "label": "SVD Bases",
            "kind": "path",
            "section": "Targeting",
            "default": "",
        },
    ]


def stable_audio3_dataset_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "materialize_mode",
            "label": "Materialize",
            "kind": "select",
            "section": "Dataset",
            "default": "symlink",
            "options": ["symlink", "copy"],
        },
        {
            "key": "logger",
            "label": "Logger",
            "kind": "select",
            "section": "Training",
            "default": "csv",
            "options": ["csv", "wandb", "comet", "none"],
        },
    ]
