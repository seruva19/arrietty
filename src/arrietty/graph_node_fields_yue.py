from __future__ import annotations


def yue_manifest_schema_fields() -> list[dict[str, object]]:
    return [
        {"key": "id_columns", "label": "ID Columns", "kind": "string", "section": "Keys", "default": "id"},
        {"key": "codec_columns", "label": "Codec Columns", "kind": "string", "section": "Codec", "default": "yue_codec_path, codec_path"},
        {"key": "vocals_codec_columns", "label": "Vocals Codec Columns", "kind": "string", "section": "Codec", "default": "yue_vocals_codec_path, vocals_codec_path"},
        {"key": "instrumental_codec_columns", "label": "Instrumental Codec Columns", "kind": "string", "section": "Codec", "default": "yue_instrumental_codec_path, instrumental_codec_path"},
        {"key": "duration_columns", "label": "Duration Columns", "kind": "string", "section": "Codec", "default": "yue_audio_length_sec, audio_length_in_sec, duration_sec"},
        {"key": "msa_json_columns", "label": "MSA JSON Columns", "kind": "string", "section": "MSA", "default": "yue_msa_json"},
        {"key": "msa_path_columns", "label": "MSA Path Columns", "kind": "string", "section": "MSA", "default": "yue_msa_path"},
        {"key": "segmented_lyrics_json_columns", "label": "Segmented Lyrics JSON Columns", "kind": "string", "section": "Lyrics", "default": "yue_segmented_lyrics_json"},
        {"key": "segmented_lyrics_path_columns", "label": "Segmented Lyrics Path Columns", "kind": "string", "section": "Lyrics", "default": "yue_segmented_lyrics_path"},
        {"key": "genres_columns", "label": "Genres Columns", "kind": "string", "section": "Metadata", "default": "genres"},
        {"key": "tags_columns", "label": "Tags Columns", "kind": "string", "section": "Metadata", "default": "tags"},
        {"key": "language_columns", "label": "Language Columns", "kind": "string", "section": "Metadata", "default": "language"},
        {"key": "artist_columns", "label": "Artist Columns", "kind": "string", "section": "Metadata", "default": "artist"},
        {"key": "title_columns", "label": "Title Columns", "kind": "string", "section": "Metadata", "default": "title"},
        {"key": "caption_columns", "label": "Caption Columns", "kind": "string", "section": "Metadata", "default": "caption"},
    ]


def yue_mmap_prep_fields(*, tokenizer_model_default: str, mmap_dir_default: str) -> list[dict[str, object]]:
    return [
        {"key": "tokenizer_model", "label": "Tokenizer Model", "kind": "path", "section": "Prep", "default": tokenizer_model_default},
        {"key": "mmap_dir", "label": "MMAP Dir", "kind": "path", "section": "Prep", "default": mmap_dir_default},
        {"key": "preprocess_mode", "label": "Prep Mode", "kind": "select", "section": "Prep", "default": "cot", "options": ["cot", "icl_cot"]},
        {"key": "audio_prompt_modes", "label": "Audio Prompt Modes", "kind": "string", "section": "Prep", "default": "dual, inst, vocal, mixture"},
        {"key": "audio_prompt_path", "label": "Reference Audio", "kind": "path", "section": "Inference", "default": ""},
        {"key": "prompt_start_time", "label": "Reference Start (seconds)", "kind": "number", "section": "Inference", "default": 0.0},
        {"key": "prompt_end_time", "label": "Reference End (seconds)", "kind": "number", "section": "Inference", "default": 30.0},
        {"key": "workers", "label": "Workers", "kind": "number", "section": "Prep", "default": 4},
        {"key": "partitions", "label": "Partitions", "kind": "number", "section": "Prep", "default": 1},
        {"key": "split_sentences", "label": "Split Sentences", "kind": "boolean", "section": "Prep", "default": False},
        {"key": "keep_newlines", "label": "Keep Newlines", "kind": "boolean", "section": "Prep", "default": False},
        {"key": "append_eod", "label": "Append EOD", "kind": "boolean", "section": "Prep", "default": True},
        {"key": "instruction", "label": "Instruction", "kind": "string", "section": "Prep", "default": "Generate music from the given lyrics segment by segment."},
        {"key": "instruction_dropout_rate", "label": "Instruction Dropout", "kind": "number", "section": "Prep", "default": 0.0},
        {"key": "order", "label": "Order", "kind": "select", "section": "Prep", "default": "textfirst", "options": ["textfirst", "audiofirst"]},
        {"key": "use_token_level_interleave", "label": "Token-Level Interleave", "kind": "boolean", "section": "Prep", "default": True},
        {"key": "keep_sequential_samples", "label": "Keep Sequential Samples", "kind": "boolean", "section": "Prep", "default": True},
        {"key": "audio_prompt_len", "label": "Audio Prompt Length", "kind": "number", "section": "Prep", "default": 30},
        {"key": "min_icl_song_duration_sec", "label": "Min ICL Song Seconds", "kind": "number", "section": "Prep", "default": 40.0},
    ]


def yue_data_settings_fields(*, data_cache_dir_default: str) -> list[dict[str, object]]:
    return [
        {"key": "data_cache_dir", "label": "Data Cache Dir", "kind": "path", "section": "Training", "default": data_cache_dir_default},
        {"key": "data_split", "label": "Train/Val/Test Split", "kind": "string", "section": "Training", "default": "900,50,50"},
        {"key": "sequence_length", "label": "Sequence Length", "kind": "number", "section": "Training", "default": 8192},
        {"key": "train_iters", "label": "Train Iters", "kind": "number", "section": "Training", "default": 150},
        {"key": "reset_position_ids", "label": "Reset Position IDs", "kind": "boolean", "section": "Training", "default": False},
        {"key": "reset_attention_mask", "label": "Reset Attention Mask", "kind": "boolean", "section": "Training", "default": False},
        {"key": "eod_mask_loss", "label": "EOD Mask Loss", "kind": "boolean", "section": "Training", "default": False},
        {"key": "enable_shuffle", "label": "Enable Shuffle", "kind": "boolean", "section": "Training", "default": False},
    ]


def yue_tracking_fields(*, model_cache_dir_default: str) -> list[dict[str, object]]:
    return [
        {"key": "model_cache_dir", "label": "Model Cache Dir", "kind": "path", "section": "Tracking", "default": model_cache_dir_default},
        {"key": "use_wandb", "label": "Use WandB", "kind": "boolean", "section": "Tracking", "default": False},
        {"key": "wandb_project", "label": "WandB Project", "kind": "string", "section": "Tracking", "default": "YuE-finetune"},
    ]


def yue_recipe_fields(
    *,
    tokenizer_model_default: str,
    mmap_dir_default: str,
    data_cache_dir_default: str,
    model_cache_dir_default: str,
) -> list[dict[str, object]]:
    return [
        {"key": "tokenizer_model", "label": "Tokenizer Model", "kind": "path", "section": "Prep", "default": tokenizer_model_default},
        {"key": "mmap_dir", "label": "MMAP Dir", "kind": "path", "section": "Prep", "default": mmap_dir_default},
        {"key": "data_cache_dir", "label": "Data Cache", "kind": "path", "section": "Prep", "default": data_cache_dir_default},
        {"key": "model_cache_dir", "label": "Model Cache", "kind": "path", "section": "Prep", "default": model_cache_dir_default},
        {"key": "preprocess_mode", "label": "Prep Mode", "kind": "select", "section": "Prep", "default": "cot", "options": ["cot", "icl_cot"]},
        {"key": "audio_prompt_modes", "label": "Audio Prompt Modes", "kind": "string", "section": "Prep", "default": "dual, inst, vocal, mixture"},
        {"key": "audio_prompt_path", "label": "Reference Audio", "kind": "path", "section": "Inference", "default": ""},
        {"key": "prompt_start_time", "label": "Reference Start (seconds)", "kind": "number", "section": "Inference", "default": 0.0},
        {"key": "prompt_end_time", "label": "Reference End (seconds)", "kind": "number", "section": "Inference", "default": 30.0},
        {"key": "workers", "label": "Workers", "kind": "number", "section": "Prep", "default": 4},
        {"key": "partitions", "label": "Partitions", "kind": "number", "section": "Prep", "default": 1},
        {"key": "split_sentences", "label": "Split Sentences", "kind": "boolean", "section": "Prep", "default": False},
        {"key": "keep_newlines", "label": "Keep Newlines", "kind": "boolean", "section": "Prep", "default": False},
        {"key": "append_eod", "label": "Append EOD", "kind": "boolean", "section": "Prep", "default": True},
        {"key": "instruction", "label": "Instruction", "kind": "string", "section": "Prep", "default": "Generate music from the given lyrics segment by segment."},
        {"key": "instruction_dropout_rate", "label": "Instruction Dropout", "kind": "number", "section": "Prep", "default": 0.0},
        {"key": "order", "label": "Order", "kind": "select", "section": "Prep", "default": "textfirst", "options": ["textfirst", "audiofirst"]},
        {"key": "use_token_level_interleave", "label": "Token-Level Interleave", "kind": "boolean", "section": "Prep", "default": True},
        {"key": "keep_sequential_samples", "label": "Keep Sequential Samples", "kind": "boolean", "section": "Prep", "default": True},
        {"key": "audio_prompt_len", "label": "Audio Prompt Length", "kind": "number", "section": "Prep", "default": 30},
        {"key": "min_icl_song_duration_sec", "label": "Min ICL Song Seconds", "kind": "number", "section": "Prep", "default": 40.0},
        {"key": "data_split", "label": "Train/Val/Test Split", "kind": "string", "section": "Training", "default": "900,50,50"},
        {"key": "sequence_length", "label": "Sequence Length", "kind": "number", "section": "Training", "default": 8192},
        {"key": "train_iters", "label": "Train Iters", "kind": "number", "section": "Training", "default": 150},
        {"key": "reset_position_ids", "label": "Reset Position IDs", "kind": "boolean", "section": "Training", "default": False},
        {"key": "reset_attention_mask", "label": "Reset Attention Mask", "kind": "boolean", "section": "Training", "default": False},
        {"key": "eod_mask_loss", "label": "EOD Mask Loss", "kind": "boolean", "section": "Training", "default": False},
        {"key": "enable_shuffle", "label": "Enable Shuffle", "kind": "boolean", "section": "Training", "default": False},
        {"key": "use_wandb", "label": "Use WandB", "kind": "boolean", "section": "Logging", "default": False},
        {"key": "wandb_project", "label": "WandB Project", "kind": "string", "section": "Logging", "default": "YuE-finetune"},
        {"key": "id_columns", "label": "ID Columns", "kind": "string", "section": "Schema", "default": "id"},
        {"key": "codec_columns", "label": "Codec Columns", "kind": "string", "section": "Schema", "default": "yue_codec_path, codec_path"},
        {"key": "vocals_codec_columns", "label": "Vocals Codec Columns", "kind": "string", "section": "Schema", "default": "yue_vocals_codec_path, vocals_codec_path"},
        {"key": "instrumental_codec_columns", "label": "Instrumental Codec Columns", "kind": "string", "section": "Schema", "default": "yue_instrumental_codec_path, instrumental_codec_path"},
        {"key": "duration_columns", "label": "Duration Columns", "kind": "string", "section": "Schema", "default": "yue_audio_length_sec, audio_length_in_sec, duration_sec"},
        {"key": "msa_json_columns", "label": "MSA JSON Columns", "kind": "string", "section": "Schema", "default": "yue_msa_json"},
        {"key": "msa_path_columns", "label": "MSA Path Columns", "kind": "string", "section": "Schema", "default": "yue_msa_path"},
        {"key": "segmented_lyrics_json_columns", "label": "Segmented Lyrics JSON Columns", "kind": "string", "section": "Schema", "default": "yue_segmented_lyrics_json"},
        {"key": "segmented_lyrics_path_columns", "label": "Segmented Lyrics Path Columns", "kind": "string", "section": "Schema", "default": "yue_segmented_lyrics_path"},
        {"key": "genres_columns", "label": "Genres Columns", "kind": "string", "section": "Schema", "default": "genres"},
        {"key": "tags_columns", "label": "Tags Columns", "kind": "string", "section": "Schema", "default": "tags"},
        {"key": "language_columns", "label": "Language Columns", "kind": "string", "section": "Schema", "default": "language"},
        {"key": "artist_columns", "label": "Artist Columns", "kind": "string", "section": "Schema", "default": "artist"},
        {"key": "title_columns", "label": "Title Columns", "kind": "string", "section": "Schema", "default": "title"},
        {"key": "caption_columns", "label": "Caption Columns", "kind": "string", "section": "Schema", "default": "caption"},
    ]
