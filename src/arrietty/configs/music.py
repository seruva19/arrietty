from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_list, _coerce_path


@dataclass(slots=True)
class SongBloomConfig:
    pos_model_path: Path | None = None
    prompt_seconds: float = 10.0
    sketch_method: str = "latent_hash"
    sketch_seed: int = 17
    ar_loss_weight: float = 1.0
    nar_loss_weight: float = 1.0
    random_crop: bool = True
    lyric_processor: str = "checkpoint_default"
    caption_fallback: bool = True
    metadata_fallback: bool = True
    cfg_dropout: float = 0.0
    h_dropout: float = 0.0
    timestep_sampler: str = "uniform"
    lyrics_dropout: float = 0.0
    prompt_wav_dropout: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path = Path(".")) -> "SongBloomConfig":
        data = payload or {}
        return cls(
            pos_model_path=_coerce_path(data.get("pos_model_path"), base_dir=base_dir),
            prompt_seconds=float(data.get("prompt_seconds", 10.0)),
            sketch_method=str(data.get("sketch_method", "latent_hash")),
            sketch_seed=int(data.get("sketch_seed", 17)),
            ar_loss_weight=float(data.get("ar_loss_weight", 1.0)),
            nar_loss_weight=float(data.get("nar_loss_weight", 1.0)),
            random_crop=bool(data.get("random_crop", True)),
            lyric_processor=str(data.get("lyric_processor", "checkpoint_default") or "checkpoint_default"),
            caption_fallback=bool(data.get("caption_fallback", True)),
            metadata_fallback=bool(data.get("metadata_fallback", True)),
            cfg_dropout=float(data.get("cfg_dropout", 0.0)),
            h_dropout=float(data.get("h_dropout", 0.0)),
            timestep_sampler=str(data.get("timestep_sampler", "uniform") or "uniform"),
            lyrics_dropout=float(data.get("lyrics_dropout", 0.0)),
            prompt_wav_dropout=float(data.get("prompt_wav_dropout", 0.0)),
        )


@dataclass(slots=True)
class MuseConfig:
    train_jsonl: Path | None = None
    validation_jsonl: Path | None = None
    mucodec_repo: Path | None = None
    decoder_python: Path | None = None
    max_length: int = 15000
    dataset_num_proc: int = 1
    num_processes: int = 1
    deepspeed: str = "none"
    max_new_tokens: int = 3000
    temperature: float = 0.9
    repetition_penalty: float = 1.3
    decoder_steps: int = 20

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MuseConfig":
        data = payload or {}
        return cls(
            train_jsonl=_coerce_path(data.get("train_jsonl"), base_dir=base_dir),
            validation_jsonl=_coerce_path(data.get("validation_jsonl"), base_dir=base_dir),
            mucodec_repo=_coerce_path(data.get("mucodec_repo"), base_dir=base_dir),
            decoder_python=_coerce_path(data.get("decoder_python"), base_dir=base_dir),
            max_length=int(data.get("max_length", 15000)),
            dataset_num_proc=int(data.get("dataset_num_proc", 1)),
            num_processes=int(data.get("num_processes", 1)),
            deepspeed=str(data.get("deepspeed", "none") or "none"),
            max_new_tokens=int(data.get("max_new_tokens", 3000)),
            temperature=float(data.get("temperature", 0.9)),
            repetition_penalty=float(data.get("repetition_penalty", 1.3)),
            decoder_steps=int(data.get("decoder_steps", 20)),
        )


@dataclass(slots=True)
class YueConfig:
    tokenizer_model: Path | None = None
    mmap_dir: Path | None = None
    data_cache_dir: Path | None = None
    model_cache_dir: Path | None = None
    preprocess_mode: str = "cot"
    audio_prompt_modes: list[str] = field(default_factory=lambda: ["dual", "inst", "vocal", "mixture"])
    audio_prompt_path: Path | None = None
    prompt_start_time: float = 0.0
    prompt_end_time: float = 30.0
    data_split: str = "900,50,50"
    sequence_length: int = 8192
    train_iters: int = 150
    reset_position_ids: bool = False
    reset_attention_mask: bool = False
    eod_mask_loss: bool = False
    enable_shuffle: bool = False
    workers: int = 4
    partitions: int = 1
    split_sentences: bool = False
    keep_newlines: bool = False
    append_eod: bool = True
    instruction: str = "Generate music from the given lyrics segment by segment."
    instruction_dropout_rate: float = 0.0
    order: str = "textfirst"
    use_token_level_interleave: bool = True
    keep_sequential_samples: bool = True
    audio_prompt_len: int = 30
    min_icl_song_duration_sec: float = 40.0
    id_columns: list[str] = field(default_factory=lambda: ["id"])
    codec_columns: list[str] = field(default_factory=lambda: ["yue_codec_path", "codec_path"])
    vocals_codec_columns: list[str] = field(default_factory=lambda: ["yue_vocals_codec_path", "vocals_codec_path"])
    instrumental_codec_columns: list[str] = field(default_factory=lambda: ["yue_instrumental_codec_path", "instrumental_codec_path"])
    duration_columns: list[str] = field(default_factory=lambda: ["yue_audio_length_sec", "audio_length_in_sec", "duration_sec"])
    msa_json_columns: list[str] = field(default_factory=lambda: ["yue_msa_json"])
    msa_path_columns: list[str] = field(default_factory=lambda: ["yue_msa_path"])
    segmented_lyrics_json_columns: list[str] = field(default_factory=lambda: ["yue_segmented_lyrics_json"])
    segmented_lyrics_path_columns: list[str] = field(default_factory=lambda: ["yue_segmented_lyrics_path"])
    genres_columns: list[str] = field(default_factory=lambda: ["genres"])
    tags_columns: list[str] = field(default_factory=lambda: ["tags"])
    language_columns: list[str] = field(default_factory=lambda: ["language"])
    artist_columns: list[str] = field(default_factory=lambda: ["artist"])
    title_columns: list[str] = field(default_factory=lambda: ["title"])
    caption_columns: list[str] = field(default_factory=lambda: ["caption"])
    use_wandb: bool = False
    wandb_project: str = "YuE-finetune"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "YueConfig":
        data = payload or {}
        return cls(
            tokenizer_model=_coerce_path(data.get("tokenizer_model"), base_dir=base_dir),
            mmap_dir=_coerce_path(data.get("mmap_dir"), base_dir=base_dir),
            data_cache_dir=_coerce_path(data.get("data_cache_dir"), base_dir=base_dir),
            model_cache_dir=_coerce_path(data.get("model_cache_dir"), base_dir=base_dir),
            preprocess_mode=str(data.get("preprocess_mode", "cot") or "cot"),
            audio_prompt_modes=_coerce_list(data.get("audio_prompt_modes")) or ["dual", "inst", "vocal", "mixture"],
            audio_prompt_path=_coerce_path(data.get("audio_prompt_path"), base_dir=base_dir),
            prompt_start_time=float(data.get("prompt_start_time", 0.0)),
            prompt_end_time=float(data.get("prompt_end_time", 30.0)),
            data_split=str(data.get("data_split", "900,50,50") or "900,50,50"),
            sequence_length=int(data.get("sequence_length", 8192)),
            train_iters=int(data.get("train_iters", 150)),
            reset_position_ids=bool(data.get("reset_position_ids", False)),
            reset_attention_mask=bool(data.get("reset_attention_mask", False)),
            eod_mask_loss=bool(data.get("eod_mask_loss", False)),
            enable_shuffle=bool(data.get("enable_shuffle", False)),
            workers=int(data.get("workers", 4)),
            partitions=int(data.get("partitions", 1)),
            split_sentences=bool(data.get("split_sentences", False)),
            keep_newlines=bool(data.get("keep_newlines", False)),
            append_eod=bool(data.get("append_eod", True)),
            instruction=str(
                data.get("instruction", "Generate music from the given lyrics segment by segment.")
                or "Generate music from the given lyrics segment by segment."
            ),
            instruction_dropout_rate=float(data.get("instruction_dropout_rate", 0.0)),
            order=str(data.get("order", "textfirst") or "textfirst"),
            use_token_level_interleave=bool(data.get("use_token_level_interleave", True)),
            keep_sequential_samples=bool(data.get("keep_sequential_samples", True)),
            audio_prompt_len=int(data.get("audio_prompt_len", 30)),
            min_icl_song_duration_sec=float(data.get("min_icl_song_duration_sec", 40.0)),
            id_columns=_coerce_list(data.get("id_columns")) or ["id"],
            codec_columns=_coerce_list(data.get("codec_columns")) or ["yue_codec_path", "codec_path"],
            vocals_codec_columns=_coerce_list(data.get("vocals_codec_columns")) or ["yue_vocals_codec_path", "vocals_codec_path"],
            instrumental_codec_columns=_coerce_list(data.get("instrumental_codec_columns")) or ["yue_instrumental_codec_path", "instrumental_codec_path"],
            duration_columns=_coerce_list(data.get("duration_columns")) or ["yue_audio_length_sec", "audio_length_in_sec", "duration_sec"],
            msa_json_columns=_coerce_list(data.get("msa_json_columns")) or ["yue_msa_json"],
            msa_path_columns=_coerce_list(data.get("msa_path_columns")) or ["yue_msa_path"],
            segmented_lyrics_json_columns=_coerce_list(data.get("segmented_lyrics_json_columns")) or ["yue_segmented_lyrics_json"],
            segmented_lyrics_path_columns=_coerce_list(data.get("segmented_lyrics_path_columns")) or ["yue_segmented_lyrics_path"],
            genres_columns=_coerce_list(data.get("genres_columns")) or ["genres"],
            tags_columns=_coerce_list(data.get("tags_columns")) or ["tags"],
            language_columns=_coerce_list(data.get("language_columns")) or ["language"],
            artist_columns=_coerce_list(data.get("artist_columns")) or ["artist"],
            title_columns=_coerce_list(data.get("title_columns")) or ["title"],
            caption_columns=_coerce_list(data.get("caption_columns")) or ["caption"],
            use_wandb=bool(data.get("use_wandb", False)),
            wandb_project=str(data.get("wandb_project", "YuE-finetune") or "YuE-finetune"),
        )


def validate_yue_reference(config: YueConfig) -> None:
    if config.audio_prompt_path is None or not config.audio_prompt_path.is_file():
        raise ConfigError("YuE ICL generation or preview requires an existing yue.audio_prompt_path file")
    start, end = config.prompt_start_time, config.prompt_end_time
    if not (math.isfinite(start) and math.isfinite(end * 50) and 0 <= start < end and int(start * 50) < int(end * 50)):
        raise ConfigError("YuE reference window must be finite, non-negative, and contain at least one codec frame")


@dataclass(slots=True)
class FunMusicConfig:
    config_path: Path | None = None
    checkpoint_path: Path | None = None
    parquet_column: str = "funmusic_parquet"
    split_column: str = "split"
    validation_split: str = "validation"
    train_engine: str = "torch_ddp"
    num_processes: int = 1
    prefetch: int = 100

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "FunMusicConfig":
        data = payload or {}
        return cls(
            config_path=_coerce_path(data.get("config_path"), base_dir=base_dir),
            checkpoint_path=_coerce_path(data.get("checkpoint_path"), base_dir=base_dir),
            parquet_column=str(data.get("parquet_column", "funmusic_parquet") or "funmusic_parquet"),
            split_column=str(data.get("split_column", "split") or "split"),
            validation_split=str(data.get("validation_split", "validation") or "validation"),
            train_engine=str(data.get("train_engine", "torch_ddp") or "torch_ddp"),
            num_processes=int(data.get("num_processes", 1)),
            prefetch=int(data.get("prefetch", 100)),
        )
