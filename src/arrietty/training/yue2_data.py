"""Validated manifest preparation for YuE2 LoRA objectives."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.training.yue2_integrity import (
    content_sha256,
    normalize_manifest_split,
    reject_duplicate_audio,
)

EOD = 151643
ABC_START, ABC_END = 151847, 151848
MUSIC_START, MUSIC_END = 151851, 151852
CODEC_OFFSET, CODEC_SIZE = 151853, 32768
INSTRUCTIONS = {
    "off": "Generate music with codec tokens from the given conditions.",
    "melody": "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.",
    "full": "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.",
}
SEMANTIC_ENCODERS = ("none", "mothersuperior-v4", "mothersuperior-v9")


def _section(config: Any) -> Any:
    try:
        return config.yue2
    except AttributeError as exc:
        raise ConfigError("YuE2 configuration section is missing") from exc


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _column(section: Any, name: str, default: str) -> str:
    return str(getattr(section, name, default))


def semantic_encoder_name(section: Any) -> str:
    name = str(getattr(section, "semantic_encoder", "none") or "none")
    if name not in SEMANTIC_ENCODERS:
        raise ConfigError(f"yue2.semantic_encoder must be one of {', '.join(SEMANTIC_ENCODERS)}")
    return name


def load_records(config: Any) -> list[dict[str, Any]]:
    """Read and validate YuE2 CSV rows, resolving file paths by the manifest."""
    manifest = getattr(getattr(config, "dataset", None), "manifest_csv", None)
    if manifest is None:
        raise ConfigError("YuE2 requires dataset.manifest_csv")
    manifest = Path(manifest).expanduser().resolve()
    if not manifest.is_file():
        raise ConfigError(f"YuE2 manifest is missing: {manifest}")
    section = _section(config)
    objective = str(getattr(section, "objective", "acoustic"))
    cot = str(getattr(section, "cot", "off"))
    encoder = semantic_encoder_name(section)
    if objective not in {"acoustic", "semantic", "joint", "paired"}:
        raise ConfigError("yue2.objective must be acoustic, semantic, joint, or paired")
    if cot not in INSTRUCTIONS:
        raise ConfigError("yue2.cot must be off, melody, or full")

    names = {
        key: _column(section, f"{key}_column", default) for key, default in {
            "caption": "caption", "lyrics": "lyrics", "audio": "audio_path",
            "semantic_tokens": "semantic_tokens_path", "latents": "latents_path",
            "abc": "abc", "split": "split",
        }.items()
    }
    # ``group_column`` is the public config name; ``source_group_column`` remains
    # a supported compatibility alias.
    names["source_group"] = str(
        getattr(section, "group_column", None)
        or getattr(section, "source_group_column", "source_track")
        or "source_track"
    )
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError("YuE2 manifest is empty")
    records: list[dict[str, Any]] = []
    for number, row in enumerate(rows, 2):
        caption = str(row.get(names["caption"]) or "").strip()
        lyrics = str(row.get(names["lyrics"]) or "").strip()
        abc = str(row.get(names["abc"]) or "").strip()
        if not caption:
            raise ConfigError(f"YuE2 manifest row {number} has no caption")
        if cot != "off" and not abc:
            raise ConfigError(f"YuE2 manifest row {number} requires ABC for cot={cot}")
        source_group = str(row.get(names["source_group"]) or "").strip()
        split = normalize_manifest_split(row.get(names["split"]), row_number=number)
        record: dict[str, Any] = {
            "caption": caption, "lyrics": lyrics, "abc": abc,
            "source_group": source_group or f"row:{number}",
            "source_group_explicit": bool(source_group), "split": split,
            "row_number": number, "manifest": manifest,
        }
        for key in ("audio", "semantic_tokens", "latents"):
            raw = str(row.get(names[key]) or "").strip()
            record[f"{key}_path"] = _resolve(manifest.parent, raw) if raw else None
            path = record[f"{key}_path"]
            if path is not None and not path.is_file():
                raise ConfigError(f"YuE2 manifest row {number} has missing {key}: {path}")
        record["audio_sha256"] = (
            content_sha256(record["audio_path"]) if record["audio_path"] is not None else None
        )
        # The community encoder approximates tokens only for rows that have audio and no
        # exact tokens; supplied token files always win.
        record["needs_encoder"] = (encoder != "none" and record["semantic_tokens_path"] is None
                                   and record["audio_path"] is not None)
        # Native YuE2 acoustic synthesis also requires semantic codec tokens;
        # the released model has no text-only NAR objective.
        if objective in {"acoustic", "semantic", "joint", "paired"} and record["semantic_tokens_path"] is None and not record["needs_encoder"]:
            hint = "; set yue2.semantic_encoder and provide audio to approximate them" if encoder == "none" else " or audio for the semantic encoder"
            raise ConfigError(f"YuE2 manifest row {number} requires precomputed semantic tokens{hint}")
        if objective in {"acoustic", "joint", "paired"} and record["latents_path"] is None and record["audio_path"] is None:
            raise ConfigError(f"YuE2 manifest row {number} requires latents or audio")
        records.append(record)
    reject_duplicate_audio(records)
    return records


def _semantic(path: Path | None) -> list[int] | None:
    if path is None:
        return None
    import numpy as np

    if path.suffix.lower() == ".npy":
        raw = np.load(path, allow_pickle=False)
    else:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"Invalid semantic token JSON: {path}") from exc
    values = np.asarray(raw)
    if (values.ndim != 1 or values.size < 1
            or not np.issubdtype(values.dtype, np.number)
            or np.issubdtype(values.dtype, np.complexfloating)):
        raise ConfigError(f"Semantic tokens must be a nonempty 1-D numeric array: {path}")
    numeric = values.astype(np.float64)
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ConfigError(f"Semantic tokens must be finite integers: {path}")
    if (numeric < 0).any() or (numeric >= CODEC_SIZE).any():
        raise ConfigError(f"Semantic tokens must be in [0, {CODEC_SIZE - 1}]: {path}")
    return numeric.astype(np.int64).tolist()


def _latents(path: Path):
    import numpy as np
    import torch

    values = np.load(path, allow_pickle=False)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 64:
        raise ConfigError(f"YuE2 latents must have shape [T,64]: {path}")
    if (not np.issubdtype(values.dtype, np.number)
            or np.issubdtype(values.dtype, np.complexfloating)
            or not np.isfinite(values).all()):
        raise ConfigError(f"YuE2 latents must contain finite numbers: {path}")
    return torch.as_tensor(values, dtype=torch.float32).clone()


def _encode_audio(path: Path, vae: Any):
    import soundfile as sf
    import torch
    import torchaudio

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] > 2:
        raise ConfigError(f"YuE2 audio must be mono or stereo: {path}")
    waveform = torch.from_numpy(audio.T.copy())
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    target_rate = int(getattr(getattr(vae, "config", None), "sample_rate", 48_000))
    if sample_rate != target_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
    try:
        with torch.inference_mode():
            latent = vae.encode(waveform.unsqueeze(0), sample=False)
    except (RuntimeError, ValueError) as exc:
        raise ConfigError(f"Could not encode YuE2 audio {path}: {exc}") from exc
    latent = latent.detach().to(device="cpu", dtype=torch.float32).squeeze(0).transpose(0, 1).contiguous().clone()
    if latent.ndim != 2 or latent.shape[1] != 64 or latent.shape[0] < 1 or not torch.isfinite(latent).all():
        raise ConfigError(f"YuE2 VAE returned invalid [T,64] latents for {path}")
    return latent


def _raw_audio_min_frames(path: Path, vae: Any) -> int:
    """Conservative lower bound used only to reject certainly oversized audio."""
    import soundfile as sf

    info = sf.info(path)
    target_rate = int(getattr(getattr(vae, "config", None), "sample_rate", 48_000))
    ratio = int(getattr(getattr(vae, "config", None), "downsampling_ratio", 1920))
    if info.frames < 1 or info.samplerate < 1 or ratio < 1:
        raise ConfigError(f"YuE2 audio metadata is invalid: {path}")
    resampled_floor = info.frames * target_rate // info.samplerate
    return max(0, resampled_floor // ratio)


def build_prefix(tokenizer: Any, caption: str, lyrics: str, cot: str, abc: str) -> tuple[list[int], tuple[int, int] | None]:
    """YuE2's request prefix up to MUSIC_START, and the ABC span when a score is supplied."""
    if cot not in INSTRUCTIONS:
        raise ConfigError("yue2.cot must be off, melody, or full")
    text = f"{INSTRUCTIONS[cot]}\n[Tags]\n{caption}\n[Lyrics]\n{lyrics}\n"
    base = [EOD] + list(tokenizer.encode(text))
    abc_ids = list(tokenizer.encode(abc)) if cot != "off" else []
    if any(type(value) is not int or not 0 <= value < EOD for value in base[1:] + abc_ids):
        raise ConfigError("YuE2 tokenizer returned IDs outside the ordinary text vocabulary")
    if cot == "off":
        return base + [ABC_START, ABC_END, MUSIC_START], None
    abc_start = len(base) + 1
    return base + [ABC_START] + abc_ids + [ABC_END, MUSIC_START], (abc_start, abc_start + len(abc_ids))


def text_prefix(tokenizer: Any, caption: str, lyrics: str, cot: str, abc: str) -> list[int]:
    return build_prefix(tokenizer, caption, lyrics, cot, abc)[0]


def prepare_example(record: dict[str, Any], config: Any, tokenizer: Any, vae: Any = None) -> dict[str, Any]:
    """Prepare one example without cropping or inventing unavailable semantics.

    Encoder-produced tokens (``record["semantic_tokens"]``) are the one exception to exact
    frame matching: they and the VAE latents are trimmed to their common 25 Hz length, and
    the trimmed count is recorded.
    """
    section = _section(config)
    objective = str(getattr(section, "objective", "acoustic"))
    cot = str(getattr(section, "cot", "off"))
    prefix, abc_span = build_prefix(tokenizer, record["caption"], record["lyrics"], cot, record["abc"])

    encoded = record.get("semantic_tokens")
    source = "encoder" if encoded is not None else ("file" if record.get("semantic_tokens_path") is not None else None)
    semantic = list(encoded) if encoded is not None else _semantic(record.get("semantic_tokens_path"))
    latent_path = record.get("latents_path")
    latents = _latents(latent_path) if latent_path is not None else None
    max_length = int(getattr(section, "max_length", 2048))
    if max_length < 1:
        raise ConfigError("yue2.max_length must be positive")
    ar_length = len(prefix) + (len(semantic) + 1 if semantic is not None else 0)
    if latents is not None:
        latent_frames = int(latents.shape[0])
    elif objective in {"acoustic", "joint", "paired"} and vae is not None:
        latent_frames = _raw_audio_min_frames(record["audio_path"], vae)
    else:
        latent_frames = 0
    if source == "encoder" and latent_frames:
        from arrietty.training.yue2_encoder import MAX_TRIM_FRAMES
        latent_frames = max(0, latent_frames - MAX_TRIM_FRAMES)
        ar_length = len(prefix) + min(len(semantic), latent_frames) + 1
    nar_frames = min(
        latent_frames,
        int(getattr(section, "acoustic_window_frames", 0))
        or (1500 if objective == "joint" else 512),
    )
    nar_length = len(prefix) + (nar_frames if semantic is not None else 0) + nar_frames + 3
    context_length = max(
        ar_length if objective in {"semantic", "joint", "paired"} else 0,
        nar_length if objective in {"acoustic", "joint", "paired"} else 0,
    )
    if context_length > max_length:
        raise ConfigError(f"YuE2 row needs at least {context_length} tokens but yue2.max_length is {max_length}; aligned cropping is required")
    if latents is None and objective in {"acoustic", "joint", "paired"}:
        if vae is None:
            raise ConfigError("Raw YuE2 audio requires a loaded frozen VAE")
        latents = _encode_audio(record["audio_path"], vae)
    trimmed = 0
    if objective in {"joint", "acoustic", "paired"} and semantic is not None and latents is not None and len(semantic) != latents.shape[0]:
        if source != "encoder":
            raise ConfigError(f"YuE2 semantic/latent frame mismatch: {len(semantic)} != {latents.shape[0]}")
        from arrietty.training.yue2_encoder import reconcile_frames
        semantic, latents, trimmed = reconcile_frames(semantic, latents)

    result: dict[str, Any] = {
        "prefix_ids": prefix, "semantic_tokens": semantic, "latents": latents,
        "input_ids": None, "labels": None, "semantic_source": source,
        "frames_trimmed": trimmed, "source_group": record.get("source_group"),
        "source_group_explicit": record.get("source_group_explicit", False),
        "split": record.get("split"), "row_number": record.get("row_number"),
        "audio_path": record.get("audio_path"), "audio_sha256": record.get("audio_sha256"),
        "semantic_tokens_path": record.get("semantic_tokens_path"),
        "latents_path": record.get("latents_path"), "caption": record.get("caption"),
        "lyrics": record.get("lyrics"), "abc": record.get("abc"),
    }
    if abc_span is not None:
        # Classifier-free score dropout must use the exact direct-mode prompt,
        # including its instruction, not a melody/full instruction with only
        # the ABC payload removed.
        off_prefix, _ = build_prefix(tokenizer, record["caption"], record["lyrics"], "off", "")
        result["score_dropout_prefix_ids"] = off_prefix
    ar_length = len(prefix) + (len(semantic) + 1 if semantic is not None else 0)
    latent_frames = int(latents.shape[0]) if latents is not None else 0
    nar_frames = min(
        latent_frames,
        int(getattr(section, "acoustic_window_frames", 0))
        or (1500 if objective == "joint" else 512),
    )
    nar_length = len(prefix) + (nar_frames if semantic is not None else 0) + nar_frames + 3
    context_length = max(
        ar_length if objective in {"semantic", "joint", "paired"} else 0,
        nar_length if objective in {"acoustic", "joint", "paired"} else 0,
    )
    if context_length > max_length:
        raise ConfigError(f"YuE2 row needs {context_length} tokens but yue2.max_length is {max_length}; aligned cropping is required")
    result["abc_span"] = (int(abc_span[0]), int(abc_span[1])) if abc_span is not None else None
    result.update(
        build_supervised_sequences(
            prefix,
            semantic,
            objective=objective,
            train_on_score=bool(getattr(section, "train_on_score", False)),
            abc_span=abc_span,
            score_dropout_prefix_ids=result.get("score_dropout_prefix_ids"),
        )
    )
    return result


def build_supervised_sequences(
    prefix: list[int],
    semantic: list[int] | None,
    *,
    objective: str,
    train_on_score: bool = False,
    abc_span: tuple[int, int] | list[int] | None = None,
    score_dropout_prefix_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Build supervised AR input/label sequences (and score-dropout variants) from tokens."""
    derived: dict[str, Any] = {"input_ids": None, "labels": None}
    if objective not in {"semantic", "joint", "paired"}:
        return derived
    if semantic is None:
        raise ConfigError("YuE2 semantic/joint/paired objective requires semantic tokens")
    input_ids = list(prefix) + [int(value) + CODEC_OFFSET for value in semantic] + [MUSIC_END]
    labels = [-100] * len(input_ids)
    labels[len(prefix):] = input_ids[len(prefix):]
    if train_on_score and abc_span is not None:
        start_idx, end_idx = int(abc_span[0]), int(abc_span[1])
        labels[start_idx:end_idx + 1] = input_ids[start_idx:end_idx + 1]
    derived["input_ids"] = input_ids
    derived["labels"] = labels
    if abc_span is not None and score_dropout_prefix_ids is not None:
        dropout_prefix = list(score_dropout_prefix_ids)
        dropout_input = dropout_prefix + [int(value) + CODEC_OFFSET for value in semantic] + [MUSIC_END]
        dropout_labels = [-100] * len(dropout_prefix) + dropout_input[len(dropout_prefix):]
        derived["score_dropout_input_ids"] = dropout_input
        derived["score_dropout_labels"] = dropout_labels
    return derived
