"""Owned, sequential real-audio preparation before loading the LaDA predictor."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

from arrietty.config_base import ConfigError
from arrietty.configs.lada_band import require_lada_codec
from arrietty.lada_band_codec_component import run_codec_component


def check_cancelled(cancel_requested: Callable[[], bool] | None) -> None:
    if cancel_requested is not None and cancel_requested():
        raise InterruptedError("LaDA-Band run cancelled")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_preflight(path: Path, cancel_requested: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Read all samples in bounded blocks without loading a neural runtime."""
    import numpy as np
    import soundfile as sf

    check_cancelled(cancel_requested)
    before = file_hash(path)
    with sf.SoundFile(path) as audio:
        if audio.frames < 1 or audio.samplerate < 1 or audio.channels not in (1, 2):
            raise ConfigError(f"LaDA-Band audio is empty or invalid: {path}")
        frames, rate, channels = audio.frames, audio.samplerate, audio.channels
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            check_cancelled(cancel_requested)
            if not np.isfinite(block).all():
                raise ConfigError(f"LaDA-Band audio contains non-finite samples: {path}")
    if file_hash(path) != before:
        raise ConfigError(f"LaDA-Band input changed during preflight: {path}")
    # torchaudio's resampler returns ceil(input_length * new_rate / old_rate).
    return {"path": str(path), "sha256": before, "frames": frames, "sample_rate": rate,
            "channels": channels, "samples_48000": math.ceil(frames * 48000 / rate)}


def codec_call(config: Any, operation: str, fields: dict[str, Any], directory: Path,
               cancel_requested: Callable[[], bool] | None = None) -> dict[str, Any]:
    check_cancelled(cancel_requested)
    require_lada_codec(config.lada_band)
    device = config.trainer.device
    # The generic trainer's PyTorch default is "cuda"; the codec child protocol
    # requires a concrete CUDA index, so translate that alias at this boundary.
    if device == "cuda":
        device = "cuda:0"
    return run_codec_component(config.lada_band.codec_component_root, operation,
                               {**fields, "device": device},
                               run_dir=directory.resolve(), predictor_python=Path(sys.executable).absolute(),
                               cancel_requested=cancel_requested)


def preflight_pairs(config, rows, cancel_requested):
    """Check all raw sources together before the first codec child."""
    require_lada_codec(config.lada_band)
    preset = config.lada_band.preprocess_preset
    required_duration = {"s1": 102.4, "s2": 163.84}.get(preset)
    if required_duration is not None and not math.isclose(config.lada_band.duration_seconds, required_duration, abs_tol=1e-6):
        raise ConfigError(f"Raw preprocessing {preset} requires duration_seconds={required_duration}")
    evidence = {}
    for row in rows:
        if row["vocal_tokens_path"] is not None:
            continue
        vocal = audio_preflight(row["vocal_path"], cancel_requested)
        accompaniment = audio_preflight(row["accompaniment_path"], cancel_requested)
        if vocal["samples_48000"] != accompaniment["samples_48000"]:
            raise ConfigError(f"{row['where']}: raw stems differ in resampled sample count")
        evidence[row["where"]] = {"where": row["where"], "vocal": vocal, "accompaniment": accompaniment}
    return evidence


def prepare_training_rows(config: Any, rows: list[dict[str, Any]], *, run_dir: Path,
                          cancel_requested: Callable[[], bool] | None = None,
                          preflight: Callable[[], dict] | None = None) -> list[dict[str, Any]]:
    """Encode raw pairs sequentially, with fresh codec receipts for each miss."""
    raw = [row for row in rows if row["vocal_tokens_path"] is None]
    if not raw:
        return rows
    checked = preflight() if preflight else preflight_pairs(config, raw, cancel_requested)
    evidence = [checked[row["where"]] for row in raw]
    root = run_dir.resolve() / "audio-preparation" / uuid.uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    prepared = []
    receipts = []
    for index, row in enumerate(rows):
        if row["vocal_tokens_path"] is not None:
            prepared.append(row)
            continue
        section = config.lada_band
        receipt = codec_call(config, "encode-pair", {
            "vocal": str(row["vocal_path"]), "accompaniment": str(row["accompaniment_path"]),
            "preprocess_preset": section.preprocess_preset, "preprocess_seed": section.preprocess_seed,
        }, root / f"pair-{index:06d}", cancel_requested)
        result = receipt["result"]
        with Path(result["outputs"]["manifest"]).open(encoding="utf-8-sig", newline="") as handle:
            metadata = next(csv.DictReader(handle))
        from arrietty.training.lada_band_data import _prepared_preset

        preset = _prepared_preset(metadata, row["where"], section.duration_seconds)
        prepared.append({**row, **{key: metadata[key] for key in ("processed_samples", "processed_duration_seconds", "crop_start_samples", "preprocess_seed")},
                         "vocal_tokens_path": Path(result["outputs"]["vocal_output"]),
                         "accompaniment_tokens_path": Path(result["outputs"]["accompaniment_output"]),
                         "preprocess_preset": preset})
        receipts.append(receipt)
    for pair in evidence:
        for stem in ("vocal", "accompaniment"):
            if file_hash(Path(pair[stem]["path"])) != pair[stem]["sha256"]:
                raise ConfigError(f"{pair['where']}: input changed during codec preparation")
    check_cancelled(cancel_requested)
    manifest = root / "prepared.csv"
    columns = ("vocal_path", "accompaniment_path", "vocal_tokens_path", "accompaniment_tokens_path", "text_embedding_path",
               "reference_embedding_path", "preprocess_preset", "processed_samples", "processed_duration_seconds", "crop_start_samples", "preprocess_seed")
    with manifest.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) or "" for key in columns} for row in prepared)
    # The codec receipts retain source/asset identity; hash both freshly encoded outputs.
    output_hashes = [{key: {"path": str(row[key]), "sha256": file_hash(row[key])}
                      for key in ("vocal_tokens_path", "accompaniment_tokens_path")} for row in prepared]
    (root / "complete.json").write_text(json.dumps({"cache_policy": "always-fresh", "codec": receipts,
                                                  "outputs": output_hashes, "manifest": str(manifest)}, indent=2), encoding="utf-8")
    return prepared
