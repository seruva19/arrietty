"""Paired LaDA-Band token data with optional precomputed conditioning prefixes."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.lada_band import ACC_PAD, VOC_PAD


_PREPARED_PRESETS = {"s1": (102.4, 4_915_200), "s2": (163.84, 7_864_320)}


def _prepared_preset(raw: dict[str, str], where: str, duration_seconds: float) -> str | None:
    """Validate metadata emitted by prepare_lada_band_codec for fixed-duration presets."""
    preset = str(raw.get("preprocess_preset") or "").strip().lower()
    if not preset:
        return None  # Manifests made before prepared-preset metadata remain supported.
    if preset == "none":
        return preset
    if preset not in _PREPARED_PRESETS:
        raise ConfigError(f"{where}: unsupported preprocess_preset {preset!r}; expected none, s1 or s2")

    expected_duration, expected_samples = _PREPARED_PRESETS[preset]
    if not math.isclose(float(duration_seconds), expected_duration, rel_tol=0.0, abs_tol=1e-6):
        raise ConfigError(
            f"{where}: preprocess_preset={preset} requires lada_band.duration_seconds="
            f"{expected_duration:g}, got {duration_seconds:g}"
        )

    values: dict[str, float | int] = {}
    for field, parser in (("processed_samples", int), ("crop_start_samples", int),
                          ("processed_duration_seconds", float)):
        value = str(raw.get(field) or "").strip()
        if not value:
            raise ConfigError(f"{where}: preprocess_preset={preset} requires {field} metadata")
        try:
            values[field] = parser(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{where}: invalid {field} metadata {value!r}") from exc
    if values["processed_samples"] != expected_samples:
        raise ConfigError(
            f"{where}: preprocess_preset={preset} requires processed_samples={expected_samples}, "
            f"got {values['processed_samples']}"
        )
    if values["crop_start_samples"] < 0:
        raise ConfigError(f"{where}: crop_start_samples must be non-negative")
    processed_duration = float(values["processed_duration_seconds"])
    if not math.isfinite(processed_duration) or not math.isclose(
        processed_duration, expected_duration, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ConfigError(
            f"{where}: preprocess_preset={preset} requires processed_duration_seconds="
            f"{expected_duration:g}, got {processed_duration:g}"
        )
    return preset


def _resolve(manifest: Path, raw: str | None) -> Path | None:
    value = str(raw or "").strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def load_tensor(path: Path) -> Any:
    """Load a numeric tensor without allowing arbitrary pickle globals."""
    import numpy as np
    import torch

    if path.suffix.lower() == ".npy":
        value = torch.from_numpy(np.load(path, allow_pickle=False))
    elif path.suffix.lower() in {".pt", ".pth"}:
        value = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(value, dict) and set(value) == {"tensor"}:
            value = value["tensor"]
    else:
        raise ConfigError(f"LaDA-Band tensor files must be .npy, .pt or .pth: {path}")
    if not isinstance(value, torch.Tensor):
        raise ConfigError(f"LaDA-Band tensor file does not contain one tensor: {path}")
    return value


def load_token_ids(path: Path, *, where: str) -> Any:
    """Read a flat MuCodec ID sequence without silently coercing other latents."""
    import torch

    value = load_tensor(path)
    if value.ndim != 1 or value.numel() == 0 or value.dtype not in {
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    }:
        raise ConfigError(f"{where}: MuCodec tokens must be a non-empty 1-D integer tensor: {path}")
    if int(value.min()) < 0 or int(value.max()) >= 16_384:
        raise ConfigError(f"{where}: MuCodec tokens must be within [0, 16383]: {path}")
    return value.long()


def read_rows(config: Any) -> list[dict[str, Any]]:
    section = config.lada_band
    manifest = Path(config.dataset.manifest_csv)
    rows: list[dict[str, Any]] = []
    presets: set[str | None] = set()
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, raw in enumerate(csv.DictReader(handle), 1):
            where = f"LaDA-Band row {index}"
            preset = _prepared_preset(raw, where, section.duration_seconds)
            presets.add(preset)
            vocal_tokens = _resolve(manifest, raw.get(section.vocal_tokens_column))
            accompaniment_tokens = _resolve(manifest, raw.get(section.accompaniment_tokens_column))
            vocal = _resolve(manifest, raw.get(section.vocal_column))
            accompaniment = _resolve(manifest, raw.get(section.accompaniment_column))
            if (vocal_tokens is None) != (accompaniment_tokens is None):
                raise ConfigError(
                    f"{where} requires both token columns or neither; partial token pairs are ambiguous"
                )
            if vocal_tokens is not None and (not vocal_tokens.is_file() or not accompaniment_tokens.is_file()):
                raise ConfigError(f"LaDA-Band row {index} has a missing token file")
            if vocal_tokens is None and (vocal is None or accompaniment is None or not vocal.is_file() or not accompaniment.is_file()):
                raise ConfigError(f"{where} requires two real, aligned audio stems or two precomputed token files")
            item: dict[str, Any] = {
                "where": where, "vocal_path": vocal, "accompaniment_path": accompaniment,
                "vocal_tokens_path": vocal_tokens, "accompaniment_tokens_path": accompaniment_tokens,
                "preprocess_preset": preset,
            }
            for field in ("preprocess_seed", "crop_start_samples", "processed_samples", "processed_duration_seconds"):
                item[field] = raw.get(field) or ""
            for key, column in (("text_embedding_path", section.text_embedding_column),
                                ("reference_embedding_path", section.reference_embedding_column)):
                path = _resolve(manifest, raw.get(column)) if column else None
                if path is not None and not path.is_file():
                    raise ConfigError(f"{item['where']} has a missing conditioning embedding: {path}")
                item[key] = path
            if any(str(raw.get(key) or "").strip() for key in ("style_prompt", "prompt", "text", "lyrics", "caption", "description")) and item["text_embedding_path"] is None:
                raise ConfigError(f"{where}: nonempty text requires an actual text_embedding_path")
            rows.append(item)
    if not rows:
        raise ConfigError("LaDA-Band manifest is empty")
    if len(presets) > 1 and presets & _PREPARED_PRESETS.keys():
        raise ConfigError(
            "LaDA-Band manifest mixes preprocess_preset values "
            f"{', '.join(sorted(value or 'legacy' for value in presets))}; "
            "use one preprocessing contract per training manifest"
        )
    return rows


def prepare_row(row: dict[str, Any]) -> dict[str, Any]:
    import torch

    if row["vocal_tokens_path"] is not None:
        vocal = load_token_ids(row["vocal_tokens_path"], where=f"{row['where']} vocal")
        accompaniment = load_token_ids(row["accompaniment_tokens_path"], where=f"{row['where']} accompaniment")
    else:
        raise ConfigError("Raw LaDA-Band rows must be prepared before predictor loading")
    if vocal.numel() != accompaniment.numel():
        raise ConfigError(f"{row['where']}: vocal/accompaniment MuCodec token lengths differ ({vocal.numel()} vs {accompaniment.numel()})")
    preset = row.get("preprocess_preset")
    if preset in _PREPARED_PRESETS:
        expected_frames = int(_PREPARED_PRESETS[preset][0] * 25) + 1
        if vocal.numel() != expected_frames:
            raise ConfigError(
                f"{row['where']}: preprocess_preset={preset} requires {expected_frames} MuCodec tokens, "
                f"got {vocal.numel()}"
            )
    if vocal.numel() == 0 or int(vocal.min()) < 0 or int(vocal.max()) >= 16_384:
        raise ConfigError(f"{row['where']}: vocal tokens must be non-empty and within [0, 16383]")
    if int(accompaniment.min()) < 0 or int(accompaniment.max()) >= 16_384:
        raise ConfigError(f"{row['where']}: accompaniment tokens must be within [0, 16383]")
    prefixes = []
    # The released checkpoint always sees P=2. Training order is text then reference; a dropped/absent modality is zero.
    for key in ("text_embedding_path", "reference_embedding_path"):
        value = torch.zeros(1, 768) if row.get(key) is None else load_tensor(row[key]).float().reshape(-1, 768)
        if value.shape[0] != 1:
            raise ConfigError(f"{row['where']}: each CLaMP3 prefix must have shape [768] or [1, 768]")
        if not torch.isfinite(value).all():
            raise ConfigError(f"{row['where']}: CLaMP3 prefixes must contain finite values")
        prefixes.append(value)
    prefix = torch.cat(prefixes, dim=0)
    return {"vocal_ids": vocal, "accompaniment_ids": accompaniment, "prefix": prefix, "where": row["where"]}


def collate(items: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    import torch

    length = max(int(item["vocal_ids"].numel()) for item in items)
    vocal = torch.full((len(items), length), VOC_PAD, dtype=torch.long)
    accompaniment = torch.full((len(items), length), ACC_PAD, dtype=torch.long)
    valid = torch.zeros((len(items), length), dtype=torch.bool)
    prefix_count = 2
    prefix = torch.zeros((len(items), prefix_count, 768), dtype=torch.float32)
    prefix_mask = torch.ones((len(items), prefix_count), dtype=torch.bool)
    for index, item in enumerate(items):
        frames = item["vocal_ids"].numel()
        vocal[index, :frames] = item["vocal_ids"]
        accompaniment[index, :frames] = item["accompaniment_ids"]
        valid[index, :frames] = True
        prefix[index] = item["prefix"]
    return {"vocal_ids": vocal.to(device), "accompaniment_ids": accompaniment.to(device), "valid": valid.to(device),
            "prefix": prefix.to(device), "prefix_mask": prefix_mask.to(device)}


def window_item(item: dict[str, Any], duration_seconds: float, rng: Any) -> dict[str, Any]:
    """Choose one aligned 25 Hz window; the +1 matches release segment tokenization."""
    maximum = max(1, int(duration_seconds * 25.0) + 1)
    length = item["vocal_ids"].numel()
    if length <= maximum:
        return item
    start = rng.randrange(0, length - maximum + 1)
    return {**item, "vocal_ids": item["vocal_ids"][start:start + maximum],
            "accompaniment_ids": item["accompaniment_ids"][start:start + maximum]}


__all__ = ["collate", "load_tensor", "load_token_ids", "prepare_row", "read_rows", "window_item"]
