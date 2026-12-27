from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from arrietty.config_base import ConfigError
from arrietty.assets.jukebox import JUKEBOX_ASSETS


CACHE_FORMAT = "arrietty-jukebox-vq-level2-v1"
TOP_LEVEL = 2
MUSIC_VOCABULARY = 2048
CONDITIONING_TOKENS = 4 + 1 + 384


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def save_level2_cache(
    path: Path,
    *,
    codes: torch.Tensor,
    conditioning: torch.Tensor,
    source_audio: Path,
    source_audio_sha256: str | None = None,
) -> Path:
    codes = codes.detach().cpu().long().flatten()
    conditioning = conditioning.detach().cpu().long().flatten()
    validate_cached_tensors(codes, conditioning)
    payload = {
        "format": CACHE_FORMAT,
        "level": TOP_LEVEL,
        "vqvae_sha256": JUKEBOX_ASSETS[1].sha256,
        "source_audio": str(source_audio),
        "source_audio_sha256": source_audio_sha256 or _sha256(source_audio),
        "codes": codes,
        "conditioning": conditioning,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def validate_cached_tensors(codes: torch.Tensor, conditioning: torch.Tensor) -> None:
    if codes.dtype != torch.long or codes.ndim != 1 or codes.numel() < 2:
        raise ConfigError("Jukebox cache codes must be a 1-D int64 tensor with at least two tokens")
    if int(codes.min()) < 0 or int(codes.max()) >= MUSIC_VOCABULARY:
        raise ConfigError("Jukebox cache has level-2 codes outside [0, 2048)")
    if conditioning.dtype != torch.long or conditioning.shape != (CONDITIONING_TOKENS,):
        raise ConfigError(f"Jukebox cache conditioning must be int64[{CONDITIONING_TOKENS}]")


def load_level2_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Jukebox cache file is missing: {path}")
    return _validate_level2_payload(path, torch.load(path, map_location="cpu", weights_only=True))


def _validate_level2_payload(path: Path, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ConfigError(f"Invalid Jukebox cache payload: {path}")
    exact = {
        "format": CACHE_FORMAT,
        "level": TOP_LEVEL,
        "vqvae_sha256": JUKEBOX_ASSETS[1].sha256,
    }
    if any(payload.get(key) != value for key, value in exact.items()):
        raise ConfigError(f"Jukebox cache provenance mismatch: {path}")
    source_hash = payload.get("source_audio_sha256")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ConfigError(f"Jukebox cache lacks source-audio SHA-256: {path}")
    codes, conditioning = payload.get("codes"), payload.get("conditioning")
    if not isinstance(codes, torch.Tensor) or not isinstance(conditioning, torch.Tensor):
        raise ConfigError(f"Jukebox cache must contain tensor codes and conditioning: {path}")
    validate_cached_tensors(codes, conditioning)
    return payload


@dataclass(frozen=True, slots=True)
class JukeboxCacheRow:
    path: Path


class JukeboxCodeDataset(Dataset):
    def __init__(self, manifest_csv: Path, *, cache_column: str = "jukebox_cache") -> None:
        if not manifest_csv.is_file():
            raise ConfigError(f"Jukebox manifest not found: {manifest_csv}")
        with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            rows = list(reader)
        if cache_column not in columns:
            raise ConfigError(
                f"Jukebox manifest has no {cache_column!r} column; columns are "
                f"{', '.join(columns) or '(none)'}"
            )
        self.rows: list[JukeboxCacheRow] = []
        for row in rows:
            value = str(row.get(cache_column, "") or "").strip()
            if not value:
                continue
            path = Path(value)
            if not path.is_absolute():
                path = (manifest_csv.parent / path).resolve()
            self.rows.append(JukeboxCacheRow(path))
        if not self.rows:
            raise ConfigError(f"Jukebox manifest has no {cache_column!r} cache entries")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return load_level2_cache(self.rows[index].path)

    def verified_rows(self):
        """Read provenance before lookup, including the optional original recording."""
        for row in self.rows:
            try:
                raw = row.path.read_bytes()
            except OSError as exc:
                raise ConfigError(f"Cannot read Jukebox cache: {row.path}") from exc
            payload = _validate_level2_payload(row.path, torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
            cache_id = ("jukebox-cache-bytes", str(row.path), len(raw), hashlib.sha256(raw).hexdigest())
            source = Path(payload.get("source_audio") or "")
            if not source.is_absolute() and not source.is_file():
                source = row.path.parent / source
            yield (cache_id, source if source.is_file() else None), payload

    def cache_path(self, index: int) -> Path:
        return self.rows[index].path


def collate_level2_caches(items: list[dict[str, Any]], *, context_tokens: int = 6144) -> dict[str, torch.Tensor]:
    if not items:
        raise ConfigError("Cannot collate an empty Jukebox cache batch")
    shortest = min(item["codes"].numel() for item in items)
    if shortest < context_tokens:
        raise ConfigError(
            f"Jukebox 1b_lyrics training needs {context_tokens} exact level-2 codes per example; shortest has {shortest}"
        )
    return {
        "codes": torch.stack([item["codes"][:context_tokens] for item in items]),
        "conditioning": torch.stack([item["conditioning"] for item in items]),
    }
