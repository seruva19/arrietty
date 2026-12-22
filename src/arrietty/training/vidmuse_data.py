"""Manifest and deterministic video-window handling for VidMuse."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig


@dataclass(frozen=True, slots=True)
class GenerationWindow:
    token_offset: int
    chunk_tokens: int
    local_start_frame: int
    local_frames: int


def local_frame_indices(
    frame_count: int, source_fps: float, *, seek_seconds: float, duration_seconds: float, target_fps: int = 2,
) -> list[int]:
    """Match the release: start at seek and step by ceil(source_fps / target_fps)."""
    if frame_count <= 0 or source_fps <= 0 or target_fps <= 0:
        raise ValueError("video frame count and frame rates must be positive")
    count = max(1, int(round(duration_seconds * target_fps)))
    start = min(frame_count - 1, max(0, int(seek_seconds * source_fps)))
    step = max(1, int(math.ceil(source_fps / target_fps)))
    result = list(range(start, min(frame_count, start + step * count), step))
    result.extend([result[-1]] * (count - len(result)))
    return result


def global_frame_indices(frame_count: int, count: int = 32) -> list[int]:
    """Uniform endpoints over the complete video, including deterministic duplication."""
    if frame_count <= 0 or count <= 0:
        raise ValueError("frame_count and count must be positive")
    if count == 1:
        return [0]
    # torch.linspace(...).long() in the release truncates positive positions.
    return [int(index * (frame_count - 1) / (count - 1)) for index in range(count)]


def generation_windows(
    total_seconds: float, *, token_rate: float = 50.0, video_fps: int = 2,
    window_seconds: float = 30.0, stride_seconds: float = 29.5,
) -> list[GenerationWindow]:
    """Describe the official overlapping long-generation chunks without running a model."""
    if not all(math.isfinite(value) and value > 0 for value in (total_seconds, token_rate, video_fps, window_seconds, stride_seconds)):
        raise ConfigError("VidMuse window duration, rates and stride must be finite and positive")
    if stride_seconds >= window_seconds:
        raise ConfigError("VidMuse stride must be shorter than its generation window")
    total_tokens = max(1, int(total_seconds * token_rate))
    stride_tokens = int(stride_seconds * token_rate)
    max_tokens = int(window_seconds * token_rate)
    if stride_tokens < 1 or max_tokens < 1:
        raise ConfigError("VidMuse stride and window must each represent at least one audio token at the model frame rate")
    windows: list[GenerationWindow] = []
    offset = 0
    while offset < total_tokens:
        chunk = min(max_tokens, total_tokens - offset)
        windows.append(GenerationWindow(offset, chunk, int(offset / token_rate * video_fps), int(math.ceil(chunk / token_rate * video_fps))))
        if offset + chunk >= total_tokens:
            break
        offset += stride_tokens
    return windows


def read_vidmuse_rows(config: RunConfig) -> list[dict[str, str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("VidMuse training requires an existing CSV manifest")
    rows: list[dict[str, str]] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, raw in enumerate(csv.DictReader(handle), 1):
            audio = _resolve(manifest, raw.get("audio_path"))
            video = _resolve(manifest, raw.get(config.vidmuse.video_column))
            if audio is None or video is None or not audio.is_file() or not video.is_file():
                raise ConfigError(f"VidMuse manifest row {index} needs existing audio_path and {config.vidmuse.video_column}")
            item = dict(raw)
            item.update(audio_path=str(audio), video_path=str(video))
            rows.append(item)
    if not rows:
        raise ConfigError("VidMuse manifest is empty")
    return rows


def read_video_conditions(path: Path, *, seek_seconds: float, duration_seconds: float, fps: int, global_frames: int) -> tuple[Any, Any]:
    """Return `[C,T,H,W]` uint8 local/global frames; CLIP owns normalization."""
    # Initialize PyTorch before decord2's globally loaded BLAS libraries.
    import torch

    try:
        from decord import VideoReader, cpu
    except ImportError as exc:
        raise ConfigError("VidMuse requires decord; install the vidmuse extra") from exc
    import torch.nn.functional as F

    reader = VideoReader(str(path), ctx=cpu(0))
    local_ids = local_frame_indices(len(reader), float(reader.get_avg_fps()), seek_seconds=seek_seconds,
                                    duration_seconds=duration_seconds, target_fps=fps)
    global_ids = global_frame_indices(len(reader), global_frames)

    def load(indices: list[int]) -> Any:
        frames = torch.from_numpy(decode_video_frames(reader, indices)).permute(0, 3, 1, 2).float()
        frames = F.interpolate(frames, size=(224, 224), mode="bilinear", align_corners=False)
        return frames.clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3).contiguous()

    return load(local_ids), load(global_ids)


def decode_video_frames(reader: Any, indices: list[int]) -> Any:
    """Decode selected frames as compact RGB rows, preserving index order.

    decord2 can expose aligned RGB24 rows as an extra trailing-channel extent.
    Only the first ``width * 3`` bytes of each logical row are pixels; treating
    that extent as image channels makes ``get_batch`` allocate incompatible
    source and destination shapes for some widths.
    """
    import numpy as np

    if not indices:
        raise ValueError("VidMuse frame indices must not be empty")

    decoded = []
    for index in indices:
        frame = reader[index].asnumpy()
        if frame.dtype != np.uint8 or frame.ndim != 3:
            raise ValueError("VidMuse expects decoded uint8 RGB row storage")
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if height <= 0 or width <= 0:
            raise ValueError("VidMuse decoded frame dimensions must be positive")
        rows = frame.reshape(height, -1)
        logical_row_bytes = width * 3
        if rows.shape[1] < logical_row_bytes:
            raise ValueError("VidMuse decoded rows are shorter than RGB24 geometry")
        decoded.append(np.ascontiguousarray(rows[:, :logical_row_bytes].reshape(height, width, 3)))
    return np.stack(decoded, axis=0)


def _resolve(manifest: Path, value: str | None) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else (manifest.parent / path).resolve()
