from __future__ import annotations

import csv
import fnmatch
import re
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig


def _patterns(raw: object) -> list[str]:
    return [part.strip().lower() for part in re.split(r"[;\n]+", str(raw or "")) if part.strip()]


def _row_text(row: dict[str, str]) -> str:
    return " ".join(str(value or "") for value in row.values()).lower()


def _matches(
    row: dict[str, str],
    patterns: list[str],
    *,
    match_mode: str = "glob",
    match_column: str = "",
) -> bool:
    if not patterns:
        return False
    if match_mode not in {"glob", "contains", "exact"}:
        raise ConfigError(f"Dataset Filter match_mode must be glob, contains, or exact, got {match_mode!r}.")

    # Keep the legacy whole-row glob contract for saved workflows that have no
    # column selection. New matching modes compare individual field values.
    if match_mode == "glob" and not match_column:
        haystack = _row_text(row)
        audio_name = Path(str(row.get("audio_path") or "")).name.lower()
        return any(fnmatch.fnmatch(haystack, pattern) or fnmatch.fnmatch(audio_name, pattern) for pattern in patterns)

    values: list[str] = []
    if match_column:
        for key, value in row.items():
            if key.casefold() == match_column.casefold():
                text = str(value or "").lower()
                values.append(text)
                if key.casefold() == "audio_path":
                    audio_name = Path(text).name.lower()
                    if audio_name and audio_name != text:
                        values.append(audio_name)
    else:
        values = [str(value or "").lower() for value in row.values()]
        if "audio_path" in row:
            audio_name = Path(str(row.get("audio_path") or "")).name.lower()
            if audio_name:
                values.append(audio_name)

    def matches(value: str, pattern: str) -> bool:
        if match_mode == "glob":
            return fnmatch.fnmatch(value, pattern)
        if match_mode == "contains":
            return pattern in value
        return value == pattern

    return any(matches(value, pattern) for value in values if value for pattern in patterns)


def _filter_with_preview(
    rows: list[dict[str, str]], params: dict[str, Any]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    include = _patterns(params.get("include_pattern"))
    exclude = _patterns(params.get("exclude_pattern"))
    match_mode = str(params.get("match_mode") or "glob").strip().lower()
    match_column = str(params.get("match_column") or "").strip()
    if match_mode not in {"glob", "contains", "exact"}:
        raise ConfigError(f"Dataset Filter match_mode must be glob, contains, or exact, got {match_mode!r}.")
    if match_column and (include or exclude) and not any(
        key.casefold() == match_column.casefold() for row in rows for key in row
    ):
        raise ConfigError(f"Dataset Filter column {match_column!r} is not present in the manifest.")

    included = [
        row for row in rows
        if not include or _matches(row, include, match_mode=match_mode, match_column=match_column)
    ]
    filtered = [
        row for row in included
        if not exclude or not _matches(row, exclude, match_mode=match_mode, match_column=match_column)
    ]
    minimum = max(int(params.get("min_examples", 0)), 0)
    if len(filtered) < minimum:
        raise ConfigError(f"Dataset Filter produced {len(filtered)} examples; minimum is {minimum}.")
    return filtered, {
        "match_mode": match_mode,
        "match_column": match_column,
        "include_patterns": include,
        "exclude_patterns": exclude,
        "min_examples": minimum,
        "input_examples": len(rows),
        "included_examples": len(included),
        "excluded_examples": len(included) - len(filtered),
        "output_examples": len(filtered),
        "removed_examples": len(rows) - len(filtered),
    }


def _apply_filter(rows: list[dict[str, str]], params: dict[str, Any]) -> list[dict[str, str]]:
    return _filter_with_preview(rows, params)[0]


def _caption_from_metadata(row: dict[str, str]) -> str:
    keys = ("title", "artist", "genre", "tags", "mood", "instrumentation")
    return ", ".join(str(row.get(key) or "").strip() for key in keys if str(row.get(key) or "").strip())


def _apply_captioner(rows: list[dict[str, str]], params: dict[str, Any]) -> None:
    provider = str(params.get("provider", "existing") or "existing")
    target = str(params.get("target_column", "caption") or "caption")
    prefix = str(params.get("prompt_preset", "") or "").strip()
    hook = params.get("caption_hook")
    for row in rows:
        if provider == "existing":
            caption = str(row.get(target) or "").strip()
        elif provider == "filename":
            stem = Path(str(row.get("audio_path") or "")).stem
            caption = re.sub(r"[_-]+", " ", stem).strip()
        elif provider == "metadata":
            caption = _caption_from_metadata(row)
        elif provider == "neural":
            if callable(hook):
                caption = str(hook(row, params) or "").strip()
            else:
                backend = str(params.get("neural_backend") or "").strip()
                if not backend:
                    raise ConfigError("Neural captioner requires neural_backend or caption_hook.")
                raise ConfigError(
                    f"Neural captioner backend '{backend}' requires an explicit caption_hook in pipeline execution; "
                    "run the dedicated captioning backend node for model inference."
                )
        else:
            raise ConfigError(f"Unsupported caption provider: {provider}")
        row[target] = ", ".join(part for part in (prefix, caption) if part)


def _convert_channels(waveform: Any, channels: str) -> Any:
    if channels == "mono":
        return waveform.mean(dim=0, keepdim=True)
    if channels == "stereo":
        if waveform.shape[0] == 1:
            return waveform.repeat(2, 1)
        return waveform[:2]
    raise ConfigError(f"Audio Resample channels must be mono or stereo, got {channels}.")


def _process_audio(
    source: Path,
    destination: Path,
    steps: list[dict[str, Any]],
) -> float:
    try:
        import torch
        import torchaudio
    except ImportError as exc:
        raise ConfigError("Audio preprocessing requires the torch and torchaudio packages.") from exc

    waveform, sample_rate = torchaudio.load(str(source))
    for step in steps:
        params = step["params"]
        if step["type"] == "audio_resample":
            target_rate = int(params.get("sample_rate", sample_rate))
            if target_rate <= 0:
                raise ConfigError("Audio Resample sample_rate must be positive.")
            if target_rate != sample_rate:
                waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
                sample_rate = target_rate
            waveform = _convert_channels(waveform, str(params.get("channels", "stereo")))
        elif step["type"] == "silence_trim":
            threshold = 10.0 ** (float(params.get("threshold_db", -42.0)) / 20.0)
            active = torch.nonzero(waveform.abs().amax(dim=0) >= threshold).flatten()
            if active.numel():
                padding = max(int(float(params.get("padding_ms", 120.0)) * sample_rate / 1000.0), 0)
                start = max(int(active[0]) - padding, 0)
                end = min(int(active[-1]) + padding + 1, waveform.shape[-1])
                waveform = waveform[:, start:end]
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(destination, waveform, int(sample_rate))
    return float(waveform.shape[-1]) / float(sample_rate)


def _write_manifest_to_handle(
    handle: Any,
    rows: list[dict[str, str]],
    *,
    fieldnames: list[str] | None = None,
) -> None:
    names = list(fieldnames or [])
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    writer = csv.DictWriter(handle, fieldnames=names)
    writer.writeheader()
    writer.writerows(rows)


def _write_manifest(
    path: Path,
    rows: list[dict[str, str]],
    *,
    fieldnames: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        _write_manifest_to_handle(handle, rows, fieldnames=fieldnames)


def _profile_rows(rows: list[dict[str, str]], source_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
    split_counts: dict[str, int] = {}
    extensions: dict[str, int] = {}
    missing_audio = 0
    missing_caption = 0
    duplicate_audio = 0
    seen_audio: set[str] = set()
    check_files = bool(params.get("check_files", True))
    missing_files = 0
    for row in rows:
        split = str(row.get("split") or "train")
        split_counts[split] = split_counts.get(split, 0) + 1
        audio = str(row.get("audio_path") or "").strip()
        if not audio:
            missing_audio += 1
        else:
            extensions[Path(audio).suffix.lower() or "unknown"] = extensions.get(Path(audio).suffix.lower() or "unknown", 0) + 1
            resolved = Path(audio) if Path(audio).is_absolute() else (source_dir / audio).resolve()
            identity = str(resolved).lower()
            if identity in seen_audio:
                duplicate_audio += 1
            seen_audio.add(identity)
            if check_files and not resolved.is_file():
                missing_files += 1
        if not str(row.get("caption") or "").strip():
            missing_caption += 1
    preview_count = max(int(params.get("preview_examples", 8)), 0)
    preview = rows[:preview_count]
    return {
        "examples": len(rows),
        "split_counts": split_counts,
        "audio_extensions": extensions,
        "missing_audio": missing_audio,
        "missing_caption": missing_caption,
        "missing_files": missing_files,
        "duplicate_audio": duplicate_audio,
        "preview_count": len(preview),
        "preview_total": len(rows),
        "preview_truncated": len(rows) > len(preview),
        "preview": preview,
    }


def materialize_dataset_pipeline(
    config: RunConfig,
    run_dir: Path,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    identity_manifest: Path | str | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    from arrietty.data.operation_executor import execute_dataset_operation_plan, plan_from_preprocess_steps

    plan = plan_from_preprocess_steps(config.dataset.preprocess_steps)
    if config.dataset.snapshot_cache_dir is not None:
        from arrietty.data.dataset_snapshot_pipeline import materialize_pipeline_snapshot

        return materialize_pipeline_snapshot(
            config, run_dir, plan, identity_manifest=identity_manifest,
            progress_callback=progress_callback, cancel_check=cancel_check,
        )
    return execute_dataset_operation_plan(config, run_dir, plan, progress_callback=progress_callback)
