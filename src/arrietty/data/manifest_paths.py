from __future__ import annotations

import csv
import hashlib
from pathlib import Path, PureWindowsPath
from typing import Any

from arrietty.config import ConfigError, RunConfig


MANIFEST_PATH_COLUMNS = (
    "audio_path",
    "source_audio_path",
    "video_path",
    "lyrics_path",
    "melody_audio_path",
    "vocal_audio_path",
    "accompaniment_audio_path",
    "reference_audio_path",
    "abc_path",
    "midi_path",
    "beats_path",
    "chosen_audio_path",
    "rejected_audio_path",
    "drums_audio_path",
)

# Only these native generation paths consume a CSV. Five can instead use a
# directly selected score/audio source, in which case the training manifest is
# irrelevant and must not block generation.
GENERATION_MANIFEST_BACKENDS = frozenset({
    "anticipatory", "coconet", "jukebox", "musemorphose", "pop2piano",
    "seedvc", "spectrogram_diffusion", "vampnet",
})
GENERATION_DIRECT_SOURCES = {
    "anticipatory": "source_midi_path",
    "coconet": "midi_source",
    "seedvc": "source_audio",
    "spectrogram_diffusion": "midi_source",
    "vampnet": "variation_source",
}
GENERATION_MANIFEST_COLUMNS = {
    "anticipatory": "midi_column",
    "coconet": "midi_column",
    "jukebox": "cache_column",
    "musemorphose": "remi_column",
    "pop2piano": "audio_column",
    "seedvc": "audio_column",
    "spectrogram_diffusion": "midi_column",
    "vampnet": "audio_column",
}

# Their train loaders select their own rows/columns and resolve their own paths.
# The generic all-columns rewriter can reject unused audio or non-train rows.
NATIVE_TRAIN_MANIFEST_BACKENDS = frozenset({
    "audiox", "ezaudio", "jukebox", "mulacover", "musegran", "musicon_gen", "phraseldm",
})


def generation_uses_manifest(config: RunConfig) -> bool:
    backend = config.trainer.backend
    if backend not in GENERATION_MANIFEST_BACKENDS:
        return False
    direct_field = GENERATION_DIRECT_SOURCES.get(backend)
    return direct_field is None or getattr(getattr(config, backend), direct_field) is None


def resolve_manifest_path(value: str, manifest_dir: Path, override_dir: Path | None = None) -> Path:
    text = str(value or "").strip()
    if not text:
        raise ConfigError("Dataset manifest contains an empty audio_path.")
    windows = PureWindowsPath(text)
    if windows.is_absolute():
        native = Path(text)
        # A Windows path is native only when its drive exists in this process.
        # Otherwise it came from a manifest authored on another machine and must
        # be mapped explicitly; silently accepting it defeats audio_dir.
        if native.drive and native.drive.lower() == manifest_dir.resolve().drive.lower() and override_dir is None:
            return native.resolve()
        if override_dir is None:
            raise ConfigError(
                f"Dataset path {text!r} belongs to a different operating system. "
                "Use relative manifest paths or set Dataset Source > Audio Dir Override."
            )
        return (override_dir / windows.name).resolve()
    native = Path(text)
    if native.is_absolute():
        return native.resolve()
    base = override_dir.resolve() if override_dir is not None else manifest_dir.resolve()
    candidate = (base / native).resolve()
    if override_dir is not None and not candidate.exists() and len(native.parts) > 1:
        basename_candidate = (base / native.name).resolve()
        if basename_candidate.exists():
            return basename_candidate
    return candidate


def ace_text_sidecar(value: str, manifest_dir: Path) -> Path | None:
    if not value or "\n" in value or "\r" in value or len(value) > 240:
        return None
    if Path(value).suffix.lower() not in {".txt", ".lrc", ".md"}:
        return None
    try:
        root = manifest_dir.resolve()
        candidate = (root / value).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate
    except (OSError, ValueError):
        pass
    return None


def _materialize_ace_sidecars(rows, source, output, text_columns, file_columns):
    # Text references must remain confined to the CSV directory, even when
    # the resolved config is reloaded without the original manifest.
    copies = {}
    for row in rows:
        for column in file_columns:
            value = (row.get(column) or "").strip()
            if value:
                row[column] = str((source.parent / value).resolve())
        for column in text_columns:
            path = ace_text_sidecar((row.get(column) or "").strip(), source.parent)
            if path is None:
                continue
            if path not in copies:
                data = path.read_bytes()
                name = f"dataset-{hashlib.sha256(data).hexdigest()}{path.suffix}"
                target = output.parent / name
                try:
                    with target.open("xb") as stream:
                        stream.write(data)
                except FileExistsError:
                    if target.is_symlink() or target.read_bytes() != data:
                        raise ConfigError(f"Conflicting ACE text sidecar: {target}") from None
                copies[path] = name
            row[column] = copies[path]


def materialize_manifest_paths(config: RunConfig, run_dir: Path | None) -> dict[str, Any] | None:
    if config.run_mode == "generate" and not generation_uses_manifest(config):
        return None
    if config.run_mode == "train" and config.trainer.backend in NATIVE_TRAIN_MANIFEST_BACKENDS and (
        config.dataset.audio_dir is None
        or (config.trainer.backend == "musegran" and config.musegran.data_mode == "latent")
        or (config.trainer.backend == "mulacover" and config.mulacover.token_source == "exact")
    ):
        # Preserve the generic audio_dir rebasing route when requested, except
        # for precomputed objectives that do not consume audio_path at all.
        # Native loaders resolve the selected fields; their backend preflight
        # checks the rows before any checkpoint work.
        return None
    source = config.dataset.manifest_csv
    if source is None or not source.is_file():
        return None
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    ace = config.run_mode == "train" and config.trainer.backend == "acemusic_flash"
    ace_prep = ace and config.acemusic_flash.dataset_prep_enabled
    if ace_prep:
        rows = [row for row in rows if (row.get("split") or "train").strip() == "train"]
    candidates = list(MANIFEST_PATH_COLUMNS)
    if ace:
        section = config.acemusic_flash
        text_columns = {section.caption_column, section.lyrics_column} - {"audio_path"}
        file_columns = {"music_tokens_path", section.music_tokens_column, "teacher_features_path"}
        file_columns.update(key for key in fieldnames if key.endswith("_teacher_features_path"))
        file_columns -= text_columns | {"audio_path"}
        sidecars = text_columns | file_columns
        candidates = [key for key in candidates if key not in sidecars]
    yue2 = config.trainer.backend == "yue2"
    minimax_music3 = config.trainer.backend == "minimax_music3"
    songgen = config.trainer.backend == "songgen"
    llambada = config.trainer.backend == "llambada"
    lada_band = config.trainer.backend == "lada_band"
    sonicmaster = config.trainer.backend == "sonicmaster"
    songcomposer = config.trainer.backend == "songcomposer"
    tunesformer = config.trainer.backend == "tunesformer"
    yingmusic_singer = config.trainer.backend == "yingmusic_singer"
    yingmusic_singer_v1 = config.trainer.backend == "yingmusic_singer_v1"
    audio_column = (
        config.yue2.audio_column if yue2 else
        config.llambada.accompaniment_column if llambada else
        config.lada_band.accompaniment_column if lada_band else
        config.sonicmaster.audio_column if sonicmaster else
        config.yingmusic_singer.audio_column if yingmusic_singer else
        config.yingmusic_singer_v1.audio_column if yingmusic_singer_v1 else "audio_path"
    )
    if yue2:
        candidates.extend((audio_column, config.yue2.semantic_tokens_column, config.yue2.latents_column))
    if minimax_music3:
        candidates.append(config.minimax_music3.rvq_tokens_column)
    if songgen:
        candidates.extend((config.songgen.vocal_audio_column, config.songgen.accompaniment_audio_column))
    llambada_columns = (
        {config.llambada.vocal_column, config.llambada.accompaniment_column} if llambada else set()
    )
    if llambada:
        candidates.extend((config.llambada.vocal_column, config.llambada.accompaniment_column))
    lada_band_audio_columns = (
        {config.lada_band.vocal_column, config.lada_band.accompaniment_column} if lada_band else set()
    )
    lada_band_token_columns = (
        (config.lada_band.vocal_tokens_column, config.lada_band.accompaniment_tokens_column)
        if lada_band else ()
    )
    lada_band_condition_columns = (
        {config.lada_band.text_embedding_column, config.lada_band.reference_embedding_column}
        if lada_band else set()
    )
    lada_band_audio_provenance = lada_band_audio_columns | {
        column for column in MANIFEST_PATH_COLUMNS
        if column == "audio_path" or column.endswith("_audio_path")
    }
    if lada_band:
        candidates.extend(column for column in (
            config.lada_band.vocal_column,
            config.lada_band.accompaniment_column,
            config.lada_band.vocal_tokens_column,
            config.lada_band.accompaniment_tokens_column,
            config.lada_band.text_embedding_column,
            config.lada_band.reference_embedding_column,
        ) if column)
    if sonicmaster:
        candidates.extend((config.sonicmaster.audio_column, config.sonicmaster.target_column))
    if songcomposer:
        candidates.append(f"{config.songcomposer.answer_column}_path")
    if tunesformer:
        candidates.append(config.tunesformer.abc_column)
    if yingmusic_singer or yingmusic_singer_v1:
        candidates.append(audio_column)
    generation = config.run_mode == "generate"
    if generation:
        backend = config.trainer.backend
        selected_column = getattr(getattr(config, backend), GENERATION_MANIFEST_COLUMNS[backend])
        path_columns = [selected_column] if selected_column in fieldnames else []
    else:
        path_columns = [column for column in dict.fromkeys(candidates) if column in fieldnames]
    if not path_columns and not lada_band and not (ace and sidecars.intersection(fieldnames)):
        return None

    resolved_count = 0
    lada_band_audio_count = 0
    audio_required = not ace and not yue2 and not (
        minimax_music3 and config.minimax_music3.training_components == "autoregressive"
    )
    selected_rows = rows[:1] if generation else rows
    for row_number, row in enumerate(selected_rows, start=2):
        lada_band_selected_columns: set[str] = set()
        lada_band_has_tokens = False
        if lada_band:
            token_values = [bool(str(row.get(column) or "").strip()) for column in lada_band_token_columns]
            if token_values[0] != token_values[1]:
                missing = lada_band_token_columns[0 if not token_values[0] else 1]
                raise ConfigError(
                    f"Dataset manifest row {row_number}: LaDA-Band requires both token columns or neither; "
                    f"{missing} is missing (partial token pair)."
                )
            lada_band_has_tokens = token_values[0]
            if lada_band_has_tokens:
                lada_band_selected_columns = set(lada_band_token_columns)
            else:
                raw_columns = (config.lada_band.vocal_column, config.lada_band.accompaniment_column)
                missing = [column for column in raw_columns if not str(row.get(column) or "").strip()]
                if missing:
                    raise ConfigError(
                        f"Dataset manifest row {row_number}: LaDA-Band requires both raw audio stems "
                        f"({raw_columns[0]}, {raw_columns[1]}) when no token pair is supplied; "
                        f"missing {', '.join(missing)}."
                    )
                lada_band_selected_columns = set(raw_columns)
        for column in path_columns:
            raw = str(row.get(column) or "").strip()
            if not raw:
                if (column == "audio_path" and audio_required and not lada_band) or (
                    sonicmaster and column in {config.sonicmaster.audio_column, config.sonicmaster.target_column}
                ) or column in llambada_columns or (
                    (yingmusic_singer or yingmusic_singer_v1) and column == audio_column
                ):
                    raise ConfigError(f"Dataset manifest row {row_number} is missing {column}.")
                continue
            if tunesformer and column == config.tunesformer.abc_column and not raw.endswith(".abc"):
                # TunesFormer deliberately accepts either inline notation or a file
                # reference in this column. Only relocate the latter before the
                # manifest itself moves into the run directory.
                continue
            if minimax_music3 and column == config.minimax_music3.rvq_tokens_column and raw.startswith("["):
                continue
            selected_audio = generation and backend in {"pop2piano", "seedvc", "vampnet"}
            paired_audio = (
                (sonicmaster and column == config.sonicmaster.target_column)
                or column in llambada_columns
                or column in lada_band_audio_columns
            )
            override = config.dataset.audio_dir if column == audio_column or paired_audio or selected_audio else None
            optional_provenance = (
                lada_band and column in lada_band_audio_provenance
                and column not in lada_band_selected_columns
                and column not in lada_band_condition_columns
            )
            try:
                resolved = resolve_manifest_path(raw, source.parent, override)
            except ConfigError as exc:
                if not optional_provenance:
                    if lada_band and column in lada_band_selected_columns:
                        pair = "token" if lada_band_has_tokens else "raw audio"
                        raise ConfigError(
                            f"Dataset manifest row {row_number}, column {column}: LaDA-Band selected "
                            f"{pair} pair requires both files. {exc}"
                        ) from exc
                    raise
                # The reader accepts provenance from another machine. Preserve
                # its original-manifest interpretation when the CSV moves.
                native = Path(raw)
                resolved = native if native.is_absolute() else (source.parent / native).resolve()
            if not resolved.is_file():
                if optional_provenance:
                    row[column] = str(resolved)
                    continue
                if lada_band and column in lada_band_selected_columns:
                    pair = "token" if lada_band_has_tokens else "raw audio"
                    raise ConfigError(
                        f"File not found for manifest row {row_number}, column {column}: {resolved} "
                        f"(LaDA-Band selected {pair} pair requires both files)."
                    )
                raise ConfigError(f"File not found for manifest row {row_number}, column {column}: {resolved}")
            row[column] = str(resolved)
            resolved_count += 1
            if (lada_band and column == audio_column
                    and (not lada_band_has_tokens or column not in lada_band_token_columns)):
                lada_band_audio_count += 1

    if run_dir is None:
        return None

    output = run_dir / "dataset.resolved.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    if ace:
        if output.exists() and source.samefile(output):
            raise ConfigError("Resolved manifest must not overwrite the source manifest")
        _materialize_ace_sidecars(rows, source, output, text_columns, file_columns)
        config.acemusic_flash._source_manifest = source.resolve()
    if lada_band and output.exists() and source.samefile(output):
        raise ConfigError("LaDA-Band resolved manifest must not overwrite the input manifest.")
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    config.dataset.manifest_csv = output
    if generation:
        audio_rows = selected_rows if backend in {"pop2piano", "seedvc", "vampnet"} else []
        audio_count_column = selected_column
    else:
        audio_rows = selected_rows
        audio_count_column = audio_column
    return {
        "input_manifest": str(source),
        "output_manifest": str(output),
        "resolved_path_columns": path_columns,
        "resolved_paths": resolved_count,
        "resolved_audio_paths": (
            lada_band_audio_count if lada_band else
            sum(bool(str(row.get(audio_count_column) or "").strip()) for row in audio_rows)
        ),
    }
