"""Bind the shared music preparation pipeline to ACE Music manifests."""

import csv
import importlib as importlib

from arrietty.configs.acemusic_flash import PREP_FIELDS, _validate_options, chunk_geometry as chunk_geometry
from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import _is_instrumental_lyric as _is_instrumental_lyric
from arrietty.training import music_dataset_prep as prep
from arrietty.training.acemusic_flash_edit import load_audio_48k_stereo
from arrietty.training.music_dataset_prep import (
    _plugin as _plugin,
    _plugin_specs as _plugin_specs,
    _plugins as _plugins,
    _plugin_identity as _plugin_identity,
    _digest as _digest,
    _read_cache as _read_cache,
    _write_json as _write_json,
    RATE as RATE,
    HOP as HOP,
    COLUMNS as COLUMNS,
    apply_safe_audio_augmentations as apply_safe_audio_augmentations,
    _augmentation_gain as _augmentation_gain,
    _k_weight as _k_weight,
    integrated_lufs as integrated_lufs,
    true_peak as true_peak,
    normalize_loudness as normalize_loudness,
    _limit as _limit,
    _frames as _frames,
    _activity as _activity,
    analyze_frames as analyze_frames,
    estimate_bpm as estimate_bpm,
    estimate_key as estimate_key,
    _chunk_plan as _chunk_plan,
    chunk_ranges as chunk_ranges,
    _metrics as _metrics,
    _chunk_lyrics as _chunk_lyrics,
    _center as _center,
)


def _sources(config, output):
    from arrietty.training.acemusic_flash import _resolve_text

    section = config.acemusic_flash
    root = section.dataset_prep_input_dir
    if root:
        if not root.is_dir() or root.resolve() == output or output in root.resolve().parents:
            raise ConfigError("Choose an existing dataset_prep_input_dir distinct from the output")
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg", ".m4a") and path.is_file():
                if output not in path.resolve().parents:
                    yield path, "", "", 0.0, None
    else:
        manifest = config.dataset.manifest_csv
        if not manifest or not manifest.is_file():
            raise ConfigError("Provide dataset_prep_input_dir or a separate source manifest")
        text_root = manifest.parent
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if (row.get("split") or "train").strip() != "train" or not row.get("audio_path"):
                    continue
                path = (manifest.parent / row["audio_path"]).resolve()
                caption = _resolve_text(row.get(section.caption_column) or "", text_root)
                lyrics = _resolve_text(row.get(section.lyrics_column) or "", text_root)
                yield path, caption, lyrics, float(row.get("seconds_start") or 0), row.get("seconds_total")


def _prepare_track(path, caption, lyrics, offset, total, section, plugins, output, fingerprint):
    yield from prep._prepare_track(path, caption, lyrics, offset, total, section, plugins, output, fingerprint,
                                   load_audio=load_audio_48k_stereo)


def prepare_acemusic_flash_dataset(config, *, run_dir, hooks=None):
    section = config.acemusic_flash
    _validate_options(section)
    return prep.prepare_music_dataset(
        section, run_dir=run_dir, sources=lambda output: _sources(config, output), load_audio=load_audio_48k_stereo,
        settings={key: getattr(section, key) for key in PREP_FIELDS}, seed=config.eval.seed,
        source_manifests=(config.dataset.manifest_csv, section._source_manifest), hooks=hooks,
    )
