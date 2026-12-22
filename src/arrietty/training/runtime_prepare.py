from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from arrietty.config import ConfigError, RunConfig
from arrietty.data.acestep_dataset import build_acestep_dataset_json
from arrietty.data.yue_dataset import build_yue_jsonl_from_manifest
from arrietty.yue_runner import default_yue_jsonl_path
from arrietty.vendor_contracts import VENDOR_CONTRACTS
from arrietty.assets.vendor import bundled_auxiliary_source, resolve_vendor_source

_AUDIOX_SOURCE_MANIFEST_SHA256 = "a35f217fe5e6042c5661727830c3243bb493abf6e806e68f04b6a9355e010779"


def _same_path_or_file(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _rebase_acestep_json_references(
    payload: object, source_json: Path, output_json: Path,
) -> None:
    if isinstance(payload, dict):
        samples = payload.get('samples')
    elif isinstance(payload, list):
        samples = payload
    else:
        samples = None
    if not isinstance(samples, list):
        raise ConfigError('ACE-Step dataset JSON must be a sample list or contain a samples list.')
    base = source_json.parent
    if not base.is_absolute():
        base = Path.cwd() / base
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ConfigError(f'ACE-Step dataset sample {index} must be an object.')
        field = 'audio_path'
        reference = sample.get(field)
        if not reference:
            field = 'filename'
            reference = sample.get(field)
        if not reference:
            for empty_field in ('audio_path', 'filename'):
                value = sample.get(empty_field)
                if value is not None and not isinstance(value, str):
                    raise ConfigError(
                        f'ACE-Step dataset sample {index} {empty_field} must be a path string.'
                    )
            continue
        if not isinstance(reference, str) or '\x00' in reference:
            raise ConfigError(f'ACE-Step dataset sample {index} {field} must be a path string.')
        try:
            path = Path(reference)
            if not path.is_absolute():
                path = base / path
                try:
                    # Win32 normalizes ".." even when an intermediate directory is missing.
                    if (os.name == "nt" and len(path.drive) == 2 and ".." in path.parts
                            and any(p.name != ".." and not p.is_dir() for p in path.parents)):
                        path = Path("\\\\?\\" + str(path))
                    else:
                        path = path.resolve(strict=True)
                except (OSError, RuntimeError):
                    # Keep unresolved .. components from inventing an existing file.
                    pass
                reference = str(path)
            conflicts = _same_path_or_file(path, output_json)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ConfigError(f'ACE-Step dataset sample {index} {field} is not a valid path.') from exc
        if conflicts:
            raise ConfigError(f'ACE-Step dataset output would overwrite sample {index} audio.')
        sample['audio_path'] = reference


def build_dataset_json(config: RunConfig, output_json: Path) -> dict[str, object] | list[object]:
    if config.dataset.manifest_csv is None:
        if config.dataset.dataset_json is None:
            raise ConfigError("No dataset source configured.")
        source_json = config.dataset.dataset_json
        payload = json.loads(source_json.read_text(encoding="utf-8"))
        if config.trainer.backend == "acestep":
            try:
                same_source = _same_path_or_file(source_json, output_json)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ConfigError("Invalid ACE-Step dataset JSON output path.") from exc
            if same_source:
                raise ConfigError("ACE-Step dataset output must not overwrite its source JSON.")
            _rebase_acestep_json_references(payload, source_json, output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload
    session_options: dict[str, bool] = {}
    if config.trainer.backend == "acestep":
        from arrietty.training.acestep_cache import acestep_cache_requested

        if acestep_cache_requested(config):
            session_options["for_cache_session"] = True
    return build_acestep_dataset_json(
        config.dataset.manifest_csv,
        output_json,
        dataset_name=config.project_name,
        custom_tag=config.dataset.custom_tag,
        tag_position=config.dataset.tag_position,
        genre_ratio=config.dataset.genre_ratio,
        all_instrumental=config.dataset.all_instrumental,
        **session_options,
    )


def build_yue_jsonl(config: RunConfig, run_dir: Path) -> Path:
    output_jsonl = config.dataset.yue_jsonl or default_yue_jsonl_path(run_dir)
    if config.dataset.yue_jsonl is not None and config.dataset.yue_jsonl.exists():
        return config.dataset.yue_jsonl
    if config.dataset.manifest_csv is None:
        raise ConfigError("YuE requires dataset.manifest_csv or dataset.yue_jsonl.")
    build_yue_jsonl_from_manifest(
        config.dataset.manifest_csv,
        output_jsonl,
        id_columns=config.yue.id_columns,
        codec_columns=config.yue.codec_columns,
        vocals_codec_columns=config.yue.vocals_codec_columns,
        instrumental_codec_columns=config.yue.instrumental_codec_columns,
        duration_columns=config.yue.duration_columns,
        msa_json_columns=config.yue.msa_json_columns,
        msa_path_columns=config.yue.msa_path_columns,
        segmented_lyrics_json_columns=config.yue.segmented_lyrics_json_columns,
        segmented_lyrics_path_columns=config.yue.segmented_lyrics_path_columns,
        genres_columns=config.yue.genres_columns,
        tags_columns=config.yue.tags_columns,
        language_columns=config.yue.language_columns,
        artist_columns=config.yue.artist_columns,
        title_columns=config.yue.title_columns,
        caption_columns=config.yue.caption_columns,
    )
    return output_jsonl


def _resolve_ezaudio_source(config: RunConfig) -> None:
    """Bind EzAudio to its verified installed source or a strict explicit override."""
    from arrietty.assets.ezaudio import bundled_source_dir, verify_source_dir

    section = config.ezaudio
    trainer_source = config.trainer.vendor_repo
    section_source = section.source_dir
    if trainer_source is not None and section_source is not None:
        if Path(trainer_source).resolve() != Path(section_source).resolve():
            raise ConfigError(
                "EzAudio trainer.vendor_repo and ezaudio.source_dir must refer to the same verified source"
            )
    configured = section_source if section_source is not None else trainer_source
    try:
        source = bundled_source_dir() if configured is None else verify_source_dir(Path(configured))
    except (OSError, ValueError, RuntimeError) as exc:
        raise ConfigError("EzAudio source override must contain the exact verified source inventory") from exc
    config.trainer.vendor_repo = source
    section.source_dir = source


def _verify_audiox_source(root: Path) -> Path:
    supplied = Path(root)
    if supplied.is_symlink():
        raise ConfigError("AudioX source root must not be a symlink")
    root = supplied.resolve(strict=True)
    manifest_path = root / "UPSTREAM_MANIFEST.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        if manifest_path.is_symlink() or hashlib.sha256(manifest_bytes).hexdigest() != _AUDIOX_SOURCE_MANIFEST_SHA256:
            raise ConfigError("AudioX source manifest digest does not match the reviewed release")
        manifest = json.loads(manifest_bytes)
        files = manifest["files"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError("AudioX source requires its exact redistributed source manifest") from exc
    paths = [item.get("path") for item in files if isinstance(item, dict)]
    if (manifest.get("revision") != "3bdfb7081636b9e62224039e37dadaa264dc781f"
            or len(files) != 46 or len(set(paths)) != 46):
        raise ConfigError("AudioX source manifest does not match the pinned source inventory")
    allowed = set(paths)
    for item in files:
        try:
            relative = Path(item["path"])
            expected_size = item["redistributed_bytes"]
            expected_sha = item["redistributed_sha256"]
        except (KeyError, TypeError) as exc:
            raise ConfigError("AudioX source manifest contains an invalid file record") from exc
        if relative.is_absolute() or ".." in relative.parts:
            raise ConfigError("AudioX source manifest contains an unsafe path")
        path = root / relative
        parent = path.parent
        while parent != root:
            if parent.is_symlink():
                raise ConfigError(f"AudioX source ancestor is a symlink: {relative.as_posix()}")
            parent = parent.parent
        try:
            stat = path.stat(follow_symlinks=False)
        except OSError as exc:
            raise ConfigError(f"AudioX source is missing {relative.as_posix()}") from exc
        if path.is_symlink() or not os.path.isfile(path) or stat.st_size != expected_size:
            raise ConfigError(f"AudioX source file is invalid: {relative.as_posix()}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha:
            raise ConfigError(f"AudioX source digest mismatch: {relative.as_posix()}")
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ConfigError(f"AudioX source contains an unexpected symlink: {relative}")
        if not path.is_file():
            continue
        if relative.endswith(".py") and relative not in allowed:
            raise ConfigError(f"AudioX source contains unexpected executable code: {relative}")
    return root


def _resolve_audiox_source(config: RunConfig) -> None:
    from arrietty.assets.vendor import bundled_vendor_source

    configured = config.trainer.vendor_repo
    source = bundled_vendor_source("audiox") if configured is None else Path(configured)
    if source is None:
        raise ConfigError("The verified bundled AudioX source is unavailable")
    config.trainer.vendor_repo = _verify_audiox_source(source)


def validate_vendor_repo(config: RunConfig) -> None:
    backend = config.trainer.backend
    if backend == "yingmusic_singer" and config.yingmusic_singer.engine == "cpu":
        return
    if backend == "ezaudio":
        _resolve_ezaudio_source(config)
    if backend == "audiox":
        _resolve_audiox_source(config)
    if backend == "vampnet":
        from arrietty.training.vampnet_loader import verify_vampnet_source

        source = resolve_vendor_source(config)
        if source is None:
            raise ConfigError("The verified bundled VampNet source is unavailable")
        config.trainer.vendor_repo = verify_vampnet_source(source)[0]
    if backend == "ultimate_drums":
        source_root = config.ultimate_drums.source_dir
        if source_root is not None:
            native_source = (Path(source_root) / "source").resolve()
            explicit_source = config.trainer.vendor_repo
            if (explicit_source is not None
                    and Path(explicit_source).resolve() != native_source):
                raise ConfigError(
                    "Ultimate Drums trainer.vendor_repo and ultimate_drums.source_dir "
                    "must refer to the same pinned source checkout"
                )
            config.trainer.vendor_repo = native_source
    vendor_repo = resolve_vendor_source(config)
    contract = VENDOR_CONTRACTS.get(backend)
    if contract is None:
        raise ConfigError(f"Backend {backend!r} has no vendor validation contract")
    if contract.required:
        if vendor_repo is None:
            raise ConfigError(f"{contract.label} vendor_repo is required")
        missing = [relative for relative in contract.required_files if not (vendor_repo / relative).is_file()]
        if missing:
            raise ConfigError(
                f"{contract.label} vendor source is incomplete at {vendor_repo}; missing: "
                + ", ".join(missing)
            )
    if backend == "muse":
        needs_sampler = config.run_mode == "generate" or config.trainer.sample_every_n_epochs > 0
        mucodec = config.muse.mucodec_repo
        bundled_mucodec = bundled_auxiliary_source("MuCodec")
        if needs_sampler and (mucodec is None or not mucodec.exists()) and (bundled_mucodec / "generate.py").is_file():
            config.muse.mucodec_repo = mucodec = bundled_mucodec
        if needs_sampler and (mucodec is None or not (mucodec / "generate.py").is_file()):
            raise ConfigError("Muse sampling requires a MuCodec checkout with generate.py")
