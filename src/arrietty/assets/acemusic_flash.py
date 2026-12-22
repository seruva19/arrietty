from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError


ACE_SPEC_ENCODER_V2_FILENAME = "ace_spec_encoder_v2.safetensors"
ACEMUSIC_FLASH_AUDIO_TOKENIZER_FILENAME = "flash-audiotok-v1.safetensors"
ACEMUSIC_FLASH_REPO = "ACE-Music/ACE-Music-V1-Flash"
ACEMUSIC_FLASH_REVISION = "24af681c6be59f85cca8213a898de2e0b854ea04"
ACEMUSIC_FLASH_VARIANT_LM_SUBDIRS = {
    "acemusic_flash_bf16": "lm",
    "acemusic_flash_fp8": "lm-fp8",
    "acemusic_flash_int8": "lm-int8",
    "acemusic_flash_int4": "lm-int4",
}


def acemusic_flash_lm_subdir(model_variant: str) -> str:
    try:
        return ACEMUSIC_FLASH_VARIANT_LM_SUBDIRS[model_variant]
    except KeyError as exc:
        raise ConfigError(f"Unsupported ACE Music Flash variant: {model_variant}") from exc


def acemusic_flash_variant_root(config: Any) -> Path:
    return config.trainer.checkpoints_dir / config.trainer.model_variant


def _checkpoints_dir(value: Any) -> Path:
    return Path(value.trainer.checkpoints_dir if hasattr(value, "trainer") else value)


def default_ace_spec_encoder_path(config_or_checkpoints_dir: Any) -> Path:
    return _checkpoints_dir(config_or_checkpoints_dir) / ACE_SPEC_ENCODER_V2_FILENAME


def default_acemusic_flash_audio_tokenizer_path(config_or_checkpoints_dir: Any) -> Path:
    return _checkpoints_dir(config_or_checkpoints_dir) / ACEMUSIC_FLASH_AUDIO_TOKENIZER_FILENAME


def resolved_acemusic_flash_assets(config: Any) -> dict[str, Path]:
    """Resolve the selected variant layout and fill missing configured paths."""
    section = config.acemusic_flash
    root = acemusic_flash_variant_root(config)
    lm_subdir = acemusic_flash_lm_subdir(config.trainer.model_variant)
    defaults = {
        "root": root,
        "language model": root / lm_subdir,
        "DiT": root / "dit",
        "audio decoder": root / "decoder",
        "drafter": root / "drafter",
    }
    if section.lm_dir is None:
        section.lm_dir = defaults["language model"]
    if section.dit_dir is None:
        section.dit_dir = defaults["DiT"]
    if section.decoder_dir is None:
        section.decoder_dir = defaults["audio decoder"]
    if section.drafter_dir is None:
        section.drafter_dir = defaults["drafter"]
    return {
        "root": root,
        "language model": Path(section.lm_dir),
        "DiT": Path(section.dit_dir),
        "audio decoder": Path(section.decoder_dir),
        "drafter": Path(section.drafter_dir),
        "spec encoder": section.spec_encoder_path or default_ace_spec_encoder_path(config),
        "audio tokenizer": section.audio_tokenizer_path or default_acemusic_flash_audio_tokenizer_path(config),
    }


def required_acemusic_flash_files(config: Any) -> dict[str, Path]:
    """Required files for the managed variant layout.

    The drafter is deliberately absent: upstream PyTorch generation does not
    require it. Tokenizer files live inside the language-model snapshot and are
    validated by the runtime loader rather than duplicated as a brittle file list.
    """
    paths = resolved_acemusic_flash_assets(config)
    lm_subdir = acemusic_flash_lm_subdir(config.trainer.model_variant)
    root = paths["root"]
    required = {
        "config.json": root / "config.json",
        f"{lm_subdir}/config.json": paths["language model"] / "config.json",
        f"{lm_subdir}/model.safetensors": paths["language model"] / "model.safetensors",
        "dit/config.json": paths["DiT"] / "config.json",
        "dit/weights.safetensors": paths["DiT"] / "weights.safetensors",
        "decoder/config.json": paths["audio decoder"] / "config.json",
        "decoder/weights.safetensors": paths["audio decoder"] / "weights.safetensors",
    }
    if ((config.run_mode == "train" and config.acemusic_flash.training_target in ("dit", "both"))
            or (config.run_mode == "generate" and config.acemusic_flash.edit_mode != "none")):
        required["spec encoder"] = paths["spec encoder"]
    return required


def missing_acemusic_flash_assets(config: Any) -> list[str]:
    """Describe missing local assets without contacting the network."""
    missing: list[str] = []
    for relative, path in required_acemusic_flash_files(config).items():
        # The generic snapshot dispatcher receives no training target. Defer
        # managed encoder provisioning to the manifest-aware training preflight.
        if (relative == "spec encoder" and config.run_mode == "train" and _auto_download(config)
                and path == default_ace_spec_encoder_path(config)):
            continue
        if not _available(path):
            missing.append(f"ACE Music Flash {relative}: {path}")
    return missing


def acemusic_flash_snapshot_patterns(model_variant: str) -> list[str]:
    lm_subdir = acemusic_flash_lm_subdir(model_variant)
    return ["config.json", "dit/**", "decoder/**", f"{lm_subdir}/**"]


def download_acemusic_flash_file(
    repo_id: str, filename: str, destination_dir: Path, *, local_name: str | None = None
) -> Path:
    """Place one external component in the shared checkpoints directory."""
    from shutil import copyfile

    from huggingface_hub import hf_hub_download

    name = filename if local_name is None else local_name
    if not name or Path(name).name != name or name == "..":
        raise ConfigError("Expected a checkpoint filename without directories")
    destination_dir.mkdir(parents=True, exist_ok=True)
    target = destination_dir / name
    # A renamed file can come from the Hub cache without creating a second local copy.
    downloaded = Path(hf_hub_download(
        repo_id=repo_id, filename=filename, local_dir=str(destination_dir) if name == filename else None,
    ))
    if downloaded.resolve() != target.resolve():
        import tempfile

        fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".partial", dir=str(destination_dir))
        tmp_path = Path(tmp_name)
        try:
            import os

            os.close(fd)
            copyfile(downloaded, tmp_path)
            tmp_path.replace(target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    return target


def _available(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _auto_download(config):
    return config.trainer.auto_download_checkpoints is True and not config.trainer.asset_offline_mode


TOKEN_SOURCE_HELP = (
    "Supply music_tokens_path (.npy) or a local audio_tokenizer_path, or enable "
    "auto_download=True (trainer.auto_download_checkpoints) and allow_non_commercial_tokenizer_download=True."
)


def _download_components(directory, *, need_encoder, need_tokenizer, consent):
    result = {}
    if need_tokenizer and consent is True:
        from arrietty.acemusic_flash_tokenizer import download_acemusic_flash_audio_tokenizer

        try:
            result["audio tokenizer"] = str(download_acemusic_flash_audio_tokenizer(
                directory, allow_non_commercial_download=True,
            ))
        except Exception as exc:
            raise ConfigError(f"Audio tokenizer download failed. {TOKEN_SOURCE_HELP}") from exc
    if need_encoder:
        from arrietty.acemusic_flash_encoder import download_ace_spec_encoder_v2

        result["spec encoder"] = str(download_ace_spec_encoder_v2(directory))
    return result


def ensure_training_audio_assets(config, rows):
    paths = resolved_acemusic_flash_assets(config)
    section = config.acemusic_flash
    need_encoder = section.training_target in ("dit", "both") and not _available(paths["spec encoder"])
    need_tokenizer = (any(row.audio_path and not row.music_tokens_path for row in rows)
                      and not _available(paths["audio tokenizer"]))
    if need_tokenizer and (not _auto_download(config) or section.allow_non_commercial_tokenizer_download is not True
                           or paths["audio tokenizer"] != default_acemusic_flash_audio_tokenizer_path(config)):
        raise ConfigError(f"Missing 25 Hz music tokens. {TOKEN_SOURCE_HELP}")
    if _auto_download(config):
        _download_components(
            config.trainer.checkpoints_dir,
            need_encoder=need_encoder and paths["spec encoder"] == default_ace_spec_encoder_path(config),
            need_tokenizer=need_tokenizer,
            consent=section.allow_non_commercial_tokenizer_download,
        )
    if need_tokenizer and not _available(paths["audio tokenizer"]):
        raise ConfigError(f"Missing 25 Hz music tokens. {TOKEN_SOURCE_HELP}")
    if need_encoder and not _available(paths["spec encoder"]):
        raise ConfigError(f"Missing AceSpecEncoderV2 spec_encoder_path: {paths['spec encoder']}")
    return paths


def download_acemusic_flash_assets(
    checkpoints_dir: Path,
    model_variant: str,
    *,
    training_target: str = "lm",
    rows=(),
    allow_non_commercial_tokenizer_download: bool = False,
    auto_download: bool = True,
    include_spec_encoder: bool = False,
) -> dict[str, str]:
    """Download only the files used by one ACE Music Flash variant."""
    if auto_download is not True:
        return {}
    from huggingface_hub import snapshot_download

    root = checkpoints_dir / model_variant
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=ACEMUSIC_FLASH_REPO,
        revision=ACEMUSIC_FLASH_REVISION,
        repo_type="model",
        local_dir=str(root),
        allow_patterns=acemusic_flash_snapshot_patterns(model_variant),
    )
    components = _download_components(
        checkpoints_dir,
        need_encoder=(include_spec_encoder or training_target in ("dit", "both"))
        and not _available(default_ace_spec_encoder_path(checkpoints_dir)),
        need_tokenizer=any(row.audio_path and not row.music_tokens_path for row in rows)
        and not _available(default_acemusic_flash_audio_tokenizer_path(checkpoints_dir)),
        consent=allow_non_commercial_tokenizer_download,
    )
    return {"variant": str(root), **components}
