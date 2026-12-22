from __future__ import annotations

from pathlib import Path
from typing import Callable

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from arrietty.checkpoint_catalog import (
    SONGBLOOM_MANUAL_VARIANTS,
    SONGBLOOM_MIRROR_REPO,
    SONGBLOOM_MIRROR_REVISION,
    SONGBLOOM_SHARED_FILES,
    SONGBLOOM_VARIANT_REPOS,
)
from arrietty.config import ConfigError
from arrietty.assets.songbloom_pos import provision_pos_model


def download_songbloom_checkpoints(
    checkpoints_dir: Path, model_variant: str, variant_dir: Path,
    *, pos_model_path: Path | None = None, cancel_requested: Callable[[], bool] | None = None,
) -> dict[str, str]:
    variant_files = (
        (f"{model_variant}.yaml", "config"),
        (f"{model_variant}.pt", "weights"),
    )
    if model_variant in SONGBLOOM_MANUAL_VARIANTS:
        missing = [filename for filename, _ in variant_files if not (variant_dir / filename).is_file()]
        if missing:
            required = ", ".join(filename for filename, _ in variant_files)
            raise ConfigError(
                f"Automatic download is unavailable for SongBloom variant '{model_variant}' because "
                "no authoritative immutable source has been verified for its model-specific files. "
                f"Manually place {required} in {variant_dir} after verifying their source, license, "
                "and checksums, then retry; or select songbloom_full_150s, whose download is pinned. "
                f"Missing: {', '.join(missing)}."
            )
    elif model_variant not in SONGBLOOM_VARIANT_REPOS:
        raise ConfigError(f"Unsupported SongBloom checkpoint variant: {model_variant}")

    pos_path, pos_created = provision_pos_model(
        checkpoints_dir, pos_model_path, allow_download=True, cancel_requested=cancel_requested,
    )
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    variant_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {"pos_model": str(pos_path)} if pos_created else {}
    try:
        if model_variant not in SONGBLOOM_MANUAL_VARIANTS:
            for filename, result_key in variant_files:
                if not (variant_dir / filename).is_file():
                    hf_hub_download(
                        repo_id=SONGBLOOM_VARIANT_REPOS[model_variant],
                        revision=SONGBLOOM_MIRROR_REVISION,
                        filename=filename,
                        local_dir=str(variant_dir),
                    )
                    results[result_key] = str(variant_dir / filename)
        for filename in SONGBLOOM_SHARED_FILES:
            if not (variant_dir / filename).is_file():
                hf_hub_download(
                    repo_id=SONGBLOOM_MIRROR_REPO, revision=SONGBLOOM_MIRROR_REVISION,
                    filename=filename, local_dir=str(variant_dir),
                )
                results[filename] = str(variant_dir / filename)
    except HfHubHTTPError as exc:
        raise ConfigError(
            f"Hugging Face rejected the pinned SongBloom download from {SONGBLOOM_MIRROR_REPO}. "
            "Authenticate with `hf auth login` or HF_TOKEN, then retry."
        ) from exc
    return results
