from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from huggingface_hub import snapshot_download

from arrietty.assets.audio_diffusion import _has_complete_weights

VERSBAND_FLAN_REPO = "google/flan-t5-large"
VERSBAND_FLAN_REVISION = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
VERSBAND_VOCODER_DRIVE_ID = "19DHgcdDHl0WOLulTtpSHPg9h7B7m-b_B"


def managed_versband_paths(root: Path) -> tuple[Path, Path]:
    return root / "flan-t5-large", root / "hifigan"


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _valid_yaml_or_json(path: Path) -> bool:
    if not _nonempty(path):
        return False
    try:
        import yaml

        return isinstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict)
    except (OSError, UnicodeError, ValueError, yaml.YAMLError):
        return False


def _complete_flan(path: Path) -> bool:
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return False
    return (
        isinstance(config, dict)
        and _has_complete_weights(path, diffusers_component=False)
        and _nonempty(path / "tokenizer_config.json")
        and _nonempty(path / "spiece.model")
    )


def _complete_vocoder(path: Path) -> bool:
    return _valid_yaml_or_json(path / "config.yaml") and any(
        _nonempty(candidate) for candidate in path.glob("model_ckpt_steps_*.ckpt")
    )


def missing_versband_checkpoints(root: Path) -> list[str]:
    flan, vocoder = managed_versband_paths(root)
    missing: list[str] = []
    if not _complete_flan(flan):
        missing.append("flan-t5-large (complete model and tokenizer)")
    if not _complete_vocoder(vocoder):
        missing.append("hifigan/config.yaml and model_ckpt_steps_*.ckpt")
    return missing


def download_versband_checkpoints(root: Path) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    flan, vocoder = managed_versband_paths(root)
    results: dict[str, str] = {}
    if not _complete_flan(flan):
        snapshot_download(
            repo_id=VERSBAND_FLAN_REPO,
            revision=VERSBAND_FLAN_REVISION,
            repo_type="model",
            local_dir=str(flan),
            cache_dir=str(root / "hf_cache"),
            allow_patterns=[
                "config.json", "generation_config.json", "model*.safetensors*",
                "pytorch_model*.bin*", "spiece.model", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json",
            ],
        )
        results["flan_t5"] = str(flan)
    if not _complete_vocoder(vocoder):
        import gdown

        with tempfile.TemporaryDirectory(prefix="versband-vocoder-", dir=root) as temporary:
            staging = Path(temporary)
            downloaded = gdown.download_folder(
                id=VERSBAND_VOCODER_DRIVE_ID, output=str(staging), quiet=False,
            )
            if not downloaded:
                raise RuntimeError("VersBand's official HiFi-GAN folder download failed")
            source = _find_vocoder_folder(staging)
            if source is None:
                raise RuntimeError("VersBand's official HiFi-GAN folder is incomplete")
            unexpected = [
                path.relative_to(staging).as_posix() for path in staging.rglob("*")
                if path.is_file() and path.suffix.lower() not in {".yaml", ".ckpt"}
            ]
            if unexpected:
                raise RuntimeError(
                    "VersBand's official HiFi-GAN folder contains non-asset files: "
                    + ", ".join(unexpected)
                )
            vocoder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / "config.yaml", vocoder / "config.yaml")
            for checkpoint in source.glob("model_ckpt_steps_*.ckpt"):
                shutil.copy2(checkpoint, vocoder / checkpoint.name)
        results["hifigan"] = str(vocoder)
    remaining = missing_versband_checkpoints(root)
    if remaining:
        raise RuntimeError("Downloaded VersBand assets are incomplete: " + ", ".join(remaining))
    return results


def _find_vocoder_folder(destination: Path) -> Path | None:
    candidates = sorted({
        path.parent for path in destination.rglob("config.yaml") if _complete_vocoder(path.parent)
    })
    return candidates[0] if len(candidates) == 1 else None


def resolve_versband_asset_paths(config: Any) -> None:
    flan, vocoder = managed_versband_paths(config.trainer.checkpoints_dir)
    if config.versband.text_encoder == VERSBAND_FLAN_REPO:
        config.versband.text_encoder = str(flan)
    if config.versband.vocoder_path is None:
        config.versband.vocoder_path = vocoder
