from __future__ import annotations

import json
from pathlib import Path
import re

from huggingface_hub import snapshot_download

from arrietty.assets.audioldm import (
    VARIANTS as EXACT_AUDIOLDM_VARIANTS,
    download_audioldm_assets,
    missing_audioldm_assets,
)
from arrietty.assets.audioldm2 import (
    VARIANTS as EXACT_AUDIOLDM2_VARIANTS,
    download_audioldm2_assets,
    missing_audioldm2_assets,
)

DIFFUSERS_REPOS = {
    "audioldm-s-full-v2": "cvssp/audioldm-s-full-v2",
    "audioldm-m-full": "cvssp/audioldm-m-full",
    "audioldm-l-full": "cvssp/audioldm-l-full",
    "audioldm2-full": "cvssp/audioldm2",
    "audioldm2-music-665k": "cvssp/audioldm2-music",
    "audioldm2-full-large-1150k": "cvssp/audioldm2-large",
}
TANGO_REPOS = {
    "tango": "declare-lab/tango",
    "tango-full": "declare-lab/tango-full",
    "tango-music-af-ft-mc": "declare-lab/tango-music-af-ft-mc",
    "tango2": "declare-lab/tango2",
    "tango2-full": "declare-lab/tango2-full",
}
TANGO_REVISIONS = {
    "tango": "5ed94b368f5a05993d20938dad1d5fbb832c4f7f",
    "tango-full": "28c2cd4451d772cf3f2ae4927669ad91e938ebca",
    "tango-music-af-ft-mc": "06019c8800144839172c353c857015ce5463224c",
    "tango2": "86d7260a578b8a51218d26f1ba4e8398eaac9761",
    "tango2-full": "b779f5a77c18e21b0c093bf4700e3ad743f6ef0b",
}
TANGO_REQUIRED_FILES = (
    "main_config.json", "vae_config.json", "stft_config.json",
    "pytorch_model_main.bin", "pytorch_model_vae.bin", "pytorch_model_stft.bin",
)
TANGO_FLAN_REPO = "google/flan-t5-large"
TANGO_FLAN_REVISION = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
TANGO_SCHEDULERS = {
    "sd2-community/stable-diffusion-2-1": "bb2154823665391b4fb29b0b9cf82a198964ee05",
}

_AUDIOLDM_COMPONENTS = {"scheduler", "text_encoder", "tokenizer", "unet", "vae", "vocoder"}
_AUDIOLDM2_COMPONENTS = _AUDIOLDM_COMPONENTS | {
    "feature_extractor", "language_model", "projection_model", "text_encoder_2", "tokenizer_2",
}
_WEIGHT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.(?:safetensors|bin)$")


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _valid_weight_index(index: Path, directory: Path) -> bool:
    if not _nonempty(index):
        return False
    try:
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        values = set(weight_map.values())
    except (AttributeError, OSError, KeyError, TypeError, ValueError):
        return False
    return bool(values) and all(
        _WEIGHT_NAME.fullmatch(str(value)) is not None
        and "/" not in str(value)
        and "\\" not in str(value)
        and _nonempty(directory / str(value))
        for value in values
    )


def _has_complete_weights(directory: Path, *, diffusers_component: bool) -> bool:
    stem = "diffusion_pytorch_model" if diffusers_component else "model"
    binary = "diffusion_pytorch_model.bin" if diffusers_component else "pytorch_model.bin"
    candidates = (
        (directory / f"{stem}.safetensors", False),
        (directory / f"{stem}.safetensors.index.json", True),
        (directory / binary, False),
        (directory / f"{binary}.index.json", True),
    )
    for path, indexed in candidates:
        if path.exists():
            return _valid_weight_index(path, directory) if indexed else _nonempty(path)
    return False


def _missing_diffusers_snapshot(directory: Path, variant: str) -> list[str]:
    marker = directory / "model_index.json"
    if not _nonempty(marker):
        return [f"{variant}/model_index.json"]
    try:
        index = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return [f"{variant}/model_index.json (invalid)"]
    if not isinstance(index, dict):
        return [f"{variant}/model_index.json (invalid)"]
    expected = _AUDIOLDM2_COMPONENTS if variant.startswith("audioldm2") else _AUDIOLDM_COMPONENTS
    missing: list[str] = []
    for component in sorted(expected):
        declaration = index.get(component)
        root = directory / component
        if not isinstance(declaration, list) or len(declaration) != 2 or not all(declaration):
            missing.append(f"{variant}/model_index.json ({component})")
            continue
        if component == "scheduler":
            if not _nonempty(root / "scheduler_config.json"):
                missing.append(f"{variant}/{component}/scheduler_config.json")
        elif component == "feature_extractor":
            if not _nonempty(root / "preprocessor_config.json"):
                missing.append(f"{variant}/{component}/preprocessor_config.json")
        elif component.startswith("tokenizer"):
            if not _nonempty(root / "tokenizer_config.json"):
                missing.append(f"{variant}/{component}/tokenizer_config.json")
            if not any(_nonempty(root / name) for name in ("tokenizer.json", "vocab.json", "spiece.model")):
                missing.append(f"{variant}/{component}/tokenizer data")
        else:
            if not _nonempty(root / "config.json"):
                missing.append(f"{variant}/{component}/config.json")
            if not _has_complete_weights(root, diffusers_component=component in {"projection_model", "unet", "vae"}):
                missing.append(f"{variant}/{component}/model weights")
    return missing


def missing_audio_diffusion_checkpoints(root: Path, variant: str) -> list[str]:
    if variant in EXACT_AUDIOLDM_VARIANTS:
        return missing_audioldm_assets(root, variant)
    if variant in EXACT_AUDIOLDM2_VARIANTS:
        return missing_audioldm2_assets(root, variant)
    directory = root / variant
    if variant not in TANGO_REPOS:
        return _missing_diffusers_snapshot(directory, variant)
    missing = []
    for name in TANGO_REQUIRED_FILES:
        path = directory / name
        if not _nonempty(path):
            missing.append(f"{variant}/{name}")
        elif name.endswith(".json"):
            try:
                valid = isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
            except (OSError, ValueError):
                valid = False
            if not valid:
                missing.append(f"{variant}/{name} (invalid)")
    shared = root / "tango_shared"
    flan = shared / "flan-t5-large"
    if not (_nonempty(flan / "config.json") and _has_complete_weights(flan, diffusers_component=False)
            and _nonempty(flan / "tokenizer_config.json") and _nonempty(flan / "spiece.model")):
        missing.append("tango_shared/flan-t5-large")
    main = directory / "main_config.json"
    if _nonempty(main):
        try:
            scheduler = json.loads(main.read_text(encoding="utf-8")).get("scheduler_name")
        except (AttributeError, OSError, ValueError):
            scheduler = None
        if scheduler in TANGO_SCHEDULERS:
            scheduler_dir = shared / "schedulers" / scheduler.replace("/", "--")
            if not _nonempty(scheduler_dir / "scheduler" / "scheduler_config.json"):
                missing.append(f"tango_shared/schedulers/{scheduler.replace('/', '--')}")
    return missing


def download_audio_diffusion_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant in EXACT_AUDIOLDM_VARIANTS:
        return download_audioldm_assets(root, variant)
    if variant in EXACT_AUDIOLDM2_VARIANTS:
        return download_audioldm2_assets(root, variant)
    directory = root / variant
    missing = missing_audio_diffusion_checkpoints(root, variant)
    if not missing:
        return {}
    directory.mkdir(parents=True, exist_ok=True)
    repo = TANGO_REPOS.get(variant) or DIFFUSERS_REPOS[variant]
    results: dict[str, str] = {}
    if variant not in TANGO_REPOS or any(item.startswith(f"{variant}/") for item in missing):
        revision = {"revision": TANGO_REVISIONS[variant]} if variant in TANGO_REPOS else {}
        snapshot_download(repo_id=repo, repo_type="model", local_dir=str(directory), **revision)
        results["variant"] = str(directory)
    if variant not in TANGO_REPOS:
        return results
    missing = missing_audio_diffusion_checkpoints(root, variant)
    shared = root / "tango_shared"
    flan = shared / "flan-t5-large"
    if "tango_shared/flan-t5-large" in missing:
        snapshot_download(
            repo_id=TANGO_FLAN_REPO, revision=TANGO_FLAN_REVISION, repo_type="model",
            local_dir=str(flan), cache_dir=str(root / "hf_cache"),
            allow_patterns=["config.json", "generation_config.json", "model*.safetensors*",
                            "pytorch_model*.bin*", "spiece.model", "tokenizer.json",
                            "tokenizer_config.json", "special_tokens_map.json"],
        )
        results["flan_t5"] = str(flan)
    main = directory / "main_config.json"
    config = json.loads(main.read_text(encoding="utf-8")) if _nonempty(main) else {}
    scheduler = config.get("scheduler_name")
    if scheduler in TANGO_SCHEDULERS:
        destination = shared / "schedulers" / scheduler.replace("/", "--")
        label = f"tango_shared/schedulers/{scheduler.replace('/', '--')}"
        if label in missing:
            snapshot_download(
                repo_id=scheduler, revision=TANGO_SCHEDULERS[scheduler], repo_type="model",
                local_dir=str(destination), cache_dir=str(root / "hf_cache"),
                allow_patterns=["scheduler/scheduler_config.json"],
            )
            results["scheduler"] = str(destination)
    remaining = missing_audio_diffusion_checkpoints(root, variant)
    if remaining:
        raise RuntimeError("Downloaded TANGO assets are incomplete: " + ", ".join(remaining))
    return results
