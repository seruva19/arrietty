from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download

from arrietty.assets.audio_diffusion import _has_complete_weights

MUSTANGO_REPOS = {"mustango": "declare-lab/mustango", "mustango-pretrained": "declare-lab/mustango-pretrained"}
MUSTANGO_REVISIONS = {
    "mustango": "b3fdef6a5b387d89ad79a4d17e7bfc13313a63bf",
    "mustango-pretrained": "85a237b333a7d6b276f09eeb32ad848ea8767f4b",
}
FLAN_REPO, FLAN_REVISION = "google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
DEBERTA_REPO, DEBERTA_REVISION = "microsoft/deberta-v3-large", "64a8c8eab3e352a784c658aef62be1662607476f"
REQUIRED_FILES = (
    "configs/main_config.json", "configs/music_diffusion_model_config.json", "configs/vae_config.json",
    "configs/stft_config.json", "ldm/pytorch_model_ldm.bin", "vae/pytorch_model_vae.bin",
    "stft/pytorch_model_stft.bin", "beats/microsoft-deberta-v3-large.pt", "chords/flan-t5-large.bin",
)


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _valid_json(path: Path) -> bool:
    if not _nonempty(path): return False
    try: return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
    except (OSError, ValueError): return False


def _complete_flan(path: Path) -> bool:
    return (_valid_json(path / "config.json") and _has_complete_weights(path, diffusers_component=False)
            and _nonempty(path / "tokenizer_config.json") and _nonempty(path / "spiece.model"))


def _complete_deberta(path: Path) -> bool:
    return (_valid_json(path / "config.json") and _has_complete_weights(path, diffusers_component=False)
            and _nonempty(path / "tokenizer_config.json") and _nonempty(path / "spm.model"))


def shared_asset_paths(checkpoints_dir: Path) -> tuple[Path, Path]:
    shared = checkpoints_dir / "mustango_shared"
    return shared / "flan-t5-large", shared / "deberta-v3-large"


def missing_mustango_checkpoints(checkpoints_dir: Path, variant: str) -> list[str]:
    model_dir = checkpoints_dir / variant
    missing = [f"{variant}/{name}" for name in REQUIRED_FILES
               if not _nonempty(model_dir / name) or (name.endswith(".json") and not _valid_json(model_dir / name))]
    flan, deberta = shared_asset_paths(checkpoints_dir)
    if not _complete_flan(flan): missing.append("mustango_shared/flan-t5-large")
    if not _complete_deberta(deberta): missing.append("mustango_shared/deberta-v3-large")
    return missing


def download_mustango_checkpoints(checkpoints_dir: Path, variant: str) -> dict[str, str]:
    missing = missing_mustango_checkpoints(checkpoints_dir, variant)
    if not missing: return {}
    model_dir = checkpoints_dir / variant; model_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    if any(item.startswith(f"{variant}/") for item in missing):
        snapshot_download(repo_id=MUSTANGO_REPOS[variant], revision=MUSTANGO_REVISIONS[variant], repo_type="model",
                          local_dir=str(model_dir), cache_dir=str(checkpoints_dir / "hf_cache"))
        results["variant"] = str(model_dir)
    flan, deberta = shared_asset_paths(checkpoints_dir)
    if "mustango_shared/flan-t5-large" in missing:
        snapshot_download(repo_id=FLAN_REPO, revision=FLAN_REVISION, repo_type="model", local_dir=str(flan),
                          cache_dir=str(checkpoints_dir / "hf_cache"),
                          allow_patterns=["config.json", "generation_config.json", "model*.safetensors*", "pytorch_model*.bin*",
                                          "spiece.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"])
        results["flan_t5"] = str(flan)
    if "mustango_shared/deberta-v3-large" in missing:
        snapshot_download(repo_id=DEBERTA_REPO, revision=DEBERTA_REVISION, repo_type="model", local_dir=str(deberta),
                          cache_dir=str(checkpoints_dir / "hf_cache"),
                          allow_patterns=["config.json", "pytorch_model.bin", "model.safetensors", "spm.model",
                                          "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"])
        results["deberta"] = str(deberta)
    remaining = missing_mustango_checkpoints(checkpoints_dir, variant)
    if remaining: raise RuntimeError("Downloaded Mustango assets are incomplete: " + ", ".join(remaining))
    return results
