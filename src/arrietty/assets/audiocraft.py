from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {
    "jasco-chords-drums-400M": "facebook/jasco-chords-drums-400M",
    "jasco-chords-drums-1B": "facebook/jasco-chords-drums-1B",
    "magnet-small-10secs": "facebook/magnet-small-10secs",
    "magnet-medium-10secs": "facebook/magnet-medium-10secs",
    "magnet-small-30secs": "facebook/magnet-small-30secs",
    "magnet-medium-30secs": "facebook/magnet-medium-30secs",
    "musicgen-style": "facebook/musicgen-style",
    "audiogen-medium": "facebook/audiogen-medium",
}

# Immutable revisions for additional family checkpoints.
REVISIONS = {
    "audiogen-medium": "1277dd7dfd8fa57a205a70acc5de0ee90804502f",
    "jasco-chords-drums-400M": "3ea0c25218ff419fd3744575a3b8da5f71378884",
    "jasco-chords-drums-1B": "8a75cf3165c0b18350a0e64170abdbd2aeec4d8c",
}


def missing_audiocraft_checkpoints(root: Path, variant: str) -> list[str]:
    directory = root / variant
    return [f"{variant}/{name}" for name in ("state_dict.bin", "compression_state_dict.bin")
            if not (directory / name).is_file()]


def download_audiocraft_checkpoints(root: Path, variant: str) -> dict[str, str]:
    directory = root / variant
    if not missing_audiocraft_checkpoints(root, variant):
        return {}
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPOS[variant], revision=REVISIONS.get(variant), local_dir=str(directory),
                      allow_patterns=["state_dict.bin", "compression_state_dict.bin", "*.json", "*.pkl"])
    return {"variant": str(directory)}
