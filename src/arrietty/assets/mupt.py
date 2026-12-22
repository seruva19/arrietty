from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

# The vocabulary and merge tables live in the checkpoint, and `tokenization_mupt.py`
# supplies the merge logic Arrietty reuses, so both are required downloads. The
# Megatron artefact (`model_optim_rng.pt`) is not fetched because the Transformers
# runtime does not consume its optimizer and RNG state.
REPOS = {
    "mupt-190m": ("m-a-p/MuPT-v0-8192-190M", "be1a482466b67e81a41383ffbdd5ea40ea12fea3"),
    "mupt-550m": ("m-a-p/MuPT-v0-8192-550M", "fed9824fc94e5ab0ce8be0f2c7fae0942aa04209"),
    "mupt-1.97b": ("m-a-p/MuPT-v0-8192-1.97B", "d49c80a4394546a27c7885efd3d59e51cc65e635"),
}

FILES = (
    "config.json",
    "generation_config.json",
    "pytorch_model.bin",
    "tokenization_mupt.py",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_mupt_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_mupt_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target),
        allow_patterns=list(FILES),
    )
    return {"variant_dir": str(target), "repo_id": repo_id, "revision": revision}
