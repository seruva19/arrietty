"""Checkpoint provisioning for Pop2Piano.

The repository also carries the original Lightning `.ckpt` - the same weights in the
pre-conversion layout - which is skipped. Everything the transformers classes load is
in the flat files alongside it.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {
    "pop2piano-base": ("sweetcocoa/pop2piano", "142e8ed35614bcf77a3515b979e48ed528342349"),
}

ALLOW_PATTERNS = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "pytorch_model.bin",
)
IGNORE_PATTERNS = ("*.ckpt",)

FILES = ALLOW_PATTERNS

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_pop2piano_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_pop2piano_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target),
        allow_patterns=list(ALLOW_PATTERNS),
        ignore_patterns=list(IGNORE_PATTERNS),
    )
    return {"variant_dir": str(target), "repo_id": repo_id, "revision": revision}
