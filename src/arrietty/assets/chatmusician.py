"""Checkpoint provisioning for ChatMusician.

MIT weights, ungated. The instruction-tuned repo ships safetensors; the base repo ships only
pickled `.bin` shards, which transformers loads with `weights_only`. Both carry the same
SentencePiece model. The slow tokenizer is used because upstream's preprocessing does
(`use_fast=False`), so `tokenizer.json` is not fetched. Shard digests are the LFS pointers
at the pinned revisions and are checked after download.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

TOKENIZER_FILES = ("config.json", "generation_config.json", "tokenizer.model", "tokenizer_config.json",
                   "special_tokens_map.json", "added_tokens.json")
TOKENIZER_SHA256 = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"

REPOS = {
    "chatmusician": ("m-a-p/ChatMusician", "cd8064911f26cd6701561eb733319adfa88383df"),
    "chatmusician-base": ("m-a-p/ChatMusician-Base", "49ca840fe0b9949ee0ad9b4f8c98456a1c4818b9"),
}

SHARDS = {
    "chatmusician": {
        "model.safetensors.index.json": None,
        "model-00001-of-00002.safetensors": (9_976_570_304, "7bd49680e096abfabd609ecb11dd0fb8a9e07387d99258b4fee64dc17129afc3"),
        "model-00002-of-00002.safetensors": (3_500_294_472, "f9684322efbc4d2ce646ba73d8c12eecd13a875a7c59aa6cac37dc3bb7857849"),
    },
    "chatmusician-base": {
        "pytorch_model.bin.index.json": None,
        "pytorch_model-00001-of-00002.bin": (9_976_620_609, "d94e37fe9777b378a28c2e2401b3a70dc228fd06abfed01ebebe0727a75e46e5"),
        "pytorch_model-00002-of-00002.bin": (3_500_311_262, "102691012c3a02ef6a66e388175d48970201d01c79f022fbae06a0ae23df2b93"),
    },
}

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def _files(variant: str) -> list[str]:
    return [*TOKENIZER_FILES, *SHARDS[variant]]


def missing_chatmusician_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    missing = [name for name in _files(variant) if not (target / name).is_file()]
    if not (target / "PROVENANCE.json").is_file():
        missing.append("PROVENANCE.json")
    return missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download_chatmusician_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in REPOS:
        raise ValueError(f"Unknown ChatMusician variant: {variant}")
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(target), allow_patterns=_files(variant))

    expected = {name: pin for name, pin in SHARDS[variant].items() if pin is not None}
    expected["tokenizer.model"] = (None, TOKENIZER_SHA256)
    verified = {}
    for name, (size, sha) in expected.items():
        path = target / name
        actual_size, actual_sha = path.stat().st_size, _sha256(path)
        if (size is not None and actual_size != size) or actual_sha != sha:
            path.unlink()
            raise RuntimeError(f"{name} is {actual_size} bytes with sha256 {actual_sha}; the pinned LFS pointer "
                               f"says {size} and {sha}. Removed.")
        verified[name] = actual_sha
    (target / "PROVENANCE.json").write_text(
        json.dumps({"repo_id": repo_id, "revision": revision, "sha256": verified, "terms": "MIT"}, indent=2),
        encoding="utf-8",
    )
    return {"variant_dir": str(target), "repo_id": repo_id, "revision": revision}
