"""Immutable external encoder snapshots for the released MuseGran variants."""

from __future__ import annotations

import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download


# Files required by the actual author constructors, not optional model-card
# metadata or the separate 14B StructPlanner base.
COMPONENTS = {
    "t5-base": {
        "repo": "google-t5/t5-base",
        "revision": "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
        "files": {
            "config.json": (1_208, "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033"),
            "model.safetensors": (891_646_390, "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4"),
            "spiece.model": (791_656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
            "tokenizer.json": (1_389_353, "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
        },
    },
    "qwen-embedding": {
        "repo": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "files": {
            "config.json": (727, "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9"),
            "model.safetensors": (1_191_586_416, "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
            "tokenizer.json": (11_423_705, "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
            "tokenizer_config.json": (9_706, "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"),
            "vocab.json": (2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        },
    },
    "glap": {
        "repo": "mispeech/GLAP",
        "revision": "79b13014511e2d5628cb57c4712a90edd19cebbd",
        "files": {
            "__init__.py": (119, "a46ebec2e90d4941c861f9d8b086fc016d56fdeed874e8af2b3501ebd07adddb"),
            "config.json": (609, "bb3cf4cdd1e16ca02a497d8e198808b042159ae480584205957dc6d509bf50cb"),
            "configuration_glap.py": (1_635, "9fb623f5be62e70967ecb8f8c8a49981313b28156b0a0fb4cdf51f4f07d88cb9"),
            "model.safetensors": (3_422_036_400, "ee8fd92bba30d03b4c31c624739b1599a222506f0e045cde7cb51c34e3223864"),
            "modeling_glap.py": (29_858, "c3aac580c92f28ac198c306deb5fa7b12b6390fbc2928b71f1760680d8ee6b43"),
            "sentencepiece.source.256000.model": (4_852_054, "14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a"),
        },
    },
}


def required_components(variant: str) -> tuple[str, ...]:
    if variant == "musegran-qo":
        return ("t5-base",)
    if variant == "musegran-co":
        return ("t5-base", "qwen-embedding", "glap")
    raise ValueError(f"Unknown MuseGran variant: {variant}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_musegran_components(root: Path, variant: str) -> dict[str, Path]:
    root = Path(root)
    paths: dict[str, Path] = {}
    invalid = []
    for name in required_components(variant):
        directory = root / name
        for filename, (size, digest) in COMPONENTS[name]["files"].items():
            path = directory / filename
            if not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
                invalid.append(f"{name}/{filename}")
        paths[name] = directory
    if invalid:
        raise RuntimeError("MuseGran component integrity failure: " + ", ".join(invalid))
    return paths


def download_musegran_components(root: Path, variant: str) -> dict[str, Path]:
    root = Path(root)
    for name in required_components(variant):
        spec = COMPONENTS[name]
        snapshot_download(
            repo_id=spec["repo"], revision=spec["revision"],
            local_dir=root / name,
            allow_patterns=list(spec["files"]),
            token=False,
        )
    return verify_musegran_components(root, variant)
