"""Checkpoint provisioning for SongComposer.

Two Apache-2.0 releases of the same InternLM2 7B, pinned by revision, every shard by the sha256 of its
LFS pointer. The checkpoint directory also carries the model's own Python code, which transformers
imports; `songcomposer_runtime.verify_model_code` checks those files by digest before any load.

`tokenizer.model` holds one NUL piece (index 354) that sentencepiece >= 0.2 refuses to load. After the
download is verified, that one piece is renamed to a placeholder - indices, scores and types unchanged,
so ids for any text without a NUL byte are unchanged - and the original is kept as
`tokenizer.model.orig`. Both digests are pinned.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

from huggingface_hub import snapshot_download

from arrietty.training.songcomposer_runtime import MODEL_CODE_SHA256, verify_model_code
from arrietty.assets.vendor import bundled_vendor_source

REPOS = {
    "songcomposer-sft": ("Mar2Ding/songcomposer_sft", "75d57fddaa46ed9a54546fb612c96bc0b1b79572"),
    "songcomposer-pretrain": ("Mar2Ding/songcomposer_pretrain", "495ac2e0b414f918aee3a81d64598d1d84b40895"),
}
SHARDS = {
    "songcomposer-sft": {
        "pytorch_model-00001-of-00002.bin": (9_989_249_697, "73bf71d79a533ee4658e7d5a4cfea70fc7899a619a3fbb5fc2ba4ead237fdda6"),
        "pytorch_model-00002-of-00002.bin": (6_704_975_684, "d3a3580ff23afd55743c71fc4c4a1439bc6bb0f9d9f5e34dcf862b5d43c88992"),
    },
    "songcomposer-pretrain": {
        "pytorch_model-00001-of-00002.bin": (9_989_249_697, "bd30a5c066cc4768561161e694192a7f34f6038162f7a54bd206b162d3600704"),
        "pytorch_model-00002-of-00002.bin": (6_704_975_684, "346c80dea3b8a35a14f4359d25642214ea0fedd0126ea5c429aed896d72b2580"),
    },
}
SMALL_FILES = (
    "config.json", "generation_config.json", "pytorch_model.bin.index.json", "added_tokens.json",
    "special_tokens_map.json", "tokenizer_config.json", "tokenizer.model",
    "modeling_internlm2.py", "configuration_internlm.py", "tokenization_internlm.py", "build_mlp.py",
)

TOKENIZER_ORIGINAL = (1_477_754, "f868398fc4e05ee1e8aeba95ddf18ddcc45b8bce55d5093bead5bbf80429b48b")
TOKENIZER_PATCHED = (1_477_775, "99c30ebad2bc61a9cfd1b7a56b03cc8f288bde6c8450fe778f79944df20b79c4")
NUL_PIECE_INDEX = 354
NUL_PLACEHOLDER = "<nul-byte-placeholder>"

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def missing_songcomposer_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    names = [*SMALL_FILES, *SHARDS[variant], "tokenizer.model.orig", "PROVENANCE.json"]
    missing = [name for name in names if not (target / name).is_file()]
    if missing:
        return missing
    try:
        verify_model_code(target, variant)
        provenance = json.loads((target / "PROVENANCE.json").read_text(encoding="utf-8"))
        reviewed = provenance["reviewed_model_code"]
        if reviewed != {
            "source": "installed:arrietty/_vendor/SongComposer",
            "sha256": MODEL_CODE_SHA256[variant],
        }:
            raise ValueError("reviewed model-code provenance differs")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return [*MODEL_CODE_SHA256[variant], "PROVENANCE.json"]
    return []


def publish_reviewed_model_code(directory: Path, variant: str) -> dict[str, str]:
    """Atomically replace remote Python modules with the reviewed installed copies."""
    if variant not in REPOS:
        raise ValueError(f"Unknown SongComposer variant: {variant}")
    target = Path(directory)
    if not target.is_dir() or target.is_symlink():
        raise RuntimeError(f"SongComposer checkpoint target is not a plain directory: {target}")
    bundled = bundled_vendor_source("songcomposer")
    if bundled is None or not bundled.is_dir() or bundled.is_symlink():
        raise RuntimeError("The installed reviewed SongComposer source bundle is unavailable")
    source_names = {
        "configuration_internlm.py": "configuration_internlm.py",
        "tokenization_internlm.py": "tokenization_internlm.py",
        "build_mlp.py": "build_mlp.py",
        "modeling_internlm2.py": (
            "sft/modeling_internlm2.py" if variant == "songcomposer-sft"
            else "pretrain/modeling_internlm2.py"
        ),
    }
    staged: list[tuple[Path, Path]] = []
    nonce = uuid.uuid4().hex
    try:
        for name, relative in source_names.items():
            source = bundled / relative
            expected = MODEL_CODE_SHA256[variant][name]
            if not source.is_file() or source.is_symlink() or _sha256(source) != expected:
                raise RuntimeError(f"Installed reviewed SongComposer module identity mismatch: {relative}")
            temporary = target / f".{name}.{nonce}.partial"
            destination = target / name
            with source.open("rb") as input_stream, temporary.open("xb") as output_stream:
                staged.append((temporary, destination))
                shutil.copyfileobj(input_stream, output_stream, 1 << 20)
                output_stream.flush()
                os.fsync(output_stream.fileno())
            if temporary.is_symlink() or _sha256(temporary) != expected:
                raise RuntimeError(f"Copied SongComposer module identity mismatch: {name}")
        for temporary, destination in staged:
            os.replace(temporary, destination)
        verify_model_code(target, variant)
    finally:
        for temporary, _destination in staged:
            if temporary.is_file() and not temporary.is_symlink():
                temporary.unlink()
    return dict(MODEL_CODE_SHA256[variant])


def patch_tokenizer(directory: Path) -> str:
    """Rename the NUL piece; the original stays beside it. Returns the patched digest."""
    from sentencepiece import SentencePieceProcessor
    from sentencepiece import sentencepiece_model_pb2 as spm_pb2

    path, original = directory / "tokenizer.model", directory / "tokenizer.model.orig"
    source = original if original.is_file() else path
    data = source.read_bytes()
    if (len(data), hashlib.sha256(data).hexdigest()) != TOKENIZER_ORIGINAL:
        raise RuntimeError(f"{source} is not the pinned SongComposer tokenizer.model")
    model = spm_pb2.ModelProto()
    model.ParseFromString(data)
    nul = [i for i, piece in enumerate(model.pieces) if "\x00" in piece.piece]
    if nul != [NUL_PIECE_INDEX]:
        raise RuntimeError(f"unexpected NUL pieces {nul}; refusing to patch a different vocabulary")
    model.pieces[NUL_PIECE_INDEX].piece = NUL_PLACEHOLDER
    patched = model.SerializeToString()
    if (len(patched), hashlib.sha256(patched).hexdigest()) != TOKENIZER_PATCHED:
        raise RuntimeError("patched tokenizer.model does not match the pinned patched digest")
    if not original.is_file():
        original.write_bytes(data)
    path.write_bytes(patched)
    processor = SentencePieceProcessor()
    processor.LoadFromSerializedProto(patched)
    if processor.PieceToId(NUL_PLACEHOLDER) != NUL_PIECE_INDEX:
        raise RuntimeError("the renamed piece did not keep its id")
    return TOKENIZER_PATCHED[1]


def download_songcomposer_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in REPOS:
        raise ValueError(f"Unknown SongComposer variant: {variant}")
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    # snapshot_download restores tokenizer.model when it differs from the Hub, so the patch always
    # runs after it, from the original.
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(target),
                      allow_patterns=[*SMALL_FILES, *SHARDS[variant]])
    verified = {}
    for name, (size, sha) in SHARDS[variant].items():
        path = target / name
        actual_size, actual_sha = path.stat().st_size, _sha256(path)
        if actual_size != size or actual_sha != sha:
            path.unlink()
            raise RuntimeError(f"{name} is {actual_size} bytes with sha256 {actual_sha}; pinned {size} and {sha}. Removed.")
        verified[name] = actual_sha
    reviewed_code = publish_reviewed_model_code(target, variant)
    (target / "tokenizer.model.orig").unlink(missing_ok=True)
    patched = patch_tokenizer(target)
    (target / "PROVENANCE.json").write_text(json.dumps({
        "repo_id": repo_id, "revision": revision, "sha256": verified,
        "reviewed_model_code": {
            "source": "installed:arrietty/_vendor/SongComposer",
            "sha256": reviewed_code,
        },
        "tokenizer_model": {"original_sha256": TOKENIZER_ORIGINAL[1], "patched_sha256": patched,
                            "patched_piece": NUL_PIECE_INDEX, "placeholder": NUL_PLACEHOLDER},
        "terms": "Apache-2.0",
    }, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "repo_id": repo_id, "revision": revision}
