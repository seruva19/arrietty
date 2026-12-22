"""Immutable release pins and provisioning for EleutherAI Aria."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SOURCE_REPO = ("EleutherAI/aria", "c2f67bc90b49335543c0249fe00fb84a9337faf8")
UTILS_REPO = ("EleutherAI/aria-utils", "4ed0749d2d70918610f03a5316bf283479ff9d09")
HF_REPO = "loubb/aria-medium-base"
HF_REVISION = "5a1ef36c5007ee10fbe57d61d96725a7244bd2b2"
TERMS = "Apache-2.0 source, MIDI tooling, and model weights"
BUNDLED_SOURCE_FILES = {
    "model.py": "edc44bb1d73d20defe1b7cddc1203580b46c65177101ffc2dcca492a25e11055",
    "inference/__init__.py": "67dea0f5b3ffcd4cd722f6b1ed5868b989e8d0b914c9417e4237a99679bcf355",
    "inference/model_cuda.py": "ff8c77cc5ffcd7dd5d65f78e0aa004c8e8b95be4f400a1c44192567693e4d176",
    "inference/sample_cuda.py": "dd4b68b05287ea0fa67e071e13d4762b618bc9bd07494192ccb8942dd8be6be9",
    "LICENSE": "1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6",
}
OVERRIDE_SOURCE_FILES = {
    "aria/model.py": "edc44bb1d73d20defe1b7cddc1203580b46c65177101ffc2dcca492a25e11055",
    "aria/inference/__init__.py": "67dea0f5b3ffcd4cd722f6b1ed5868b989e8d0b914c9417e4237a99679bcf355",
    "aria/inference/model_cuda.py": "8e7e243c3d656d3e3a0c70e0dd6baf395bc0999f403a60c8b8096a10f1620ace",
    "aria/inference/sample_cuda.py": "13239492348538978eb7a765d8abfe60441fb4a712af015a5ce53f4052f3d859",
}


@dataclass(frozen=True, slots=True)
class AriaAsset:
    filename: str
    sha256: str
    size: int | None

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{self.filename}"


ASSETS = {
    "medium-gen": AriaAsset(
        "model-gen.safetensors",
        "5e6b07ee2680f0044deea30da613d89b12e3e30d012d1812b388d6b8d8306c90",
        2_634_170_640,
    ),
    "medium-base": AriaAsset(
        "model.safetensors",
        "9057480d90c91e0b9000f365ceafcbd7e21cd1940dc4bb25f1bd328cbe26c28f",
        2_634_170_640,
    ),
}
FILES = ("model.safetensors", "model_config.json", "PROVENANCE.json")
MODEL_CONFIG = {
    "d_model": 1536,
    "n_heads": 24,
    "n_layers": 16,
    "ff_mult": 4,
    "drop_p": 0.0,
    "max_seq_len": 8192,
    "vocab_size": 17727,
    "grad_checkpoint": True,
}


def variant_dir(root: Path, variant: str = "medium-gen") -> Path:
    return Path(root) / variant


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_bundled_aria_source() -> Path:
    root = Path(__file__).resolve().parents[1] / "vendors" / "aria"
    for relative, expected in BUNDLED_SOURCE_FILES.items():
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"Bundled Aria source is incomplete: missing {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"Bundled Aria source changed: {relative} has sha256 {actual}; expected {expected}"
            )
    return root


def validate_aria_override_source(root: Path) -> Path:
    root = Path(root)
    for relative, expected in OVERRIDE_SOURCE_FILES.items():
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"Aria vendor_repo is incomplete: missing {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"Aria vendor_repo is not {SOURCE_REPO[0]}@{SOURCE_REPO[1]}: "
                f"{relative} has sha256 {actual}; expected {expected}"
            )
    return root


def validate_aria_asset(path: Path, variant: str) -> None:
    asset = ASSETS.get(variant)
    if asset is None:
        raise ValueError(f"Unknown Aria variant: {variant}")
    actual_size = path.stat().st_size
    actual_sha = sha256_file(path)
    if (asset.size is not None and actual_size != asset.size) or actual_sha != asset.sha256:
        expected_size = str(asset.size) if asset.size is not None else "the pinned artifact size"
        raise RuntimeError(
            f"Aria {variant} checkpoint is {actual_size} bytes with sha256 {actual_sha}; "
            f"expected {expected_size} and {asset.sha256}."
        )


def aria_provenance(variant: str) -> dict[str, object]:
    asset = ASSETS[variant]
    return {
        "repository": HF_REPO,
        "revision": HF_REVISION,
        "filename": asset.filename,
        "bytes": asset.size,
        "sha256": asset.sha256,
        "source": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}",
        "tokenizer_source": f"{UTILS_REPO[0]}@{UTILS_REPO[1]}",
        "tokenizer": "AbsTokenizer",
        "vocab_size": 17727,
        "terms": TERMS,
    }


def validate_aria_checkpoint(root: Path, variant: str) -> Path:
    target = variant_dir(root, variant)
    weights = target / "model.safetensors"
    config_path = target / "model_config.json"
    provenance_path = target / "PROVENANCE.json"
    for path in (weights, config_path, provenance_path):
        if not path.is_file():
            raise RuntimeError(f"Aria {variant} checkpoint is incomplete: missing {path.name}")
    validate_aria_asset(weights, variant)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Aria {variant} checkpoint metadata is unreadable") from exc
    if config != MODEL_CONFIG:
        raise RuntimeError(f"Aria {variant} model_config.json does not match the pinned architecture")
    expected = aria_provenance(variant)
    if provenance != expected:
        raise RuntimeError(f"Aria {variant} PROVENANCE.json does not match the pinned release identity")
    return target


def missing_aria_checkpoints(root: Path, variant: str) -> list[str]:
    if variant not in ASSETS:
        return [f"unsupported variant: {variant}"]
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_aria_checkpoints(root: Path, variant: str) -> dict[str, str]:
    asset = ASSETS.get(variant)
    if asset is None:
        raise ValueError(f"Unknown Aria variant: {variant}")
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    partial = target / f"{asset.filename}.download"
    try:
        with urllib.request.urlopen(asset.url, timeout=300) as response, partial.open("wb") as handle:  # noqa: S310
            shutil.copyfileobj(response, handle, 1 << 20)
        validate_aria_asset(partial, variant)
        partial.replace(target / "model.safetensors")
        (target / "model_config.json").write_text(json.dumps(MODEL_CONFIG, indent=2), encoding="utf-8")
        (target / "PROVENANCE.json").write_text(
            json.dumps(
                {
                    **aria_provenance(variant),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    finally:
        partial.unlink(missing_ok=True)
    return {"variant_dir": str(target), "source": asset.url}
