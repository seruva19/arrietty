from __future__ import annotations

import hashlib
import os
import stat
import time
import uuid
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download, snapshot_download

REPOS = {
    "diffrhythm-1_2": "ASLP-lab/DiffRhythm-1_2",
    "diffrhythm-1_2-full": "ASLP-lab/DiffRhythm-1_2-full",
}
MODEL_ASSETS = {
    "diffrhythm-1_2": (
        "ASLP-lab/DiffRhythm-1_2", "185bdeb80541b9260d266c5f041859017441f307",
        2_218_709_125, "3e819b317ce2cf1fb22f386d74f351b697204ec1f57f03edfe50dbca71cf0768",
    ),
    "diffrhythm-1_2-full": (
        "ASLP-lab/DiffRhythm-1_2-full", "2aea17a3cf7072e0933f15be3a01e762a5c7fbe9",
        2_219_500_168, "72a1215fda7b4117eb5314c6a4f00b1f9a9d0ca7c89e19bae10b73246a8f4993",
    ),
}
VAE_ASSET = (
    "ASLP-lab/DiffRhythm-vae", "74e2afacfd91dd1b96662c96dcef763c1258768b",
    624_520_127, "712693f27299937c6ccf1a6d6f1d9b45c7c8c11210d3b0cbb0f36181465ba29f",
)
G2P_ONNX_SHA256 = "8765d835ffdf9811c832d4dc7b6a552757aa8615c01d1184db716a50c20aebbc"
G2P_ONNX_SIZE = 76_583_333
G2P_DOWNLOAD_TIMEOUT_SECONDS = 120.0
G2P_ONNX_URL = (
    "https://raw.githubusercontent.com/ASLP-lab/DiffRhythm/"
    "28ad63c0f096fe2ee258bcabbcf081d5d9366afd/"
    "g2p/sources/g2p_chinese_model/poly_bert_model.onnx"
)
MUQ_ASSETS = {
    "mulan": ("OpenMuQ/MuQ-MuLan-large", "2e01c796b71dca71b45251384c04cd7b237c9020"),
    "audio": ("OpenMuQ/MuQ-large-msd-iter", "0562a57814f6f8bbd9fdea0a25921a2fce1a841a"),
    "text": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
}
MUQ_FILE_PINS = {
    "mulan": {
        "config.json": (847, "8fefc545ef87ecd9bcde7417dd03464370c48c321f36dcff20266a752079e468"),
        "pytorch_model.bin": (2_653_954_401, "d42ae3f7cb9b66759ee0089ddc70e2f28b130c2d8ba621457358272d32dd0444"),
    },
    "audio": {
        "config.json": (3_133, "237335ee27d8fb951ce778701a12a79e06c51ae636dd786f97e45f51ce532543"),
        "model.safetensors": (1_333_825_096, "273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6"),
    },
    "text": {
        "config.json": (615, "d66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579"),
        "model.safetensors": (1_115_567_652, "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb"),
        "sentencepiece.bpe.model": (5_069_051, "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"),
        "tokenizer.json": (9_096_718, "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c"),
        "tokenizer_config.json": (25, "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce"),
    },
}


def _valid_g2p_model(path: Path) -> bool:
    try:
        _reject_symlink_ancestors(path.parent)
    except RuntimeError:
        return False
    if path.is_symlink() or not path.is_file() or path.stat().st_size != G2P_ONNX_SIZE:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == G2P_ONNX_SHA256


def missing_diffrhythm_g2p(root: Path) -> list[str]:
    """Return the external G2P asset required by both DiffRhythm runtimes."""
    return [] if _valid_g2p_model(root / "g2p" / "poly_bert_model.onnx") else [
        "g2p/poly_bert_model.onnx"
    ]


def download_diffrhythm_g2p(root: Path) -> dict[str, str]:
    """Install the pinned polyphone model after verifying its complete bytes."""
    root = Path(os.path.abspath(root))
    _reject_symlink_ancestors(root)
    g2p_dir = root / "g2p"
    _reject_symlink_ancestors(g2p_dir)
    g2p = g2p_dir / "poly_bert_model.onnx"
    if _valid_g2p_model(g2p):
        return {}
    if g2p.exists() or g2p.is_symlink():
        raise RuntimeError(f"Refusing to replace invalid DiffRhythm G2P asset: {g2p}")
    g2p_dir.mkdir(parents=True, exist_ok=True)
    _reject_symlink_ancestors(g2p_dir)
    temporary = g2p_dir / f".poly_bert_model.{uuid.uuid4().hex}.onnx.part"
    digest = hashlib.sha256(); size = 0
    started = time.monotonic()
    stage_created = False
    try:
        with temporary.open("xb") as output:
            stage_created = True
            with urlopen(G2P_ONNX_URL, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > G2P_ONNX_SIZE:
                        raise RuntimeError("Downloaded DiffRhythm G2P model exceeds its pinned size")
                    if time.monotonic() - started > G2P_DOWNLOAD_TIMEOUT_SECONDS:
                        raise TimeoutError("DiffRhythm G2P download exceeded its time limit")
                    output.write(block); digest.update(block)
                if time.monotonic() - started > G2P_DOWNLOAD_TIMEOUT_SECONDS:
                    raise TimeoutError("DiffRhythm G2P download exceeded its time limit")
        if size != G2P_ONNX_SIZE or digest.hexdigest() != G2P_ONNX_SHA256:
            raise RuntimeError("Downloaded DiffRhythm G2P model failed its integrity check")
        try:
            os.link(temporary, g2p)
        except FileExistsError:
            if not _valid_g2p_model(g2p):
                raise RuntimeError(f"Concurrent DiffRhythm G2P publication is invalid: {g2p}")
    finally:
        if stage_created:
            temporary.unlink(missing_ok=True)
    return {"g2p": str(g2p)}


def _reject_symlink_ancestors(path: Path) -> None:
    """Reject links and Windows reparse points in existing lexical components."""
    current = path
    components = []
    while current != current.parent:
        components.append(current)
        current = current.parent
    components.append(current)
    for component in reversed(components):
        try:
            metadata = os.lstat(component)
        except FileNotFoundError:
            continue
        attributes = int(getattr(metadata, "st_file_attributes", 0))
        reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
        if stat.S_ISLNK(metadata.st_mode) or attributes & reparse_flag:
            raise RuntimeError(
                f"DiffRhythm G2P path must not contain links or reparse points: {component}"
            )


def _valid_exact_file(path: Path, expected: tuple[int, str]) -> bool:
    size, sha256 = expected
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == sha256


def _valid_muq_snapshot(path: Path, role: str) -> bool:
    return all(_valid_exact_file(path / filename, expected)
               for filename, expected in MUQ_FILE_PINS[role].items())


def missing_diffrhythm_muq(root: Path) -> list[str]:
    """Return MuQ roles whose complete exact-revision inventories are not valid."""
    return [f"muq/{role}" for role in MUQ_ASSETS
            if not _valid_muq_snapshot(root / "muq" / role, role)]


def download_diffrhythm_muq(root: Path) -> dict[str, str]:
    """Materialize only the exact MuQ inventories used by both runtimes."""
    results: dict[str, str] = {}
    for role, (repo_id, revision) in MUQ_ASSETS.items():
        destination = root / "muq" / role
        if _valid_muq_snapshot(destination, role):
            continue
        corrupt = [filename for filename, expected in MUQ_FILE_PINS[role].items()
                   if (destination / filename).exists()
                   and not _valid_exact_file(destination / filename, expected)]
        if corrupt:
            raise RuntimeError(
                f"Refusing to replace invalid DiffRhythm MuQ {role} assets: {', '.join(corrupt)}"
            )
        destination.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id, revision=revision, local_dir=str(destination),
            cache_dir=str(root / "hf_cache"), allow_patterns=list(MUQ_FILE_PINS[role]),
        )
        if not _valid_muq_snapshot(destination, role):
            raise RuntimeError(f"Downloaded DiffRhythm MuQ {role} snapshot is incomplete or invalid")
        results[f"muq_{role}"] = str(destination)
    return results


def missing_diffrhythm_checkpoints(root: Path, variant: str) -> list[str]:
    missing = []
    _, _, model_size, model_sha = MODEL_ASSETS[variant]
    if not _valid_exact_file(root / variant / "cfm_model.pt", (model_size, model_sha)):
        missing.append(f"{variant}/cfm_model.pt")
    _, _, vae_size, vae_sha = VAE_ASSET
    if not _valid_exact_file(root / "vae" / "vae_model.pt", (vae_size, vae_sha)):
        missing.append("vae/vae_model.pt")
    missing.extend(missing_diffrhythm_g2p(root))
    missing.extend(missing_diffrhythm_muq(root))
    return missing


def download_diffrhythm_checkpoints(root: Path, variant: str) -> dict[str, str]:
    root = Path(os.path.abspath(root)); _reject_symlink_ancestors(root)
    results = {}; model = root / variant; vae = root / "vae"
    model_repo, model_revision, model_size, model_sha = MODEL_ASSETS[variant]
    if _install_hf_asset(root, model / "cfm_model.pt", model_repo, model_revision,
                         "cfm_model.pt", (model_size, model_sha)):
        results["model"] = str(model)
    vae_repo, vae_revision, vae_size, vae_sha = VAE_ASSET
    if _install_hf_asset(root, vae / "vae_model.pt", vae_repo, vae_revision,
                         "vae_model.pt", (vae_size, vae_sha)):
        results["vae"] = str(vae)
    results.update(download_diffrhythm_g2p(root))
    results.update(download_diffrhythm_muq(root))
    return results


def _install_hf_asset(root: Path, target: Path, repo_id: str, revision: str,
                      filename: str, expected: tuple[int, str]) -> bool:
    """Copy one pinned cache object into place without replacing any existing target."""
    _reject_symlink_ancestors(target)
    if _valid_exact_file(target, expected):
        return False
    if target.exists() or target.is_symlink():
        raise RuntimeError(f"Refusing to replace invalid DiffRhythm asset: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_ancestors(target.parent)
    cache = root / "hf_cache"
    _reject_symlink_ancestors(cache)
    source = Path(hf_hub_download(
        repo_id=repo_id, filename=filename, revision=revision,
        cache_dir=str(cache),
    ))
    stage = target.parent / f".{target.name}.{uuid.uuid4().hex}.part"
    created = False
    try:
        size = 0
        with source.open("rb") as input_handle, stage.open("xb") as output_handle:
            created = True
            while block := input_handle.read(4 * 1024 * 1024):
                size += len(block)
                if size > expected[0]:
                    raise RuntimeError(f"Downloaded DiffRhythm asset exceeds its pinned size: {target}")
                output_handle.write(block)
        if not _valid_exact_file(stage, expected):
            raise RuntimeError(f"Downloaded DiffRhythm asset failed its integrity check: {target}")
        try:
            os.link(stage, target)
        except FileExistsError:
            try:
                _reject_symlink_ancestors(target)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Concurrent DiffRhythm asset publication is invalid: {target}"
                ) from exc
            if not _valid_exact_file(target, expected):
                raise RuntimeError(f"Concurrent DiffRhythm asset publication is invalid: {target}")
        if not _valid_exact_file(target, expected):
            raise RuntimeError(f"Installed DiffRhythm asset failed its integrity check: {target}")
    finally:
        if created:
            stage.unlink(missing_ok=True)
    return True
