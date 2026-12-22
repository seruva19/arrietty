from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download, snapshot_download

from arrietty.checkpoint_catalog import (
    OPENMUSIC_CHECKPOINT,
    OPENMUSIC_CLAP_FILE,
    OPENMUSIC_CLAP_REPO,
    OPENMUSIC_FLAN_REPO,
    OPENMUSIC_REPO,
    OPENMUSIC_REVISION,
    OPENMUSIC_ROBERTA_REPO,
)
from arrietty.assets.audio_diffusion import _has_complete_weights

OPENMUSIC_AUXILIARY_DRIVE_ID = "1T6EnuAHIc8ioeZ9kB1OZ_WGgwXAVGOZS"
OPENMUSIC_FLAN_REVISION = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
OPENMUSIC_ROBERTA_REVISION = "c8b8a37ce3afa8b16a98ff5d0016c157a16ef432"
OPENMUSIC_CLAP_REVISION = "4226474e38defca6fc9272a7848bb7b0355ccd7a"
OPENMUSIC_CLAP_SHA256 = "51c68f12f9d7ea25fdaaccf741ec7f81e93ee594455410f3bca4f47f88d8e006"


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _valid_json(path: Path) -> bool:
    if not _nonempty(path): return False
    try: return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
    except (OSError, ValueError): return False


def _complete_flan(path: Path) -> bool:
    return (_valid_json(path / "config.json") and _has_complete_weights(path, diffusers_component=False)
            and _nonempty(path / "tokenizer_config.json") and _nonempty(path / "spiece.model"))


def _complete_roberta(path: Path) -> bool:
    return (_valid_json(path / "config.json") and _has_complete_weights(path, diffusers_component=False)
            and _nonempty(path / "tokenizer_config.json") and _nonempty(path / "vocab.json")
            and _nonempty(path / "merges.txt"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def _valid_clap(path: Path) -> bool:
    return _nonempty(path) and _sha256(path) == OPENMUSIC_CLAP_SHA256


def download_openmusic_checkpoints(checkpoints_dir: Path) -> dict[str, str]:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    qa_dir = checkpoints_dir / "qa_mdt"
    qa_dir.mkdir(parents=True, exist_ok=True)
    if not _nonempty(qa_dir / OPENMUSIC_CHECKPOINT):
        hf_hub_download(
            repo_id=OPENMUSIC_REPO, revision=OPENMUSIC_REVISION,
            filename=OPENMUSIC_CHECKPOINT, local_dir=str(qa_dir),
        )
        results["qa_mdt"] = str(qa_dir / OPENMUSIC_CHECKPOINT)
    flan = checkpoints_dir / "flan-t5-large"
    if not _complete_flan(flan):
        snapshot_download(repo_id=OPENMUSIC_FLAN_REPO, revision=OPENMUSIC_FLAN_REVISION, repo_type="model",
                          local_dir=str(flan), allow_patterns=["config.json", "model*.safetensors*", "pytorch_model*.bin*",
                          "spiece.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"])
        results["flan-t5-large"] = str(flan)
    roberta = checkpoints_dir / "roberta-base"
    if not _complete_roberta(roberta):
        snapshot_download(repo_id=OPENMUSIC_ROBERTA_REPO, revision=OPENMUSIC_ROBERTA_REVISION, repo_type="model",
                          local_dir=str(roberta), allow_patterns=["config.json", "model*.safetensors*", "pytorch_model*.bin*",
                          "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"])
        results["roberta-base"] = str(roberta)
    clap = checkpoints_dir / f"clap_{OPENMUSIC_CLAP_FILE}"
    if not _valid_clap(clap):
        downloaded = Path(hf_hub_download(
            repo_id=OPENMUSIC_CLAP_REPO, revision=OPENMUSIC_CLAP_REVISION, filename=OPENMUSIC_CLAP_FILE,
            local_dir=str(checkpoints_dir),
        ))
        downloaded.replace(clap)
        if not _valid_clap(clap):
            raise RuntimeError("Downloaded OpenMusic CLAP checkpoint does not match the published SHA-256")
        results["clap"] = str(clap)
    if not _has_hifigan(checkpoints_dir):
        _download_official_auxiliary_bundle(checkpoints_dir)
        results["hifi-gan"] = str(checkpoints_dir / "hifi-gan")
    remaining = missing_openmusic_checkpoints(checkpoints_dir)
    if remaining:
        raise RuntimeError("Downloaded OpenMusic assets are incomplete: " + ", ".join(remaining))
    return results


def missing_openmusic_checkpoints(checkpoints_dir: Path) -> list[str]:
    checks = {
        f"qa_mdt/{OPENMUSIC_CHECKPOINT}": checkpoints_dir / "qa_mdt" / OPENMUSIC_CHECKPOINT,
    }
    missing = [name for name, path in checks.items() if not _nonempty(path)]
    if not _complete_flan(checkpoints_dir / "flan-t5-large"): missing.append("flan-t5-large (complete model and tokenizer)")
    if not _complete_roberta(checkpoints_dir / "roberta-base"): missing.append("roberta-base (complete model and tokenizer)")
    if not _valid_clap(checkpoints_dir / f"clap_{OPENMUSIC_CLAP_FILE}"): missing.append(f"clap_{OPENMUSIC_CLAP_FILE} (published SHA-256)")
    if not _has_hifigan(checkpoints_dir):
        missing.append("hifi-gan/hifigan_16k_64bins.{json,ckpt}")
    return missing


def _has_hifigan(checkpoints_dir: Path) -> bool:
    base = checkpoints_dir / "hifi-gan" / "hifigan_16k_64bins"
    return _valid_json(base.with_suffix(".json")) and _nonempty(base.with_suffix(".ckpt"))


def _download_official_auxiliary_bundle(checkpoints_dir: Path) -> None:
    import gdown

    archive = checkpoints_dir / "openmusic_auxiliary_download"
    downloaded = gdown.download(id=OPENMUSIC_AUXILIARY_DRIVE_ID, output=str(archive), quiet=False, fuzzy=True)
    if not downloaded:
        raise RuntimeError("OpenMusic's official auxiliary checkpoint download failed")
    source = Path(downloaded)
    try:
        extract_archive_safely(source, checkpoints_dir)
        _normalize_official_bundle(checkpoints_dir)
    finally:
        source.unlink(missing_ok=True)
    if not _has_hifigan(checkpoints_dir):
        raise RuntimeError("OpenMusic's official auxiliary bundle did not contain the 16 kHz HiFi-GAN files")


def _rejects_member(name: str, destination: Path) -> str | None:
    """Return a reason when an archive member would escape ``destination``."""
    if not name or name.startswith("/") or name.startswith("\\"):
        return f"absolute member path: {name!r}"
    candidate = PurePosixPath(name.replace("\\", "/"))
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        return f"traversing member path: {name!r}"
    if len(name) > 1 and name[1] == ":":
        return f"drive-qualified member path: {name!r}"
    resolved = (destination / Path(*candidate.parts)).resolve()
    root = destination.resolve()
    if resolved != root and root not in resolved.parents:
        return f"member escapes the destination: {name!r}"
    return None


def extract_archive_safely(source: Path, destination: Path) -> None:
    """Extract a downloaded tar/zip bundle, refusing members that escape ``destination``.

    Third-party archives are untrusted input: ``shutil.unpack_archive`` happily
    writes ``../`` members and tar symlinks outside the target directory.
    """
    destination.mkdir(parents=True, exist_ok=True)
    # A tar member is itself a PyTorch ZIP checkpoint, so zipfile can
    # misidentify the outer extensionless tar by finding its central directory.
    if tarfile.is_tarfile(source):
        with tarfile.open(source) as archive:
            for member in archive.getmembers():
                reason = _rejects_member(member.name, destination)
                if reason is not None:
                    raise RuntimeError(f"OpenMusic's auxiliary bundle has an unsafe entry - {reason}")
                if not (member.isfile() or member.isdir()):
                    raise RuntimeError(
                        "OpenMusic's auxiliary bundle has an unsafe entry - "
                        f"only regular files and directories are allowed: {member.name!r}"
                    )
            if hasattr(tarfile, "data_filter"):
                archive.extractall(str(destination), filter="data")
            else:  # Python 3.10/3.11 without extraction filters: the manual check above stands in.
                archive.extractall(str(destination))
        return
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                reason = _rejects_member(name, destination)
                if reason is not None:
                    raise RuntimeError(f"OpenMusic's auxiliary bundle has an unsafe entry - {reason}")
            archive.extractall(str(destination))
        return
    raise RuntimeError("OpenMusic's official auxiliary bundle is not a supported archive")


def _normalize_official_bundle(checkpoints_dir: Path) -> None:
    """Adapt AudioLDM's flat checkpoints.tar layout to OpenMusic's offset file."""
    extracted = checkpoints_dir / "checkpoints"
    hifigan_dir = checkpoints_dir / "hifi-gan"
    hifigan_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".json", ".ckpt"):
        source = extracted / f"hifigan_16k_64bins{suffix}"
        target = hifigan_dir / source.name
        if source.is_file() and not target.is_file():
            shutil.move(str(source), str(target))
