from __future__ import annotations

import hashlib
import io
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import stat
import tempfile
from typing import Callable
import urllib.request
import zipfile

from arrietty.config_base import ConfigError


POS_ARCHIVE_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/taggers/averaged_perceptron_tagger.zip"
POS_ARCHIVE_SIZE = 2_526_731
POS_ARCHIVE_SHA256 = "e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9"
POS_MEMBER = "averaged_perceptron_tagger/averaged_perceptron_tagger.pickle"
POS_MODEL_SIZE = 6_138_625
POS_MODEL_SHA256 = "25a5a19c7ced7b2bac3831da5bc0afcc2c34e5dd01cd4f361bb799949a696238"
POS_RELATIVE_PATH = Path("_shared/songbloom/nltk/averaged_perceptron_tagger.pickle")
_BUNDLED_POS = (
    Path(__file__).resolve().parents[1] / "vendors/songbloom/g2p/cn_zh_g2p/nltk_data/taggers"
    / "averaged_perceptron_tagger/averaged_perceptron_tagger.pickle"
)


def verify_pos_model(path: Path) -> Path:
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size != POS_MODEL_SIZE:
            raise ValueError("missing file or unexpected size")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != POS_MODEL_SHA256:
            raise ValueError("digest mismatch")
    except (OSError, ValueError) as exc:
        raise ConfigError(f"SongBloom POS model is missing or does not match the pinned asset: {path}") from exc
    return path.resolve()


def find_pos_model(checkpoints_dir: Path, override: Path | None = None) -> Path | None:
    if override is not None:
        return verify_pos_model(override)
    managed = Path(checkpoints_dir) / POS_RELATIVE_PATH
    if managed.is_symlink():
        raise ConfigError(f"SongBloom managed POS model must not be a symlink: {managed}")
    for candidate in (managed, _BUNDLED_POS):
        if candidate.exists():
            return verify_pos_model(candidate)
    return None


@contextmanager
def songbloom_pos_context(config):
    path = find_pos_model(config.trainer.checkpoints_dir, config.songbloom.pos_model_path)
    if path is None:
        raise ConfigError("SongBloom POS model is missing; provide songbloom.pos_model_path or prepare checkpoints")
    # lyric_common imports this package as a top-level module, not via arrietty.vendors.
    from cn_zh_g2p.safe_pos import pos_model_context

    with pos_model_context(path):
        yield


def with_songbloom_pos(function):
    @wraps(function)
    def wrapped(config, *args, **kwargs):
        with songbloom_pos_context(config):
            return function(config, *args, **kwargs)
    return wrapped


def _offline_requested() -> bool:
    return any(os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"} for name in (
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
    ))


def _download_archive(cancel_requested: Callable[[], bool] | None) -> bytes:
    if _offline_requested():
        raise ConfigError("SongBloom POS asset download is unavailable in offline mode")
    data = bytearray()
    with urllib.request.urlopen(POS_ARCHIVE_URL, timeout=30) as response:
        while True:
            if cancel_requested is not None and cancel_requested():
                raise ConfigError("SongBloom POS asset download was cancelled")
            chunk = response.read(min(64 * 1024, POS_ARCHIVE_SIZE + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > POS_ARCHIVE_SIZE:
                raise ConfigError("SongBloom POS archive exceeds its pinned size")
    if len(data) != POS_ARCHIVE_SIZE or hashlib.sha256(data).hexdigest() != POS_ARCHIVE_SHA256:
        raise ConfigError("SongBloom POS archive does not match its pinned size and digest")
    return bytes(data)


def _verified_archive_member(archive: bytes, cancel_requested: Callable[[], bool] | None = None) -> bytes:
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            infos = source.infolist()
            allowed = {"averaged_perceptron_tagger/", POS_MEMBER}
            if len(infos) != 2 or {info.filename for info in infos} != allowed:
                raise ValueError("unexpected or duplicate archive members")
            member = source.getinfo(POS_MEMBER)
            mode = member.external_attr >> 16
            if (member.is_dir() or member.file_size != POS_MODEL_SIZE
                    or (stat.S_IFMT(mode) not in {0, stat.S_IFREG})):
                raise ValueError("unexpected POS model member type or size")
            data = bytearray()
            with source.open(member) as stream:
                while True:
                    if cancel_requested is not None and cancel_requested():
                        raise ConfigError("SongBloom POS asset preparation was cancelled")
                    chunk = stream.read(min(64 * 1024, POS_MODEL_SIZE + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) > POS_MODEL_SIZE:
                        raise ValueError("POS model member exceeds its pinned size")
            if len(data) != POS_MODEL_SIZE or hashlib.sha256(data).hexdigest() != POS_MODEL_SHA256:
                raise ValueError("POS model member digest mismatch")
            return bytes(data)
    except ConfigError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ConfigError("SongBloom POS archive has an invalid pinned member") from exc


def provision_pos_model(
    checkpoints_dir: Path,
    override: Path | None = None,
    *,
    allow_download: bool = False,
    cancel_requested: Callable[[], bool] | None = None,
) -> tuple[Path, bool]:
    existing = find_pos_model(checkpoints_dir, override)
    if existing is not None:
        return existing, False
    if not allow_download:
        raise ConfigError("SongBloom POS model is missing; provide songbloom.pos_model_path or enable checkpoint downloads")
    if _offline_requested():
        raise ConfigError("SongBloom POS asset download is unavailable in offline mode")

    destination = Path(checkpoints_dir) / POS_RELATIVE_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    from arrietty.backend_environments import _backend_install_lock
    from arrietty.assets.musicgen_style import _rename_noreplace

    with _backend_install_lock(destination.parent, "songbloom-pos", cancel_requested=cancel_requested):
        existing = find_pos_model(checkpoints_dir, override)
        if existing is not None:
            return existing, False
        payload = _verified_archive_member(_download_archive(cancel_requested), cancel_requested)
        if cancel_requested is not None and cancel_requested():
            raise ConfigError("SongBloom POS asset download was cancelled")
        fd, temp_name = tempfile.mkstemp(prefix=".songbloom-pos-", dir=destination.parent)
        temp = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                for offset in range(0, len(payload), 64 * 1024):
                    if cancel_requested is not None and cancel_requested():
                        raise ConfigError("SongBloom POS asset preparation was cancelled")
                    stream.write(payload[offset:offset + 64 * 1024])
                stream.flush()
                os.fsync(stream.fileno())
            if cancel_requested is not None and cancel_requested():
                raise ConfigError("SongBloom POS asset preparation was cancelled")
            try:
                _rename_noreplace(temp, destination)
            except FileExistsError:
                if destination.is_symlink():
                    raise ConfigError(f"SongBloom managed POS model must not be a symlink: {destination}")
                return verify_pos_model(destination), False
        finally:
            temp.unlink(missing_ok=True)
        return verify_pos_model(destination), True
