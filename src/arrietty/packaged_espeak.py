"""Configure the optional packaged eSpeak NG library before phonemizer backends."""
from __future__ import annotations

import importlib
import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path

from arrietty.config_base import ConfigError

# The bundled 0.2.4 POSIX library has a 160-byte path_home buffer, including NUL.
_DATA_PATH_BYTES = 159
_DATA_COPIES: dict[str, tuple[tempfile.TemporaryDirectory, Path]] = {}
_DATA_LOCK = threading.Lock()


def _data_manifest(root: Path) -> dict[str, tuple[int, str]]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("Packaged eSpeak data must not contain symbolic links")
        if path.is_file():
            content = path.read_bytes()
            result[path.relative_to(root).as_posix()] = (
                len(content), hashlib.sha256(content).hexdigest()
            )
        elif not path.is_dir():
            raise RuntimeError("Packaged eSpeak data contains a non-regular entry")
    return result


def _short_data_path(data: Path) -> Path:
    if len(os.fsencode(data)) <= _DATA_PATH_BYTES:
        return data
    with _DATA_LOCK:
        key = str(data.resolve())
        if key in _DATA_COPIES:
            return _DATA_COPIES[key][1]
        # TMPDIR may itself be too deep. A private directory directly under the
        # platform temporary root avoids retaining a writable shared alias.
        candidates = [Path(tempfile.gettempdir())]
        if os.name == "posix" and Path("/tmp") not in candidates:
            candidates.append(Path("/tmp"))
        for parent in candidates:
            if len(os.fsencode(parent / ("arrietty-espeak-" + "x" * 8) / "data")) > _DATA_PATH_BYTES:
                continue
            try:
                temporary = tempfile.TemporaryDirectory(prefix="arrietty-espeak-", dir=parent)
            except OSError:
                continue
            try:
                root = Path(temporary.name)
                os.chmod(root, 0o700)
                destination = root / "data"
                expected = _data_manifest(data)
                if not expected:
                    raise RuntimeError("Packaged eSpeak data is empty")
                shutil.copytree(data, root / "partial", symlinks=False)
                if _data_manifest(root / "partial") != expected or _data_manifest(data) != expected:
                    raise RuntimeError("Packaged eSpeak data changed during the verified copy")
                (root / "partial").rename(destination)
                if len(os.fsencode(destination)) > _DATA_PATH_BYTES:
                    raise RuntimeError("Temporary eSpeak data path exceeds the native limit")
                # Keep the directory alive while any wrapper can still use it.
                _DATA_COPIES[key] = (temporary, destination)
                return destination
            except BaseException:
                temporary.cleanup()
                raise
        raise RuntimeError("A short writable temporary directory is required for packaged eSpeak data")


def configure_packaged_espeak() -> dict[str, str]:
    """Select the declared loader's library and language data without host setup."""
    try:
        loader = importlib.import_module("espeakng_loader")
        wrapper = importlib.import_module("phonemizer.backend.espeak.wrapper").EspeakWrapper
        library = Path(loader.get_library_path())
        data = Path(loader.get_data_path())
        if not library.is_file() or not data.is_dir():
            raise RuntimeError("Packaged eSpeak NG library or language data is missing")
        data = _short_data_path(data)
        wrapper.set_library(str(library))
        wrapper.set_data_path(str(data))
    except Exception as exc:
        raise ConfigError(
            "Packaged eSpeak NG is unavailable; the backend requires "
            "phonemizer>=3.4 and espeakng-loader==0.2.4. "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return {"library": str(library), "data": str(data)}
