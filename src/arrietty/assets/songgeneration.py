"""Exact immutable checkpoint publication for SongGeneration.

The external model repositories declare their weight license as unknown. The
bundled SongGeneration source has separate non-commercial terms; this module
does not redistribute weights or infer a weight-license grant.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import urllib.request
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, BinaryIO

INVENTORIES = {'songgeneration_base': {'files': {'.gitattributes': (1519,
                                                      '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                                   'README.md': (28,
                                                 'c124ced0567b60b36b5ebf1a66eebd651c82333287e880e874502d64ab0ea208'),
                                   'config.yaml': (3349,
                                                   'd846b27d83a9ba33648d51fc5a2db451a89100b66b7007a91d701dfaf3fdf603'),
                                   'model.pt': (11318365872,
                                                '8763fc75e5db768c334a9fbadd08e2004eccb6e15156c76b4c2a3984f8fbb884')},
                         'repo_id': 'lglg666/SongGeneration-base',
                         'revision': '0730c1874831a6e7aca481be1fd9852c46be46cd'},
 'songgeneration_base_full': {'files': {'.gitattributes': (1519,
                                                           '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                                        'README.md': (28,
                                                      'c124ced0567b60b36b5ebf1a66eebd651c82333287e880e874502d64ab0ea208'),
                                        'config.yaml': (3351,
                                                        '1932a4b1e8e7396d825e077155cfa7494739ab8f1ab455e8a6fba95902174878'),
                                        'model.pt': (11318365836,
                                                     'ee3a2f0a38b5f99ee82b7e08406b50389407caaf3749bd11007c27ea1b6e0806')},
                              'repo_id': 'lglg666/SongGeneration-base-full',
                              'revision': '19ebdb6090e4df5c1e211ffb9588f9c8d98c9279'},
 'songgeneration_base_new': {'files': {'.gitattributes': (1519,
                                                          '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                                       'README.md': (28,
                                                     'c124ced0567b60b36b5ebf1a66eebd651c82333287e880e874502d64ab0ea208'),
                                       'config.yaml': (3349,
                                                       'd846b27d83a9ba33648d51fc5a2db451a89100b66b7007a91d701dfaf3fdf603'),
                                       'model.pt': (11318365836,
                                                    '4ba918b85a34acc9a5fab564e5120eb8588add2d20337040f8a61fd1dbae46ca')},
                             'repo_id': 'lglg666/SongGeneration-base-new',
                             'revision': '6f5da44b2ec38c5599d475d16cbe89c1af858284'},
 'songgeneration_large': {'files': {'.gitattributes': (1519,
                                                       '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                                    'README.md': (28,
                                                  'c124ced0567b60b36b5ebf1a66eebd651c82333287e880e874502d64ab0ea208'),
                                    'config.yaml': (3352,
                                                    '6fbcb212f5bc98dc8a09a0a6be4aea3f1b13098c25a60b0672046f3c3428f641'),
                                    'model.pt': (20489347676,
                                                 'cce9120765bae326d568fb39bf0cb20b6ccc983024ce42e358aa7e04532986d4')},
                          'repo_id': 'lglg666/SongGeneration-large',
                          'revision': '75e20435b1cc7f97339f453c84ae5cffba58f5ea'},
 'songgeneration_runtime': {'files': {'ckpt/encode-s12k.pt': (3957949089,
                                                              'e250df56b035f74c1f66f15133f4c78f664d70fa0b09aa9a752b7871bb58c02f'),
                                      'ckpt/model_1rvq/model_2_fixed.safetensors': (4704507596,
                                                                                    '339a16956b859a82defc02bfd32c3744d11ff942065f6ec9306dfd4400d62110'),
                                      'ckpt/model_septoken/model_2.safetensors': (4808167708,
                                                                                  '430b7c1c245722fbe3893cd621b3d4a90076404596e9fb1ce987a4a0f2a4fc6f'),
                                      'ckpt/models--lengyue233--content-vec-best/.no_exist/c0b9ba13db21beaa4053faae94c102ebe326fd68/model.safetensors': (0,
                                                                                                                                                         'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
                                      'ckpt/models--lengyue233--content-vec-best/.no_exist/c0b9ba13db21beaa4053faae94c102ebe326fd68/model.safetensors.index.json': (0,
                                                                                                                                                                    'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
                                      'ckpt/models--lengyue233--content-vec-best/blobs/5186a71b15933aca2d9942db95e1aff02642d1f0': (1388,
                                                                                                                                   '2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b'),
                                      'ckpt/models--lengyue233--content-vec-best/blobs/d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e': (378342945,
                                                                                                                                                           'd8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e'),
                                      'ckpt/models--lengyue233--content-vec-best/refs/main': (40,
                                                                                              '819e16afac87b230b4126b4c2b16d9bed88da9aff9dd61ce490962153ac73a34'),
                                      'ckpt/models--lengyue233--content-vec-best/snapshots/c0b9ba13db21beaa4053faae94c102ebe326fd68/config.json': (1388,
                                                                                                                                                   '2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b'),
                                      'ckpt/models--lengyue233--content-vec-best/snapshots/c0b9ba13db21beaa4053faae94c102ebe326fd68/pytorch_model.bin': (378342945,
                                                                                                                                                         'd8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e'),
                                      'ckpt/vae/autoencoder_music_1320k.ckpt': (674920616,
                                                                                '10ccb6c83613781ad32e998a90597ba7eb9292911a224598da1fd53728eb4cd3'),
                                      'ckpt/vae/stable_audio_1920_vae.json': (3613,
                                                                              '5cd2859efe00bc2b0f6f9bdac738ad11822a36473d6d810427b60efd057c538b'),
                                      'third_party/Qwen2-7B/LICENSE': (11343,
                                                                       '832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'),
                                      'third_party/Qwen2-7B/README.md': (4601,
                                                                         '310d17f6409b7ccfadc402d5ab7157151cdcb99706043248fe06a6ca5bd27f41'),
                                      'third_party/Qwen2-7B/config.json': (664,
                                                                           'd318b49c4a29771e259d93053084eb752f5bfe69c20c4f2e041bd1017884f810'),
                                      'third_party/Qwen2-7B/generation_config.json': (138,
                                                                                      '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8'),
                                      'third_party/Qwen2-7B/merges.txt': (1671839,
                                                                          '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
                                      'third_party/Qwen2-7B/tokenizer.json': (7028015,
                                                                              'f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8'),
                                      'third_party/Qwen2-7B/tokenizer_config.json': (1289,
                                                                                     '80d64fccf954f022eb43b7425eb45a133cbb92c76a5f24d4cea6dbe3d45548d9'),
                                      'third_party/Qwen2-7B/vocab.json': (2776833,
                                                                          'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
                                      'third_party/demucs/ckpt/htdemucs.pth': (168138881,
                                                                               'e4378974c3df2fbcf872d2aeb32218e4de376799494579655775a375d09931c2'),
                                      'third_party/demucs/ckpt/htdemucs.yaml': (21,
                                                                                '97c29b48bd9957b0425fa1a691a2ac37506645f44b2615df877746b605006527'),
                                      'tools/new_auto_prompt.pt': (14959842,
                                                                   '616dbe27c99ac8ce7447423b6baa102f8c19d35e35d9020f32ad27e9a52134e7')},
                            'repo_id': 'lglg666/SongGeneration-Runtime',
                            'revision': 'cc258cc694a63114c61684cc26d0583b8ad777d0'},
 'songgeneration_v2_large': {'files': {'.gitattributes': (1519,
                                                          '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                                       'README.md': (28,
                                                     'c124ced0567b60b36b5ebf1a66eebd651c82333287e880e874502d64ab0ea208'),
                                       'config.yaml': (3352,
                                                       '14a991bd7342b9dde348e6324afd44b5c6ecb1db8d0ed4d2dbe666b220b04c59'),
                                       'model.pt': (12899965446,
                                                    'dc763aa9a76a22a87597c2faf9a51c24d13349ac754699b37e9068b483639def')},
                             'repo_id': 'lglg666/SongGeneration-v2-large',
                             'revision': '115805364ad74479fb3764fe65970c92faeb1a5a'}}

VARIANT_KEYS = frozenset(key for key in INVENTORIES if key != "songgeneration_runtime")
RUNTIME_KEY = "songgeneration_runtime"
PROVENANCE_FILE = "SONGGENERATION_ASSETS.json"
_FORMAT = "arrietty-songgeneration-assets-v1"
AUTO_PROMPT_SOURCE = {
    "kind": "git_lfs",
    "repository": "https://github.com/syang1993/SongGeneration",
    "revision": "b1b03ec93a38ae4a566ad8a22010f51dd49cb803",
    "path": "tools/new_auto_prompt.pt",
    "url": (
        "https://media.githubusercontent.com/media/syang1993/SongGeneration/"
        "b1b03ec93a38ae4a566ad8a22010f51dd49cb803/tools/new_auto_prompt.pt"
    ),
}
EXTERNAL_FILE_SOURCES = {
    (RUNTIME_KEY, AUTO_PROMPT_SOURCE["path"]): AUTO_PROMPT_SOURCE,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_link(path: Path) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    reparse = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return stat.S_ISLNK(metadata.st_mode) or bool(int(getattr(metadata, "st_file_attributes", 0)) & reparse)


def _assert_ancestors_unlinked(path: Path) -> None:
    current = Path(os.path.abspath(path))
    for component in (current, *current.parents):
        if _is_link(component):
            raise RuntimeError(f"SongGeneration path contains a link or reparse point: {component}")


def _regular_files(root: Path) -> set[str]:
    result: set[str] = set()
    for current, directories, files in os.walk(root, followlinks=False):
        directories.sort(); files.sort()
        base = Path(current)
        for name in directories:
            if _is_link(base / name):
                raise RuntimeError(f"SongGeneration inventory contains a linked directory: {base / name}")
        for name in files:
            path = base / name
            if _is_link(path) or not path.is_file():
                raise RuntimeError(f"SongGeneration inventory contains a non-regular file: {path}")
            result.add(path.relative_to(root).as_posix())
    return result


def _provenance(key: str, nonce: str) -> dict[str, Any]:
    inventory = INVENTORIES[key]
    record = {
        "format": _FORMAT,
        "publication_nonce": nonce,
        "inventory_key": key,
        "repository": inventory["repo_id"],
        "revision": inventory["revision"],
        "files": {name: {"bytes": pin[0], "sha256": pin[1]} for name, pin in inventory["files"].items()},
        "weight_license": "unknown",
        "distribution": "Downloaded from the official immutable repository; not redistributed by Arrietty.",
    }
    external = {
        name: dict(source)
        for (inventory_key, name), source in EXTERNAL_FILE_SOURCES.items()
        if inventory_key == key
    }
    if external:
        record["external_sources"] = external
    return record


def verify_songgeneration_inventory(root: Path, key: str) -> dict[str, str]:
    if key not in INVENTORIES:
        raise ValueError(f"Unknown SongGeneration inventory: {key}")
    root = Path(root)
    _assert_ancestors_unlinked(root)
    if not root.is_dir() or _is_link(root):
        raise RuntimeError(f"SongGeneration inventory directory is absent or linked: {root}")
    inventory = INVENTORIES[key]
    expected = set(inventory["files"]) | {PROVENANCE_FILE}
    actual = _regular_files(root)
    if actual != expected:
        raise RuntimeError(f"SongGeneration exact inventory differs: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    for name, (size, digest) in inventory["files"].items():
        path = root / name
        if path.stat().st_size != size or _sha256(path) != digest:
            raise RuntimeError(f"SongGeneration pinned file mismatch: {name}")
    record = json.loads((root / PROVENANCE_FILE).read_text(encoding="utf-8"))
    nonce = record.get("publication_nonce")
    if not isinstance(nonce, str) or len(nonce) != 32 or set(nonce) - set("0123456789abcdef"):
        raise RuntimeError("SongGeneration provenance nonce is invalid")
    if record != _provenance(key, nonce):
        raise RuntimeError("SongGeneration provenance differs from the exact inventory")
    return {"inventory": key, "root": str(root), "repo_id": inventory["repo_id"], "revision": inventory["revision"]}


def missing_songgeneration_inventory(root: Path, key: str) -> list[str]:
    try:
        verify_songgeneration_inventory(root, key)
    except (OSError, RuntimeError, ValueError) as exc:
        return [f"SongGeneration exact {key} inventory: {exc}"]
    return []


@contextmanager
def _verified_download(repo_id: str, revision: str, name: str, size: int, digest: str):
    from huggingface_hub import hf_hub_download
    returned = Path(hf_hub_download(repo_id=repo_id, revision=revision, filename=name, repo_type="model"))
    source_path = returned.resolve(strict=True)
    _assert_ancestors_unlinked(source_path.parent)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(source_path, flags)
    stream = os.fdopen(descriptor, "rb")
    try:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
            raise RuntimeError(f"SongGeneration downloaded file size differs: {name}")
        actual = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 22), b""):
            actual.update(block)
        if actual.hexdigest() != digest:
            raise RuntimeError(f"SongGeneration downloaded file digest differs: {name}")
        current = os.lstat(source_path)
        if _is_link(source_path) or (current.st_dev, current.st_ino) != (metadata.st_dev, metadata.st_ino):
            raise RuntimeError(f"SongGeneration downloaded path changed during verification: {name}")
        stream.seek(0)
        yield stream
    finally:
        stream.close()


@contextmanager
def _verified_git_lfs_download(url: str, name: str, size: int, digest: str):
    request = urllib.request.Request(url, headers={"User-Agent": "arrietty-songgeneration-assets/1"})
    with urllib.request.urlopen(request) as response, tempfile.TemporaryFile(mode="w+b") as stream:
        actual = hashlib.sha256()
        total = 0
        for block in iter(lambda: response.read(1 << 22), b""):
            total += len(block)
            if total > size:
                raise RuntimeError(f"SongGeneration downloaded file size differs: {name}")
            actual.update(block)
            stream.write(block)
        if total != size:
            raise RuntimeError(f"SongGeneration downloaded file size differs: {name}")
        if actual.hexdigest() != digest:
            raise RuntimeError(f"SongGeneration downloaded file digest differs: {name}")
        stream.flush()
        stream.seek(0)
        yield stream


@contextmanager
def _verified_inventory_download(
    key: str, repo_id: str, revision: str, name: str, size: int, digest: str,
):
    source = EXTERNAL_FILE_SOURCES.get((key, name))
    if source is None:
        with _verified_download(repo_id, revision, name, size, digest) as stream:
            yield stream
        return
    if source.get("kind") != "git_lfs":
        raise RuntimeError(f"Unsupported SongGeneration external source for {name}")
    with _verified_git_lfs_download(str(source["url"]), name, size, digest) as stream:
        yield stream


@contextmanager
def _windows_stage(stage: Path, identity: tuple[int, int], directories=()):
    from arrietty.training.acestep_cache_selected_assets import _windows_directory

    with ExitStack() as locks:
        locks.enter_context(_windows_directory(stage))
        info = stage.lstat()
        if (info.st_dev, info.st_ino) != identity:
            raise RuntimeError("SongGeneration staging identity changed")
        parent = stage
        for component in directories:
            parent /= component
            parent.mkdir(exist_ok=True)
            locks.enter_context(_windows_directory(parent))
        yield parent


def _open_stage_file(stage: Path, relative: str, identity: tuple[int, int]) -> int:
    parts = tuple(relative.split("/"))
    if not parts or Path(relative).is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise RuntimeError(f"Unsafe SongGeneration inventory path: {relative}")
    if os.name == "nt":
        devices = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
        devices.update(prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³")
        if ("\\" in relative or Path(relative).drive
                or any(":" in part or part.rstrip(" .") != part or part.split(".")[0].rstrip().upper() in devices
                       for part in parts)
                or stage.resolve() not in stage.joinpath(*parts).resolve().parents):
            raise RuntimeError(f"Unsafe SongGeneration inventory path: {relative}")
        with _windows_stage(stage, identity, parts[:-1]) as parent:
            return os.open(parent / parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_BINARY)
    directory = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(directory)
        if (metadata.st_dev, metadata.st_ino) != identity:
            raise RuntimeError("SongGeneration staging identity changed before file creation")
        for component in parts[:-1]:
            try:
                os.mkdir(component, mode=0o700, dir_fd=directory)
            except FileExistsError:
                pass
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory); directory = child
        return os.open(
            parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600, dir_fd=directory,
        )
    finally:
        os.close(directory)


def _copy_held(source: BinaryIO, stage: Path, relative: str, identity: tuple[int, int]) -> None:
    descriptor = _open_stage_file(stage, relative, identity)
    with os.fdopen(descriptor, "wb") as output:
        shutil.copyfileobj(source, output, 1 << 22)
        output.flush(); os.fsync(output.fileno())


def _write_stage_json(
    stage: Path, relative: str, payload: dict[str, Any], identity: tuple[int, int],
) -> None:
    descriptor = _open_stage_file(stage, relative, identity)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())


def _unlink_stage_file(stage: Path, name: str, identity: tuple[int, int]) -> None:
    if os.name == "nt":
        with _windows_stage(stage, identity):
            (stage / name).unlink()
        return
    directory = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(directory)
        if (metadata.st_dev, metadata.st_ino) != identity:
            raise RuntimeError("SongGeneration staging identity changed before marker removal")
        os.unlink(name, dir_fd=directory)
    finally:
        os.close(directory)


def _rename_noreplace(parent_fd: int | None, source: Path, destination: Path) -> None:
    if os.name == "nt":
        from arrietty.assets.musicgen_style import _rename_noreplace as move

        return move(source, destination)
    if not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("Automatic SongGeneration publication requires Linux O_DIRECTORY and O_NOFOLLOW")
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        raise RuntimeError("Automatic SongGeneration publication requires renameat2(RENAME_NOREPLACE)")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(parent_fd, os.fsencode(source.name), parent_fd, os.fsencode(destination.name), 1) != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(destination)
        raise OSError(error, os.strerror(error), str(destination))


def _secure_publication_supported() -> bool:
    if os.name == "nt":
        try:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            return hasattr(os, "O_BINARY") and all(hasattr(kernel, name) for name in (
                "CreateFileW", "CloseHandle", "MoveFileExW",
            ))
        except (AttributeError, OSError):
            return False
    if not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        return False
    try:
        return getattr(ctypes.CDLL(None), "renameat2", None) is not None
    except OSError:
        return False


def _owned_stage(stage: Path, nonce: str, device: int, inode: int) -> bool:
    try:
        metadata = os.lstat(stage)
        marker = stage / ".songgeneration-stage.json"
        record = json.loads(marker.read_text(encoding="utf-8"))
        return (not _is_link(stage) and stat.S_ISDIR(metadata.st_mode)
                and (metadata.st_dev, metadata.st_ino) == (device, inode)
                and record == {"format": _FORMAT, "publication_nonce": nonce, "state": "staging"})
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False


def publish_songgeneration_inventory(root: Path, key: str) -> dict[str, str]:
    if key not in INVENTORIES:
        raise ValueError(f"Unknown SongGeneration inventory: {key}")
    root = Path(root).absolute()
    _assert_ancestors_unlinked(root.parent)
    if root.exists() or root.is_symlink():
        return verify_songgeneration_inventory(root, key)
    if not _secure_publication_supported():
        raise RuntimeError(
            "Automatic SongGeneration publication requires Windows directory locks and MoveFileExW or Linux O_DIRECTORY, "
            "O_NOFOLLOW, and renameat2(RENAME_NOREPLACE)"
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    _assert_ancestors_unlinked(root.parent)
    with ExitStack() as locks:
        parent_fd = None
        if os.name == "nt":
            from arrietty.training.acestep_cache_selected_assets import _windows_directory

            for parent in reversed(root.parents):
                if parent.name:
                    locks.enter_context(_windows_directory(parent))
        else:
            parent_fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            locks.callback(os.close, parent_fd)
        return _publish_inventory(root, key, parent_fd)


def _publish_inventory(root: Path, key: str, parent_fd: int | None) -> dict[str, str]:
    nonce = uuid.uuid4().hex
    stage = root.parent / f".{root.name}.songgeneration-{nonce}"
    marker = stage / ".songgeneration-stage.json"
    published = False
    identity: os.stat_result | None = None
    try:
        stage.mkdir(mode=0o700)
        identity = os.lstat(stage)
        _write_stage_json(
            stage, marker.name,
            {"format": _FORMAT, "publication_nonce": nonce, "state": "staging"},
            (identity.st_dev, identity.st_ino),
        )
        inventory = INVENTORIES[key]
        for name, (size, digest) in inventory["files"].items():
            if not _owned_stage(stage, nonce, identity.st_dev, identity.st_ino):
                raise RuntimeError("SongGeneration staging identity changed")
            with _verified_inventory_download(
                key, inventory["repo_id"], inventory["revision"], name, size, digest,
            ) as source:
                _copy_held(source, stage, name, (identity.st_dev, identity.st_ino))
            copied = stage / name
            if copied.stat().st_size != size or _sha256(copied) != digest:
                raise RuntimeError(f"SongGeneration copied file mismatch: {name}")
        _write_stage_json(
            stage, PROVENANCE_FILE, _provenance(key, nonce),
            (identity.st_dev, identity.st_ino),
        )
        _unlink_stage_file(stage, marker.name, (identity.st_dev, identity.st_ino))
        verify_songgeneration_inventory(stage, key)
        if not _owned_stage_for_publication(stage, key, nonce, identity.st_dev, identity.st_ino):
            raise RuntimeError("SongGeneration staging identity changed before publication")
        try:
            _rename_noreplace(parent_fd, stage, root)
            published = True
        except FileExistsError:
            verify_songgeneration_inventory(root, key)
        return verify_songgeneration_inventory(root, key)
    finally:
        if not published and (stage.exists() or stage.is_symlink()):
            if identity is None or not _owned_stage_for_cleanup(
                stage, key, nonce, identity.st_dev, identity.st_ino,
            ):
                raise RuntimeError(f"Refusing to remove unowned SongGeneration staging path: {stage}")
            shutil.rmtree(stage)


def _owned_stage_for_publication(stage: Path, key: str, nonce: str, device: int, inode: int) -> bool:
    try:
        metadata = os.lstat(stage)
        if _is_link(stage) or not stat.S_ISDIR(metadata.st_mode) or (metadata.st_dev, metadata.st_ino) != (device, inode):
            return False
        record = json.loads((stage / PROVENANCE_FILE).read_text(encoding="utf-8"))
        return record == _provenance(key, nonce)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False


def _owned_stage_for_cleanup(stage: Path, key: str, nonce: str, device: int, inode: int) -> bool:
    try:
        metadata = os.lstat(stage)
        empty_owned = (
            not _is_link(stage)
            and stat.S_ISDIR(metadata.st_mode)
            and (metadata.st_dev, metadata.st_ino) == (device, inode)
            and not any(stage.iterdir())
        )
    except OSError:
        empty_owned = False
    return (empty_owned or _owned_stage(stage, nonce, device, inode)
            or _owned_stage_for_publication(stage, key, nonce, device, inode))


def publish_songgeneration_assets(checkpoints_dir: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_KEYS:
        raise ValueError(f"Unknown SongGeneration variant: {variant}")
    checkpoints_dir = Path(checkpoints_dir)
    variant_result = publish_songgeneration_inventory(checkpoints_dir / variant, variant)
    runtime_result = publish_songgeneration_inventory(checkpoints_dir / RUNTIME_KEY, RUNTIME_KEY)
    return {"variant": variant_result["root"], "runtime": runtime_result["root"],
            "repo_id": variant_result["repo_id"], "revision": variant_result["revision"]}
