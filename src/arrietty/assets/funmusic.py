"""Immutable first-party FunMusic checkpoint manifests and verification."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import uuid
from pathlib import Path

from arrietty.backend_environments import _rename_directory_noreplace
from arrietty.config_base import ConfigError

ASSETS = json.loads(r'''
{
  "InspireMusic-Base": {
    "repo": "iic/InspireMusic",
    "revision": "244f5623d3bf7f51de22a7b820a00da99dfd0b53",
    "files": {
      "config.json": [
        659,
        "168aa1bd401abc3bc262ba15ba4e499627a8b4e006e9d050b47c22de20660185"
      ],
      "flow.pt": [
        306402045,
        "274801d494a510956c58c0cfea56d20b790265be1574618fc68b296d82971985"
      ],
      "inspiremusic.yaml": [
        5817,
        "940493a4187d09e7b17e7e159135932052f0ab069a9e8d7db7c9c57895d2f87e"
      ],
      "llm.pt": [
        2006352049,
        "97a9ceabe2d6ccdbaef154aedb85c2c6cfc71fe309bb31c9b911b742a7424553"
      ],
      "merges.txt": [
        946577,
        "7311febff87d7b4a78c3543f6ef06e8ef5f6baa25c1fdbb134851aa868588ad3"
      ],
      "music_tokenizer/config.json": [
        882,
        "1e6d6740d8ee6c18b59e322d407cd7bcdc9936054271d2f4d49dd7e5f6c5d181"
      ],
      "music_tokenizer/model.pt": [
        537087507,
        "ba71efdc50378baf9776d607eb11566907c3810e6f221c316719c02591135626"
      ],
      "tokenizer_config.json": [
        1287,
        "482bd979881423375ca5414e4e0d94cd7c5349dbb17fffd46b4d36d71e62a1bc"
      ],
      "vocab.json": [
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      ],
      "wavtokenizer/config.yaml": [
        4123,
        "ba4ea53468bc6db25f43847163e11ddfaed71d67320cf619433612d8e1b5a4f3"
      ],
      "wavtokenizer/model.pt": [
        1754883448,
        "65dc00edbd293c0b4de81045648688207e5e69f1c32025beaaba0eb273fa851c"
      ]
    }
  },
  "InspireMusic-Base-24kHz": {
    "repo": "iic/InspireMusic-Base-24kHz",
    "revision": "b970c32f3f587e47b65cfbe960210d0bd8f2ad88",
    "files": {
      "config.json": [
        659,
        "168aa1bd401abc3bc262ba15ba4e499627a8b4e006e9d050b47c22de20660185"
      ],
      "flow.pt": [
        306402045,
        "274801d494a510956c58c0cfea56d20b790265be1574618fc68b296d82971985"
      ],
      "inspiremusic.yaml": [
        5641,
        "e6ef3744da6dc34797cf6ffc99af63df068adf28a77655e41454a9ba89a57e43"
      ],
      "llm.pt": [
        2006352049,
        "97a9ceabe2d6ccdbaef154aedb85c2c6cfc71fe309bb31c9b911b742a7424553"
      ],
      "merges.txt": [
        946577,
        "7311febff87d7b4a78c3543f6ef06e8ef5f6baa25c1fdbb134851aa868588ad3"
      ],
      "music_tokenizer/config.json": [
        882,
        "1e6d6740d8ee6c18b59e322d407cd7bcdc9936054271d2f4d49dd7e5f6c5d181"
      ],
      "music_tokenizer/model.pt": [
        254691363,
        "08d26564f725b5b4a38d0c9ea3d8d5e7df42173f15eeb4453930c2bfb93ef783"
      ],
      "tokenizer_config.json": [
        1287,
        "482bd979881423375ca5414e4e0d94cd7c5349dbb17fffd46b4d36d71e62a1bc"
      ],
      "vocab.json": [
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      ],
      "wavtokenizer/config.yaml": [
        4123,
        "ba4ea53468bc6db25f43847163e11ddfaed71d67320cf619433612d8e1b5a4f3"
      ],
      "wavtokenizer/model.pt": [
        1754883448,
        "65dc00edbd293c0b4de81045648688207e5e69f1c32025beaaba0eb273fa851c"
      ]
    }
  },
  "InspireMusic-1.5B": {
    "repo": "iic/InspireMusic-1.5B",
    "revision": "4c64dcb074bbfb153d698584f7216948f1fe1933",
    "files": {
      "config.json": [
        684,
        "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77"
      ],
      "flow.pt": [
        306396789,
        "b3a58f28ac60b6771690c87bc0461325bb9b071975b20e520b33f61f0fcb7687"
      ],
      "inspiremusic.yaml": [
        5631,
        "ab8d5a009ce2dbb91f507b97769ae3b73d6353b2e4a6878fe82dd39d30639e50"
      ],
      "llm.pt": [
        6226587828,
        "bf4e62c50ee1c3e4c6e25803342d49a0a5e03d0792c11fb89190d6f6002bb3c1"
      ],
      "merges.txt": [
        1671839,
        "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
      ],
      "music_tokenizer/config.json": [
        914,
        "d4f180b8b5a045be86f2bddcffa8f7dda5a6c7e0500019a113554023221ad0bb"
      ],
      "music_tokenizer/model.pt": [
        537087507,
        "ba71efdc50378baf9776d607eb11566907c3810e6f221c316719c02591135626"
      ],
      "tokenizer_config.json": [
        7228,
        "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9"
      ],
      "tokenizer.json": [
        7031645,
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
      ],
      "vocab.json": [
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      ],
      "wavtokenizer/config.yaml": [
        4126,
        "18c94d0f4264a9ce9d448fcec80252113b232f858b86f74b331235807bea50fe"
      ],
      "wavtokenizer/model.pt": [
        1754883448,
        "65dc00edbd293c0b4de81045648688207e5e69f1c32025beaaba0eb273fa851c"
      ]
    }
  },
  "InspireMusic-1.5B-24kHz": {
    "repo": "iic/InspireMusic-1.5B-24kHz",
    "revision": "8a0cfba106e823d5a2939501f76cd4d32225f84e",
    "files": {
      "config.json": [
        684,
        "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77"
      ],
      "flow.pt": [
        306402045,
        "274801d494a510956c58c0cfea56d20b790265be1574618fc68b296d82971985"
      ],
      "inspiremusic.yaml": [
        5643,
        "b70a98657ccf1b472f87135ded46f3eaca01c682bce36f9e763777fdbb77cf41"
      ],
      "llm.pt": [
        6226587828,
        "bf4e62c50ee1c3e4c6e25803342d49a0a5e03d0792c11fb89190d6f6002bb3c1"
      ],
      "merges.txt": [
        1671839,
        "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
      ],
      "music_tokenizer/config.json": [
        882,
        "1e6d6740d8ee6c18b59e322d407cd7bcdc9936054271d2f4d49dd7e5f6c5d181"
      ],
      "music_tokenizer/model.pt": [
        254691363,
        "08d26564f725b5b4a38d0c9ea3d8d5e7df42173f15eeb4453930c2bfb93ef783"
      ],
      "tokenizer_config.json": [
        7228,
        "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9"
      ],
      "vocab.json": [
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      ],
      "wavtokenizer/config.yaml": [
        4123,
        "ba4ea53468bc6db25f43847163e11ddfaed71d67320cf619433612d8e1b5a4f3"
      ],
      "wavtokenizer/model.pt": [
        1754883448,
        "65dc00edbd293c0b4de81045648688207e5e69f1c32025beaaba0eb273fa851c"
      ]
    }
  },
  "InspireMusic-1.5B-Long": {
    "repo": "iic/InspireMusic-1.5B-Long",
    "revision": "3c604bcfd68f8effce8dde30d9a42aa3e6326981",
    "files": {
      "config.json": [
        684,
        "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77"
      ],
      "flow.pt": [
        306396789,
        "b3a58f28ac60b6771690c87bc0461325bb9b071975b20e520b33f61f0fcb7687"
      ],
      "inspiremusic.yaml": [
        5641,
        "6eeacaaeff27d116d268d2610cde602420e9697312a9f3d766c0683e87f78245"
      ],
      "llm.pt": [
        6226588239,
        "0f78e470893e3d6affe5e0b15210af79d16c2ed676f7a7dc4690723bec65696c"
      ],
      "merges.txt": [
        1671839,
        "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
      ],
      "music_tokenizer/config.json": [
        914,
        "d4f180b8b5a045be86f2bddcffa8f7dda5a6c7e0500019a113554023221ad0bb"
      ],
      "music_tokenizer/model.pt": [
        537087507,
        "ba71efdc50378baf9776d607eb11566907c3810e6f221c316719c02591135626"
      ],
      "tokenizer_config.json": [
        7228,
        "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9"
      ],
      "tokenizer.json": [
        7031645,
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
      ],
      "vocab.json": [
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      ],
      "wavtokenizer/config.yaml": [
        4126,
        "18c94d0f4264a9ce9d448fcec80252113b232f858b86f74b331235807bea50fe"
      ],
      "wavtokenizer/model.pt": [
        1754883448,
        "65dc00edbd293c0b4de81045648688207e5e69f1c32025beaaba0eb273fa851c"
      ]
    }
  }
}
''')
PROVENANCE = "FUNMUSIC_ASSETS.json"
STAGE_MARKER = ".arrietty-owned-stage"
CODEC_48K_CONFIG = "music_tokenizer/config.48khz.json"
CODEC_48K_SOURCE = {
    "repo": "iic/InspireMusic-1.5B",
    "revision": "4c64dcb074bbfb153d698584f7216948f1fe1933",
    "path": "music_tokenizer/config.json",
    "bytes": 914,
    "sha256": "d4f180b8b5a045be86f2bddcffa8f7dda5a6c7e0500019a113554023221ad0bb",
}
CODEC_48K_VARIANTS = {"InspireMusic-Base", "InspireMusic-1.5B", "InspireMusic-1.5B-Long"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _lexical_absolute(path: Path) -> Path:
    return Path(os.path.abspath(path.expanduser()))


def _is_link_or_reparse(path: Path) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    attributes = int(getattr(metadata, "st_file_attributes", 0))
    reparse = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return stat.S_ISLNK(metadata.st_mode) or bool(attributes & reparse)


def _reject_linked_path(root: Path, path: Path) -> None:
    current = root
    if _is_link_or_reparse(current):
        raise ConfigError(f"FunMusic managed paths must not contain links: {current}")
    for part in path.relative_to(root).parts:
        current = current / part
        if _is_link_or_reparse(current):
            raise ConfigError(f"FunMusic managed paths must not contain links: {current}")


def _reject_linked_ancestors(path: Path) -> None:
    for current in reversed((path, *path.parents)):
        if current.exists() and _is_link_or_reparse(current):
            raise ConfigError(f"FunMusic checkpoint ancestors must not contain links: {current}")


def _owned_stage(path: Path, identity: tuple[int, int], nonce: str) -> bool:
    if not path.exists() or _is_link_or_reparse(path) or not path.is_dir():
        return False
    metadata = os.lstat(path)
    marker = path / STAGE_MARKER
    if (metadata.st_dev, metadata.st_ino) != identity or _is_link_or_reparse(marker) or not marker.is_file():
        return False
    try:
        return marker.read_text(encoding="ascii") == nonce
    except OSError:
        return False


def asset_spec(variant: str) -> dict[str, object]:
    try:
        return ASSETS[variant]
    except KeyError as exc:
        raise ConfigError(f"Unsupported FunMusic variant: {variant}") from exc


def _files_for_variant(variant: str, spec: dict[str, object]) -> dict[str, object]:
    files = dict(spec["files"])
    if variant in CODEC_48K_VARIANTS:
        files[CODEC_48K_CONFIG] = [CODEC_48K_SOURCE["bytes"], CODEC_48K_SOURCE["sha256"]]
    return files


def verify_funmusic_assets(root: Path, variant: str) -> None:
    spec = asset_spec(variant)
    root = _lexical_absolute(root)
    if _is_link_or_reparse(root) or not root.is_dir():
        raise ConfigError(f"FunMusic checkpoint directory is missing or unsafe: {root}")
    files = _files_for_variant(variant, spec)
    for relative, pin in files.items():
        path = root / relative
        _reject_linked_path(root, path)
        size, digest = int(pin[0]), str(pin[1])
        if _is_link_or_reparse(path) or not path.is_file():
            raise ConfigError(f"Pinned FunMusic asset is missing or unsafe: {relative}")
        if path.stat().st_size != size or _sha256(path) != digest:
            raise ConfigError(f"FunMusic asset differs from the pinned release: {relative}")
    provenance = root / PROVENANCE
    _reject_linked_path(root, provenance)
    if _is_link_or_reparse(provenance) or not provenance.is_file():
        raise ConfigError("FunMusic asset provenance is missing")
    try:
        actual = json.loads(provenance.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("FunMusic asset provenance is invalid") from exc
    expected = {"variant": variant, "provider": "modelscope", "repo_id": spec["repo"],
                "revision": spec["revision"], "files": files,
                "supplemental_codec_config": CODEC_48K_SOURCE if variant in CODEC_48K_VARIANTS else None,
                "terms": "Published model files are limited by upstream to research use."}
    if actual != expected:
        raise ConfigError("FunMusic asset provenance does not match the pinned release")


def missing_funmusic_assets(root: Path, variant: str) -> list[str]:
    try:
        verify_funmusic_assets(root, variant)
    except (ConfigError, OSError):
        spec = asset_spec(variant)
        return list(_files_for_variant(variant, spec))
    return []


def provision_funmusic_assets(checkpoints_dir: Path, variant: str) -> dict[str, str]:
    spec = asset_spec(variant)
    checkpoints_dir = _lexical_absolute(checkpoints_dir)
    _reject_linked_ancestors(checkpoints_dir)
    root = checkpoints_dir / variant
    if root.exists() or _is_link_or_reparse(root):
        try:
            verify_funmusic_assets(root, variant)
            return {"variant": str(root), "provenance": str(root / PROVENANCE)}
        except ConfigError as exc:
            raise ConfigError(f"Refusing to replace existing FunMusic assets: {exc}") from exc
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / f".{root.name}.funmusic-{uuid.uuid4().hex}.tmp"
    staging_identity: tuple[int, int] | None = None
    stage_nonce: str | None = None
    try:
        staging.mkdir()
        metadata = os.lstat(staging)
        staging_identity = (metadata.st_dev, metadata.st_ino)
        stage_nonce = uuid.uuid4().hex
        (staging / STAGE_MARKER).write_text(stage_nonce, encoding="ascii")
        from modelscope.hub.snapshot_download import snapshot_download
        snapshot_download(model_id=spec["repo"], revision=spec["revision"],
                          local_dir=str(staging), allow_file_pattern=list(spec["files"]))
        if variant in CODEC_48K_VARIANTS:
            supplemental = staging / ".codec-config"
            snapshot_download(
                model_id=CODEC_48K_SOURCE["repo"], revision=CODEC_48K_SOURCE["revision"],
                local_dir=str(supplemental), allow_file_pattern=[CODEC_48K_SOURCE["path"]],
            )
            source = supplemental / CODEC_48K_SOURCE["path"]
            target = staging / CODEC_48K_CONFIG
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            shutil.rmtree(supplemental)
        files = _files_for_variant(variant, spec)
        payload = {"variant": variant, "provider": "modelscope", "repo_id": spec["repo"],
                   "revision": spec["revision"], "files": files,
                   "supplemental_codec_config": CODEC_48K_SOURCE if variant in CODEC_48K_VARIANTS else None,
                   "terms": "Published model files are limited by upstream to research use."}
        (staging / PROVENANCE).write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        verify_funmusic_assets(staging, variant)
        _rename_directory_noreplace(staging, root)
        verify_funmusic_assets(root, variant)
        if not _owned_stage(root, staging_identity, stage_nonce):
            raise ConfigError("FunMusic published staging ownership changed")
        (root / STAGE_MARKER).unlink()
        return {"variant": str(root), "provenance": str(root / PROVENANCE)}
    except BaseException:
        if staging_identity is not None and stage_nonce is not None and _owned_stage(
            staging, staging_identity, stage_nonce
        ):
            shutil.rmtree(staging)
        raise
