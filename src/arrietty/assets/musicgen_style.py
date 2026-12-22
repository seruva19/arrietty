"""Exact immutable assets for the native MusicGen-Style runtime."""
from __future__ import annotations
import ctypes
import errno
import hashlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "facebook/musicgen-style"
REVISION = "bd0bbe32a093ef751414cf2dd7a9a7e4fef16e96"
TERMS = "cc-by-nc-4.0"
README_SHA256 = "c9079fa55e219611c8e9c5dc98d07b144c6e7c838cbc36aa5bc18a93638ca612"
FILE_PINS = {
    ".gitattributes": (1519, "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361"),
    "README.md": (7168, README_SHA256),
    "compression_state_dict.bin": (236001935, "37d256b525d4117f8bbf790ab448a8e9f4746cd401900fe1ae72e154b1513a30"),
    "state_dict.bin": (2836706311, "87f54d61170fa09cd8a724ef0055a18bfeb213ba339239b4ce8ddf0c7f2ce0a3"),
}
T5_REPO_ID = "google-t5/t5-base"
T5_REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
T5_TERMS = "apache-2.0"
T5_README_SHA256 = "c43c23f205b6839a6adb10f0757265f76c1c6f96b7793a4e53582d3a61cbfb23"
T5_FILE_PINS = {
    ".gitattributes": (537, "9cb6af9979ddc57566b17a283ee7e56957066c3646b3ca2b2d8f23646c51b02e"),
    "README.md": (8477, T5_README_SHA256),
    "config.json": (1208, "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033"),
    "generation_config.json": (147, "f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a"),
    "model.safetensors": (891646390, "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4"),
    "spiece.model": (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    "tokenizer.json": (1389353, "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
}
MERT_REPO_ID = "m-a-p/MERT-v1-95M"
MERT_REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
MERT_TERMS = "cc-by-nc-4.0"
MERT_README_SHA256 = "4bd95e900185d8b393785c0038aa662355a904e5a98ec692003b8011c802455d"
MERT_FILE_PINS = {
    ".gitattributes": (1477, "db7c0371f46f0840b8f25794c1e3321c9b5820a8cb6ba9694a46fc64b8fae5a6"),
    "README.md": (6756, MERT_README_SHA256),
    "config.json": (1817, "ea2627c4c7825cd66f3c944b6b966331604c35928174e0100cd4a82829424e32"),
    "configuration_MERT.py": (5340, "ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03"),
    "modeling_MERT.py": (18033, "6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c"),
    "preprocessor_config.json": (211, "cc5a5e4a5d3b1a758a5ed984b2eaa15bb0522d811d44a9eed82bfca4baa0dc8f"),
    "pytorch_model.bin": (377552987, "a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd"),
}
PROVENANCE_FILE = "arrietty-musicgen-style-assets.json"

def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""): digest.update(block)
    return digest.hexdigest()

def _valid(path: Path, pin: tuple[int,str]) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_size==pin[0] and _sha256(path)==pin[1]

def missing_musicgen_style_assets(root: Path) -> list[str]:
    root=Path(root)
    if root.is_symlink() or not root.is_dir():
        return [*FILE_PINS, *(f"t5-base/{name}" for name in T5_FILE_PINS),
                *(f"mert-v1-95m/{name}" for name in MERT_FILE_PINS)]
    missing=[name for name,pin in FILE_PINS.items() if not _valid(root/name,pin)]
    t5=root/"t5-base"; mert=root/"mert-v1-95m"
    missing += [f"t5-base/{name}" for name,pin in T5_FILE_PINS.items()
                if t5.is_symlink() or not t5.is_dir() or not _valid(t5/name,pin)]
    missing += [f"mert-v1-95m/{name}" for name,pin in MERT_FILE_PINS.items()
                if mert.is_symlink() or not mert.is_dir() or not _valid(mert/name,pin)]
    return missing

def verify_musicgen_style_assets(root: Path) -> None:
    invalid=missing_musicgen_style_assets(root)
    if invalid: raise RuntimeError(f"MusicGen-Style snapshot is incomplete or invalid: {', '.join(invalid)}")

def _rename_noreplace(source: Path,destination: Path) -> None:
    if os.name=="nt":
        move=ctypes.WinDLL("kernel32",use_last_error=True).MoveFileExW; move.argtypes=[ctypes.c_wchar_p,ctypes.c_wchar_p,ctypes.c_uint]; move.restype=ctypes.c_int
        if not move(str(source),str(destination),0):
            code=ctypes.get_last_error()
            if code in {80,183}: raise FileExistsError(code,os.strerror(code),str(destination))
            raise OSError(code,os.strerror(code),str(destination))
    elif sys.platform.startswith("linux"):
        libc=ctypes.CDLL(None,use_errno=True); rename=getattr(libc,"renameat2",None)
        if rename is None: raise RuntimeError("Safe MusicGen-Style publication requires renameat2")
        rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]; rename.restype=ctypes.c_int
        if rename(-100,os.fsencode(source),-100,os.fsencode(destination),1)!=0:
            code=ctypes.get_errno()
            if code==errno.EEXIST: raise FileExistsError(code,os.strerror(code),str(destination))
            raise OSError(code,os.strerror(code),str(destination))
    else: raise RuntimeError("Atomic MusicGen-Style publication is unsupported on this platform")

def download_musicgen_style_assets(root: Path) -> dict[str,str]:
    root=Path(root).absolute()
    if root.exists() or root.is_symlink():
        verify_musicgen_style_assets(root)
        return {"variant":str(root),"repo_id":REPO_ID,"revision":REVISION}
    root.parent.mkdir(parents=True,exist_ok=True)
    nonce=uuid.uuid4().hex; staging=root.parent/f".{root.name}.{nonce}.partial"; staging.mkdir()
    staging_identity=(staging.stat().st_dev,staging.stat().st_ino)
    marker=staging/PROVENANCE_FILE
    try:
        marker.write_text(json.dumps({"format":"arrietty-musicgen-style-assets-v1","publication_nonce":nonce,"state":"staging"})+"\n",encoding="utf-8")
        inventories=((REPO_ID,REVISION,"",FILE_PINS),(T5_REPO_ID,T5_REVISION,"t5-base",T5_FILE_PINS),
                     (MERT_REPO_ID,MERT_REVISION,"mert-v1-95m",MERT_FILE_PINS))
        for repo_id,revision,prefix,pins in inventories:
          for name,pin in pins.items():
            relative=f"{prefix}/{name}" if prefix else name
            returned=Path(hf_hub_download(repo_id=repo_id,revision=revision,filename=name,repo_type="model"))
            try: cached=returned.resolve(strict=True)
            except OSError as exc: raise RuntimeError(f"Pinned MusicGen-Style cache path is invalid: {name}") from exc
            if cached.is_symlink() or not _valid(cached,pin):
                raise RuntimeError(f"Pinned MusicGen-Style download mismatch: {relative}")
            target=staging/relative; target.parent.mkdir(parents=True,exist_ok=True)
            with cached.open("rb") as source,target.open("xb") as destination:
                shutil.copyfileobj(source,destination,1<<20); destination.flush(); os.fsync(destination.fileno())
            if not _valid(target,pin): raise RuntimeError(f"Copied MusicGen-Style asset mismatch: {relative}")
        marker.write_text(json.dumps({
            "format":"arrietty-musicgen-style-assets-v1","publication_nonce":nonce,
            "repo_id":REPO_ID,"revision":REVISION,"terms":TERMS,
            "terms_evidence":{"file":"README.md","sha256":README_SHA256},
            "files":{name:{"bytes":pin[0],"sha256":pin[1]} for name,pin in FILE_PINS.items()},
            "t5":{"repo_id":T5_REPO_ID,"revision":T5_REVISION,"terms":T5_TERMS,
                  "terms_evidence":{"file":"t5-base/README.md","sha256":T5_README_SHA256},
                  "files":{name:{"bytes":pin[0],"sha256":pin[1]} for name,pin in T5_FILE_PINS.items()}},
            "mert":{"repo_id":MERT_REPO_ID,"revision":MERT_REVISION,"terms":MERT_TERMS,
                    "terms_evidence":{"file":"mert-v1-95m/README.md","sha256":MERT_README_SHA256},
                    "files":{name:{"bytes":pin[0],"sha256":pin[1]} for name,pin in MERT_FILE_PINS.items()}},
        },indent=2,sort_keys=True)+"\n",encoding="utf-8")
        _rename_noreplace(staging,root); verify_musicgen_style_assets(root)
    finally:
        if staging.exists() or staging.is_symlink():
            owned=False; same_identity=False
            try:
                current=os.lstat(staging)
                same_identity=(current.st_dev,current.st_ino)==staging_identity and not staging.is_symlink()
            except OSError:
                pass
            if staging.is_dir() and not staging.is_symlink() and marker.is_file() and not marker.is_symlink():
                try: owned=json.loads(marker.read_text(encoding="utf-8")).get("publication_nonce")==nonce
                except (OSError,UnicodeError,json.JSONDecodeError): pass
            if not owned and same_identity:
                try: owned=all(path==marker for path in staging.iterdir())
                except OSError: pass
            if not owned: raise RuntimeError(f"Refusing to remove unowned MusicGen-Style staging path: {staging}")
            shutil.rmtree(staging)
    return {"variant":str(root),"repo_id":REPO_ID,"revision":REVISION}
