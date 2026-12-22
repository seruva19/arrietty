"""Exact immutable assets for the native AudioGen runtime."""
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

REPO_ID = "facebook/audiogen-medium"
REVISION = "1277dd7dfd8fa57a205a70acc5de0ee90804502f"
TERMS = "cc-by-nc-4.0"
README_SHA256 = "d396a9bac8f9bfacc666f72c4c52fbd230135449819f416412f68be1d545babd"
FILE_PINS = {
    ".gitattributes": (1519, "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361"),
    "README.md": (2240, README_SHA256),
    "compression_state_dict.bin": (235740815, "5a520e64ca99226a9956f83b06df0617b713183fcdc384779883a6bb46dc1095"),
    "state_dict.bin": (3678455287, "f3b20997834de1ca47d6a31d00a5dc37019b279c7c8f250fd482d56def04faaa"),
}
T5_REPO_ID = "google-t5/t5-large"
T5_REVISION = "150ebc2c4b72291e770f58e6057481c8d2ed331a"
T5_TERMS = "apache-2.0"
T5_README_SHA256 = "dbea00e79f1600483f67d1246735ae805a1f2f4bf327a332e61c393ee44c1653"
T5_FILE_PINS = {
    ".gitattributes": (445, "98c91dabef4df27b2fc7c8454d220aba47476f73593cbd034d961fe4927304c1"),
    "README.md": (8473, T5_README_SHA256),
    "config.json": (1209, "3ae9083d31e82430ac5ffaf87af48e4a39758c8911d33837b0d01d423fc50eeb"),
    "generation_config.json": (147, "f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a"),
    "model.safetensors": (2950736730, "bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32"),
    "spiece.model": (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    "tokenizer.json": (1389353, "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
}
PROVENANCE_FILE = "arrietty-audiogen-assets.json"

def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""): digest.update(block)
    return digest.hexdigest()

def _valid(path: Path, pin: tuple[int,str]) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_size==pin[0] and _sha256(path)==pin[1]

def missing_audiogen_assets(root: Path) -> list[str]:
    root=Path(root)
    if root.is_symlink() or not root.is_dir(): return list(FILE_PINS)
    missing=[name for name,pin in FILE_PINS.items() if not _valid(root/name,pin)]
    missing += [f"t5-large/{name}" for name,pin in T5_FILE_PINS.items()
                if not _valid(root/"t5-large"/name,pin)]
    return missing

def verify_audiogen_assets(root: Path) -> None:
    invalid=missing_audiogen_assets(root)
    if invalid: raise RuntimeError(f"AudioGen snapshot is incomplete or invalid: {', '.join(invalid)}")

def _rename_noreplace(source: Path,destination: Path) -> None:
    if os.name=="nt":
        move=ctypes.WinDLL("kernel32",use_last_error=True).MoveFileExW; move.argtypes=[ctypes.c_wchar_p,ctypes.c_wchar_p,ctypes.c_uint]; move.restype=ctypes.c_int
        if not move(str(source),str(destination),0):
            code=ctypes.get_last_error()
            if code in {80,183}: raise FileExistsError(code,os.strerror(code),str(destination))
            raise OSError(code,os.strerror(code),str(destination))
    elif sys.platform.startswith("linux"):
        libc=ctypes.CDLL(None,use_errno=True); rename=getattr(libc,"renameat2",None)
        if rename is None: raise RuntimeError("Safe AudioGen publication requires renameat2")
        rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]; rename.restype=ctypes.c_int
        if rename(-100,os.fsencode(source),-100,os.fsencode(destination),1)!=0:
            code=ctypes.get_errno()
            if code==errno.EEXIST: raise FileExistsError(code,os.strerror(code),str(destination))
            raise OSError(code,os.strerror(code),str(destination))
    else: raise RuntimeError("Atomic AudioGen publication is unsupported on this platform")

def download_audiogen_assets(root: Path) -> dict[str,str]:
    root=Path(root).absolute()
    if root.exists() or root.is_symlink():
        verify_audiogen_assets(root)
        return {"variant":str(root),"repo_id":REPO_ID,"revision":REVISION}
    root.parent.mkdir(parents=True,exist_ok=True)
    nonce=uuid.uuid4().hex; staging=root.parent/f".{root.name}.{nonce}.partial"; staging.mkdir()
    marker=staging/PROVENANCE_FILE
    marker.write_text(json.dumps({"format":"arrietty-audiogen-assets-v1","publication_nonce":nonce,"state":"staging"})+"\n",encoding="utf-8")
    try:
        inventories=((REPO_ID,REVISION,"",FILE_PINS),(T5_REPO_ID,T5_REVISION,"t5-large",T5_FILE_PINS))
        for repo_id,revision,prefix,pins in inventories:
          for name,pin in pins.items():
            relative=f"{prefix}/{name}" if prefix else name
            returned=Path(hf_hub_download(repo_id=repo_id,revision=revision,filename=name,repo_type="model"))
            try: cached=returned.resolve(strict=True)
            except OSError as exc: raise RuntimeError(f"Pinned AudioGen cache path is invalid: {name}") from exc
            if cached.is_symlink() or not _valid(cached,pin):
                raise RuntimeError(f"Pinned AudioGen download mismatch: {relative}")
            target=staging/relative; target.parent.mkdir(parents=True,exist_ok=True)
            with cached.open("rb") as source,target.open("xb") as destination:
                shutil.copyfileobj(source,destination,1<<20); destination.flush(); os.fsync(destination.fileno())
            if not _valid(target,pin): raise RuntimeError(f"Copied AudioGen asset mismatch: {relative}")
        marker.write_text(json.dumps({
            "format":"arrietty-audiogen-assets-v1","publication_nonce":nonce,
            "repo_id":REPO_ID,"revision":REVISION,"terms":TERMS,
            "terms_evidence":{"file":"README.md","sha256":README_SHA256},
            "files":{name:{"bytes":pin[0],"sha256":pin[1]} for name,pin in FILE_PINS.items()},
            "t5":{"repo_id":T5_REPO_ID,"revision":T5_REVISION,"terms":T5_TERMS,
                  "terms_evidence":{"file":"t5-large/README.md","sha256":T5_README_SHA256},
                  "files":{name:{"bytes":pin[0],"sha256":pin[1]} for name,pin in T5_FILE_PINS.items()}},
        },indent=2,sort_keys=True)+"\n",encoding="utf-8")
        _rename_noreplace(staging,root); verify_audiogen_assets(root)
    finally:
        if staging.exists() or staging.is_symlink():
            owned=False
            if staging.is_dir() and not staging.is_symlink() and marker.is_file() and not marker.is_symlink():
                try: owned=json.loads(marker.read_text(encoding="utf-8")).get("publication_nonce")==nonce
                except (OSError,UnicodeError,json.JSONDecodeError): pass
            if not owned: raise RuntimeError(f"Refusing to remove unowned AudioGen staging path: {staging}")
            shutil.rmtree(staging)
    return {"variant":str(root),"repo_id":REPO_ID,"revision":REVISION}
