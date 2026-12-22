"""Pinned, atomic HeartLib model asset acquisition."""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from huggingface_hub import hf_hub_download
from arrietty.config_base import ConfigError

@dataclass(frozen=True, slots=True)
class PinnedFile:
    name: str
    size: int
    sha256: str

@dataclass(frozen=True, slots=True)
class PinnedRepo:
    repo_id: str
    revision: str
    destination: str
    files: tuple[PinnedFile, ...]

GENERATION = PinnedRepo("HeartMuLa/HeartMuLaGen", "9906b2bcd4598772a32cad4aec0760170fe0d177", "", (
    PinnedFile("gen_config.json",101,"2fc578fc8d8445fa9d73d1925146d53d25b2e5f5d74b8a19aa5c000e37094f41"),
    PinnedFile("tokenizer.json",9085657,"79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"),
    PinnedFile("README.md",1887,"44e1dd3edb4e2a82c0be9ac0f65b4de0694cee61867e03774ad1626188815f0c"),
))
CODEC = PinnedRepo("HeartMuLa/HeartCodec-oss-20260123", "f889dab0532cfa4bf459f2a3367eb6d346b8eeda", "HeartCodec-oss", (
    PinnedFile("config.json",981,"b55a505b4cf5cd22bba40aac0d9d5082d560c1c942fe17583aaa95f28e3c08cf"),
    PinnedFile("model.safetensors.index.json",83875,"d19153a142865e4a90508294f36c7ec5ab07d33bf0e8b01a0717c75b80ce6a63"),
    PinnedFile("model-00001-of-00002.safetensors",4930472472,"50d2c022468a0e127992d99e02117d2efbad2b10fddc8ceaf09550f154e185d4"),
    PinnedFile("model-00002-of-00002.safetensors",1707911436,"6f319d0f5b31858dfe98bd8fc89d3083cbfff74ac75a0531f1a7b86949197917"),
    PinnedFile("README.md",31,"4bcf87ecfbbb8e07a01b21415a970c8b53a5283bf6872b657040d3f45c9241f7"),
))
ENCODER = PinnedRepo("HeartMuLa/HeartCodec-oss-encoder", "92ca812778d7c4278f768de3ce06b7d62aa129dd", "HeartCodec-oss-encoder", (
    PinnedFile(".gitattributes",1519,"11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361"),
    PinnedFile("LICENSE",11357,"c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
    PinnedFile("README.md",3626,"3c4074aa3c736bc1881a8b193b08ea22162bb8dd07e34381616abdb15462eafd"),
    PinnedFile("SHA256SUMS",86,"420ebcf7363b81ed9bdb6924bfc61f55b9caa43bd0c80d8d74ba499eebfe6e9e"),
    PinnedFile("encoder.safetensors",2148691856,"19b3c0284fecac70983731433a213ad20eb08d096be3b9a287078171de0d4e79"),
    PinnedFile("encoder_config.json",2444,"f0df2ae7cefd138058e6aa7db03553b22d01c9551396971ff1ab2ed8c40abb9b"),
))
_MODELS = {
"heartmula_3b": PinnedRepo("HeartMuLa/HeartMuLa-oss-3B-happy-new-year", "41f6fc68490e11dc43fdabaa6b5767946408c903", "HeartMuLa-oss-3B-happy-new-year", (
    PinnedFile("config.json",308,"a05bf0650f560d235fb3a0c109173d44eb3a9b6231fe599968e12706cd20edf4"), PinnedFile("model.safetensors.index.json",22579,"a96e28d71e3f767c94a7d25723f7ab77ce2abd06d5495315d9770be0e87e00ca"),
    PinnedFile("model-00001-of-00004.safetensors",4933188000,"4815367cdbddc0192abe3dbe81e2ae6a6e8978a39ad4dd1d26a20e445b3aeea6"), PinnedFile("model-00002-of-00004.safetensors",4932808592,"f079416ba4c0570231f7a2830a2e95033336a8b3528d1c033a07923a25f4b5d7"), PinnedFile("model-00003-of-00004.safetensors",4935901576,"b43cd60ff50033fa9a5e08c4eb26edff55d5e95e0a313592804ab026ed3b895d"), PinnedFile("model-00004-of-00004.safetensors",950588000,"07c5f5820c0c00f0b8ad4544ed8a24ae1888f7d8c8a5d8bb3cdaba418a39cf2f"), PinnedFile("README.md",2184,"f243fc15258130c36d17223046057f12a52c05971f0f48b131cbd87f2f484a35"),)),
"heartmula_rl_3b": PinnedRepo("HeartMuLa/HeartMuLa-RL-oss-3B-20260123", "fc0eff19a204ce3d77f999c494e3a53a98033cd3", "HeartMuLa-RL-oss-3B-20260123", (
    PinnedFile("config.json",308,"a05bf0650f560d235fb3a0c109173d44eb3a9b6231fe599968e12706cd20edf4"), PinnedFile("model.safetensors.index.json",22579,"a96e28d71e3f767c94a7d25723f7ab77ce2abd06d5495315d9770be0e87e00ca"),
    PinnedFile("model-00001-of-00004.safetensors",4933188000,"4bb9fa182c68f4a8205c006dfbf7da9686ac5c78b75b215538af2b97394b9eff"), PinnedFile("model-00002-of-00004.safetensors",4932808592,"eae31b37e40b0d6d2dc75ee313dde6a0687322d1430c6681bf8eb7d5ba394a70"), PinnedFile("model-00003-of-00004.safetensors",4935901576,"66676f07af6ce2739053c5edef585b50ab6c3ac709e74ab47b1c79773ccdbfda"), PinnedFile("model-00004-of-00004.safetensors",950588000,"3f63bfe7120ece5bba84dbabc033167bf605b2ac38067f7040178377aaaaad8f"), PinnedFile("README.md",31,"4bcf87ecfbbb8e07a01b21415a970c8b53a5283bf6872b657040d3f45c9241f7"),)),
}
PROVENANCE="asset-manifest.json"

def heartlib_bridge_path(config) -> Path:
    return getattr(config.heartlib, "bridge_path", None) or config.trainer.checkpoints_dir / "bridge_conv" / "bridge.pt"


def validate_heartlib_codec_layout(variant_dir: Path, *, official_encoder: bool) -> None:
    repos = (CODEC, ENCODER) if official_encoder else (CODEC,)
    for repo in repos:
        directory = variant_dir / repo.destination
        if variant_dir.is_symlink() or directory.is_symlink() or not directory.is_dir():
            raise ConfigError(f"HeartMuLa requires a local HeartCodec directory at {directory}")
        for item in repo.files:
            if not item.name.endswith((".json", ".safetensors")):
                continue
            path = directory / item.name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != item.size:
                raise ConfigError(f"HeartMuLa HeartCodec asset is missing or has the wrong size: {path}")


def _sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()

def _valid(path: Path, item: PinnedFile) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_size==item.size and _sha(path)==item.sha256

def _repos(variant: str) -> tuple[PinnedRepo,...]:
    if variant not in _MODELS: raise ValueError(f"Unsupported HeartLib variant: {variant}")
    return (GENERATION,_MODELS[variant],CODEC,ENCODER)

def heartmula_model_directory(variant_dir: Path, variant: str) -> Path:
    """Select the declared model directory without mixing base and RL releases."""
    if variant not in _MODELS:
        raise ValueError(f"Unsupported HeartLib variant: {variant}")
    directory = Path(variant_dir) / _MODELS[variant].destination
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"HeartMuLa checkpoint is incomplete: {directory}")
    return directory

def verify_heartlib_assets(root: Path, variant: str) -> dict[str, object]:
    target=Path(root)/variant
    if target.is_symlink() or not target.is_dir():
        raise RuntimeError(f"HeartLib asset directory is missing or linked: {target}")
    manifest=target/PROVENANCE
    if not manifest.is_file() or manifest.is_symlink(): raise RuntimeError("HeartLib asset manifest is missing")
    expected=[]
    for repo in _repos(variant):
        if (target / repo.destination).is_symlink():
            raise RuntimeError(f"HeartLib asset directory is linked: {target / repo.destination}")
        for item in repo.files:
            path=target/repo.destination/item.name
            if not _valid(path,item): raise RuntimeError(f"HeartLib asset identity mismatch: {path}")
            expected.append({"repo_id":repo.repo_id,"revision":repo.revision,"path":str(Path(repo.destination)/item.name),"bytes":item.size,"sha256":item.sha256})
    terms_evidence=[{"repo_id":repo.repo_id,"revision":repo.revision,"readme_sha256":next(item.sha256 for item in repo.files if item.name=="README.md")} for repo in _repos(variant)]
    data=json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("HeartLib asset manifest must be a JSON object")
    nonce=data.get("publication_nonce")
    if (data.get("format")!="arrietty-heartlib-assets-v2" or data.get("variant")!=variant or data.get("files")!=expected or data.get("terms")!="Pinned repository model cards declare Apache-2.0" or data.get("terms_evidence")!=terms_evidence or not isinstance(nonce,str) or len(nonce)!=32 or set(nonce)-set("0123456789abcdef")): raise RuntimeError("HeartLib asset manifest differs")
    return data

def missing_heartlib_assets(root: Path, variant: str) -> list[str]:
    try: verify_heartlib_assets(root,variant)
    except (OSError,ValueError,RuntimeError,json.JSONDecodeError): return [str(Path(root)/variant/PROVENANCE)]
    return []

def _rename_noreplace(source: Path,destination: Path) -> None:
    if os.name=="nt":
        move=ctypes.WinDLL("kernel32",use_last_error=True).MoveFileExW; move.argtypes=[ctypes.c_wchar_p,ctypes.c_wchar_p,ctypes.c_uint]; move.restype=ctypes.c_int
        if not move(str(source),str(destination),0):
            e=ctypes.get_last_error(); raise FileExistsError(e,os.strerror(e),str(destination)) if e in {80,183} else OSError(e,os.strerror(e),str(destination))
    elif sys.platform.startswith("linux"):
        libc=ctypes.CDLL(None,use_errno=True); fn=getattr(libc,"renameat2",None)
        if fn is None: raise RuntimeError("Safe HeartLib publication requires renameat2")
        fn.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]; fn.restype=ctypes.c_int
        if fn(-100,os.fsencode(source),-100,os.fsencode(destination),1)!=0:
            e=ctypes.get_errno(); raise FileExistsError(e,os.strerror(e),str(destination)) if e==errno.EEXIST else OSError(e,os.strerror(e),str(destination))
    else: raise RuntimeError("Atomic HeartLib publication unsupported on this platform")

def download_heartlib_assets(root: Path, variant: str) -> dict[str,str]:
    root=Path(root).absolute(); target=root/variant
    if target.exists() or target.is_symlink():
        verify_heartlib_assets(root,variant); return {"variant_dir":str(target),"manifest":str(target/PROVENANCE)}
    root.mkdir(parents=True,exist_ok=True); nonce=uuid.uuid4().hex; stage=root/f".{variant}.{nonce}.partial"; stage.mkdir()
    (stage/PROVENANCE).write_text(json.dumps({"format":"arrietty-heartlib-assets-v2","variant":variant,"publication_nonce":nonce,"state":"staging"})+"\n",encoding="utf-8")
    try:
        files=[]; terms_evidence=[]
        for repo in _repos(variant):
            for item in repo.files:
                cached=Path(hf_hub_download(repo_id=repo.repo_id,revision=repo.revision,filename=item.name,repo_type="model"))
                if cached.stat().st_size!=item.size or _sha(cached)!=item.sha256: raise RuntimeError(f"Pinned HeartLib download mismatch: {repo.repo_id}/{item.name}")
                dst=stage/repo.destination/item.name; dst.parent.mkdir(parents=True,exist_ok=True)
                with cached.open("rb") as src,dst.open("xb") as out: shutil.copyfileobj(src,out,1<<20); out.flush(); os.fsync(out.fileno())
                if not _valid(dst,item): raise RuntimeError(f"Copied HeartLib asset mismatch: {dst}")
                files.append({"repo_id":repo.repo_id,"revision":repo.revision,"path":str(Path(repo.destination)/item.name),"bytes":item.size,"sha256":item.sha256})
            terms_evidence.append({"repo_id":repo.repo_id,"revision":repo.revision,"readme_sha256":next(item.sha256 for item in repo.files if item.name=="README.md")})
        (stage/PROVENANCE).write_text(json.dumps({"format":"arrietty-heartlib-assets-v2","variant":variant,"publication_nonce":nonce,"terms":"Pinned repository model cards declare Apache-2.0","terms_evidence":terms_evidence,"files":files},indent=2)+"\n",encoding="utf-8")
        _rename_noreplace(stage,target); verify_heartlib_assets(root,variant)
    finally:
        if stage.exists() and not stage.is_symlink():
            try: owned=json.loads((stage/PROVENANCE).read_text(encoding="utf-8")).get("publication_nonce")==nonce
            except (OSError,UnicodeError,json.JSONDecodeError): owned=False
            if owned: shutil.rmtree(stage)
            else: raise RuntimeError(f"Refusing to remove unowned HeartLib staging path: {stage}")
    return {"variant_dir":str(target),"manifest":str(target/PROVENANCE)}
