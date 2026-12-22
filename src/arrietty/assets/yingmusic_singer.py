"""Checkpoint provisioning for YingMusic-Singer-Plus.

The authors' Hugging Face repository `ASLP-lab/YingMusic-Singer-Plus`, pinned by revision and file digest. Its root
`model.safetensors` is the whole packaged model (EMA weights, as its `config.json` says) and is split by owner and terms:

* `cfm.safetensors` - the flow-matching DiT and the unused student melody extractor (`model.*`), CC BY 4.0;
* `vae.safetensors` - the Stable Audio 2 VAE (`vae.*`), under the Stability AI Community License;
* `melody_extractor.safetensors` - the SOME encoder used as melody extractor, and the mel filterbank it reads (CC BY 4.0).

The packaged VAE and SOME tensors duplicate the repository's separate `ckpts/` files, so those are not
fetched. The Chinese polyphone model `poly_bert_model.onnx` the lyric tokenizer loads is fetched from the authors' Space at
a pinned revision; it is the same file DiffRhythm's front end uses.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO = ("ASLP-lab/YingMusic-Singer-Plus", "9b3f444f2bccd77fbc03e32eb7c334fc96040b8d")
SPACE = ("ASLP-lab/YingMusic-Singer-Plus", "92715003f208d5c05d625c1736ff03125a014ee8")
CODE = ("ASLP-lab/YingMusic-Singer-Plus", "baa409c2e7e5e775f09b4e92a220808f4827d2cc")
PACKAGE = ("model.safetensors", 2_910_134_776, "b32dc225a6cfff37f2252b7d3b60cbf536f656de349eba6d5b773aa5f5b780e4")
G2P_ONNX = ("src/YingMusicSinger/utils/f5_tts/g2p/sources/g2p_chinese_model/poly_bert_model.onnx", 76_583_333,
            "8765d835ffdf9811c832d4dc7b6a552757aa8615c01d1184db716a50c20aebbc")

CFM_SAFETENSORS = "cfm.safetensors"
VAE_SAFETENSORS = "vae.safetensors"
MELODY_SAFETENSORS = "melody_extractor.safetensors"
G2P_FILE = "poly_bert_model.onnx"
# package prefix -> (file, prefix kept inside the file)
SPLIT = {"model.": (CFM_SAFETENSORS, ""), "vae.": (VAE_SAFETENSORS, ""),
         "midi_teacher.": (MELODY_SAFETENSORS, "midi_teacher."), "melody_spectrogram_extract.": (MELODY_SAFETENSORS, "melody_spectrogram_extract.")}
TERMS = {CFM_SAFETENSORS: "CC BY 4.0", MELODY_SAFETENSORS: "CC BY 4.0",
         VAE_SAFETENSORS: "Stability AI Community License (Stable Audio 2 VAE)", G2P_FILE: "MIT (Amphion front end)"}
VARIANT_DIRS = {"yingmusic-singer-plus": "yingmusic-singer-plus"}
FILES = (CFM_SAFETENSORS, VAE_SAFETENSORS, MELODY_SAFETENSORS, G2P_FILE, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_yingmusic_singer_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(staging: Path, repo: tuple[str, str], pin: tuple[str, int, str], repo_type: str = "model") -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, repo_type=repo_type, local_dir=str(staging)))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{repo[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
    return path


def split_package(package: Path, target: Path, source: str) -> dict[str, int]:
    """Write each owner's tensors to its own file; every packaged tensor must land in exactly one."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    groups: dict[str, dict] = {}
    with safe_open(str(package), framework="pt") as handle:
        for key in handle.keys():
            prefix = next((p for p in SPLIT if key.startswith(p)), None)
            if prefix is None:
                raise RuntimeError(f"{package.name}: tensor {key!r} belongs to no known component")
            name, kept = SPLIT[prefix]
            groups.setdefault(name, {})[kept + key[len(prefix):]] = handle.get_tensor(key).contiguous()
    counts = {}
    for name, tensors in groups.items():
        save_file(tensors, str(target / name), metadata={"source": source, "terms": TERMS[name]})
        counts[name] = len(tensors)
    return counts


def download_yingmusic_singer_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown YingMusic-Singer variant: {variant}")
    from arrietty.yingmusic_singer_dependencies import prepare_yingmusic_singer_espeak

    prepare_yingmusic_singer_espeak()
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    package = _fetch(staging, REPO, PACKAGE)
    counts = split_package(package, target, f"{REPO[0]}@{REPO[1]} {PACKAGE[0]} sha256 {PACKAGE[2]}")
    shutil.copyfile(_fetch(staging, SPACE, G2P_ONNX, repo_type="space"), target / G2P_FILE)
    shutil.rmtree(staging)
    provenance = {
        "package": {"repo": REPO[0], "revision": REPO[1], "file": PACKAGE[0], "sha256": PACKAGE[2], "weights": "EMA"},
        "split": {name: {"tensors": count, "terms": TERMS[name]} for name, count in counts.items()},
        "g2p": {"space": SPACE[0], "revision": SPACE[1], "file": G2P_ONNX[0], "sha256": G2P_ONNX[2], "terms": TERMS[G2P_FILE]},
        "code_commit": CODE[1],
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{name: str(count) for name, count in counts.items()}}
