"""Checkpoint provisioning for RAVE.

The released weights are the three complete training checkpoints in the Intelligent Instruments Lab's collection
(`Intelligent-Instruments-Lab/rave-models`, card licence CC BY-NC 4.0), pinned by revision, size and sha256. Each is a
PyTorch Lightning checkpoint (`last.ckpt`: state dict, both Adam states, loop and callback state) beside the operative
`config.gin` it was trained with, from the IIL fork of RAVE. The collection's other entries are TorchScript streaming
exports (`*.ts`) with no discriminator; they are not provisioned.

Every provisioning downloads into `<variant>/staging/`, checks size and digest, reads the checkpoint weights-only and
memory-mapped (its pickle holds only `OrderedDict` and tensor storages), writes the state dict as `model.safetensors`
(encoder, decoder, discriminator, PQMF filters and the receptive-field buffers), keeps `config.gin`, records provenance,
and removes the staging directory: the raw checkpoint and its optimiser state are not kept. Fine-tuning starts fresh
optimisers, as the fork's `--transfer_ckpt` does.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

MODEL_REPO = ("Intelligent-Instruments-Lab/rave-models", "c25a03d625840c40cd3a48779ed72f2a1947d7b4")
CODE = ("victor-shepardson/RAVE", "ab7d40d6740130f0268debbc4b6633318357ea7d")  # the IIL fork; branch vs-ups
UPSTREAM = ("acids-ircam/RAVE", "f048ec4569afba7c6ba38d590be8a07b8ab24840")
CACHED_CONV = ("victor-shepardson/cached_conv", "d2da85992d030dcf1dd8ebf318c3d69753729295")

# variant: (lightning version folder, (ckpt size, sha256), (config.gin size, sha256), (epoch, global_step), tensors)
RELEASES: dict[str, tuple[str, tuple[int, str], tuple[int, str], tuple[int, int], int]] = {
    "organ_archive_b512_r48000": (
        "version_1", (669_961_497, "218518cb0f7c2670a9cd3973c3e2972632893f599deacc851998b372a8f8a22e"),
        (7_087, "975e0e8615204af6c9f8aa901275ac634d70f60011c898dbc103e1e4fb09ccb0"), (2, 63_612), 644),
    "organ_archive_b2048_r48000": (
        "version_0", (896_871_001, "f97cbb87f51bbbeeafc91594a590e5ad96c0fe47f9a44d6a556977bb8cbe373c"),
        (7_089, "e970ab12f20fe697063239474bddce8f0c3e507a4654c10d075cbb16baa7a261"), (5, 144_030), 644),
    "voice_multi_b2048_r48000": (
        "version_0", (898_749_315, "a02d2d61e58dfad6c30f476a7c2e7396e0285a6fbf890dcf135dfbadb28b36c7"),
        (7_954, "dc73921fcce8f529d26ace20b1c661fa545650046b512e0fe890971fe6388d3d"), (250, 1_489_936), 651),
}
TERMS = "CC BY-NC 4.0 (Intelligent-Instruments-Lab/rave-models card licence); RAVE code CC BY-NC 4.0"
PICKLE_GLOBALS = frozenset({"collections OrderedDict", "torch FloatStorage", "torch LongStorage", "torch._utils _rebuild_tensor_v2"})

MODEL_SAFETENSORS = "model.safetensors"
CONFIG_GIN = "config.gin"
FILES = (MODEL_SAFETENSORS, CONFIG_GIN, "PROVENANCE.json")
STAGING = "staging"


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_rave_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, size: int, sha: str, label: str) -> str:
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{label} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return actual


def pickle_globals(checkpoint: Path) -> set[str]:
    """The classes and functions the checkpoint's pickle names (read from its opcodes, nothing executed)."""
    import pickletools
    import zipfile

    with zipfile.ZipFile(checkpoint) as archive:
        raw = archive.read(next(n for n in archive.namelist() if n.endswith("data.pkl")))
    ops = list(pickletools.genops(raw))
    names: set[str] = set()
    for index, (op, arg, _) in enumerate(ops):
        if op.name == "GLOBAL":
            names.add(str(arg))
        elif op.name == "STACK_GLOBAL":
            strings = [a for (o, a, _) in ops[max(0, index - 4):index] if o.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE")]
            names.add(" ".join(strings[-2:]))
    return names


def _fetch(staging: Path, filename: str, size: int, sha: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=MODEL_REPO[0], revision=MODEL_REPO[1], filename=filename, local_dir=str(staging)))
    _check(path, size, sha, f"{MODEL_REPO[0]}/{filename}")
    return path


def download_rave_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    if variant not in RELEASES:
        raise ValueError(f"Unknown RAVE variant: {variant}")
    target = variant_dir(root, variant)
    if not missing_rave_checkpoints(root, variant):  # a finished provisioning is reused; its raw download is gone
        return {"variant_dir": str(target), "reused": "true"}
    version, (ckpt_size, ckpt_sha), (gin_size, gin_sha), (epoch, step), tensor_count = RELEASES[variant]
    staging = target / STAGING
    staging.mkdir(parents=True, exist_ok=True)
    gin_path = _fetch(staging, f"checkpoints/{variant}/{CONFIG_GIN}", gin_size, gin_sha)
    ckpt_path = _fetch(staging, f"checkpoints/{variant}/{version}/checkpoints/last.ckpt", ckpt_size, ckpt_sha)
    globals_named = pickle_globals(ckpt_path)
    if not globals_named <= PICKLE_GLOBALS:
        raise RuntimeError(f"{variant}: the checkpoint names unexpected pickle globals {sorted(globals_named - PICKLE_GLOBALS)}")
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["state_dict"]
    if (checkpoint.get("epoch"), checkpoint.get("global_step"), len(state)) != (epoch, step, tensor_count):
        raise RuntimeError(f"{variant}: epoch {checkpoint.get('epoch')}, step {checkpoint.get('global_step')}, {len(state)} tensors; "
                           f"the pinned release is {epoch}, {step}, {tensor_count}")
    groups: dict[str, list[int]] = {}
    for name, value in state.items():
        entry = groups.setdefault(name.split(".")[0], [0, 0])
        entry[0] += 1
        entry[1] += value.numel()
    target.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().clone().contiguous() for k, v in state.items()}, str(target / MODEL_SAFETENSORS),
              metadata={"source": f"{MODEL_REPO[0]}@{MODEL_REPO[1]} checkpoints/{variant}", "global_step": str(step)})
    shutil.copyfile(gin_path, target / CONFIG_GIN)
    provenance = {
        "variant": variant, "repo": MODEL_REPO[0], "revision": MODEL_REPO[1],
        "files": {f"checkpoints/{variant}/{version}/checkpoints/last.ckpt": {"size": ckpt_size, "sha256": ckpt_sha},
                  f"checkpoints/{variant}/{CONFIG_GIN}": {"size": gin_size, "sha256": gin_sha}},
        "epoch": epoch, "global_step": step, "tensors": len(state), "groups": groups,
        "pickle_globals": sorted(globals_named), "read_weights_only": True, "optimizer_state_kept": False,
        "code": {"repo": CODE[0], "commit": CODE[1]}, "terms": TERMS,
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    del checkpoint, state
    shutil.rmtree(staging)
    return {"variant_dir": str(target), "global_step": str(step), "tensors": str(tensor_count)}
