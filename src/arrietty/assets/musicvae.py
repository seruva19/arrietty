"""Checkpoint provisioning for MusicVAE / GrooVAE.

The released checkpoints are tar archives of TensorFlow V2 checkpoints on Magenta's public bucket
(`storage.googleapis.com/magentadata/models/music_vae/checkpoints/`), linked from the MusicVAE README of
magenta/magenta. They carry no licence file of their own; the only statement covering them is the repository's
Apache-2.0 licence and its README ("we release our models and tools in open source"). See the notice.

Each archive is streamed once: its sha256 and size are computed while the two checkpoint files are unpacked, the digest
is compared with the pinned one (a mismatch removes everything), the model variables are read by this backend's own
tensor-bundle reader (no TensorFlow), mapped onto the PyTorch model with every tensor accounted for, saved as
safetensors, and the TensorFlow files are deleted. `MUSICVAE_TAR_DIR` may point at a directory already holding the
archives; they are digest-checked the same way.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

SOURCE_REPO = ("magenta/magenta", "c15687ebd1c1cc12658cd468c737d3c24c02b918")
BUCKET_URL = "https://storage.googleapis.com/magentadata/models/music_vae/checkpoints/{name}"
# variant -> (archive, bytes, sha256, GCS md5 (base64), checkpoint prefix inside the archive, TF global_step)
VARIANT_FILES = {
    "musicvae-cat-mel-2bar-big": ("cat-mel_2bar_big.tar", 1_614_858_240,
                                  "328e5afc331be8588495587192aeb99a9663a4ed9040094ea0c6659069f18de7",
                                  "pFSwnNLlxpMovTltdt5zRw==", "cat-mel_2bar_big.ckpt"),
    "groovae-2bar-humanize": ("groovae_2bar_humanize.tar", 64_479_232,
                              "d7e919dd83d7800b297bbc220f68301ea251f1af622dcc797d25cd795aa09b38",
                              "Gz6lbRDZ1daRpwWk0F0jTA==", "groovae_2bar_humanize/model.ckpt-3061"),
}
FILES = ("model.safetensors", "PROVENANCE.json")
TERMS = ("No licence file ships with the checkpoint; covered only by magenta/magenta's repository-wide Apache-2.0 "
         "licence and README statement that Magenta releases its models in open source")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_musicvae_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


class _Hashing(io.RawIOBase):
    def __init__(self, stream) -> None:
        self.stream, self.digest, self.bytes = stream, hashlib.sha256(), 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        data = self.stream.read(len(buffer))
        n = len(data)
        buffer[:n] = data
        self.digest.update(data)
        self.bytes += n
        return n


def _open_archive(name: str):
    local = os.environ.get("MUSICVAE_TAR_DIR")
    if local and (Path(local) / name).is_file():
        return open(Path(local) / name, "rb"), str(Path(local) / name)
    url = BUCKET_URL.format(name=name)
    return urllib.request.urlopen(url, timeout=300), url  # noqa: S310 - a fixed, pinned public URL


def download_musicvae_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.musicvae_runtime import SPECS, build_model, load_state, read_checkpoint, tensorflow_parameter_count, tf_to_torch

    if variant not in VARIANT_FILES:
        raise ValueError(f"Unknown MusicVAE variant: {variant}")
    archive, size, sha, _md5, prefix = VARIANT_FILES[variant]
    target = variant_dir(root, variant)
    staging = target / "tensorflow"
    staging.mkdir(parents=True, exist_ok=True)
    stem = Path(prefix).name
    wanted = {f"{prefix}.index": staging / f"{stem}.index",
              f"{prefix}.data-00000-of-00001": staging / f"{stem}.data-00000-of-00001"}
    source, where = _open_archive(archive)
    try:
        hashing = _Hashing(source)
        reader = io.BufferedReader(hashing, 1 << 20)
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                if member.isfile() and member.name in wanted:
                    with tar.extractfile(member) as src, wanted[member.name].open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
        while reader.read(1 << 20):
            pass
    finally:
        source.close()
    actual = (hashing.bytes, hashing.digest.hexdigest())
    if actual != (size, sha) or not all(path.is_file() for path in wanted.values()):
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(f"{archive} from {where} is {actual[0]} bytes with sha256 {actual[1]}; the pinned archive is "
                           f"{size} bytes, {sha}. Removed.")
    spec = SPECS[variant]
    weights = read_checkpoint(staging / stem, lambda name: "Adam" not in name and not name.endswith("_power")
                              and "opaque_kernel" not in name)
    global_step = int(weights.pop("global_step"))
    model = build_model(spec)
    load_state(model, tf_to_torch(spec, weights))  # every model variable accounted for, in both directions
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(target / "model.safetensors"),
              metadata={"source": f"{BUCKET_URL.format(name=archive)} sha256 {sha}", "config": spec.config_name})
    shutil.rmtree(staging)
    provenance = {
        "archive": BUCKET_URL.format(name=archive), "bytes": size, "sha256": sha, "checkpoint": prefix,
        "config": spec.config_name, "code": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}", "global_step": global_step,
        "tensorflow_parameters": tensorflow_parameter_count(weights),
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "terms": TERMS,
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    del torch
    return {"variant_dir": str(target), "global_step": str(global_step), "source": where}
