"""Checkpoint provisioning for the Piano Transformer (Magenta score2perf Music Transformer).

The released checkpoints are TensorFlow V2 checkpoints on Magenta's public bucket
(`storage.googleapis.com/magentadata/models/music_transformer/checkpoints/`), loaded by the Piano Transformer colab that
magenta/magenta's score2perf README links. They carry no licence file of their own; the only statement covering them is
the repository's Apache-2.0 licence and README. See the notice.

Per variant the `.index` and `.data-00000-of-00001` files are streamed once with their sha256 and size checked against
the pinned values (a mismatch removes them), read by this backend's own tensor-bundle reader (no TensorFlow), mapped onto
the PyTorch model with every model variable accounted for, and saved as safetensors together with the checkpoint's
Adafactor second-moment slots (so fine-tuning resumes upstream's optimiser state); the TensorFlow files are then
deleted. The `.meta` graph files are not needed and not downloaded. `MUSIC_TRANSFORMER_CKPT_DIR` may point at a
directory already holding the files; they are digest-checked the same way.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

SOURCE_REPO = ("magenta/magenta", "c15687ebd1c1cc12658cd468c737d3c24c02b918")
T2T_SOURCE = ("tensorflow/tensor2tensor", "v1.15.7", "15ea434070b341e36b356ff7224ba7d247cac8a4")
BUCKET_URL = "https://storage.googleapis.com/magentadata/models/music_transformer/checkpoints/{name}"
# variant -> {file: (bytes, sha256, GCS md5 base64)}
VARIANT_FILES = {
    "piano-transformer-unconditional": {
        "unconditional_model_16.ckpt.index": (7_604, "512b9fec519de8e55e25256408201b3939e9d498008c54af5cb2bc2fef03bd29", "EbU5/lmIkaIPsKxsVaA2rw=="),
        "unconditional_model_16.ckpt.data-00000-of-00001": (203_152_624, "d2b51fd9756a004469ef755274580d7edeac0cf7b015a1fe7c9c260fd3ac4dc6", "r2P79jrib+bWYUDufCKlFQ=="),
    },
    "piano-transformer-melody": {
        "melody_conditioned_model_16.ckpt.index": (18_427, "21a80015a495c9f249c42146110c3155f521f17deab61db8a5c9bf9781b78610", "Dn4xOap/v3WFE1jCeYirlQ=="),
        "melody_conditioned_model_16.ckpt.data-00000-of-00001": (474_065_848, "99681b44ca42a41b7e964c45772de925f6c2001454655450169f47cdfeec829b", "GYezwJIu+onWQ/HTRa+L/g=="),
    },
}
FILES = ("model.safetensors", "adafactor_slots.safetensors", "PROVENANCE.json")
TERMS = ("No licence file ships with the checkpoints; covered only by magenta/magenta's repository-wide Apache-2.0 licence "
         "and README statement that Magenta releases its models in open source. Trained on transcriptions of YouTube piano "
         "recordings (colab).")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_music_transformer_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _fetch(name: str, destination: Path) -> tuple[int, str, str]:
    local = os.environ.get("MUSIC_TRANSFORMER_CKPT_DIR")
    if local and (Path(local) / name).is_file():
        source, where = open(Path(local) / name, "rb"), str(Path(local) / name)
    else:
        where = BUCKET_URL.format(name=name)
        source = urllib.request.urlopen(where, timeout=300)  # noqa: S310 - a fixed, pinned public URL
    digest, size = hashlib.sha256(), 0
    try:
        with destination.open("wb") as handle:
            while True:
                chunk = source.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
                size += len(chunk)
                handle.write(chunk)
    finally:
        source.close()
    return size, digest.hexdigest(), where


def download_music_transformer_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.music_transformer_runtime import SPECS, build_model, load_state, read_checkpoint, tf_slots_to_named, tf_to_torch

    if variant not in VARIANT_FILES:
        raise ValueError(f"Unknown Music Transformer variant: {variant}")
    spec = SPECS[variant]
    target = variant_dir(root, variant)
    staging = target / "tensorflow"
    staging.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, (size, sha, _md5) in VARIANT_FILES[variant].items():
        actual_size, actual_sha, where = _fetch(name, staging / name)
        if (actual_size, actual_sha) != (size, sha):
            shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(f"{name} from {where} is {actual_size} bytes with sha256 {actual_sha}; the pinned file is "
                               f"{size} bytes, {sha}. Removed.")
        sources[name] = where
    weights = read_checkpoint(staging / f"{spec.checkpoint}.ckpt")
    global_step = int(weights["global_step"])
    model = build_model(spec)
    load_state(model, tf_to_torch(spec, weights))  # every model variable accounted for, in both directions
    slots = tf_slots_to_named(spec, weights)
    metadata = {"source": f"{BUCKET_URL.format(name=spec.checkpoint + '.ckpt')} ({SOURCE_REPO[0]})", "variant": variant}
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(target / "model.safetensors"), metadata=metadata)
    save_file({k: torch.as_tensor(v).contiguous() for k, v in slots.items()}, str(target / "adafactor_slots.safetensors"),
              metadata={**metadata, "orientation": "tensorflow"})
    shutil.rmtree(staging)
    provenance = {
        "files": {name: {"url": BUCKET_URL.format(name=name), "bytes": size, "sha256": sha, "gcs_md5": md5}
                  for name, (size, sha, md5) in VARIANT_FILES[variant].items()},
        "checkpoint": spec.checkpoint, "hparams": "transformer_tpu, num_hidden_layers=16 (Piano Transformer colab)",
        "code": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}; {T2T_SOURCE[0]}@{T2T_SOURCE[1]} ({T2T_SOURCE[2]})",
        "global_step": global_step,
        "training_loss_avg": float(weights.get("losses_avg/problem_0/training_loss", float("nan"))),
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "adafactor_slots": len(slots), "terms": TERMS,
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "global_step": str(global_step), "source": ", ".join(sources.values())}

