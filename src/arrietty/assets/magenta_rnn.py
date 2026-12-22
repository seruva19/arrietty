"""Checkpoint provisioning for the Magenta RNN bundles.

The bundles are `.mag` files (GeneratorBundle protobufs) on Magenta's public download host, linked from the Melody RNN
and Performance RNN READMEs of magenta/magenta ("download a pre-trained model bundle"). They carry no licence of their
own; the only statement covering them is the repository's Apache-2.0 licence and its README ("we release our models and
tools in open source"). See vendor/MagentaRNN/UPSTREAM_NOTICE.md.

Each bundle is downloaded once, its size and sha256 compared with the pinned values (a mismatch removes it), the
bundle's generator id checked, its TensorFlow V1 checkpoint read by this backend's own reader (no TensorFlow), mapped
onto the PyTorch model with every tensor accounted for, saved as safetensors, and the `.mag` file deleted.
`MAGENTA_RNN_BUNDLE_DIR` may point at a directory already holding the bundles; they are digest-checked the same way and
left in place.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

SOURCE_REPO = ("magenta/magenta", "c15687ebd1c1cc12658cd468c737d3c24c02b918")
BUNDLE_URL = "http://download.magenta.tensorflow.org/models/{name}"
# variant -> (bundle, bytes, sha256, GCS md5 (base64))
VARIANT_FILES = {
    "performance-rnn-dynamics": ("performance_with_dynamics.mag", 25_055_747,
                                 "befa1c7a7ee1d0f854813c277f40981b5763aa172a9982aae034346a76901eb9", "KYnuk29uwjyWySixz/JjKQ=="),
    "performance-rnn": ("performance.mag", 24_727_914,
                        "c2a11de423fdd838fee8f94f71274edefb0ee11022815ef66bbdf7d3a6f0e4bf", "eaTI8D1mEYQf6VPMG4rGbw=="),
    "melody-rnn-basic": ("basic_rnn.mag", 13_044_885,
                         "8726e7427cec1b1a507a8217242e0ffa117c53a4c8d7734fa904e33ee58436ff", "gSgoQLSOBfb7eABsT1fomA=="),
    "melody-rnn-lookback": ("lookback_rnn.mag", 13_728_925,
                            "d99de2ae9af9c9e229b0a6ba820b2fe9eef9a735343ecd2a0e41696fbe718736", "OpatEO2C3eZ5KuOp55TiTA=="),
}
FILES = ("model.safetensors", "PROVENANCE.json")
TERMS = ("No licence file or statement ships with the bundle; covered only by magenta/magenta's repository-wide Apache-2.0 "
         "licence and README statement that Magenta releases its models in open source")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_magenta_rnn_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_magenta_rnn_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.magenta_rnn_runtime import SPECS, build_model, load_state, parse_bundle, read_v1_checkpoint, tensorflow_parameter_count, tf_to_torch

    if variant not in VARIANT_FILES:
        raise ValueError(f"Unknown Magenta RNN variant: {variant}")
    name, size, sha, _md5 = VARIANT_FILES[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    local = os.environ.get("MAGENTA_RNN_BUNDLE_DIR")
    if local and (Path(local) / name).is_file():
        bundle_path, where, downloaded = Path(local) / name, str(Path(local) / name), False
    else:
        bundle_path, where, downloaded = target / name, BUNDLE_URL.format(name=name), True
        with urllib.request.urlopen(where, timeout=300) as response, bundle_path.open("wb") as handle:  # noqa: S310 - pinned URL
            shutil.copyfileobj(response, handle, 1 << 20)
    actual = (bundle_path.stat().st_size, _sha256(bundle_path))
    if actual != (size, sha):
        if downloaded:
            bundle_path.unlink()
        raise RuntimeError(f"{name} from {where} is {actual[0]} bytes with sha256 {actual[1]}; the pinned bundle is {size} "
                           f"bytes, {sha}." + (" Removed." if downloaded else ""))
    spec = SPECS[variant]
    bundle = parse_bundle(bundle_path.read_bytes())
    if bundle["id"] != spec.bundle_id or len(bundle["checkpoint_files"]) != 1:
        raise RuntimeError(f"{name} holds generator {bundle['id']!r} with {len(bundle['checkpoint_files'])} checkpoint files; "
                           f"expected {spec.bundle_id!r} with one")
    weights = read_v1_checkpoint(bundle["checkpoint_files"][0])
    model = build_model(spec)
    load_state(model, tf_to_torch(spec, weights))  # every model variable accounted for, in both directions
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(target / "model.safetensors"),
              metadata={"source": f"{BUNDLE_URL.format(name=name)} sha256 {sha}", "generator_id": spec.bundle_id})
    if downloaded:
        bundle_path.unlink()
    provenance = {
        "bundle": BUNDLE_URL.format(name=name), "bytes": size, "sha256": sha, "generator_id": bundle["id"],
        "generator_description": bundle["description"], "bundle_description": bundle["bundle_description"],
        "code": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}", "tensorflow_parameters": tensorflow_parameter_count(weights),
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "layers": list(spec.layers), "input_size": spec.input_size, "num_classes": spec.num_classes, "terms": TERMS,
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    del torch
    return {"variant_dir": str(target), "source": where}
