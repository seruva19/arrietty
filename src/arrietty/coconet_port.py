#!/usr/bin/env python
"""Port Magenta's Coconet from TensorFlow to PyTorch, once.

Coconet's released checkpoint uses TensorFlow. This converter produces the
tensor-only PyTorch assets consumed by Arrietty's runtime.

This module ships in the installed wheel. Online checkpoint preparation installs
the exact conversion dependencies in a temporary environment and invokes it
automatically. TensorFlow is excluded from the model runtime. For a separate manual
conversion environment, use:

    python -m pip install tensorflow-cpu==2.20.0 numpy==2.2.6 safetensors==0.8.0 PyYAML==6.0.3
    python -m arrietty.coconet_port \\
        --checkpoint checkpoints/coconet/.coconet-64layers-128filters.tensorflow \\
        --output checkpoints/coconet/coconet-64layers-128filters

It writes `model.safetensors`, `config.json` and `PROVENANCE.json`. The provenance
records the source URL, the checkpoint's own hyper-parameter file and a hash of every
tensor, so a converted artefact can always be traced back to what produced it.

The conversion itself is mechanical, and the two places it could go wrong silently are
both checked rather than trusted:

* **Layout.** TensorFlow stores a conv kernel as `(kh, kw, in, out)` and PyTorch as
  `(out, in, kh, kw)`. A wrong permutation still loads and still runs.
* **Coverage.** Every variable in the checkpoint must be consumed and every parameter
  in the PyTorch module must be filled. The script fails if either side has leftovers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from arrietty.assets.coconet import (
    CONVERTED_FILE_PINS,
    CONVERTED_LOGICAL_SHA256,
    CONVERTED_PARAMETER_COUNT,
    CONVERTED_TENSOR_COUNT,
    SOURCE_BYTES,
    SOURCE_REPO,
    SOURCE_SHA256,
    SOURCE_URL,
    TENSORFLOW_FILE_PINS,
)

# The released checkpoint's own `config` file; recorded here so the port is reproducible
# without it, and asserted against it when it is present.
RELEASED_HPARAMS = {
    "num_layers": 64,
    "num_filters": 128,
    "num_instruments": 4,
    "num_pitches": 46,
    "min_pitch": 36,
    "max_pitch": 81,
    "crop_piece_len": 64,
    "batch_norm_variance_epsilon": 1e-07,
    "use_residual": True,
    "architecture": "straight",
    "mask_indicates_context": True,
    "separate_instruments": True,
    "rescale_loss": True,
    "optimize_mask_only": False,
    "quantization_level": 0.125,
}

def straight_layers(num_layers: int, num_filters: int, input_depth: int, output_depth: int):
    """Upstream's `Straight` architecture, from `lib_hparams.py`.

    One 3x3 entry layer, `num_layers - 3` 3x3 body layers, then two 2x2 layers of which
    the last has no activation and narrows to the output depth.
    """
    layers = [(3, 3, input_depth, num_filters)]
    layers += [(3, 3, num_filters, num_filters)] * (num_layers - 3)
    layers.append((2, 2, num_filters, num_filters))
    layers.append((2, 2, num_filters, output_depth))
    return layers


def _export_to_staging(checkpoint: Path, staging: Path) -> dict:
    import numpy as np
    import tensorflow as tf
    from safetensors.numpy import save_file

    source_files = {}
    for name, expected in TENSORFLOW_FILE_PINS.items():
        path = checkpoint / name
        if not path.is_file():
            raise SystemExit(f"pinned Coconet conversion input is missing: {path}")
        actual = (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        if actual != expected:
            raise SystemExit(f"pinned Coconet conversion input changed: {name} is {actual}, expected {expected}")
        source_files[name] = {"bytes": actual[0], "sha256": actual[1]}

    hparams = dict(RELEASED_HPARAMS)
    config_file = checkpoint / "config"
    if config_file.is_file():
        import yaml

        released = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        for key, expected in RELEASED_HPARAMS.items():
            if key in released and released[key] != expected:
                raise SystemExit(
                    f"the checkpoint's config disagrees with this script on {key}: "
                    f"{released[key]!r} vs {expected!r}. The port was written for the "
                    f"64-layer 128-filter release; do not convert a different one "
                    f"without re-reading the architecture."
                )

    index = tf.train.load_checkpoint(str(checkpoint / "best_model.ckpt"))
    shapes = index.get_variable_to_shape_map()
    available = set(shapes)

    layers = straight_layers(
        hparams["num_layers"], hparams["num_filters"],
        input_depth=2 * hparams["num_instruments"],
        output_depth=hparams["num_instruments"],
    )
    tensors: dict[str, "np.ndarray"] = {}
    consumed: set[str] = set()

    for position, (kh, kw, fan_in, fan_out) in enumerate(layers):
        scope = f"model/conv{position}"
        weights = index.get_tensor(f"{scope}/weights")
        consumed.add(f"{scope}/weights")
        if tuple(weights.shape) != (kh, kw, fan_in, fan_out):
            raise SystemExit(
                f"conv{position} is {weights.shape} but the architecture says "
                f"{(kh, kw, fan_in, fan_out)}"
            )
        # (kh, kw, in, out) -> (out, in, kh, kw)
        tensors[f"layers.{position}.conv.weight"] = np.ascontiguousarray(
            weights.transpose(3, 2, 0, 1)
        )

        # Batch norm: gamma and popmean/popvariance are stored as [1, 1, 1, C].
        for source, target in (
            ("gamma", "weight"), ("beta", "bias"),
            ("popmean", "running_mean"), ("popvariance", "running_var"),
        ):
            name = f"{scope}/{source}"
            if name not in available:
                raise SystemExit(f"{name} is absent; this is not the batch-norm release")
            consumed.add(name)
            tensors[f"layers.{position}.norm.{target}"] = np.ascontiguousarray(
                index.get_tensor(name).reshape(-1)
            )

    # Coverage, both ways. Anything left over means the architecture here is not the
    # architecture in the file.
    # Training state is not part of the model. Matched on the last path component so
    # that a prefix like `model/beta1_power` is recognised too.
    TRAINING_STATE = {
        "global_step", "beta1_power", "beta2_power", "learning_rate",
    }
    leftover = sorted(
        name for name in available - consumed
        if name.rsplit("/", 1)[-1] not in TRAINING_STATE
        and "Adam" not in name and "Momentum" not in name
    )
    if leftover:
        raise SystemExit(
            f"{len(leftover)} checkpoint variables were not consumed, so the port does "
            f"not describe this model: {leftover[:8]}"
        )

    model_path = staging / "model.safetensors"
    config_path = staging / "config.json"
    save_file(tensors, str(model_path))
    config_path.write_text(json.dumps(hparams, indent=2), encoding="utf-8")

    digest = hashlib.sha256()
    for name in sorted(tensors):
        digest.update(name.encode())
        digest.update(tensors[name].tobytes())
    converted_files = {
        "model.safetensors": (model_path.stat().st_size, hashlib.sha256(model_path.read_bytes()).hexdigest()),
        "config.json": (config_path.stat().st_size, hashlib.sha256(config_path.read_bytes()).hexdigest()),
    }
    logical_sha256 = digest.hexdigest()
    if converted_files != CONVERTED_FILE_PINS:
        raise RuntimeError(
            f"converted Coconet files differ from the reviewed output: {converted_files}"
        )
    if logical_sha256 != CONVERTED_LOGICAL_SHA256:
        raise RuntimeError(
            "converted Coconet tensor stream differs from the reviewed output: "
            f"{logical_sha256}"
        )
    if (len(tensors), int(sum(t.size for t in tensors.values()))) != (
        CONVERTED_TENSOR_COUNT,
        CONVERTED_PARAMETER_COUNT,
    ):
        raise RuntimeError("converted Coconet tensor or parameter count differs from the reviewed output")
    provenance = {
        "ported_from": "TensorFlow",
        "source_url": SOURCE_URL,
        "source_archive_bytes": SOURCE_BYTES,
        "source_archive_sha256": SOURCE_SHA256,
        "source_files": source_files,
        "upstream": f"https://github.com/{SOURCE_REPO[0]}@{SOURCE_REPO[1]} (magenta/models/coconet)",
        "upstream_revision": SOURCE_REPO[1],
        "terms": "Apache-2.0",
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
        "tensor_count": CONVERTED_TENSOR_COUNT,
        "parameter_count": CONVERTED_PARAMETER_COUNT,
        "sha256": CONVERTED_LOGICAL_SHA256,
        "model_safetensors_bytes": converted_files["model.safetensors"][0],
        "model_safetensors_sha256": converted_files["model.safetensors"][1],
        "config_json_bytes": converted_files["config.json"][0],
        "config_json_sha256": converted_files["config.json"][1],
        "note": (
            "Converted by the installed arrietty.coconet_port module. The runtime needs only PyTorch; "
            "TensorFlow is required for the conversion and nothing else."
        ),
    }
    provenance_path = staging / "PROVENANCE.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def export(checkpoint: Path, output: Path) -> dict:
    """Convert into an isolated sibling and atomically publish an absent target."""
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing Coconet conversion target: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        provenance = _export_to_staging(checkpoint, staging)
        from arrietty.assets.coconet import validated_ported_provenance

        if not validated_ported_provenance(staging):
            raise RuntimeError("staged Coconet conversion failed its provenance/file integrity check")
        os.replace(staging, output)
        return provenance
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    provenance = export(arguments.checkpoint, arguments.output)
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
