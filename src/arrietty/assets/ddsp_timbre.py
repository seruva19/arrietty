"""Checkpoint provisioning for DDSP timbre transfer.

The released models are the five "solo instrument" autoencoders Magenta's timbre-transfer colab downloads
(`gs://ddsp/models/timbre_transfer_colab/2021-07-08/solo_<instrument>_ckpt`, served over HTTPS from
storage.googleapis.com). Each is a TensorFlow object-graph checkpoint (`ckpt-<step>.index` + `.data-00000-of-00001`)
and its `operative_config-0.gin`. TensorFlow is not a dependency: the index (a snappy-compressed LevelDB table of
`BundleEntryProto` records) and the raw little-endian tensor data are read here in plain Python, every file first
checked against its pinned size and sha256. The model weights and the Adam slots the checkpoint carries are saved as
safetensors under PyTorch names; the gin file is kept for provenance. `dataset_statistics.pkl` (a pickled scikit-learn
quantile transform used only by the colab's optional loudness auto-adjust) is never downloaded or unpickled.

Terms: the code is Apache-2.0 (magenta/ddsp LICENSE); the checkpoints are published by Magenta without a separate
licence file, as the pretrained models of that Apache-2.0 project and its Apache-2.0 colab.
"""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
from pathlib import Path

CODE = ("magenta/ddsp", "cf5e62dfe5d5c80aa14761832233a2e68e840e53")  # ddsp 3.7.0
BASE_URL = "https://storage.googleapis.com/ddsp/models/timbre_transfer_colab/2021-07-08"
DATA_SIZE = 58_210_801

# variant: (folder, step, {file: (size, sha256)})
RELEASES: dict[str, tuple[str, int, dict[str, tuple[int, str]]]] = {
    "solo-violin": ("solo_violin_ckpt", 40000, {
        "ckpt-40000.index": (2588, "83e1ae3c86d66f8b41949d63a020e1cfefe8dc6b6b5585c49d12d56732e2b659"),
        "ckpt-40000.data-00000-of-00001": (DATA_SIZE, "83a427cbfe18c259790731822ee58431a2ffd49deb4a1cd6bb0224384039b314"),
        "operative_config-0.gin": (4269, "62fe6179837f58f65a87e3e5b2b3b615d0ae571330cc9489ee33154e7148fcc8"),
    }),
    "solo-flute": ("solo_flute_ckpt", 20000, {
        "ckpt-20000.index": (2585, "5ffc4c15bc6855ec549b84ae8dcbf86fb58380cf80e12eeb8ff062c123bd169d"),
        "ckpt-20000.data-00000-of-00001": (DATA_SIZE, "f2ab02267cd448621b0c2aa94cd15a82c16db1a285e1dfbb6987f9c4a6782424"),
        "operative_config-0.gin": (4263, "957a8be785091caf1030a3e52d2b24f101b3c3db46b19a4deba8e4792a5bcef1"),
    }),
    "solo-flute2": ("solo_flute2_ckpt", 20000, {
        "ckpt-20000.index": (2590, "dc845bde9f3bebd7cbb38ee11d3d57a0883824136cbd02f732a7c1ea00b84b69"),
        "ckpt-20000.data-00000-of-00001": (DATA_SIZE, "fb39ee656047503cd79304f7566143d337f5807cc2f31fe9004e55e0113e1fae"),
        "operative_config-0.gin": (4269, "39136d8721431037f1f4a9c238b4f609910e59a5b6df2cf1e020defc4d1dacea"),
    }),
    "solo-trumpet": ("solo_trumpet_ckpt", 20000, {
        "ckpt-20000.index": (2590, "fde966e83c8f7b474be6cd3b9a6b91bc3a1385e7856b7a45b2cefbf61a288621"),
        "ckpt-20000.data-00000-of-00001": (DATA_SIZE, "689d5ca68f972540f6ebc54e48ede7779dbec0a39b3919dbb770eaf5092c2512"),
        "operative_config-0.gin": (4275, "61c3b08d76f744c72a2d3724ff38bae5c02f1fb53b09670359256d6e953766e0"),
    }),
    "solo-tenor-saxophone": ("solo_tenor_saxophone_ckpt", 20000, {
        "ckpt-20000.index": (2586, "afa875131d9b7ef414f14049d127fecfb9b4abe5d44f24560e5f1e4d707e9084"),
        "ckpt-20000.data-00000-of-00001": (DATA_SIZE, "07cf9eefb638ec1c2c70188aea25a4878afb4baf35a10c570d84f3db5304dfe1"),
        "operative_config-0.gin": (4317, "9e139b4984e0e7cab5fbf376781907ec918fb61aa57ee7ab9e296e8744c6d1fd"),
    }),
}
CREPE_PIN = ("torchcrepe/assets/full.pth", 88_991_291, "133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986")

MODEL_SAFETENSORS = "model.safetensors"
OPTIMIZER_SAFETENSORS = "optimizer.safetensors"
GIN_FILE = "operative_config-0.gin"
FILES = (MODEL_SAFETENSORS, OPTIMIZER_SAFETENSORS, GIN_FILE, "PROVENANCE.json")
TF_DTYPES = {1: "<f4", 9: "<i8"}  # DT_FLOAT, DT_INT64: the only dtypes in these checkpoints
OBJECT_GRAPH_KEY = "_CHECKPOINTABLE_OBJECT_GRAPH"


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_ddsp_timbre_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, size: int, sha: str, label: str, *, remove: bool = True) -> str:
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        if remove:
            path.unlink()
        raise RuntimeError(f"{label} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return actual


def crepe_weights() -> Path:
    """torchcrepe's bundled CREPE full weights, checked against the pin (the package is the only source)."""
    import torchcrepe

    path = Path(torchcrepe.__file__).resolve().parent / "assets" / "full.pth"
    _check(path, CREPE_PIN[1], CREPE_PIN[2], f"torchcrepe {CREPE_PIN[0]}", remove=False)
    return path


# ---------------------------------------------------------------- TensorFlow checkpoint reading, without TensorFlow

def _varint(data: bytes, index: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = data[index]
        index += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, index


def snappy_decompress(data: bytes) -> bytes:
    """Raw snappy (the block compression LevelDB tables use)."""
    length, i = _varint(data, 0)
    out = bytearray()
    while i < len(data):
        tag = data[i]
        i += 1
        kind = tag & 3
        if kind == 0:
            size = tag >> 2
            if size >= 60:
                width = size - 59
                size = int.from_bytes(data[i:i + width], "little")
                i += width
            size += 1
            out += data[i:i + size]
            i += size
            continue
        if kind == 1:
            size, offset = ((tag >> 2) & 7) + 4, ((tag >> 5) << 8) | data[i]
            i += 1
        elif kind == 2:
            size, offset = (tag >> 2) + 1, int.from_bytes(data[i:i + 2], "little")
            i += 2
        else:
            size, offset = (tag >> 2) + 1, int.from_bytes(data[i:i + 4], "little")
            i += 4
        if offset == 0 or offset > len(out):
            raise ValueError("corrupt snappy block")
        for _ in range(size):
            out.append(out[-offset])
    if len(out) != length:
        raise ValueError("snappy length mismatch")
    return bytes(out)


def _table_block(buffer: bytes, offset: int, size: int) -> list[tuple[bytes, bytes]]:
    data = buffer[offset:offset + size]
    compression = buffer[offset + size]
    if compression == 1:
        data = snappy_decompress(data)
    elif compression != 0:
        raise ValueError(f"unsupported table compression {compression}")
    restarts = struct.unpack("<I", data[-4:])[0]
    end = len(data) - 4 - 4 * restarts
    i, key, entries = 0, b"", []
    while i < end:
        shared, i = _varint(data, i)
        unshared, i = _varint(data, i)
        value_length, i = _varint(data, i)
        key = key[:shared] + data[i:i + unshared]
        i += unshared
        entries.append((key, data[i:i + value_length]))
        i += value_length
    return entries


def _proto_fields(data: bytes) -> list[tuple[int, object]]:
    i, fields = 0, []
    while i < len(data):
        tag, i = _varint(data, i)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value, i = _varint(data, i)
        elif wire == 2:
            length, i = _varint(data, i)
            value, i = data[i:i + length], i + length
        elif wire == 5:
            value, i = struct.unpack("<I", data[i:i + 4])[0], i + 4
        elif wire == 1:
            value, i = struct.unpack("<Q", data[i:i + 8])[0], i + 8
        else:
            raise ValueError(f"unsupported wire type {wire}")
        fields.append((number, value))
    return fields


def read_bundle_index(path: Path) -> dict[str, dict]:
    """{tensor name: {dtype, shape, shard, offset, size}} from a TensorBundle `.index` file."""
    buffer = Path(path).read_bytes()
    footer = buffer[-48:]
    if struct.unpack("<Q", footer[-8:])[0] != 0xDB4775248B80FB57:
        raise ValueError(f"{path} is not a TensorFlow checkpoint index")
    i = 0
    _, i = _varint(footer, i)
    _, i = _varint(footer, i)
    index_offset, i = _varint(footer, i)
    index_size, i = _varint(footer, i)
    entries: dict[str, dict] = {}
    for _, handle in _table_block(buffer, index_offset, index_size):
        offset, j = _varint(handle, 0)
        size, _ = _varint(handle, j)
        for key, value in _table_block(buffer, offset, size):
            if not key:
                continue  # BundleHeaderProto
            record = {"dtype": 0, "shape": [], "shard": 0, "offset": 0, "size": 0}
            for number, field in _proto_fields(value):
                if number == 1:
                    record["dtype"] = field
                elif number == 2:
                    record["shape"] = [dict(_proto_fields(dim)).get(1, 0) for n, dim in _proto_fields(field) if n == 2]
                elif number in (3, 4, 5):
                    record[{3: "shard", 4: "offset", 5: "size"}[number]] = field
            entries[key.decode("utf-8")] = record
    return entries


def read_bundle(index_path: Path, data_path: Path) -> dict[str, "object"]:
    """Every numeric tensor of a single-shard checkpoint as numpy arrays (the object graph proto is skipped)."""
    import numpy as np

    index = read_bundle_index(index_path)
    tensors = {}
    with Path(data_path).open("rb") as handle:
        for name, record in index.items():
            if name == OBJECT_GRAPH_KEY:
                continue
            if record["shard"] != 0 or record["dtype"] not in TF_DTYPES:
                raise ValueError(f"unexpected checkpoint entry {name}: {record}")
            dtype = np.dtype(TF_DTYPES[record["dtype"]])
            count = int(np.prod(record["shape"])) if record["shape"] else 1
            if count * dtype.itemsize != record["size"]:
                raise ValueError(f"{name}: {record['size']} bytes do not hold {record['shape']} {dtype}")
            handle.seek(record["offset"])
            tensors[name] = np.frombuffer(handle.read(record["size"]), dtype=dtype).reshape(record["shape"]).copy()
    return tensors


# ---------------------------------------------------------------- names: TensorFlow object graph -> PyTorch modules

VALUE, SLOT = "/.ATTRIBUTES/VARIABLE_VALUE", "/.OPTIMIZER_SLOT/optimizer/{}/.ATTRIBUTES/VARIABLE_VALUE"


def _gru_reorder(array, axis):
    """Keras stacks GRU gates as (update z, reset r, candidate h); PyTorch as (reset, update, new)."""
    import numpy as np

    z, r, h = np.split(array, 3, axis=axis)
    return np.concatenate([r, z, h], axis=axis)


def torch_state(tensors: dict, suffix: str = VALUE) -> dict[str, "object"]:
    """The decoder and reverb of `ddsp.training.models.Autoencoder` under this backend's module names.

    `suffix` selects the variables themselves or one of Adam's slots (the same linear maps apply to both)."""
    state = {}

    def get(name):
        return tensors[f"model/decoder/{name}{suffix}"]

    def fc_stack(prefix, target):
        for layer in range(3):
            base = f"{prefix}/layer_with_weights-{layer}"
            state[f"{target}.{layer}.dense.weight"] = get(f"{base}/layer_with_weights-0/kernel").T
            state[f"{target}.{layer}.dense.bias"] = get(f"{base}/layer_with_weights-0/bias")
            state[f"{target}.{layer}.norm.weight"] = get(f"{base}/layer_with_weights-1/gamma")
            state[f"{target}.{layer}.norm.bias"] = get(f"{base}/layer_with_weights-1/beta")

    for stack in range(2):
        fc_stack(f"input_stacks/{stack}", f"decoder.input_stacks.{stack}")
    fc_stack("out_stack", "decoder.out_stack")
    state["decoder.rnn.weight_ih_l0"] = _gru_reorder(get("rnn/rnn/cell/kernel"), axis=1).T
    state["decoder.rnn.weight_hh_l0"] = _gru_reorder(get("rnn/rnn/cell/recurrent_kernel"), axis=1).T
    bias = get("rnn/rnn/cell/bias")
    state["decoder.rnn.bias_ih_l0"] = _gru_reorder(bias[0], axis=0)
    state["decoder.rnn.bias_hh_l0"] = _gru_reorder(bias[1], axis=0)
    state["decoder.dense_out.weight"] = get("dense_out/kernel").T
    state["decoder.dense_out.bias"] = get("dense_out/bias")
    state["reverb_ir"] = tensors[f"model/processor_group/reverb/ir{suffix}"]
    return state


def convert_checkpoint(tensors: dict) -> tuple[dict, dict, dict]:
    """(model state, Adam slots `exp_avg.<name>` / `exp_avg_sq.<name>`, facts). Refuses anything left unmapped."""
    import numpy as np

    model = torch_state(tensors, VALUE)
    optimizer = {f"exp_avg.{k}": v for k, v in torch_state(tensors, SLOT.format("m")).items()}
    optimizer.update({f"exp_avg_sq.{k}": v for k, v in torch_state(tensors, SLOT.format("v")).items()})
    used = sum(int(np.prod(v.shape)) for v in model.values()) * 3
    stored = sum(int(v.size) for k, v in tensors.items() if k.startswith("model/"))
    if used != stored:
        raise ValueError(f"checkpoint holds {stored} model values, the mapping uses {used}")
    iterations = int(tensors["optimizer/iter" + VALUE])
    facts = {"iterations": iterations, "beta_1": float(tensors["optimizer/beta_1" + VALUE]),
             "beta_2": float(tensors["optimizer/beta_2" + VALUE]), "decay": float(tensors["optimizer/decay" + VALUE]),
             "parameters": sum(int(np.prod(v.shape)) for v in model.values()), "tensors": len(model)}
    return model, optimizer, facts


def contiguous_float32(arrays: dict) -> dict:
    """Return C-ordered float32 copies so transposed Dense and GRU kernels serialize in logical element order."""
    import numpy as np

    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in arrays.items()}


def _fetch(url: str, target: Path, size: int, sha: str) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as handle:  # noqa: S310 - pinned https URL
        while block := response.read(1 << 20):
            handle.write(block)
    partial.replace(target)
    return _check(target, size, sha, url)


def download_ddsp_timbre_checkpoints(root: Path, variant: str) -> dict[str, str]:
    from safetensors.numpy import save_file

    if variant not in RELEASES:
        raise ValueError(f"Unknown DDSP timbre variant: {variant}")
    folder, step, files = RELEASES[variant]
    target = variant_dir(root, variant)
    staging = target / "staging"
    digests = {}
    for name, (size, sha) in files.items():
        path = staging / name
        if path.is_file():
            digests[name] = _check(path, size, sha, name)
        else:
            digests[name] = _fetch(f"{BASE_URL}/{folder}/{name}", path, size, sha)
    tensors = read_bundle(staging / f"ckpt-{step}.index", staging / f"ckpt-{step}.data-00000-of-00001")
    model, optimizer, facts = convert_checkpoint(tensors)
    if facts["iterations"] != step:
        raise RuntimeError(f"{variant}: checkpoint iteration {facts['iterations']} is not the release step {step}")
    source = f"{BASE_URL}/{folder} ckpt-{step}"
    save_file(contiguous_float32(model), str(target / MODEL_SAFETENSORS), metadata={"source": source})
    save_file(contiguous_float32(optimizer), str(target / OPTIMIZER_SAFETENSORS),
              metadata={"source": source, "slots": "keras Adam m/v", "iterations": str(facts["iterations"])})
    (target / GIN_FILE).write_bytes((staging / GIN_FILE).read_bytes())
    provenance = {
        "variant": variant, "url": f"{BASE_URL}/{folder}", "files": {n: {"size": files[n][0], "sha256": d} for n, d in digests.items()},
        "code": {"repo": CODE[0], "commit": CODE[1]}, **facts,
        "read_without_tensorflow": True, "not_downloaded": ["dataset_statistics.pkl (pickled scikit-learn object)"],
        "terms": "Apache-2.0 code (magenta/ddsp); checkpoints published by Magenta with no separate licence file",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    for name in files:
        (staging / name).unlink()
    staging.rmdir()
    return {"variant_dir": str(target), "parameters": str(facts["parameters"]), "step": str(step)}
