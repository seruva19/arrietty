"""Checkpoint provisioning for DDSP-Piano.

The release is committed inside the upstream repository (lrenault/ddsp-piano, Apache-2.0) at
`ddsp_piano/model_weights/v2/ckpt-225000` with its architecture `ddsp_piano/configs/maestro-v2.gin`; both are fetched
from the pinned commit over HTTPS (raw.githubusercontent.com), every file checked against its pinned size and sha256.
The TensorFlow object-graph checkpoint is read without TensorFlow by the `ddsp_timbre` backend's reader (snappy LevelDB
index, raw little-endian tensors); the model and the legacy Keras Adam slots are saved as safetensors under PyTorch names
and the raw files are deleted. The `dafx22` checkpoint of the same repository (the papers' first model: other modules,
16 kHz, no optimiser state) is not provisioned.

Terms: the source is Apache-2.0. The checkpoint has no separate stated licence, and its rights remain unverified.
The weights were trained on MAESTRO v3.0.0, whose recordings and MIDI are CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import json
from pathlib import Path

from arrietty.assets.ddsp_timbre import SLOT, VALUE, _check, _fetch, _gru_reorder, contiguous_float32, read_bundle

CODE = ("lrenault/ddsp-piano", "e868b7ccd3fe31b39132048a72561d7fcf1b465f")
RAW_URL = f"https://raw.githubusercontent.com/{CODE[0]}/{CODE[1]}"
TUNING_NAMES = ("alpha_b", "beta_b", "alpha_t", "beta_t", "pitch_ref", "K", "alpha")
REVERB_NAMES = ("input_gain", "output_gain", "gain_allpass", "delays_allpass", "time_rev_0_sec", "alpha_tone", "early_ir")

# variant: (checkpoint prefix in the repository, step, {repository path: (size, sha256)})
RELEASES: dict[str, tuple[str, int, dict[str, tuple[int, str]]]] = {
    "v2": ("ddsp_piano/model_weights/v2/ckpt-225000", 225000, {
        "ddsp_piano/model_weights/v2/ckpt-225000.index": (21577, "9628c42a43aacb68d8eccf1ebf19e496b86a25d30fc575f7d97033674cf51982"),
        "ddsp_piano/model_weights/v2/ckpt-225000.data-00000-of-00001": (4198370, "f5e3f10c26cb66aeee35d21b3b2744223ab98938741d1734cb79034d715a28f3"),
        "ddsp_piano/configs/maestro-v2.gin": (5408, "5e7451ce02ef7f03f3c504a4ed50a5bbe04432381a46021f97b34d044a39e1ce"),
    }),
}

MODEL_SAFETENSORS = "model.safetensors"
OPTIMIZER_SAFETENSORS = "optimizer.safetensors"
GIN_FILE = "maestro-v2.gin"
FILES = (MODEL_SAFETENSORS, OPTIMIZER_SAFETENSORS, GIN_FILE, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_ddsp_piano_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def tensor_map() -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """(trainable, frozen) rows of (PyTorch name, checkpoint variable path, kind).

    Kinds: `kernel` (Dense, transposed), `plain`, `gru_ih` / `gru_hh` (Keras gate order z, r, h -> PyTorch r, z, n, then
    transposed), `gru_b0` / `gru_b1` (the input and recurrent rows of Keras' reset-after bias, reordered). Trainable rows
    are the 96 variables whose Adam slots the checkpoint carries; frozen rows are the tuning model and note release."""
    trainable: list[tuple[str, str, str]] = []

    def dense(target: str, path: str) -> None:
        trainable.extend([(f"{target}.weight", f"{path}/kernel", "kernel"), (f"{target}.bias", f"{path}/bias", "plain")])

    def norm(target: str, path: str) -> None:
        trainable.extend([(f"{target}.weight", f"{path}/gamma", "plain"), (f"{target}.bias", f"{path}/beta", "plain")])

    def fc_stack(target: str, path: str, layers: int) -> None:
        for i in range(layers):
            dense(f"{target}.{i}.dense", f"{path}/layer_with_weights-{i}/layer_with_weights-0")
            norm(f"{target}.{i}.norm", f"{path}/layer_with_weights-{i}/layer_with_weights-1")

    def gru(target: str, path: str) -> None:
        trainable.extend([(f"{target}.weight_ih_l0", f"{path}/kernel", "gru_ih"), (f"{target}.weight_hh_l0", f"{path}/recurrent_kernel", "gru_hh"),
                          (f"{target}.bias_ih_l0", f"{path}/bias", "gru_b0"), (f"{target}.bias_hh_l0", f"{path}/bias", "gru_b1")])

    ctx, mono = "model/context_network", "model/monophonic_network"
    fc_stack("context_network.conditioning_head", f"{ctx}/conditioning_head", 2)
    fc_stack("context_network.pedal_head", f"{ctx}/pedal_head", 2)
    trainable.append(("context_network.piano_id_head.weight", f"{ctx}/piano_id_head/embeddings", "plain"))
    dense("context_network.main_dense0", f"{ctx}/main_model/layer_with_weights-0")
    gru("context_network.main_gru", f"{ctx}/main_model/layer_with_weights-1/cell")
    dense("context_network.main_dense2", f"{ctx}/main_model/layer_with_weights-2")
    norm("context_network.main_norm", f"{ctx}/main_model/layer_with_weights-3")
    dense("context_network.film", f"{ctx}/film_input_reshape")
    fc_stack("context_network.output_layer", f"{ctx}/output_layer", 2)
    for stack in range(3):
        fc_stack(f"monophonic_network.input_stacks.{stack}", f"{mono}/input_stacks/{stack}", 3)
    gru("monophonic_network.gru", f"{mono}/model/layer_with_weights-0/rnn/cell")
    fc_stack("monophonic_network.out_stack", f"{mono}/out_stack", 3)
    dense("monophonic_network.dense_out", f"{mono}/dense_out")
    for name in REVERB_NAMES:
        trainable.append((f"reverb_model.{name}.weight", f"model/reverb_model/_{name}/embeddings", "plain"))
    frozen = [(f"tuning.{name}", f"model/inharm_model/{name}/embeddings", "plain") for name in TUNING_NAMES]
    frozen.append(("release_duration", "model/note_release/layer/cell/release_duration", "plain"))
    return trainable, frozen


def to_torch(kind: str, array):
    """The linear map from a checkpoint variable (or its Adam slot, or its gradient) to the PyTorch tensor."""
    if kind == "kernel":
        return array.T
    if kind in ("gru_ih", "gru_hh"):
        return _gru_reorder(array, axis=1).T
    if kind == "gru_b0":
        return _gru_reorder(array[0], axis=0)
    if kind == "gru_b1":
        return _gru_reorder(array[1], axis=0)
    return array


def convert_checkpoint(tensors: dict) -> tuple[dict, dict, dict]:
    """(model state, Adam slots `exp_avg.<name>` / `exp_avg_sq.<name>`, facts). Refuses anything left unmapped."""
    import numpy as np

    trainable, frozen = tensor_map()
    model = {name: to_torch(kind, tensors[path + VALUE]) for name, path, kind in trainable + frozen}
    optimizer = {}
    for name, path, kind in trainable:
        optimizer[f"exp_avg.{name}"] = to_torch(kind, tensors[path + SLOT.format("m")])
        optimizer[f"exp_avg_sq.{name}"] = to_torch(kind, tensors[path + SLOT.format("v")])
    unique_trainable = {path for _, path, _ in trainable}
    used = 3 * sum(int(tensors[p + VALUE].size) for p in unique_trainable) + sum(int(tensors[p + VALUE].size) for _, p, _ in frozen)
    stored = sum(int(v.size) for k, v in tensors.items() if k.startswith("model/"))
    if used != stored:
        raise ValueError(f"checkpoint holds {stored} model values, the mapping uses {used}")
    facts = {"iterations": int(tensors["optimizer/iter" + VALUE]), "beta_1": float(tensors["optimizer/beta_1" + VALUE]),
             "beta_2": float(tensors["optimizer/beta_2" + VALUE]), "decay": float(tensors["optimizer/decay" + VALUE]),
             "trainable_variables": len(unique_trainable),
             "trainable_parameters": sum(int(np.prod(tensors[p + VALUE].shape)) for p in unique_trainable),
             "frozen_values": sum(int(tensors[p + VALUE].size) for _, p, _ in frozen), "tensors": len(model)}
    return model, optimizer, facts


def download_ddsp_piano_checkpoints(root: Path, variant: str) -> dict[str, str]:
    from safetensors.numpy import save_file

    if variant not in RELEASES:
        raise ValueError(f"Unknown DDSP-Piano variant: {variant}")
    prefix, step, files = RELEASES[variant]
    target = variant_dir(root, variant)
    staging = target / "staging"
    digests = {}
    for repo_path, (size, sha) in files.items():
        path = staging / Path(repo_path).name
        if path.is_file():
            digests[repo_path] = _check(path, size, sha, repo_path)
        else:
            digests[repo_path] = _fetch(f"{RAW_URL}/{repo_path}", path, size, sha)
    name = Path(prefix).name
    tensors = read_bundle(staging / f"{name}.index", staging / f"{name}.data-00000-of-00001")
    model, optimizer, facts = convert_checkpoint(tensors)
    if facts["iterations"] != step:
        raise RuntimeError(f"{variant}: checkpoint iteration {facts['iterations']} is not the release step {step}")
    source = f"{CODE[0]}@{CODE[1]}:{prefix}"
    save_file(contiguous_float32(model), str(target / MODEL_SAFETENSORS), metadata={"source": source})
    save_file(contiguous_float32(optimizer), str(target / OPTIMIZER_SAFETENSORS),
              metadata={"source": source, "slots": "keras legacy Adam m/v", "iterations": str(facts["iterations"])})
    (target / GIN_FILE).write_bytes((staging / GIN_FILE).read_bytes())
    provenance = {
        "variant": variant, "code": {"repo": CODE[0], "commit": CODE[1]}, "checkpoint": prefix,
        "files": {p: {"size": files[p][0], "sha256": d} for p, d in digests.items()}, **facts, "read_without_tensorflow": True,
        "terms": "Apache-2.0 source; checkpoint rights unverified; MAESTRO v3 training data CC BY-NC-SA 4.0",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    for repo_path in files:
        (staging / Path(repo_path).name).unlink()
    staging.rmdir()
    return {"variant_dir": str(target), "trainable_parameters": str(facts["trainable_parameters"]), "step": str(step)}
