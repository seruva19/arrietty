"""Checkpoint provisioning for MuseCoco.

Both models come from the authors' Hugging Face repositories (card licence tag `apache-2.0`, the only statement of terms;
neither repository carries a licence file), pinned by revision and every used file by size and sha256:

* `XinXuNLPer/MuseCoco_attribute2music` - `attribute2music.pt`, a fairseq training
  checkpoint containing the model, architecture arguments and Adam state. It is read
  weights-only (with `argparse.Namespace` admitted); the model is written as
  safetensors and the architecture arguments as JSON.
* `XinXuNLPer/MuseCoco_text2attribute` - the BERT-large attribute classifier: `pytorch_model.bin` read weights-only and
  written as safetensors, with its `config.json` and `tokenizer.json`. `optimizer.pt`, `scheduler.pt` and the trainer
  state in the same repository are not downloaded.

Every provisioning downloads into `<variant>/staging/`, checks each file's size and digest, converts, and removes the
staging directory - the raw checkpoint and the classifier pickle are not kept beside the converted weights.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

A2M_REPO = ("XinXuNLPer/MuseCoco_attribute2music", "8d9df584e3e09da88601546e7980323221f12644")
T2A_REPO = ("XinXuNLPer/MuseCoco_text2attribute", "3a4f5610206240f6d81971a0e69f7489dcc8ba2e")
CODE = ("microsoft/muzic", "2b8739671ba06f819f31f568b8a79da581aaf6f9")
A2M_CHECKPOINT = ("attribute2music.pt", 14_546_294_489, "b3d99658eee895f8773a86d1f41e32e9e11df7e0c4b0e899e175e31b9f62955f")
T2A_WEIGHTS = ("pytorch_model.bin", 1_345_836_413, "85dd23b1a3b6ea8927b77cdb4a011d8396c4f2f23d8808938369dbe58e1ea71b")
T2A_FILES = (
    ("config.json", 671, "a016f90383251b42e6fb3b398c50272787a60e3a59a233cb0fea797d17a46d2f"),
    ("tokenizer.json", 722_622, "4dff9640b5ca42d043853ce894d464ef9225644a9a70ac77c13ff3e344dc6b24"),
)
A2M_PARAMETERS = 1_212_161_474  # counts the one-element version buffer and sinusoid placeholder
A2M_TENSORS = 390
A2M_LOGICAL_IDENTITY = {
    "logical_sha256": "710edc5bd3d347828bb64da2ad38113a92464f835abff839e335edf04efdb628",
    "tensors": A2M_TENSORS,
    "parameters": A2M_PARAMETERS,
}
T2A_LOGICAL_IDENTITY = {
    "logical_sha256": "153716c008c3095a418c3a759bdc2034f7a6158ff8815dcb6f5c64411467e696",
    "tensors": 514,
    "parameters": 336_416_475,
}
A2M_ARGS = ("arch", "decoder_embed_dim", "decoder_ffn_embed_dim", "decoder_layers", "decoder_attention_heads", "decoder_normalize_before",
            "no_decoder_final_norm", "share_decoder_input_output_embed", "decoder_learned_pos", "no_scale_embedding", "dropout",
            "attention_dropout", "activation_fn", "truncated_length", "command_mask_prob", "sample_break_mode", "criterion", "lr",
            "warmup_updates", "weight_decay", "adam_betas", "adam_eps", "update_freq", "batch_size", "max_update", "seed")

VARIANT_DIRS = {"musecoco-1billion": "musecoco-1billion"}
A2M_SAFETENSORS = "attribute2music.safetensors"
A2M_ARGS_FILE = "attribute2music_args.json"
T2A_DIR = "text2attribute"
STAGING = "staging"
FILES = (A2M_SAFETENSORS, A2M_ARGS_FILE, f"{T2A_DIR}/model.safetensors", f"{T2A_DIR}/config.json", f"{T2A_DIR}/tokenizer.json", "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_musecoco_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_bytes(tensor) -> bytes:
    import torch

    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _logical_tensor_sha256(tensors) -> str:
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name]
        digest.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        digest.update(_tensor_bytes(value))
    return digest.hexdigest()


def _safetensors_identity(path: Path) -> dict[str, object]:
    from safetensors import safe_open

    digest = hashlib.sha256()
    count = parameters = 0
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        for name in sorted(handle.keys()):
            value = handle.get_tensor(name)
            digest.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
            digest.update(_tensor_bytes(value))
            count += 1
            parameters += value.numel()
    return {
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "logical_sha256": digest.hexdigest(),
        "tensors": count,
        "parameters": parameters,
        "metadata": metadata,
    }


def _expected_raw_provenance() -> dict[str, object]:
    return {
        "attribute_to_music": {
            "repo": A2M_REPO[0], "revision": A2M_REPO[1], "file": A2M_CHECKPOINT[0],
            "bytes": A2M_CHECKPOINT[1], "sha256": A2M_CHECKPOINT[2], "parameters": A2M_PARAMETERS,
        },
        "text_to_attribute": {
            "repo": T2A_REPO[0], "revision": T2A_REPO[1],
            "files": {pin[0]: {"bytes": pin[1], "sha256": pin[2]} for pin in (T2A_WEIGHTS, *T2A_FILES)},
        },
        "code": {"repo": CODE[0], "commit": CODE[1]},
    }


def validate_musecoco_assets(root: Path, variant: str) -> Path:
    target = variant_dir(root, variant)
    missing = [name for name in FILES if not (target / name).is_file()]
    if missing:
        raise RuntimeError(f"MuseCoco assets are incomplete: {', '.join(missing)}")
    try:
        provenance = json.loads((target / "PROVENANCE.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("MuseCoco PROVENANCE.json is unreadable") from exc
    expected_raw = _expected_raw_provenance()
    for key, expected in expected_raw.items():
        if provenance.get(key) != expected:
            raise RuntimeError(f"MuseCoco provenance does not match pinned {key} identity")
    converted = provenance.get("converted")
    expected_names = (A2M_SAFETENSORS, A2M_ARGS_FILE, f"{T2A_DIR}/model.safetensors", f"{T2A_DIR}/config.json", f"{T2A_DIR}/tokenizer.json")
    if not isinstance(converted, dict) or set(converted) != set(expected_names):
        raise RuntimeError("MuseCoco converted-file provenance is incomplete")
    for relative in expected_names:
        path = target / relative
        actual = _safetensors_identity(path) if path.suffix == ".safetensors" else {
            "bytes": path.stat().st_size, "sha256": _sha256(path),
        }
        recorded = dict(converted[relative]) if isinstance(converted[relative], dict) else {}
        source_logical = recorded.pop("source_logical_sha256", None)
        if source_logical is not None and source_logical != actual.get("logical_sha256"):
            raise RuntimeError(f"MuseCoco converted tensor identity is not bound to its pinned source: {relative}")
        if recorded != actual:
            raise RuntimeError(f"MuseCoco converted asset changed: {relative}")
        expected_logical = {
            A2M_SAFETENSORS: A2M_LOGICAL_IDENTITY,
            f"{T2A_DIR}/model.safetensors": T2A_LOGICAL_IDENTITY,
        }.get(relative)
        if expected_logical is not None and {
            key: actual[key] for key in expected_logical
        } != expected_logical:
            raise RuntimeError(f"MuseCoco converted tensor identity does not match the pinned release: {relative}")
    for pin in T2A_FILES:
        relative = f"{T2A_DIR}/{pin[0]}"
        if converted[relative]["bytes"] != pin[1] or converted[relative]["sha256"] != pin[2]:
            raise RuntimeError(f"MuseCoco released text-to-attribute file changed: {relative}")
    return target


def _fetch(staging: Path, repo: tuple[str, str], pin: tuple[str, int, str]) -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, local_dir=str(staging / repo[0].split("/")[1])))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        raise RuntimeError(f"{repo[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return path


def download_musecoco_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import argparse

    import torch
    from safetensors.torch import save_file

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown MuseCoco variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / STAGING
    (target / T2A_DIR).mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)

    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(str(_fetch(staging, A2M_REPO, A2M_CHECKPOINT)), map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["model"]
    a2m_logical = _logical_tensor_sha256(state)
    parameters, tensors = sum(v.numel() for v in state.values()), len(state)
    if {"logical_sha256": a2m_logical, "tensors": tensors, "parameters": parameters} != A2M_LOGICAL_IDENTITY:
        raise RuntimeError(f"MuseCoco's attribute-to-music model holds {parameters} values in {tensors} entries; the pinned release holds {A2M_PARAMETERS} in {A2M_TENSORS}")
    save_file({k: v.contiguous() for k, v in state.items()}, str(target / A2M_SAFETENSORS),
              metadata={"source": f"{A2M_REPO[0]}@{A2M_REPO[1]} {A2M_CHECKPOINT[0]} sha256 {A2M_CHECKPOINT[2]}"})
    args = vars(checkpoint["args"])
    (target / A2M_ARGS_FILE).write_text(json.dumps({k: args.get(k) for k in A2M_ARGS}, indent=2, default=str), encoding="utf-8")
    del checkpoint, state

    t2a_state = torch.load(str(_fetch(staging, T2A_REPO, T2A_WEIGHTS)), map_location="cpu", weights_only=True)
    t2a_tensors = len(t2a_state)
    t2a_logical = _logical_tensor_sha256(t2a_state)
    t2a_parameters = sum(value.numel() for value in t2a_state.values())
    if {"logical_sha256": t2a_logical, "tensors": t2a_tensors, "parameters": t2a_parameters} != T2A_LOGICAL_IDENTITY:
        raise RuntimeError("MuseCoco's text-to-attribute tensor identity does not match the pinned release")
    save_file({k: v.contiguous() for k, v in t2a_state.items()}, str(target / T2A_DIR / "model.safetensors"),
              metadata={"source": f"{T2A_REPO[0]}@{T2A_REPO[1]} {T2A_WEIGHTS[0]} sha256 {T2A_WEIGHTS[2]}"})
    del t2a_state
    for pin in T2A_FILES:
        shutil.copyfile(_fetch(staging, T2A_REPO, pin), target / T2A_DIR / pin[0])
    shutil.rmtree(staging)  # the raw checkpoint (with its optimiser state) and the classifier pickle are not kept

    a2m_identity = _safetensors_identity(target / A2M_SAFETENSORS)
    t2a_identity = _safetensors_identity(target / T2A_DIR / "model.safetensors")
    if a2m_identity["logical_sha256"] != a2m_logical or t2a_identity["logical_sha256"] != t2a_logical:
        raise RuntimeError("MuseCoco safetensors conversion changed the released tensor identity")
    converted = {
        A2M_SAFETENSORS: {**a2m_identity, "source_logical_sha256": a2m_logical},
        A2M_ARGS_FILE: {"bytes": (target / A2M_ARGS_FILE).stat().st_size, "sha256": _sha256(target / A2M_ARGS_FILE)},
        f"{T2A_DIR}/model.safetensors": {**t2a_identity, "source_logical_sha256": t2a_logical},
        **{
            f"{T2A_DIR}/{pin[0]}": {
                "bytes": (target / T2A_DIR / pin[0]).stat().st_size,
                "sha256": _sha256(target / T2A_DIR / pin[0]),
            }
            for pin in T2A_FILES
        },
    }
    provenance = {
        **_expected_raw_provenance(),
        "converted": converted,
        "terms": "Apache-2.0 per both model cards' licence tag (no licence file); code MIT (microsoft/muzic); training MIDI sources may be unlicensed",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    validate_musecoco_assets(root, variant)
    return {"variant_dir": str(target), "attribute_to_music_tensors": str(tensors), "text_to_attribute_tensors": str(t2a_tensors)}
