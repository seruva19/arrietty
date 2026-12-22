"""Checkpoint provisioning for NNSVS.

Everything comes from `Canon/nnsvs-wavehax-base` at a pinned revision, directory `nnsvs_premium_acoustic_base_v1/`
(the Wavehax vocoder and the speaker-conditioned v2 models of the same repository are not provisioned: synthesis uses
WORLD, and v2 ships no model definitions or scalers). Each file is checked against its pinned size and sha256 before it
is read; the raw downloads are deleted once converted.

* **Time-lag, duration and acoustic models**: `model.pth` files are `{"state_dict": ...}` only (optimizer state removed
  by the publisher); they load weights-only and are saved as safetensors unchanged. Their `model.yaml` (the network
  definitions upstream instantiates) are copied beside them.
* **Feature scalers**: seven scikit-learn `MinMaxScaler` / `StandardScaler` objects pickled by joblib. They are opened
  once, here, by joblib's unpickler restricted to the classes required by the seven pinned files (the two scalers, joblib's array
  wrapper and three numpy reconstructors); anything else raises. Their arrays are saved as safetensors. Nothing reads a
  pickle again.
* **The question set** `jp_etk_002.hed` (Modified BSD, HTS Working Group) is fetched from ENUNU Training Kit at its
  v2.0.0 tag - only that data file: the kit's code is GPL-2.0 and is not used.
* The repository's `README.md` and `THIRD_PARTY_LICENSES.md`, which state the base models' terms, are kept beside them.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from pathlib import Path

WEIGHTS_REPO = ("Canon/nnsvs-wavehax-base", "664c78067f6a836439368680297708e13b04602c")
BASE_DIR = "nnsvs_premium_acoustic_base_v1"
CODE = ("nnsvs/nnsvs", "4415519486422e01df875f2a8afd69aed76286dc")
QUESTIONS = ("oatsu-gh/ENUNU_Training_Kit", "4ad349c4220da7e22c415aaa35d45c48c34ea455", "hed/jp_etk_002.hed", 15_937,
             "4032badd9b14337ae38e0cdb7cdbe6e974a3c0707a1f20b7f75967df6314b2d2")
MODELS = ("timelag", "duration", "acoustic")
MODEL_PINS = {
    "timelag": (1_663_035, "81fe583d71aef81bb45ee8b27aca991c01754addecce0b8205d060d2ec8566a0"),
    "duration": (6_701_655, "a6a0c05544b8271d6dfa7ead842faa12ddbf99abcbd44c934481e059b07063d3"),
    "acoustic": (93_869_135, "8736fba0acc61ea1db61ff4bbd009134b7edcc5bd9662a14af625a4deef7024e"),
}
YAML_PINS = {
    "timelag": (289, "ddb3223b50ef3a075dc0e4b5914efb345ab31e3448a6b8c3f758a957ed1f94d1"),
    "duration": (289, "8b9b29b0396212cf807ea4052ab27db33938ce70fd77046c3acfaed64ebdc089"),
    "acoustic": (3_084, "278aff477424e0ddc4ddaef6cf3b85cbc123f0eba20914b11a88c2413e92c00b"),
}
SCALER_PINS = {
    "in_timelag": (6_239, "62514cb6cb106b5bdb3603a171fec6595cb3471631aaacffc32e6d7ebfed284e"),
    "out_timelag": (623, "9b434891b360b9a458aae93f5c144fcc744fd947067080788a4c686e01ae14a1"),
    "in_duration": (6_239, "62514cb6cb106b5bdb3603a171fec6595cb3471631aaacffc32e6d7ebfed284e"),
    "out_duration": (623, "489dfc7fe1948eab1a447930534fa0f84501d35fbbc9e87a72b35efdd7601f64"),
    "in_acoustic": (6_319, "327c417edb48286441d81c7dbff55ed6162da08d41c7374d3f5a11c4856c23cc"),
    "out_acoustic": (2_207, "aa0ed05d3db93798eb18e7f69f79097b635f5510509bf2915fc8f81a5b332e6d"),
}
TERMS_PINS = {
    "README.md": (5_765, "a1135d5efa5f246b7ca2302136c58648f939ddcc552040a23938271e1c158615"),
    "THIRD_PARTY_LICENSES.md": (3_820, "a5b23ffecd08516544bd903aa35785c67f81ac2ad53a7b304f092a1aa06e6ad0"),
}
# required by the seven pinned joblib files; nothing else may be resolved while unpickling them
SCALER_GLOBALS = frozenset({
    ("sklearn.preprocessing._data", "MinMaxScaler"), ("sklearn.preprocessing._data", "StandardScaler"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"), ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
})
SCALER_ARRAYS = {"MinMaxScaler": ("min_", "scale_", "data_min_", "data_max_", "feature_range"),
                 "StandardScaler": ("mean_", "var_", "scale_")}

QUESTION_FILE = "qst.hed"
SCALERS_SAFETENSORS = "scalers.safetensors"
VARIANT_DIRS = {"nnsvs-canon-premium-v1": "nnsvs-canon-premium-v1"}
FILES = tuple(f"{kind}_model.safetensors" for kind in MODELS) + tuple(f"{kind}_model.yaml" for kind in MODELS) + (
    SCALERS_SAFETENSORS, QUESTION_FILE, "README.md", "THIRD_PARTY_LICENSES.md", "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_nnsvs_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, size: int, sha: str, label: str) -> str:
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{label} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
    return actual


def _hub(name: str, size: int, sha: str, staging: Path) -> tuple[Path, str]:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=WEIGHTS_REPO[0], revision=WEIGHTS_REPO[1], filename=name, local_dir=str(staging)))
    return path, _check(path, size, sha, f"{WEIGHTS_REPO[0]}/{name}")


def load_scaler_arrays(path: Path) -> tuple[str, dict]:
    """A joblib-pickled scikit-learn scaler, through an unpickler that resolves only `SCALER_GLOBALS`: (class, arrays)."""
    import inspect

    import joblib.numpy_pickle as numpy_pickle
    import numpy as np

    class Restricted(numpy_pickle.NumpyUnpickler):
        def find_class(self, module: str, name: str):  # noqa: ANN202 - pickle protocol
            if (module, name) not in SCALER_GLOBALS:
                raise pickle.UnpicklingError(f"{path.name} refers to {module}.{name}, which a scaler does not contain")
            return super().find_class(module, name)

    extra = {"ensure_native_byte_order": True} if "ensure_native_byte_order" in inspect.signature(numpy_pickle.NumpyUnpickler.__init__).parameters else {}
    with path.open("rb") as handle:
        scaler = Restricted(str(path), handle, mmap_mode=None, **extra).load()
    kind = type(scaler).__name__
    if kind not in SCALER_ARRAYS:
        raise pickle.UnpicklingError(f"{path.name} holds a {kind}, not a scaler")
    # Stored dtypes are kept (the release's MinMax in-scalers are float32, the Standard out-scalers float64):
    # upstream's `predict_timelag` feeds `in_scaler.transform(x)` to the network without casting, so float64 arrays
    # would reach a float32 convolution. `feature_range` is a tuple of Python numbers and becomes float64.
    return kind, {key: np.asarray(getattr(scaler, key)) if key != "feature_range" else np.asarray(scaler.feature_range, dtype=np.float64)
                  for key in SCALER_ARRAYS[kind]}


def convert_scalers(paths: dict[str, Path], output: Path) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    tensors, kinds = {}, {}
    for name, path in paths.items():
        kind, arrays = load_scaler_arrays(path)
        kinds[name] = kind
        for key, value in arrays.items():
            tensors[f"{name}.{key}"] = torch.from_numpy(value.copy()).contiguous()
    save_file(tensors, str(output), metadata={"kinds": json.dumps(kinds), "source": f"{WEIGHTS_REPO[0]}@{WEIGHTS_REPO[1]}"})
    return kinds


def convert_model(pickle_path: Path, output: Path, source: str) -> int:
    import torch
    from safetensors.torch import save_file

    checkpoint = torch.load(str(pickle_path), map_location="cpu", weights_only=True)
    if set(checkpoint) != {"state_dict"}:
        raise RuntimeError(f"{pickle_path.name} holds {sorted(checkpoint)}; the release ships state_dict only")
    state = {key: value.contiguous() for key, value in checkpoint["state_dict"].items()}
    save_file(state, str(output), metadata={"source": source})
    return len(state)


def _fetch_questions(target: Path) -> str:
    import urllib.request

    repo, commit, name, size, sha = QUESTIONS
    path = target / QUESTION_FILE
    with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{commit}/{name}", timeout=60) as response, path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return _check(path, size, sha, f"{repo}/{name}")


def download_nnsvs_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown NNSVS variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {"weights": {"repo": WEIGHTS_REPO[0], "revision": WEIGHTS_REPO[1], "directory": BASE_DIR}}

    for kind in MODELS:
        path, sha = _hub(f"{BASE_DIR}/{kind}/model.pth", *MODEL_PINS[kind], staging)
        tensors = convert_model(path, target / f"{kind}_model.safetensors", f"{WEIGHTS_REPO[0]}@{WEIGHTS_REPO[1]} {BASE_DIR}/{kind}/model.pth sha256 {sha}")
        yaml_path, yaml_sha = _hub(f"{BASE_DIR}/{kind}/model.yaml", *YAML_PINS[kind], staging)
        shutil.copyfile(yaml_path, target / f"{kind}_model.yaml")
        provenance[kind] = {"file": f"{BASE_DIR}/{kind}/model.pth", "sha256": sha, "tensors": tensors, "loaded_weights_only": True,
                            "model_yaml_sha256": yaml_sha}
        path.unlink()

    scaler_paths, scaler_sha = {}, {}
    for name, pin in SCALER_PINS.items():
        scaler_paths[name], scaler_sha[name] = _hub(f"{BASE_DIR}/scalers/{name}_scaler.joblib", *pin, staging)
    kinds = convert_scalers(scaler_paths, target / SCALERS_SAFETENSORS)
    provenance["scalers"] = {"sha256": scaler_sha, "kinds": kinds, "unpickled_with": sorted(".".join(g) for g in SCALER_GLOBALS)}

    for name, pin in TERMS_PINS.items():
        path, sha = _hub(name, *pin, staging)
        shutil.copyfile(path, target / name)
        provenance.setdefault("terms_files", {})[name] = sha
    provenance["questions"] = {"repo": QUESTIONS[0], "commit": QUESTIONS[1], "file": QUESTIONS[2], "sha256": _fetch_questions(target),
                               "terms": "Modified BSD (HTS Working Group), per the kit's hed/LICENSE.md"}
    shutil.rmtree(staging)
    provenance["terms"] = ("Base model terms (THIRD_PARTY_LICENSES.md): public distribution, commercial use including of fine-tuned "
                           "results, and redistribution of the base and derived models are all permitted; credit optional; "
                           "no other restriction. Each voice database's own terms apply when the database itself is used.")
    provenance["code"] = {"repo": CODE[0], "commit": CODE[1], "terms": "MIT"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{kind}_tensors": str(provenance[kind]["tensors"]) for kind in MODELS}}
