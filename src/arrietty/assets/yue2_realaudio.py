"""Pinned community real-audio assets for YuE2, converted to safe formats.

Every artefact comes from a pinned Hugging Face revision and is checked against its size and
sha256 before it is read. All three sources derive from YuE2-3B and are CC BY-NC 4.0, the same
terms as the YuE2 weights, so they change nothing about the backend's non-commercial status.

* **Token head**, ``Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4``
  ``tokenizer_head_joint_v4.pt``: MERT-v2-FullSong layer-20 features to YuE2 semantic codes.
  Read with ``weights_only=True``, checked strictly against the head's module tree, and saved as
  ``tokenizer-head-v4.safetensors``.
* **NAR companion**, same repository, ``nar_lora_joint_v4.pt``: a rank-32 LoRA over the NAR
  attention and MLP projections of all 28 layers plus full ``vae2llm``/``llm2vae``. Its positional
  tensor list is mapped to named modules and saved as ``nar-companion-v4.safetensors``.
* **Minted regularizer**, dataset ``Mothersuperior/yue2-minted-corpus``,
  ``regularizer/minted_regularizer_pack.pt``: 4,732 YuE2-generated songs as true semantic tokens
  with their captions and lyrics. A pickle of NumPy arrays; it is read under an explicit
  allow-list of NumPy's array constructors (no other callable can run) and saved as
  ``minted-regularizer-v1.safetensors``.
* **MERT-v2-FullSong** (``m-a-p``, CC BY-NC 4.0): safetensors weights plus remote model code that
  was reviewed at the pinned revision. The code files are pinned by sha256 and re-checked before
  every ``trust_remote_code`` load.
* **v9 matched pair**, the tokenizer repository at a newer immutable revision:
  ``tokenizer_head_joint_v9.safetensors`` and ``nar_lora_joint_v9.safetensors`` are native safe
  state dictionaries. They are installed byte-for-byte only after size, sha256, exact-key,
  shape, rank, and finiteness checks; no pickle or release code is read.

The downloaded ``.pt`` files are deleted after conversion.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable

from arrietty.config import ConfigError

NAME = "mothersuperior-v4"
V9_NAME = "mothersuperior-v9"
TOKENIZER = ("Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4", "f2278a2e005dc4ecc421c53a0929f62b3aeb2280")
TOKENIZER_V9 = ("Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4", "e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5")
CORPUS = ("Mothersuperior/yue2-minted-corpus", "5d00559c3daa5cfb7a61fbe32158c8c08f9b5f35")
MERT = ("m-a-p/MERT-v2-FullSong", "d8ba1c745e733b3908ce6ad16ebeb17ac7600a42")

HEAD_PIN = ("tokenizer_head_joint_v4.pt", 171_305_291, "d23c4f757a05f031134b8471ec84245ec2338966516e1a9e26a17ff300a5f87e")
COMPANION_PIN = ("nar_lora_joint_v4.pt", 140_626_123, "df175dbf9405a8e15b2c3f8dbdcc97303575f763787f227b03029020e28102fe")
HEAD_V9_PIN = ("tokenizer_head_joint_v9.safetensors", 171_278_808, "06440f25605c6c12c4e517ef033d7b70b8d9e961b3b06aa3848b1f8028fd7eb8")
COMPANION_V9_PIN = ("nar_lora_joint_v9.safetensors", 140_560_592, "585f303da1d5252d228d1e8ac6d4c4d11d970df9297406935cc8bdafa49cfa7e")
REGULARIZER_PIN = ("regularizer/minted_regularizer_pack.pt", 101_878_861, "bdd9b9780de46bb0752c3e3bc101869759493443c6e35b1b2d4a2c5033eadc4e")
MERT_PINS = {
    "model.safetensors": (2_529_812_848, "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d"),
    "config.json": (882, "f2e194895f58be3ddba327255db129ff0e3bee550cc0ecf08e4d22d79ce3bca3"),
    "configuration_mert2.py": (3_860, "77b53ec9d7ee31a599d744fb006e812c7eeaf7390deb46e2f460cf8c17b00bd6"),
    "modeling_mert2.py": (17_081, "b1a3174e5649c4b26b0c90d8626f0adacfbbba111a58ed3bb72ad651945a2f5c"),
    "preprocessor_config.json": (215, "fc7337f113b71062b8efd03f8a43a07aa769ce85c6a53fdc0b3bb90c299fe63f"),
    "LICENSE": (20_000, "73593d6cad4ca80f3ab1448a4908f92ab802dfffe029561e3b12fa7d07c8b87c"),
}

HEAD_FILE = "tokenizer-head-v4.safetensors"
COMPANION_FILE = "nar-companion-v4.safetensors"
HEAD_V9_FILE = HEAD_V9_PIN[0]
COMPANION_V9_FILE = COMPANION_V9_PIN[0]
REGULARIZER_FILE = "minted-regularizer-v1.safetensors"
MERT_DIR = "MERT-v2-FullSong"
PROVENANCE = "PROVENANCE.json"
COMPONENTS = {"encoder": (HEAD_FILE, MERT_DIR), "companion": (COMPANION_FILE,), "regularizer": (REGULARIZER_FILE,)}
REALAUDIO_NAMES = (NAME, V9_NAME)
TERMS = "CC BY-NC 4.0 (derived from YuE2-3B); non-commercial use only"

# YuE2-3B projection shapes (out, in) for the companion's NAR targets.
HIDDEN, KV, INTERMEDIATE, LAYERS = 2048, 1024, 6144, 28
NAR_TARGETS = (("nar_self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("nar_mlp", ("gate_proj", "up_proj", "down_proj")))
SHAPES = {"q_proj": (HIDDEN, HIDDEN), "k_proj": (KV, HIDDEN), "v_proj": (KV, HIDDEN), "o_proj": (HIDDEN, HIDDEN),
          "gate_proj": (INTERMEDIATE, HIDDEN), "up_proj": (INTERMEDIATE, HIDDEN), "down_proj": (HIDDEN, INTERMEDIATE)}
IO_SHAPES = {"vae2llm.weight": (HIDDEN, 64), "vae2llm.bias": (HIDDEN,), "llm2vae.weight": (64, HIDDEN), "llm2vae.bias": (64,)}


def realaudio_dir(checkpoints_dir: Path) -> Path:
    return Path(checkpoints_dir) / "realaudio"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def companion_keys(layers: int = LAYERS) -> Iterable[str]:
    for index in range(layers):
        for module, names in NAR_TARGETS:
            for name in names:
                yield f"model.layers.{index}.{module}.{name}"


def _component_files(component: str, choices: dict[str, str]) -> tuple[str, ...]:
    choice = choices.get(component, NAME)
    if component == "encoder" and choice == V9_NAME:
        return HEAD_V9_FILE, MERT_DIR
    if component == "companion" and choice == V9_NAME:
        return (COMPANION_V9_FILE,)
    if component in {"encoder", "companion"} and choice != NAME:
        raise ConfigError(f"Unknown YuE2 real-audio asset choice for {component}: {choice}")
    return COMPONENTS[component]


def missing_realaudio_assets(root: Path, components: Iterable[str], *, choices: dict[str, str] | None = None) -> list[str]:
    root = Path(root)
    choices = choices or {}
    missing = []
    for component in components:
        for name in _component_files(component, choices):
            path = root / name
            if not (path / "model.safetensors").is_file() if name == MERT_DIR else not path.is_file():
                missing.append(name)
    return missing


def _verify(path: Path, size: int, digest: str, label: str) -> None:
    actual_size = path.stat().st_size
    if actual_size != size:
        raise ConfigError(f"{label} is {actual_size} bytes; the pinned file is {size}")
    actual = sha256_file(path)
    if actual != digest:
        raise ConfigError(f"{label} has sha256 {actual}; the pinned file is {digest}")


def verify_mert_snapshot(directory: Path, *, weights: bool = False) -> None:
    """Check the reviewed MERT code and configuration (and optionally the weights) by sha256."""
    directory = Path(directory)
    for name, (size, digest) in MERT_PINS.items():
        path = directory / name
        if not path.is_file():
            raise ConfigError(f"MERT-v2-FullSong snapshot is missing {name}: {directory}")
        if name == "model.safetensors" and not weights:
            if path.stat().st_size != size:
                raise ConfigError("MERT-v2-FullSong weights do not match the pinned size")
            continue
        _verify(path, size, digest, f"MERT-v2-FullSong {name}")


def _fetch(repo: tuple[str, str], pin: tuple[str, int, str], staging: Path, repo_type: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    name, size, digest = pin
    path = Path(hf_hub_download(repo_id=repo[0], filename=name, revision=repo[1], repo_type=repo_type,
                                local_dir=str(staging / repo[0].split("/")[1])))
    try:
        _verify(path, size, digest, f"{repo[0]}/{name}")
    except ConfigError:
        path.unlink()
        raise
    return path


def _save_safetensors(tensors: dict, path: Path, metadata: dict[str, str]) -> None:
    from safetensors.torch import save_file

    temporary = path.with_name(path.name + ".tmp")
    save_file({key: value.detach().contiguous() for key, value in tensors.items()}, str(temporary), metadata=metadata)
    temporary.replace(path)


def _install_native_safetensors(source: Path, destination: Path, pin: tuple[str, int, str], *, component: str) -> dict:
    """Validate a native release safetensors file and install it byte-for-byte."""
    if source.suffix.lower() != ".safetensors":
        raise ConfigError(f"YuE2 {component} v9 must be a safetensors file")
    if component == "head":
        from arrietty.training.yue2_encoder import inspect_native_token_head

        summary = inspect_native_token_head(source)
    elif component == "companion":
        from arrietty.training.yue2_companion import inspect_native_companion

        summary = inspect_native_companion(source)
    else:  # pragma: no cover - private API guard
        raise ConfigError(f"Unknown native YuE2 component: {component}")
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    _verify(temporary, pin[1], pin[2], f"installed YuE2 {component} v9")
    temporary.replace(destination)
    return summary


def convert_head(source: Path, destination: Path) -> dict:
    import torch

    from arrietty.training.yue2_encoder import FEATURE_RECIPE, MERT_LAYER, build_token_head

    checkpoint = torch.load(str(source), map_location="cpu", weights_only=True)
    state = checkpoint.get("model") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict) or "pos" not in state:
        raise ConfigError("Token head checkpoint has no model state")
    window = int(state["pos"].shape[1])
    expected = build_token_head(window=window).state_dict()
    if set(state) != set(expected):
        raise ConfigError(f"Token head tensors differ from the head architecture: {sorted(set(state) ^ set(expected))[:4]}")
    for key, value in expected.items():
        if tuple(state[key].shape) != tuple(value.shape) or not torch.isfinite(state[key]).all():
            raise ConfigError(f"Token head tensor {key} has an unexpected shape or non-finite values")
    _save_safetensors({key: state[key].float() for key in expected}, destination, {
        "format": "yue2-token-head-v1", "window": str(window), "mert_layer": str(MERT_LAYER), "recipe": FEATURE_RECIPE,
        "source": f"{TOKENIZER[0]}@{TOKENIZER[1]}/{HEAD_PIN[0]}", "source_sha256": HEAD_PIN[2],
    })
    return {"tensors": len(expected), "window": window}


def convert_companion(source: Path, destination: Path) -> dict:
    import torch

    checkpoint = torch.load(str(source), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or set(checkpoint) != {"lora", "io", "rank"}:
        raise ConfigError("NAR companion checkpoint must hold exactly lora, io, and rank")
    rank, values = int(checkpoint["rank"]), list(checkpoint["lora"])
    keys = list(companion_keys())
    if len(values) != 2 * len(keys):
        raise ConfigError(f"NAR companion has {len(values)} LoRA tensors; YuE2-3B needs {2 * len(keys)}")
    tensors = {}
    for index, key in enumerate(keys):
        down, up = values[2 * index], values[2 * index + 1]
        out_features, in_features = SHAPES[key.rsplit(".", 1)[1]]
        if tuple(down.shape) != (rank, in_features) or tuple(up.shape) != (out_features, rank):
            raise ConfigError(f"NAR companion shape mismatch at {key}")
        tensors[f"{key}.lora_down.weight"] = down.float()
        tensors[f"{key}.lora_up.weight"] = up.float()
    io = checkpoint["io"]
    for name, shape in IO_SHAPES.items():
        module, kind = name.split(".")
        value = io[module][kind]
        if tuple(value.shape) != shape:
            raise ConfigError(f"NAR companion projection shape mismatch at {name}")
        tensors[name] = value.float()
    if not all(torch.isfinite(value).all() for value in tensors.values()):
        raise ConfigError("NAR companion contains non-finite tensors")
    _save_safetensors(tensors, destination, {
        "format": "yue2-nar-companion-v1", "rank": str(rank), "scale": "1.0", "layers": str(LAYERS),
        "source": f"{TOKENIZER[0]}@{TOKENIZER[1]}/{COMPANION_PIN[0]}", "source_sha256": COMPANION_PIN[2],
    })
    return {"tensors": len(tensors), "rank": rank}


def _numpy_allow_list():
    import numpy as np

    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # NumPy 1.x
        from numpy.core.multiarray import _reconstruct
    allowed = [_reconstruct, np.ndarray, np.dtype]
    allowed += [(_reconstruct, "numpy.core.multiarray._reconstruct"), (_reconstruct, "numpy._core.multiarray._reconstruct")]
    allowed += [type(np.dtype(kind)) for kind in (np.int16, np.int32, np.int64, np.uint16, np.uint32)]
    return allowed


def read_regularizer_pack(source: Path) -> list[dict]:
    """Read the pickled pack with only NumPy's array constructors allowed, then validate it."""
    import numpy as np
    import torch

    with torch.serialization.safe_globals(_numpy_allow_list()):
        data = torch.load(str(source), map_location="cpu", weights_only=True)
    if not isinstance(data, list) or not data:
        raise ConfigError("The minted regularizer must be a nonempty list")
    names = set()
    for item in data:
        if not isinstance(item, dict) or set(item) != {"name", "src", "style", "lyrics", "codec"}:
            raise ConfigError("Invalid minted regularizer record")
        codec = item["codec"]
        if (not isinstance(codec, np.ndarray) or codec.ndim != 1 or not len(codec)
                or not np.issubdtype(codec.dtype, np.integer) or codec.min() < 0 or codec.max() >= 32768):
            raise ConfigError(f"Invalid regularizer semantic tokens for {item.get('name')}")
        if item["src"] not in {"minted", "minted_val"} or not all(isinstance(item[k], str) for k in ("name", "style", "lyrics")):
            raise ConfigError("Invalid minted regularizer record fields")
        if item["name"] in names:
            raise ConfigError(f"Duplicate regularizer song: {item['name']}")
        names.add(item["name"])
    return data


def convert_regularizer(source: Path, destination: Path) -> dict:
    import numpy as np
    import torch

    data = read_regularizer_pack(source)
    lengths = np.array([len(item["codec"]) for item in data], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    codec = np.concatenate([item["codec"].astype(np.int32) for item in data])
    records = [{key: item[key] for key in ("name", "src", "style", "lyrics")} for item in data]
    _save_safetensors({"codec": torch.from_numpy(codec), "offsets": torch.from_numpy(offsets)}, destination, {
        "format": "yue2-minted-regularizer-v1", "records": json.dumps(records, ensure_ascii=True),
        "source": f"{CORPUS[0]}@{CORPUS[1]}/{REGULARIZER_PIN[0]}", "source_sha256": REGULARIZER_PIN[2],
    })
    return {"songs": len(records), "validation_songs": sum(r["src"] == "minted_val" for r in records),
            "frames": int(lengths.sum())}


def load_regularizer(path: Path) -> list[dict]:
    """Read the converted pack: tokens as NumPy views, text from the header. No pickle."""
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import load_file

    with safe_open(str(path), framework="np") as handle:
        metadata = handle.metadata() or {}
    if metadata.get("format") != "yue2-minted-regularizer-v1":
        raise ConfigError(f"Not a converted minted regularizer: {path}")
    arrays = load_file(str(path))
    codec, offsets = arrays["codec"], arrays["offsets"]
    records = json.loads(metadata["records"])
    if codec.dtype != np.int32 or len(offsets) != len(records) + 1 or int(offsets[-1]) != len(codec):
        raise ConfigError(f"Converted minted regularizer is inconsistent: {path}")
    return [{**record, "codec": codec[int(offsets[i]):int(offsets[i + 1])]} for i, record in enumerate(records)]


def _read_provenance(root: Path) -> dict:
    path = root / PROVENANCE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write_provenance(root: Path, value: dict) -> None:
    temporary = root / (PROVENANCE + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / PROVENANCE)


def ensure_realaudio_assets(root: Path, components: Iterable[str], *, allow_download: bool,
                            staging: Path | None = None, choices: dict[str, str] | None = None) -> dict[str, Path]:
    """Provision, verify, and convert the requested components; return their local paths."""
    root = Path(root)
    components = sorted(set(components))
    choices = choices or {}
    unknown = set(components) - set(COMPONENTS)
    if unknown:
        raise ConfigError(f"Unknown YuE2 real-audio components: {sorted(unknown)}")
    # Validate choices even when all requested files already exist.
    for component in components:
        _component_files(component, choices)
    missing = missing_realaudio_assets(root, components, choices=choices)
    if missing and not allow_download:
        raise ConfigError(f"Missing YuE2 real-audio assets {missing} under {root}; enable auto_download_checkpoints "
                          "or run with network access once")
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(staging) if staging is not None else root / "staging"
    provenance = _read_provenance(root)
    base = {"terms": TERMS}
    encoder_choice = choices.get("encoder", NAME)
    companion_choice = choices.get("companion", NAME)
    if "encoder" in components and encoder_choice == NAME and not (root / HEAD_FILE).is_file():
        raw = _fetch(TOKENIZER, HEAD_PIN, staging)
        summary = convert_head(raw, root / HEAD_FILE)
        provenance["head"] = {**base, "repo": TOKENIZER[0], "revision": TOKENIZER[1], "file": HEAD_PIN[0],
                              "sha256": HEAD_PIN[2], "bytes": HEAD_PIN[1], "converted": HEAD_FILE,
                              "converted_sha256": sha256_file(root / HEAD_FILE), "mert_revision": MERT[1],
                              "mert_weights_sha256": MERT_PINS["model.safetensors"][1], **summary}
        raw.unlink()
    if "encoder" in components and encoder_choice == V9_NAME:
        destination = root / HEAD_V9_FILE
        if destination.is_file():
            _verify(destination, HEAD_V9_PIN[1], HEAD_V9_PIN[2], "YuE2 v9 token head")
            from arrietty.training.yue2_encoder import inspect_native_token_head

            summary = inspect_native_token_head(destination)
        else:
            raw = _fetch(TOKENIZER_V9, HEAD_V9_PIN, staging)
            summary = _install_native_safetensors(raw, destination, HEAD_V9_PIN, component="head")
            raw.unlink()
        provenance["head_v9"] = {
            **base, "name": V9_NAME, "repo": TOKENIZER_V9[0], "revision": TOKENIZER_V9[1],
            "file": HEAD_V9_PIN[0], "sha256": HEAD_V9_PIN[2], "bytes": HEAD_V9_PIN[1],
            "installed": HEAD_V9_FILE, "installed_sha256": HEAD_V9_PIN[2],
            "mert_revision": MERT[1], "mert_weights_sha256": MERT_PINS["model.safetensors"][1], **summary,
        }
    if "encoder" in components and not (root / MERT_DIR / "model.safetensors").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(MERT[0], revision=MERT[1], local_dir=str(root / MERT_DIR), allow_patterns=sorted(MERT_PINS))
        verify_mert_snapshot(root / MERT_DIR, weights=True)
        provenance["mert"] = {"repo": MERT[0], "revision": MERT[1], "files": {k: {"bytes": v[0], "sha256": v[1]} for k, v in MERT_PINS.items()},
                              "terms": "CC BY-NC 4.0 weights; remote code reviewed at the pinned revision"}
    if "companion" in components and companion_choice == NAME and not (root / COMPANION_FILE).is_file():
        raw = _fetch(TOKENIZER, COMPANION_PIN, staging)
        summary = convert_companion(raw, root / COMPANION_FILE)
        provenance["companion"] = {**base, "repo": TOKENIZER[0], "revision": TOKENIZER[1], "file": COMPANION_PIN[0],
                                   "sha256": COMPANION_PIN[2], "bytes": COMPANION_PIN[1], "converted": COMPANION_FILE,
                                   "converted_sha256": sha256_file(root / COMPANION_FILE), **summary}
        raw.unlink()
    if "companion" in components and companion_choice == V9_NAME:
        destination = root / COMPANION_V9_FILE
        if destination.is_file():
            _verify(destination, COMPANION_V9_PIN[1], COMPANION_V9_PIN[2], "YuE2 v9 NAR companion")
            from arrietty.training.yue2_companion import inspect_native_companion

            summary = inspect_native_companion(destination)
        else:
            raw = _fetch(TOKENIZER_V9, COMPANION_V9_PIN, staging)
            summary = _install_native_safetensors(raw, destination, COMPANION_V9_PIN, component="companion")
            raw.unlink()
        provenance["companion_v9"] = {
            **base, "name": V9_NAME, "repo": TOKENIZER_V9[0], "revision": TOKENIZER_V9[1],
            "file": COMPANION_V9_PIN[0], "sha256": COMPANION_V9_PIN[2], "bytes": COMPANION_V9_PIN[1],
            "installed": COMPANION_V9_FILE, "installed_sha256": COMPANION_V9_PIN[2], **summary,
        }
    if "regularizer" in components and not (root / REGULARIZER_FILE).is_file():
        raw = _fetch(CORPUS, REGULARIZER_PIN, staging, repo_type="dataset")
        summary = convert_regularizer(raw, root / REGULARIZER_FILE)
        provenance["regularizer"] = {**base, "repo": CORPUS[0], "revision": CORPUS[1], "file": REGULARIZER_PIN[0],
                                     "sha256": REGULARIZER_PIN[2], "bytes": REGULARIZER_PIN[1], "converted": REGULARIZER_FILE,
                                     "converted_sha256": sha256_file(root / REGULARIZER_FILE), **summary}
        raw.unlink()
    if staging.is_dir() and staging.parent == root:
        shutil.rmtree(staging, ignore_errors=True)
    _write_provenance(root, provenance)
    paths: dict[str, Path] = {"root": root, "provenance": root / PROVENANCE}
    if "encoder" in components:
        paths.update(head=root / (HEAD_V9_FILE if encoder_choice == V9_NAME else HEAD_FILE), mert=root / MERT_DIR)
    if "companion" in components:
        paths["companion"] = root / (COMPANION_V9_FILE if companion_choice == V9_NAME else COMPANION_FILE)
    if "regularizer" in components:
        paths["regularizer"] = root / REGULARIZER_FILE
    return paths
