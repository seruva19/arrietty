"""Checkpoint provisioning for Musika.

Every file is fetched at a pinned Hub revision and checked against its pinned size and sha256 before it is read; the
four repositories are tagged `license: mit` on their model cards, as is the code (marcoppasini/musika LICENSE):

* **The autoencoder**, `marcop/musika_ae`: `enc.h5`, `enc2.h5`, `dec.h5`, `dec2.h5` (shared by every variant).
* **One GAN per variant**, `marcop/musika_misc` / `musika_techno` / `musika_misc_small`: `gen.h5`, `gen_ema.h5`,
  `critic.h5`, the two Adam states `opt_dec.npy` / `opt_disc.npy` and the gradient-penalty `switch.npy`.

Keras h5 weights are read with h5py (no Keras, no pickle) and saved as safetensors in PyTorch layout, loaded strictly
into the restated modules. The optimiser states are NumPy object arrays, which `np.load` can only read by unpickling;
they are read by an unpickler that resolves nothing but NumPy's array reconstruction, so no other code can run.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import shutil
from pathlib import Path
from typing import Any

CODE = ("marcoppasini/musika", "b1e6e79dd99b041935a142c19f2c785efff6f461")
AE_REPO = ("marcop/musika_ae", "4572cc3d89d024e14db630b1796c93afdf1186ff")
AE_PINS = {
    "enc.h5": (19_196_936, "e56882c9e62aa4703a6d088efc374bfc534a4a8b4f3cdc0418fab1f0da1795a7"),
    "enc2.h5": (15_986_152, "b2f2f2b2b2879ad14690b2e64eb59f3b5dc3fbffaa88b37fdf5e8735b9dad305"),
    "dec.h5": (50_781_776, "9aebbb210da611415c8e15b4bd7cc62c20d6a702169c709c3e6cc3912fb0aa84"),
    "dec2.h5": (26_616_400, "ffc4c0d6821e23247889a2252da86f9ba22ad6425d004790457e0c2e57e18c65"),
}
GAN_REPOS = {
    "misc": ("marcop/musika_misc", "93a17d8e9065af30379d27fcd7e3f26b12a17d48", {
        "gen.h5": (62_200_696, "fb1a2e1ec5f37e4512bd4f602ad92fa42464f25ddbac3a01f6a4d597f90c3e03"),
        "gen_ema.h5": (62_200_720, "2f0cb86f0bf22a568f1ef1ad5782d11543f9779069de996b81907328eeb24c8e"),
        "critic.h5": (83_234_208, "3b9bcb7790cd09fb585be1e926664f4b468974b561807efe66ee8bcaa9ad8520"),
        "opt_dec.npy": (124_003_224, "f7495f9af153b240b933af163704e826fd6777f3d0495a10d3e4192d5f52df94"),
        "opt_disc.npy": (166_296_980, "4288fbe6cf718f2727dbfbf9628d90714212d082839a50b6566d76cb6fcba275"),
        "switch.npy": (132, "117a33caa790efc51aed2820cfdec67eb5352910ee08d8c33f24fe9dd400bec1"),
    }),
    "techno": ("marcop/musika_techno", "e071bf014519a495004b2d56ee5dfd3700c3fe20", {
        "gen.h5": (62_200_296, "b1a941d3b7e617426e7652536a493021555c873ec6d83478f316205cb260532a"),
        "gen_ema.h5": (62_200_304, "582149f06f50197022758a7ca981a13164364871321ab2cf0662fc6ed7d634b0"),
        "critic.h5": (83_235_440, "03f040d4a5c4bbf29c324a93349e91822c2d9815bbf407f791c1b7233b7db953"),
        "opt_dec.npy": (124_003_224, "fdb9e61ead4565e34c091ffeb7361a3e0744b94df3ca6d7437d30399ae4e2d8b"),
        "opt_disc.npy": (166_296_980, "a1c4e1552cea8b1c871271df48e818fdfd743785494dced28aca97be90f4b26f"),
        "switch.npy": (132, "10f9a735653a83928da9c0931123353bfd80f16629e4730435134cc1f0e05f54"),
    }),
    "misc-small": ("marcop/musika_misc_small", "958e0b01c6174100ccbb5cc4df55cbdf9f7354a5", {
        "gen.h5": (48_235_152, "e3ffa60560049d8ef4baaa3f6bc12858c9b1d4d15973ad6430e5b0a6ff3ac553"),
        "gen_ema.h5": (48_235_136, "1c7591381d70fd30fdb7516bd376524e7c702d96f6d38237d40c12936f8f0f86"),
        "critic.h5": (67_159_584, "8291f35b089178966e9afc8bf238c84714d2b652c15b80d83daff03f60c85d6d"),
        "opt_dec.npy": (96_084_888, "41a38974ab6556914923e66df41d8a5abc55ce488087514fdfa931de6b4c81d4"),
        "opt_disc.npy": (134_169_508, "0fdfd6dcb6c5b87ed5be321109d9ffe574d241b20b91b95eab57d4455a323d96"),
        "switch.npy": (132, "cbe48e80cf10dbdab85dac4cc058f0a38975e2d4542b19066d5a20674d299a82"),
    }),
}

AE_SAFETENSORS = "autoencoder.safetensors"
GENERATOR_SAFETENSORS = "generator.safetensors"
GENERATOR_EMA_SAFETENSORS = "generator_ema.safetensors"
CRITIC_SAFETENSORS = "critic.safetensors"
OPTIMIZER_SAFETENSORS = "optimizer.safetensors"
FILES = (AE_SAFETENSORS, GENERATOR_SAFETENSORS, GENERATOR_EMA_SAFETENSORS, CRITIC_SAFETENSORS, OPTIMIZER_SAFETENSORS, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_musika_checkpoints(root: Path, variant: str) -> list[str]:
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
        raise RuntimeError(f"{label} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return actual


class _ArrayUnpickler(pickle.Unpickler):
    """Resolves only what a pickled list of plain NumPy arrays needs."""

    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
               ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from an optimiser state")
        import importlib

        if module == "numpy":
            return getattr(importlib.import_module("numpy"), name)
        # the release was pickled by NumPy 1.x as numpy.core; NumPy 2 keeps it at numpy._core
        for candidate in ("numpy._core.multiarray", "numpy.core.multiarray"):
            try:
                return getattr(importlib.import_module(candidate), name)
            except ImportError:
                continue
        raise pickle.UnpicklingError(f"cannot resolve {module}.{name}")


def load_object_npy(path: Path) -> list[Any]:
    """An `np.save`d object array (Keras `optimizer.get_weights()`), read without a general unpickler."""
    import numpy as np

    with Path(path).open("rb") as handle:
        version = np.lib.format.read_magic(handle)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = reader(handle)
        if dtype != np.dtype(object) or len(shape) != 1:
            raise ValueError(f"{path} is not a 1-d object array")
        items = _ArrayUnpickler(io.BytesIO(handle.read())).load()
    return list(items)


def optimizer_state(items: list[Any], order: list[str], prefix: str) -> dict[str, Any]:
    """Keras OptimizerV2 Adam weights [iterations, m for each variable, v for each variable] -> named tensors."""
    import torch

    from arrietty.training.musika_runtime import _torch_layout

    if len(items) != 1 + 2 * len(order):
        raise ValueError(f"{prefix}: {len(items)} optimiser arrays for {len(order)} variables")
    state = {f"{prefix}.iterations": torch.tensor([int(items[0])], dtype=torch.int64)}
    for index, name in enumerate(order):
        state[f"{prefix}.m.{name}"] = _torch_layout(items[1 + index])
        state[f"{prefix}.v.{name}"] = _torch_layout(items[1 + len(order) + index])
    return state


def _hub(repo: str, revision: str, name: str, pin: tuple[int, str], staging: Path) -> tuple[Path, str]:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=repo, revision=revision, filename=name, local_dir=str(staging)))
    return path, _check(path, pin[0], pin[1], f"{repo}/{name}")


def convert_release(files: dict[str, Path], small: bool) -> dict[str, dict[str, Any]]:
    """Pinned release files -> the state dicts saved by `download_musika_checkpoints` (also used by the probe)."""
    import numpy as np

    from arrietty.training import musika_runtime as rt

    ae_modules = {"enc": rt.Encoder(), "enc2": rt.Encoder2(), "dec": rt.Decoder(), "dec2": rt.Decoder2()}
    ae = {}
    for name, module in ae_modules.items():
        state, _ = rt.keras_state(module, rt.read_h5_layers(files[f"{name}.h5"]))
        module.load_state_dict(state, strict=True)
        ae.update({f"{name}.{key}": value for key, value in state.items()})
    out = {"autoencoder": ae}
    gen_state, gen_order = rt.keras_state(rt.Generator(small), rt.read_h5_layers(files["gen.h5"]))
    ema_state, _ = rt.keras_state(rt.Generator(small), rt.read_h5_layers(files["gen_ema.h5"]))
    critic_state, critic_order = rt.keras_state(rt.Critic(small), rt.read_h5_layers(files["critic.h5"]))
    for model, state in ((rt.Generator(small), gen_state), (rt.Generator(small), ema_state), (rt.Critic(small), critic_state)):
        model.load_state_dict(state, strict=True)
    optimizer = {**optimizer_state(load_object_npy(files["opt_dec.npy"]), gen_order, "generator"),
                 **optimizer_state(load_object_npy(files["opt_disc.npy"]), critic_order, "critic")}
    import torch

    optimizer["switch"] = torch.tensor([float(np.load(str(files["switch.npy"]), allow_pickle=False))], dtype=torch.float32)
    out.update(generator=gen_state, generator_ema=ema_state, critic=critic_state, optimizer=optimizer)
    return out


def _save(tensors: dict[str, Any], output: Path, source: str) -> int:
    from safetensors.torch import save_file

    save_file({name: value.contiguous() for name, value in tensors.items()}, str(output), metadata={"source": source})
    return len(tensors)


def download_musika_checkpoints(root: Path, variant: str) -> dict[str, str]:
    from arrietty.configs.musika import SMALL_VARIANTS

    if variant not in GAN_REPOS:
        raise ValueError(f"Unknown Musika variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, Any] = {"code": {"repo": CODE[0], "commit": CODE[1], "terms": "MIT (Copyright (c) 2022 Marco Pasini)"}}
    files: dict[str, Path] = {}
    digests: dict[str, dict[str, Any]] = {}
    for name, pin in AE_PINS.items():
        files[name], digests[f"{AE_REPO[0]}/{name}"] = _hub(AE_REPO[0], AE_REPO[1], name, pin, staging / "ae")
    repo, revision, pins = GAN_REPOS[variant]
    for name, pin in pins.items():
        files[name], digests[f"{repo}/{name}"] = _hub(repo, revision, name, pin, staging / "gan")
    converted = convert_release(files, variant in SMALL_VARIANTS)
    source = f"{AE_REPO[0]}@{AE_REPO[1]} + {repo}@{revision}"
    counts = {
        "autoencoder_tensors": _save(converted["autoencoder"], target / AE_SAFETENSORS, f"{AE_REPO[0]}@{AE_REPO[1]}"),
        "generator_tensors": _save(converted["generator"], target / GENERATOR_SAFETENSORS, f"{repo}@{revision} gen.h5"),
        "generator_ema_tensors": _save(converted["generator_ema"], target / GENERATOR_EMA_SAFETENSORS, f"{repo}@{revision} gen_ema.h5"),
        "critic_tensors": _save(converted["critic"], target / CRITIC_SAFETENSORS, f"{repo}@{revision} critic.h5"),
        "optimizer_tensors": _save(converted["optimizer"], target / OPTIMIZER_SAFETENSORS, source),
    }
    provenance.update({
        "autoencoder": {"repo": AE_REPO[0], "revision": AE_REPO[1], "terms": "MIT (model card tag)"},
        "gan": {"repo": repo, "revision": revision, "variant": variant, "terms": "MIT (model card tag)",
                "optimizer_iterations": int(converted["optimizer"]["generator.iterations"][0]),
                "switch": float(converted["optimizer"]["switch"][0])},
        "sha256": {key: value for key, value in digests.items()}, **counts,
        "read_without_pickle_execution": True,
    })
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    shutil.rmtree(staging)
    return {"variant_dir": str(target), **{k: str(v) for k, v in counts.items()}}
