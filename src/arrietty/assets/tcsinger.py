"""Checkpoint provisioning for TCSinger.

The authors' Hugging Face repository `AaronZ345/TCSinger` (MIT), pinned by revision and every file by digest. Only two
of its checkpoints are needed:

* `checkpoints/SDLM/model_ckpt_steps_120000.ckpt` - the final stage's training state. Its `model` is the acoustic model
  with the style-and-duration language model, the weights upstream's inference loads; its `model_decoder` is the style
  adaptive decoder, identical to the separately released SAD checkpoint. The separately released acoustic checkpoint
  differs from the copy inside (up to 0.79) and is not what inference uses, so neither separate file is downloaded.
* `checkpoints/hifigan/model_ckpt_steps_1000000.ckpt` and its `config.yaml` - the 48 kHz NSF-HiFiGAN (`model_gen`),
  byte-identical to StyleSinger's.

Pickles are read only after their digest matches, weights-only; the state dicts are saved as safetensors.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO = ("AaronZ345/TCSinger", "e432855039251db5707901a3f89cd33506c1e1ac")
CODE = ("AaronZ345/TCSinger", "aa49e529bc2c0bd4f40d9a1093817aec0a0df332")
SDLM = ("checkpoints/SDLM/model_ckpt_steps_120000.ckpt", 2_650_549_953, "265db88bd7542ea1a628cfa04a97449855a9c29c75b39b8a0ede92ac6bd8b6a3")
VOCODER = ("checkpoints/hifigan/model_ckpt_steps_1000000.ckpt", 1_013_728_024, "d02734a6559601ace176d41a4edaeae6408142caaf1476ae42a23f52fe82c44d")
VOCODER_CONFIG_PIN = ("checkpoints/hifigan/config.yaml", 3_991, "7932bf75ae8ff92dd9df0d69c56211f903e620c05303ad6c57d06652b8944816")

SDLM_SAFETENSORS = "sdlm.safetensors"
SAD_SAFETENSORS = "sad.safetensors"
VOCODER_SAFETENSORS = "nsf_hifigan.safetensors"
VOCODER_CONFIG = "nsf_hifigan_config.yaml"
VARIANT_DIRS = {"tcsinger-zh-en": "tcsinger-zh-en"}
FILES = (SDLM_SAFETENSORS, SAD_SAFETENSORS, VOCODER_SAFETENSORS, VOCODER_CONFIG, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_tcsinger_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(staging: Path, pin: tuple[str, int, str]) -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=REPO[0], revision=REPO[1], filename=name, local_dir=str(staging)))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{REPO[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
    return path


def submodule(state: dict, name: str) -> dict:
    """Lightning-style `state_dict`: either nested by attribute or flat with an `attribute.` prefix, as upstream's `load_ckpt` reads."""
    if any("." in key for key in state):
        return {key[len(name) + 1:]: value for key, value in state.items() if key.startswith(f"{name}.")}
    return state[name]


def _save(state: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    tensors = {key: value.detach().clone().contiguous() for key, value in state.items() if hasattr(value, "contiguous")}
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def download_tcsinger_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown TCSinger variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    source = f"{REPO[0]}@{REPO[1]} {SDLM[0]} sha256 {SDLM[2]}"
    path = _fetch(staging, SDLM)
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)["state_dict"]
    counts = {"sdlm": _save(submodule(checkpoint, "model"), target / SDLM_SAFETENSORS, source),
              "sad": _save(submodule(checkpoint, "model_decoder"), target / SAD_SAFETENSORS, source)}
    del checkpoint
    path.unlink()
    path = _fetch(staging, VOCODER)
    counts["vocoder"] = _save(torch.load(str(path), map_location="cpu", weights_only=True)["state_dict"]["model_gen"],
                              target / VOCODER_SAFETENSORS, f"{REPO[0]}@{REPO[1]} {VOCODER[0]} sha256 {VOCODER[2]}")
    path.unlink()
    shutil.copyfile(_fetch(staging, VOCODER_CONFIG_PIN), target / VOCODER_CONFIG)
    shutil.rmtree(staging)
    provenance = {
        "repository": {"repo": REPO[0], "revision": REPO[1], "code_commit": CODE[1], "terms": "MIT; the checkpoint sings Chinese and English"},
        "sdlm_checkpoint": {"file": SDLM[0], "sha256": SDLM[2], "model_tensors": counts["sdlm"], "model_decoder_tensors": counts["sad"]},
        "vocoder": {"file": VOCODER[0], "sha256": VOCODER[2], "tensors": counts["vocoder"]},
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{k}_tensors": str(v) for k, v in counts.items()}}
