"""Checkpoint provisioning for RVC.

Every artefact is checked against its pinned size and sha256 before it is read, every pickle loads weights-only, and the
raw downloads are deleted once converted:

* **The v2 40 kHz pitch models**, `lj1995/VoiceConversionWebUI` `pretrained_v2/f0G40k.pth` (generator, posterior encoder
  included) and `f0D40k.pth` (multi-period discriminator), each `{"model", "iteration", "learning_rate"}` in float16;
  the state dicts are saved as safetensors unchanged. The repository's terms file (`使用需遵守的协议-LICENSE.txt`: MIT
  plus a research-use-only sentence) is kept beside them.
* **ContentVec**, `lengyue233/content-vec-best` (MIT), the same file DDSP-SVC pins. RVC's own copy
  (`hubert_base/pytorch_model.bin`) is the float16 form of that checkpoint, so the licensed
  float32 original is used instead.

Not provisioned: `rmvpe.pt` (no licence), `hubert_base.pt` (fairseq pickle of the same ContentVec), `mute.zip` (the silent
training entries are generated, see `rvc_data.py`), the UVR5 / MSS separation weights.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from arrietty.assets.ddsp_svc import CONTENTVEC, CONTENTVEC_WEIGHTS

CODE = ("RVC-Project/Retrieval-based-Voice-Conversion-WebUI", "81eed5e8f68b6bed1789f682fe78cdd324495afc")
WEIGHTS_REPO = ("lj1995/VoiceConversionWebUI", "e6d0c1a17da07c33557852f9dfa2bd44cc75737d")
GENERATOR_PIN = ("pretrained_v2/f0G40k.pth", 73_106_273, "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb")
DISCRIMINATOR_PIN = ("pretrained_v2/f0D40k.pth", 142_875_703, "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09")
TERMS_PIN = ("使用需遵守的协议-LICENSE.txt", 2_150, "364d04d646ecb3ffcfc39426eb746f6c24c76e3d8b264ff06b8a91f091530e0c")
CONTENTVEC_CONFIG_PIN = ("config.json", 1_388, "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b")
# `hubert_base/pytorch_model.bin` (189,206,711 bytes, sha256 cc8c20f4...) is content-vec-best cast to float16
RVC_HUBERT_COPY = ("hubert_base/pytorch_model.bin", 189_206_711, "cc8c20f4b90a520757260197a3ff2505705a7adbd20ad9eeaa4e1a9b38442ef5")

GENERATOR_SAFETENSORS = "rvc_generator.safetensors"
DISCRIMINATOR_SAFETENSORS = "rvc_discriminator.safetensors"
CONTENTVEC_SAFETENSORS = "contentvec.safetensors"
CONTENTVEC_CONFIG = "contentvec_config.json"
TERMS_FILE = "WEIGHTS_TERMS.txt"
VARIANT_DIRS = {"rvc-v2-40k": "rvc-v2-40k"}
FILES = (GENERATOR_SAFETENSORS, DISCRIMINATOR_SAFETENSORS, CONTENTVEC_SAFETENSORS, CONTENTVEC_CONFIG, TERMS_FILE, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_rvc_checkpoints(root: Path, variant: str) -> list[str]:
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


def _hub(repo: tuple[str, str], pin: tuple[str, int, str], staging: Path) -> tuple[Path, str]:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, local_dir=str(staging)))
    return path, _check(path, size, sha, f"{repo[0]}/{name}")


def load_release_state(path: Path) -> tuple[dict, dict]:
    """A `pretrained_v2` pickle, weights-only: (state dict, the other entries)."""
    import torch

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise RuntimeError(f"{path.name} is not a {{'model': state_dict}} checkpoint")
    return checkpoint["model"], {key: value for key, value in checkpoint.items() if key != "model"}


def _save(state: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    tensors = {key: value.contiguous() for key, value in state.items()}
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def download_rvc_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown RVC variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {}

    for key, pin, output in (("generator", GENERATOR_PIN, GENERATOR_SAFETENSORS), ("discriminator", DISCRIMINATOR_PIN, DISCRIMINATOR_SAFETENSORS)):
        path, sha = _hub(WEIGHTS_REPO, pin, staging)
        state, extra = load_release_state(path)
        provenance[key] = {"repo": WEIGHTS_REPO[0], "revision": WEIGHTS_REPO[1], "file": pin[0], "sha256": sha, "loaded_weights_only": True,
                           "tensors": _save(state, target / output, f"{WEIGHTS_REPO[0]}@{WEIGHTS_REPO[1]} {pin[0]} sha256 {sha}"),
                           "dtypes": sorted({str(value.dtype) for value in state.values()}),
                           "iteration": int(extra.get("iteration", -1)), "terms": "MIT tag + research-use-only sentence (WEIGHTS_TERMS.txt)"}
        del state
        path.unlink()

    path, sha = _hub(WEIGHTS_REPO, TERMS_PIN, staging)
    shutil.copyfile(path, target / TERMS_FILE)
    provenance["terms_file"] = {"repo": WEIGHTS_REPO[0], "revision": WEIGHTS_REPO[1], "file": TERMS_PIN[0], "sha256": sha}

    name = CONTENTVEC_WEIGHTS[0]
    path, sha = _hub(CONTENTVEC, CONTENTVEC_WEIGHTS, staging / "contentvec")
    config_path, config_sha = _hub(CONTENTVEC, CONTENTVEC_CONFIG_PIN, staging / "contentvec")
    shutil.copyfile(config_path, target / CONTENTVEC_CONFIG)
    provenance["contentvec"] = {"repo": CONTENTVEC[0], "revision": CONTENTVEC[1], "file": name, "sha256": sha, "config_sha256": config_sha,
                                "tensors": _save(torch.load(str(path), map_location="cpu", weights_only=True), target / CONTENTVEC_SAFETENSORS,
                                                 f"{CONTENTVEC[0]}@{CONTENTVEC[1]} sha256 {sha}"),
                                "loaded_weights_only": True, "equals": f"{WEIGHTS_REPO[0]} {RVC_HUBERT_COPY[0]} cast to float16", "terms": "MIT"}
    shutil.rmtree(staging)
    provenance["code"] = {"repo": CODE[0], "commit": CODE[1], "terms": "MIT (LICENSE; the Chinese notice adds a user-responsibility clause)"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{k}_tensors": str(v["tensors"]) for k, v in provenance.items() if "tensors" in v}}
