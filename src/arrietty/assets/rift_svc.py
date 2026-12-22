"""Checkpoint provisioning for RIFT-SVC.

Every artefact comes from a pinned Hugging Face revision and is checked against its size and sha256 before it is read:

* **The pre-trained DiT**, `Pur1zumu/RIFT-SVC-pretrained` (CC BY-NC-SA 4.0): `pretrain-v3_dit-<dim>-<depth>.ckpt`, a
  Lightning checkpoint whose `state_dict` entries under `model.` are the rectified-flow model. They are saved as
  safetensors with the prefix removed; the checkpoint's `hyper_parameters` are recorded beside them.
* **NSF-HiFiGAN 44.1 kHz / hop 512 / 128 bins, release 2024.02**, OpenVPI's DiffSinger Community Vocoder as bundled in
  `Pur1zumu/RIFT-SVC-modules`. Its weights are CC BY-NC-SA 4.0 by the `NOTICE.txt` kept beside them.
* **ContentVec**, `lengyue233/content-vec-best` (MIT) - byte-identical to the copy `RIFT-SVC-modules` bundles.

RMVPE, upstream's pitch extractor, is not provisioned: the weights it ships derive from a repository with no licence.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

CODE = ("Pur1zumu/RIFT-SVC", "c03fa5940fb8edc32bd43be41eb2655fd8a93deb")
PRETRAINED = ("Pur1zumu/RIFT-SVC-pretrained", "3d36746284a392c50a3027d69310eabf3640175f")
MODULES = ("Pur1zumu/RIFT-SVC-modules", "03c1662ba24a76fa3a653c33bc983ce6422620b4")
CONTENTVEC = ("lengyue233/content-vec-best", "ab04aa7067b99ee05cc82499bc64916b980a1967")

DIT_PINS = {
    "rift-svc-v3-512-8": ("pretrain-v3_dit-512-8.ckpt", 160_782_474, "ecca53ead07e438291c2732edfdd87b2cdfdfef5f64bc624fc219a149c9d6286"),
    "rift-svc-v3-768-12": ("pretrain-v3_dit-768-12.ckpt", 529_605_790, "c9df86597768413287895c2f515728babe0623b0d1fa8c414bcc785030b60d87"),
    "rift-svc-v3-1024-16": ("pretrain-v3_dit-1024-16.ckpt", 1_241_641_474, "c09778a8c0a455ad3357cb2e0b94f9db82caf101627684acfa6f568fb766e8f9"),
}
VOCODER_DIR = "nsf_hifigan_44.1k_hop512_128bin_2024.02"
VOCODER_PIN = (f"{VOCODER_DIR}/model.ckpt", 56_816_642, "6512580252c2675b46d7d81845d33223c2450cc5d6590afd83f6e21319d47fe8")
VOCODER_CONFIG_PIN = (f"{VOCODER_DIR}/config.json", 569, "3500d9a23b81d69b1204bcd699aea501c528c7d232e905afbbc39a3db6089220")
VOCODER_NOTICE_PIN = (f"{VOCODER_DIR}/NOTICE.txt", 3_725, "31005a94c1e591d3a09dd0702bc21082b2aaa2f36d3689fe248a651cdd83ebf6")
CONTENTVEC_WEIGHTS = ("pytorch_model.bin", 378_342_945, "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e")
CONTENTVEC_CONFIG_PIN = ("config.json", 1_388, "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b")

DIT_SAFETENSORS = "dit.safetensors"
DIT_HPARAMS = "dit_hyper_parameters.json"
VOCODER_SAFETENSORS = "nsf_hifigan.safetensors"
VOCODER_CONFIG = "nsf_hifigan_config.json"
VOCODER_NOTICE = "NSF_HIFIGAN_NOTICE.txt"
CONTENTVEC_SAFETENSORS = "contentvec.safetensors"
CONTENTVEC_CONFIG = "contentvec_config.json"
VARIANT_DIRS = {name: name for name in DIT_PINS}
FILES = (DIT_SAFETENSORS, DIT_HPARAMS, VOCODER_SAFETENSORS, VOCODER_CONFIG, VOCODER_NOTICE, CONTENTVEC_SAFETENSORS,
         CONTENTVEC_CONFIG, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_rift_svc_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(repo: tuple[str, str], pin: tuple[str, int, str], staging: Path) -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, local_dir=str(staging / repo[0].split("/")[1])))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{repo[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
    return path


def _load(path: Path) -> tuple[dict, bool]:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True), True
    except Exception:  # noqa: BLE001 - the digest already matched the pinned file
        return torch.load(str(path), map_location="cpu", weights_only=False), False


def _save(state: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    tensors = {key: value.detach().clone().contiguous() for key, value in state.items() if hasattr(value, "contiguous")}
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def dit_state(checkpoint: dict) -> dict:
    """The rectified-flow model's tensors: `state_dict` entries under `model.`, with the prefix removed."""
    return {key[len("model."):]: value for key, value in checkpoint["state_dict"].items() if key.startswith("model.")}


def download_rift_svc_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in DIT_PINS:
        raise ValueError(f"Unknown RIFT-SVC variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {}

    pin = DIT_PINS[variant]
    path = _fetch(PRETRAINED, pin, staging)
    checkpoint, weights_only = _load(path)
    tensors = _save(dit_state(checkpoint), target / DIT_SAFETENSORS, f"{PRETRAINED[0]}@{PRETRAINED[1]} {pin[0]} sha256 {pin[2]}")
    hparams = checkpoint.get("hyper_parameters", {}).get("cfg", {})
    (target / DIT_HPARAMS).write_text(json.dumps({"model": hparams.get("model"), "dataset": hparams.get("dataset"),
                                                  "training": hparams.get("training"), "spk2idx": hparams.get("spk2idx")},
                                                 indent=2, default=str), encoding="utf-8")
    provenance["dit"] = {"repo": PRETRAINED[0], "revision": PRETRAINED[1], "file": pin[0], "sha256": pin[2], "tensors": tensors,
                         "loaded_weights_only": weights_only, "terms": "CC BY-NC-SA 4.0"}
    del checkpoint
    path.unlink()

    path = _fetch(MODULES, VOCODER_PIN, staging)
    checkpoint, weights_only = _load(path)
    tensors = _save(checkpoint["generator"], target / VOCODER_SAFETENSORS, f"{MODULES[0]}@{MODULES[1]} {VOCODER_PIN[0]} sha256 {VOCODER_PIN[2]}")
    provenance["vocoder"] = {"repo": MODULES[0], "revision": MODULES[1], "file": VOCODER_PIN[0], "sha256": VOCODER_PIN[2], "tensors": tensors,
                             "loaded_weights_only": weights_only, "terms": "CC BY-NC-SA 4.0 (NSF_HIFIGAN_NOTICE.txt), OpenVPI"}
    del checkpoint
    shutil.copyfile(_fetch(MODULES, VOCODER_CONFIG_PIN, staging), target / VOCODER_CONFIG)
    shutil.copyfile(_fetch(MODULES, VOCODER_NOTICE_PIN, staging), target / VOCODER_NOTICE)

    path = _fetch(CONTENTVEC, CONTENTVEC_WEIGHTS, staging)
    checkpoint, weights_only = _load(path)
    tensors = _save(checkpoint, target / CONTENTVEC_SAFETENSORS, f"{CONTENTVEC[0]}@{CONTENTVEC[1]} sha256 {CONTENTVEC_WEIGHTS[2]}")
    provenance["contentvec"] = {"repo": CONTENTVEC[0], "revision": CONTENTVEC[1], "sha256": CONTENTVEC_WEIGHTS[2], "tensors": tensors,
                                "loaded_weights_only": weights_only, "terms": "MIT"}
    del checkpoint
    shutil.copyfile(_fetch(CONTENTVEC, CONTENTVEC_CONFIG_PIN, staging), target / CONTENTVEC_CONFIG)
    shutil.rmtree(staging)

    provenance["code"] = {"repo": CODE[0], "commit": CODE[1], "terms": "CC BY-NC-SA 4.0; every run is non-commercial"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{k}_tensors": str(v["tensors"]) for k, v in provenance.items() if "tensors" in v}}
