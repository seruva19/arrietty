"""Checkpoint provisioning for HQ-SVC.

Every artefact is checked against its pinned size and sha256 before it is read, and every pickle loads weights-only:

* **The HQ-SVC model**, `shawnpi/HQ-SVC` `utils/pretrain/250000_step_val_loss_0.50.pth` (Apache-2.0 per the model card):
  a bare state dict, saved as safetensors.
* **FACodec v2 encoder and decoder**, `amphion/naturalspeech3_facodec` (Apache-2.0 per its model card), byte-identical to
  the copies `shawnpi/HQ-SVC` bundles.
* **NSF-HiFiGAN 44.1 kHz / hop 512 / 128 bins**, OpenVPI's `nsf-hifigan-v1` release: its `model` is byte-identical to the
  copy HQ-SVC bundles. The weights are CC BY-NC-SA 4.0 by the `NOTICE.txt` in the archive, kept beside them, so every
  run is non-commercial.

RMVPE, which HQ-SVC bundles for pitch, is not provisioned: its repository carries no licence.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

CODE = ("ShawnPi233/HQ-SVC", "853a18883f6d380d5e9f9b4bf244d602b6d9d320")
MODEL_REPO = ("shawnpi/HQ-SVC", "952f1d43e7d9c3af08f5b5842b9fb18d5bd06334")
FACODEC_REPO = ("amphion/naturalspeech3_facodec", "314afc3ea1455ba881a0e484ef9408b6cb996736")

MODEL_PIN = ("utils/pretrain/250000_step_val_loss_0.50.pth", 241_473_882, "c32005b52735de474554f8b23b2711defdf8ad7271fc0785839585c8fe553653")
ENCODER_PIN = ("ns3_facodec_encoder_v2.bin", 17_089_391, "26636b05867f02f8da3690efb8c36f82909f0a8801ccc4bfdc73cdecf5f9c470")
DECODER_PIN = ("ns3_facodec_decoder_v2.bin", 432_395_901, "e6a38d81916affae40a72f5517f39ebadeec4fefea67b074f21d4ec3a0156e3a")
VOCODER_URL = "https://github.com/openvpi/vocoders/releases/download/nsf-hifigan-v1/nsf_hifigan_20221211.zip"
VOCODER_ARCHIVE_PIN = (52_778_967, "d86ea84b7e2c9169afb5ccbb720b5542704be519c643f698332f2014a8f2d6bd")
VOCODER_MEMBERS = {
    "nsf_hifigan/model": (56_825_430, "2c576b63b7ed952161b70fad34e0562ace502ce689195520d8a2a6c051de29d6"),
    "nsf_hifigan/config.json": (845, "9707614b59c299766a91ea25b5ec62cfd813a45a902766c454f75b6868118684"),
    "nsf_hifigan/NOTICE.txt": (3_104, "a393b44505ccb6d1da63c2c73ccbbdaeb9b877a5227bf41b1b1e4a8429a51dd6"),
}

MODEL_SAFETENSORS = "hq_svc.safetensors"
ENCODER_SAFETENSORS = "facodec_encoder_v2.safetensors"
DECODER_SAFETENSORS = "facodec_decoder_v2.safetensors"
VOCODER_SAFETENSORS = "nsf_hifigan.safetensors"
VOCODER_CONFIG = "nsf_hifigan_config.json"
VOCODER_NOTICE = "NSF_HIFIGAN_NOTICE.txt"
VARIANT_DIRS = {"hq-svc-250k": "hq-svc-250k"}
FILES = (MODEL_SAFETENSORS, ENCODER_SAFETENSORS, DECODER_SAFETENSORS, VOCODER_SAFETENSORS, VOCODER_CONFIG, VOCODER_NOTICE,
         "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_hq_svc_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, local_dir=str(staging / repo[0].split("/")[1])))
    return path, _check(path, size, sha, f"{repo[0]}/{name}")


def _download(url: str, target: Path) -> None:
    import urllib.request

    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)


def _save_weights_only(path: Path, output: Path, source: str, key: str | None = None) -> int:
    """A digest-checked pickle, loaded with `weights_only=True` (no fallback), saved as safetensors."""
    import torch
    from safetensors.torch import save_file

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if key is not None:
        state = state[key]
    tensors = {name: value.detach().clone().contiguous() for name, value in state.items()}
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def download_hq_svc_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown HQ-SVC variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {}

    path, sha = _hub(MODEL_REPO, MODEL_PIN, staging)
    provenance["hq_svc"] = {"repo": MODEL_REPO[0], "revision": MODEL_REPO[1], "file": MODEL_PIN[0], "sha256": sha,
                            "tensors": _save_weights_only(path, target / MODEL_SAFETENSORS, f"{MODEL_REPO[0]}@{MODEL_REPO[1]} {MODEL_PIN[0]} sha256 {sha}"),
                            "loaded_weights_only": True, "terms": "Apache-2.0 (model card metadata)"}
    path.unlink()

    for label, pin, output in (("facodec_encoder", ENCODER_PIN, ENCODER_SAFETENSORS), ("facodec_decoder", DECODER_PIN, DECODER_SAFETENSORS)):
        path, sha = _hub(FACODEC_REPO, pin, staging)
        provenance[label] = {"repo": FACODEC_REPO[0], "revision": FACODEC_REPO[1], "file": pin[0], "sha256": sha,
                             "tensors": _save_weights_only(path, target / output, f"{FACODEC_REPO[0]}@{FACODEC_REPO[1]} {pin[0]} sha256 {sha}"),
                             "loaded_weights_only": True, "terms": "Apache-2.0 (model card metadata)"}
        path.unlink()

    archive = staging / "nsf_hifigan_20221211.zip"
    _download(VOCODER_URL, archive)
    archive_sha = _check(archive, *VOCODER_ARCHIVE_PIN, label="OpenVPI nsf_hifigan_20221211.zip")
    with zipfile.ZipFile(archive) as bundle:
        for member, (size, sha) in VOCODER_MEMBERS.items():
            data = bundle.read(member)
            if len(data) != size or _sha256_bytes(data) != sha:
                raise RuntimeError(f"{member} in the vocoder archive does not match its pin")
        bundle.extract("nsf_hifigan/model", staging)
        (target / VOCODER_CONFIG).write_bytes(bundle.read("nsf_hifigan/config.json"))
        (target / VOCODER_NOTICE).write_bytes(bundle.read("nsf_hifigan/NOTICE.txt"))
    provenance["vocoder"] = {"release": "openvpi/vocoders nsf-hifigan-v1", "url": VOCODER_URL, "sha256": archive_sha,
                             "model_sha256": VOCODER_MEMBERS["nsf_hifigan/model"][1],
                             "tensors": _save_weights_only(staging / "nsf_hifigan" / "model", target / VOCODER_SAFETENSORS,
                                                           f"{VOCODER_URL} nsf_hifigan/model sha256 {VOCODER_MEMBERS['nsf_hifigan/model'][1]}", key="generator"),
                             "loaded_weights_only": True, "terms": "CC BY-NC-SA 4.0 (NSF_HIFIGAN_NOTICE.txt), OpenVPI"}
    shutil.rmtree(staging)

    provenance["code"] = {"repo": CODE[0], "commit": CODE[1], "model_card_revision": MODEL_REPO[1],
                          "terms": "No published repository license; model-card metadata does not establish a source-code license"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{k}_tensors": str(v["tensors"]) for k, v in provenance.items() if "tensors" in v}}
