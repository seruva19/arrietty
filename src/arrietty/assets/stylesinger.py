"""Checkpoint provisioning for StyleSinger.

The Hugging Face repository `AaronZ345/StyleSinger` is tagged MIT, pinned by revision and every file by digest. Explicit license terms for its checkpoint weights are not provided and remain unconfirmed; the upstream code license is not treated as a weight license:

* `checkpoints/StyleSinger/model_ckpt_steps_320000.ckpt` - the acoustic model, a Lightning-style pickle whose
  `state_dict["model"]` is saved as safetensors;
* `checkpoints/hifigan/model_ckpt_steps_1000000.ckpt` and its `config.yaml` - the 48 kHz NSF-HiFiGAN, `model_gen` kept;
* `checkpoints/global.pt` - the emotion encoder, `model_state` kept.

The speaker encoder is resemblyzer's, whose weights ship inside its Apache-2.0 package. Pickles are read only after their
digest matches; each is tried weights-only first, and the provenance records whether that sufficed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO = ("AaronZ345/StyleSinger", "f56dda8b688a56d1925df1ba47207f54f85b6cdf")
CODE = ("AaronZ345/StyleSinger", "5a977c426b16bf683baa2686c2327c3fd09b88dc")
ACOUSTIC = ("checkpoints/StyleSinger/model_ckpt_steps_320000.ckpt", 636_388_509, "d7c6e98149890e1d02f9e2d99bca56d271fb851aaf36c95bd5cfc64b6cf8e835")
VOCODER = ("checkpoints/hifigan/model_ckpt_steps_1000000.ckpt", 1_013_728_024, "d02734a6559601ace176d41a4edaeae6408142caaf1476ae42a23f52fe82c44d")
VOCODER_CONFIG_PIN = ("checkpoints/hifigan/config.yaml", 3_991, "7932bf75ae8ff92dd9df0d69c56211f903e620c05303ad6c57d06652b8944816")
EMOTION = ("checkpoints/global.pt", 17_095_286, "0e5d54cd75ec4751e5db94eb16933f4b705b3884b8afbb1736d85cae2be7c7e5")

ACOUSTIC_SAFETENSORS = "acoustic.safetensors"
VOCODER_SAFETENSORS = "nsf_hifigan.safetensors"
VOCODER_CONFIG = "nsf_hifigan_config.yaml"
EMOTION_SAFETENSORS = "emotion_encoder.safetensors"
VARIANT_DIRS = {"stylesinger-zh": "stylesinger-zh"}
FILES = (ACOUSTIC_SAFETENSORS, VOCODER_SAFETENSORS, VOCODER_CONFIG, EMOTION_SAFETENSORS, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_stylesinger_checkpoints(root: Path, variant: str) -> list[str]:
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


def _load(path: Path) -> tuple[dict, bool]:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True), True
    except Exception:  # noqa: BLE001 - the digest already matched the pinned file
        return torch.load(str(path), map_location="cpu", weights_only=False), False


def _save(state: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    # clones, so no two names share storage (safetensors refuses aliases)
    tensors = {key: value.detach().clone().contiguous() for key, value in state.items() if hasattr(value, "contiguous")}
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def download_stylesinger_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown StyleSinger variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {}
    for label, pin, output, pick in (
        ("acoustic", ACOUSTIC, ACOUSTIC_SAFETENSORS, lambda c: c["state_dict"]["model"]),
        ("vocoder", VOCODER, VOCODER_SAFETENSORS, lambda c: c["state_dict"]["model_gen"]),
        ("emotion_encoder", EMOTION, EMOTION_SAFETENSORS, lambda c: c["model_state"]),
    ):
        path = _fetch(staging, pin)
        checkpoint, weights_only = _load(path)
        tensors = _save(pick(checkpoint), target / output, f"{REPO[0]}@{REPO[1]} {pin[0]} sha256 {pin[2]}")
        provenance[label] = {"file": pin[0], "sha256": pin[2], "tensors": tensors, "loaded_weights_only": weights_only}
        del checkpoint
        path.unlink()
    shutil.copyfile(_fetch(staging, VOCODER_CONFIG_PIN), target / VOCODER_CONFIG)
    shutil.rmtree(staging)
    provenance["repository"] = {"repo": REPO[0], "revision": REPO[1], "code_commit": CODE[1],
                                "terms": "upstream code is MIT; checkpoint repository is tagged MIT but explicit weight terms are not provided and remain unconfirmed; Chinese-only checkpoint; upstream requests consent for singing generation"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{k}_tensors": str(v["tensors"]) for k, v in provenance.items() if "tensors" in v}}
