"""Checkpoint provisioning for ESPnet-Muskits SVS (VISinger 2, ACE-Opencpop 40-singer pretrain).

`espnet/aceopencpop_svs_visinger2_40singer_pretrain` on Hugging Face (model card: CC BY 4.0), pinned by revision and every
file by size and digest. Four files are needed:

* `500epoch.pth` - ESPnet's model state: the log-mel extractor's filterbank, the global normaliser's statistics, the VISinger
  2 generator and its discriminator (kept, since fine-tuning continues the GAN as the recipe does);
* `config.yaml` - the training configuration the model is rebuilt from (token list, generator and loss settings);
* `feats_stats.npz` - the normaliser's statistics, which ESPnet's `GlobalMVN` reads at construction;
* `spk2sid` - the singer table (`1` ... `30` as the speaker ids the checkpoint was trained with).

The pickle is read only after its digest matches, weights-only; its tensors are saved as safetensors and the pickle is
removed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO = ("espnet/aceopencpop_svs_visinger2_40singer_pretrain", "8620f8f72df95d1d60dc3d7483f4da9acf8073be")
ESPNET = ("espnet/espnet", "2d139b9198f954b55444c6b359d814164bc70817")  # tag v.202511, the vendored files
_EXP = "exp/svs_train_visinger2_40singer_raw_phn_None_zh"
MODEL_PIN = (f"{_EXP}/500epoch.pth", 448_208_603, "4125552c2bbd45e21137dd016bf00e3c1f3ca335eb027e0fef49967c388ee171")
CONFIG_PIN = (f"{_EXP}/config.yaml", 9_936, "c4f83c78c825bae1ad54d2a80052ee2f1c96c00746586a71580e710cb5fc5ab0")
STATS_PIN = ("exp/svs_stats_raw_phn_None_zh/train/feats_stats.npz", 1_402, "91ed268c6ea2d7a005f9fd542e21509a3625f5f10b3b4624b7dd2f28f15ee830")
SINGERS_PIN = ("dump/raw/org/tr_no_dev/spk2sid", 170, "45354b0c6006420f09b9de3569a4975599c79f35a3c76de7f75eaa152c8510bb")
PINS = (MODEL_PIN, CONFIG_PIN, STATS_PIN, SINGERS_PIN)
MODEL_TENSORS = 1_322

MODEL_SAFETENSORS = "model.safetensors"
CONFIG = "config.yaml"
STATS = "feats_stats.npz"
SINGERS = "spk2sid"
VARIANT_DIRS = {"visinger2-ace-opencpop-40singer": "visinger2-ace-opencpop-40singer"}
FILES = (MODEL_SAFETENSORS, CONFIG, STATS, SINGERS, "PROVENANCE.json")
TERMS = ("Weights: CC BY 4.0 per the model card. Training data: ACE-Opencpop, CC BY-NC 4.0 (synthesised from Opencpop "
         "scores), so the model is used for non-commercial purposes only. Code: ESPnet, Apache-2.0.")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_espnet_svs_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(staging: Path, pin: tuple[str, int, str]) -> Path:
    from huggingface_hub import hf_hub_download

    name, size, digest = pin
    path = Path(hf_hub_download(repo_id=REPO[0], revision=REPO[1], filename=name, local_dir=str(staging)))
    actual_size, actual = path.stat().st_size, sha256(path)
    if actual_size != size or actual != digest:
        path.unlink()
        raise RuntimeError(f"{REPO[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {digest}. Removed.")
    return path


def download_espnet_svs_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown ESPnet SVS variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    for pin, name in ((CONFIG_PIN, CONFIG), (STATS_PIN, STATS), (SINGERS_PIN, SINGERS)):
        shutil.copyfile(_fetch(staging, pin), target / name)
    path = _fetch(staging, MODEL_PIN)
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if len(state) != MODEL_TENSORS:
        raise RuntimeError(f"{MODEL_PIN[0]} holds {len(state)} tensors; the release holds {MODEL_TENSORS}")
    save_file({k: v.contiguous() for k, v in state.items()}, str(target / MODEL_SAFETENSORS),
              metadata={"source": f"{REPO[0]}@{REPO[1]} {MODEL_PIN[0]} sha256 {MODEL_PIN[2]}"})
    del state
    path.unlink()
    shutil.rmtree(staging)
    provenance = {
        "repository": {"repo": REPO[0], "revision": REPO[1], "terms": TERMS},
        "espnet": {"repo": ESPNET[0], "commit": ESPNET[1], "tag": "v.202511", "licence": "Apache-2.0"},
        "files": {name: {"bytes": size, "sha256": digest} for name, size, digest in PINS},
        "model_tensors": MODEL_TENSORS,
        "safetensors_sha256": sha256(target / MODEL_SAFETENSORS),
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "model_tensors": str(MODEL_TENSORS)}
