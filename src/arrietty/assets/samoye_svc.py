"""Checkpoint provisioning for SaMoye-SVC.

Every artefact is checked against its pinned size and sha256 before it is read, and every pickle loads weights-only:

* **The SaMoye model**, `karl-wang/SaMoyeSVC` `sovits_spk_1700h_0020.pt` (tagged `license: mit` on the model card, which
  carries nothing else): generator (with the speaker encoder SaMoye trained) and discriminator, saved as safetensors.
  Its optimiser states pickle OmegaConf `ListConfig` betas; those classes are resolved to inert stand-ins that only
  record their state, so nothing from `omegaconf` runs, and only the two state dicts are kept.
* **Whisper large-v2**, byte-identical to OpenAI's `large-v2.pt` (MIT; the sha256 is the one in OpenAI's own download
  URL), from the copy in the same repository: the first 24 encoder blocks upstream keeps, saved as safetensors.
* **HuBERT-Soft**, byte-identical to bshall/hubert release v0.1 `hubert-soft-0d54a1f4.pt` (MIT), from the same copy.
* **CREPE full** is `torchcrepe` 0.0.23's own `assets/full.pth` (MIT), digest-checked in place.

Not provisioned: the original speaker encoder `best_model.pth.tar` (a Mozilla TTS community release with no stated
licence; SaMoye's checkpoint already holds its fine-tuned weights) and `sovits5.0.pretrain.pth` (SaMoye's starting point).
"""

from __future__ import annotations

import collections
import hashlib
import json
import shutil
import typing
from pathlib import Path

CODE = ("CarlWangChina/SaMoye-SVC", "9dd578fc5a72e2c4b4f7ea815063b092969ffea3")
MODEL_REPO = ("karl-wang/SaMoyeSVC", "61daa72183fa6eda5a166da37045228e0b7e1481")

MODEL_PIN = ("sovits_spk_1700h_0020.pt", 751_080_785, "d289eb37557920775a0add1fe1bf9f7678ac63775218c6a4e6a6a798965e5818")
WHISPER_PIN = ("checkpoints-for-samoye-experiments/large-v2.pt", 3_086_999_982,
               "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524")
HUBERT_PIN = ("checkpoints-for-samoye-experiments/hubert-soft-0d54a1f4.pt", 378_435_957,
              "e82e7d079df05fe3aa535f6f7d42d309bdae1d2a53324e2b2386c56721f4f649")
CREPE_PIN = ("torchcrepe/assets/full.pth", 88_991_291, "133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986")
WHISPER_BLOCKS_KEPT = 24  # whisper_svc/inference.py deletes the last quarter of the 32 blocks and the decoder

GENERATOR_SAFETENSORS = "samoye_generator.safetensors"
DISCRIMINATOR_SAFETENSORS = "samoye_discriminator.safetensors"
WHISPER_SAFETENSORS = "whisper_large_v2_encoder24.safetensors"
WHISPER_DIMS = "whisper_large_v2_dims.json"
HUBERT_SAFETENSORS = "hubert_soft.safetensors"
VARIANT_DIRS = {"samoye-spk-1700h-0020": "samoye-spk-1700h-0020"}
FILES = (GENERATOR_SAFETENSORS, DISCRIMINATOR_SAFETENSORS, WHISPER_SAFETENSORS, WHISPER_DIMS, HUBERT_SAFETENSORS, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_samoye_svc_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, size: int, sha: str, label: str, *, remove: bool = True) -> str:
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        if remove:
            path.unlink()
        raise RuntimeError(f"{label} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return actual


def crepe_weights() -> Path:
    """torchcrepe's bundled CREPE full weights, checked against the pin (the package is the only source)."""
    import torchcrepe

    path = Path(torchcrepe.__file__).resolve().parent / "assets" / "full.pth"
    _check(path, CREPE_PIN[1], CREPE_PIN[2], f"torchcrepe {CREPE_PIN[0]}", remove=False)
    return path


def _stand_in(module: str, name: str) -> type:
    class StandIn:
        def __setstate__(self, state):
            self.state = state

    StandIn.__module__, StandIn.__qualname__, StandIn.__name__ = module, name, name
    return StandIn


# the only globals `get_unsafe_globals_in_checkpoint` reports for the release: OmegaConf's containers and the type
# references inside their metadata, all under `optim_g` / `optim_d` param groups
OMEGACONF_STAND_INS = (("omegaconf.base", "ContainerMetadata"), ("omegaconf.base", "Metadata"), ("omegaconf.listconfig", "ListConfig"),
                       ("omegaconf.dictconfig", "DictConfig"), ("omegaconf.nodes", "AnyNode"))


def load_release(path: Path) -> dict:
    """The release pickle, weights-only; OmegaConf objects become inert stand-ins."""
    import torch

    allowed = [_stand_in(module, name) for module, name in OMEGACONF_STAND_INS] + [int, list, dict, collections.defaultdict, typing.Any]
    with torch.serialization.safe_globals(allowed):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def whisper_encoder_state(checkpoint: dict, blocks: int = WHISPER_BLOCKS_KEPT) -> tuple[dict, list[str]]:
    """Encoder tensors of the kept blocks, renamed from `encoder.` (what `load_state_dict(strict=False)` keeps upstream)."""
    kept, dropped = {}, []
    for key, value in checkpoint["model_state_dict"].items():
        parts = key.split(".")
        if parts[0] != "encoder" or (parts[1] == "blocks" and int(parts[2]) >= blocks):
            dropped.append(key)
            continue
        kept[key[len("encoder."):]] = value
    return kept, dropped


def _save(tensors: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    save_file({name: value.detach().clone().contiguous() for name, value in tensors.items()}, str(output), metadata={"source": source})
    return len(tensors)


def _hub(pin: tuple[str, int, str], staging: Path) -> tuple[Path, str]:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=MODEL_REPO[0], revision=MODEL_REPO[1], filename=name, local_dir=str(staging)))
    return path, _check(path, size, sha, f"{MODEL_REPO[0]}/{name}")


def download_samoye_svc_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown SaMoye-SVC variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {}

    path, sha = _hub(MODEL_PIN, staging)
    release = load_release(path)
    source = f"{MODEL_REPO[0]}@{MODEL_REPO[1]} {MODEL_PIN[0]} sha256 {sha}"
    provenance["samoye"] = {"repo": MODEL_REPO[0], "revision": MODEL_REPO[1], "file": MODEL_PIN[0], "sha256": sha,
                            "generator_tensors": _save(release["model_g"], target / GENERATOR_SAFETENSORS, source),
                            "discriminator_tensors": _save(release["model_d"], target / DISCRIMINATOR_SAFETENSORS, source),
                            "step": int(release["step"]), "epoch": int(release["epoch"]), "hp_str_sha256": hashlib.sha256(release["hp_str"].encode()).hexdigest(),
                            "loaded_weights_only": True, "terms": "MIT (model card tag only)"}
    del release
    path.unlink()

    path, sha = _hub(WHISPER_PIN, staging)
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    state, dropped = whisper_encoder_state(checkpoint)
    (target / WHISPER_DIMS).write_text(json.dumps(checkpoint["dims"], indent=2), encoding="utf-8")
    provenance["whisper"] = {"repo": MODEL_REPO[0], "revision": MODEL_REPO[1], "file": WHISPER_PIN[0], "sha256": sha,
                             "identical_to": "https://openaipublic.azureedge.net/main/whisper/models/81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt",
                             "tensors": _save(state, target / WHISPER_SAFETENSORS, f"{MODEL_REPO[0]}@{MODEL_REPO[1]} {WHISPER_PIN[0]} sha256 {sha}"),
                             "dropped_tensors": len(dropped), "loaded_weights_only": True, "terms": "MIT (openai/whisper)"}
    del checkpoint, state
    path.unlink()

    path, sha = _hub(HUBERT_PIN, staging)
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
    provenance["hubert_soft"] = {"repo": MODEL_REPO[0], "revision": MODEL_REPO[1], "file": HUBERT_PIN[0], "sha256": sha,
                                 "identical_to": "https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt",
                                 "tensors": _save(state, target / HUBERT_SAFETENSORS, f"{MODEL_REPO[0]}@{MODEL_REPO[1]} {HUBERT_PIN[0]} sha256 {sha}"),
                                 "loaded_weights_only": True, "terms": "MIT (bshall/hubert)"}
    path.unlink()
    shutil.rmtree(staging)

    provenance["crepe"] = {"package": "torchcrepe==0.0.23", "file": CREPE_PIN[0], "sha256": _sha256(crepe_weights()), "terms": "MIT (torchcrepe)"}
    provenance["code"] = {"repo": CODE[0], "commit": CODE[1], "model_card_revision": MODEL_REPO[1],
                          "terms": "MIT (SaMoye-Model/LICENSE, PlayVoice); speaker encoder code from Mozilla TTS (MPL-2.0)"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{k}_tensors": str(v.get("tensors", v.get("generator_tensors"))) for k, v in provenance.items()
                                           if "tensors" in v or "generator_tensors" in v}}
