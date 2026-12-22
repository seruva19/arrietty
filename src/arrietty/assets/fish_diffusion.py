"""Checkpoint provisioning for Fish Diffusion.

Two artefacts, each checked against its pinned size and sha256 before it is read; every pickle loads weights-only:

* **The release**, fish-diffusion v2.0.0 `content-vec-pretrained-v1.ckpt` (CC BY-NC-SA 4.0 per the release notes; its
  MD5 is the one they print). A PyTorch Lightning checkpoint with no pickled Python objects: `torch.load(weights_only=True)`
  reads it as is. Kept, as safetensors: the model (content projection, WaveNet denoiser with the diffusion schedule
  buffers, pitch and key-shift projections; no speaker table) and the NSF-HiFiGAN the checkpoint carries, weight norm
  already removed. That vocoder is not OpenVPI's `nsf_hifigan_20221211` the release notes name (max |diff| 1.95): all
  206 tensors equal fish-diffusion's own `nsf_hifigan-beta-v2-epoch-434` (v1.12 release, CC BY-NC-SA 4.0), and it is
  the one upstream's inference renders with, because `load_checkpoint` loads the whole state dict over the vocoder.
  The AdamW state and Lightning loop state are dropped.
* **ContentVec**, the MIT Transformers port `lengyue233/content-vec-best`: its 212 tensors are byte-identical to the
  `content-vec-best-legacy-500.pt` upstream reads through fairseq (only the pre-training `label_embs_concat` and
  `mask_emb` are absent). Upstream reads the output of the ninth transformer layer, so the first nine layers, the
  feature encoder and `final_proj` are kept.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from arrietty.assets.ddsp_svc import CONTENTVEC, CONTENTVEC_WEIGHTS

CODE = ("fishaudio/fish-diffusion", "3201bd67234a6c29348ec62c3f367961d33a46fc", "v2.0.0")
RELEASE_URL = "https://github.com/fishaudio/fish-diffusion/releases/download/v2.0.0/content-vec-pretrained-v1.ckpt"
RELEASE_PIN = ("content-vec-pretrained-v1.ckpt", 717_992_725, "ce07abbdd8c1dce26124e8ae867aebe342f05956d513f3a7f236ed3128faf334")
RELEASE_MD5 = "64034133bdf05910210f2f08cbda65c6"  # printed in the v2.0.0 release notes
RELEASE_STEP = 300_000
EMBEDDED_VOCODER = ("fish-diffusion v1.12 nsf_hifigan-beta-v2-epoch-434.zip", 105_456_362,
                    "acf6c8620ed6ba7616ed0bd8957c492e0be119bf02713344726eb6809dac937d")  # identified once, not downloaded
CONTENT_LAYERS = 9

MODEL_SAFETENSORS = "fish_diffusion_model.safetensors"
VOCODER_SAFETENSORS = "nsf_hifigan_beta_v2_434.safetensors"
CONTENTVEC_SAFETENSORS = "contentvec_l9.safetensors"
CONTENTVEC_CONFIG = "contentvec_l9_config.json"
VARIANT_DIRS = {"fish-diffusion-content-vec-v1": "fish-diffusion-content-vec-v1"}
FILES = (MODEL_SAFETENSORS, VOCODER_SAFETENSORS, CONTENTVEC_SAFETENSORS, CONTENTVEC_CONFIG, "PROVENANCE.json")
MODEL_PARTS = ("text_encoder", "diffusion", "pitch_encoder", "pitch_shift_encoder")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_fish_diffusion_checkpoints(root: Path, variant: str) -> list[str]:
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


def _download(url: str, target: Path) -> None:
    import urllib.request

    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)


def split_release(state: dict) -> tuple[dict, dict]:
    """(model tensors without `model.`, vocoder tensors without `vocoder.model.`); anything else is an error."""
    model, vocoder = {}, {}
    for key, value in state.items():
        if key.startswith("model.") and key.split(".")[1] in MODEL_PARTS:
            model[key[len("model."):]] = value
        elif key.startswith("vocoder.model."):
            vocoder[key[len("vocoder.model."):]] = value
        else:
            raise RuntimeError(f"Fish Diffusion release has an unexpected tensor {key}")
    return model, vocoder


def contentvec_model(config: dict):
    """`HubertModel` with ContentVec's `final_proj`, as the port defines it."""
    import torch
    from transformers import HubertConfig, HubertModel

    class HubertModelWithFinalProj(HubertModel):
        def __init__(self, settings):
            super().__init__(settings)
            self.final_proj = torch.nn.Linear(settings.hidden_size, settings.classifier_proj_size)

    return HubertModelWithFinalProj(HubertConfig(**config))


def truncated_contentvec(port_state: dict, port_config: dict) -> tuple[dict, dict]:
    """The port cut to its first nine layers: (state dict as the truncated model names it, its config)."""
    import re

    config = dict(port_config)
    for key in ("architectures", "transformers_version", "_name_or_path", "torch_dtype", "dtype"):
        config.pop(key, None)
    if (config.get("hidden_size"), config.get("classifier_proj_size"), config.get("do_stable_layer_norm")) != (768, 256, False):
        raise RuntimeError("The ContentVec port is not the 768-d post-norm HuBERT with a 256-d final_proj upstream reads")
    config["num_hidden_layers"] = CONTENT_LAYERS
    model = contentvec_model(config)
    kept = {k: v for k, v in port_state.items() if not (m := re.match(r"encoder\.layers\.(\d+)\.", k)) or int(m[1]) < CONTENT_LAYERS}
    missing, unexpected = model.load_state_dict(kept, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"ContentVec port does not load into nine layers: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}, config


def _save(tensors: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    save_file({name: value.detach().clone().contiguous() for name, value in tensors.items()}, str(output), metadata={"source": source})
    return len(tensors)


def download_fish_diffusion_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from huggingface_hub import hf_hub_download

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown Fish Diffusion variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)

    name, size, sha = RELEASE_PIN
    release = staging / name
    if not release.is_file():  # a seeded copy is still digest-checked
        _download(RELEASE_URL, release)
    release_sha = _check(release, size, sha, label=f"fish-diffusion v2.0.0 {name}")
    checkpoint = torch.load(str(release), map_location="cpu", weights_only=True)
    if int(checkpoint.get("global_step", -1)) != RELEASE_STEP:
        raise RuntimeError(f"Fish Diffusion release is at step {checkpoint.get('global_step')}; the pinned release is {RELEASE_STEP}")
    model, vocoder = split_release(checkpoint["state_dict"])
    source = f"{RELEASE_URL} sha256 {release_sha}"
    provenance: dict[str, dict] = {"release": {
        "url": RELEASE_URL, "sha256": release_sha, "md5_in_release_notes": RELEASE_MD5, "global_step": RELEASE_STEP,
        "epoch": int(checkpoint["epoch"]), "loaded_weights_only": True,
        "model_tensors": _save(model, target / MODEL_SAFETENSORS, source),
        "vocoder_tensors": _save(vocoder, target / VOCODER_SAFETENSORS, source),
        "vocoder_identified_as": EMBEDDED_VOCODER[0], "dropped": ["optimizer_states", "lr_schedulers", "loops", "callbacks", "MixedPrecisionPlugin"],
        "terms": "CC BY-NC-SA 4.0 (v2.0.0 release notes; the embedded vocoder's v1.12 release and its LICENSE file say the same)"}}
    del checkpoint, model, vocoder
    release.unlink()

    weights_name, weights_size, weights_sha = CONTENTVEC_WEIGHTS
    local = str(staging / "contentvec")
    weights = Path(hf_hub_download(repo_id=CONTENTVEC[0], revision=CONTENTVEC[1], filename=weights_name, local_dir=local))
    contentvec_sha = _check(weights, weights_size, weights_sha, label=f"{CONTENTVEC[0]}/{weights_name}")
    port_config = json.loads(Path(hf_hub_download(repo_id=CONTENTVEC[0], revision=CONTENTVEC[1], filename="config.json", local_dir=local)).read_text(encoding="utf-8"))
    state, config = truncated_contentvec(torch.load(str(weights), map_location="cpu", weights_only=True), port_config)
    (target / CONTENTVEC_CONFIG).write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    provenance["contentvec"] = {"repo": CONTENTVEC[0], "revision": CONTENTVEC[1], "sha256": contentvec_sha, "layers_kept": CONTENT_LAYERS,
                                "tensors": _save(state, target / CONTENTVEC_SAFETENSORS, f"{CONTENTVEC[0]}@{CONTENTVEC[1]} sha256 {contentvec_sha}"),
                                "terms": "MIT"}
    shutil.rmtree(staging)
    provenance["code"] = {"repo": CODE[0], "tag": CODE[2], "commit": CODE[1], "terms": "Apache-2.0 (LICENSE at the tag; later relicensed Clear BSD, then MIT)"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "model_tensors": str(provenance["release"]["model_tensors"]),
            "vocoder_tensors": str(provenance["release"]["vocoder_tensors"]), "contentvec_tensors": str(provenance["contentvec"]["tensors"])}
