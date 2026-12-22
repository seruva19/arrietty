"""Checkpoint provisioning for Composer's Assistant.

The models ship as release zips of the REAPER plugin (MIT), pinned by digest:

* `composers.assistant.v.2.1.0.zip` (716 MB) holds the 2.1 plugin's default infill model under
  `Scripts/composers_assistant_v2/models_permuted_labels/unjoined/infill/finetuned_epoch_49_0/model/`.
* `CA.v2.1.0.small.model.optional.download.zip` (201 MB) holds the optional small model under `model/`.
* `composers.assistant.v1.1.3.zip` (402 MB) holds the 1.1.3 plugin's infill model under
  `composer assistant/models/unjoined/infill/finetuned_epoch_50_0/model/` (no generation config ships with it; its
  pretrained model beside it is not provisioned).

Only the model folder is kept from each archive. Its `pytorch_model.bin` is checked against the digest read out of the
pinned archive, loaded weights-only and saved as safetensors beside the config, so nothing reads the pickle again. The
archive is deleted after conversion.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

REPOSITORY = "m-malandro/composers-assistant-REAPER"
RELEASE = (REPOSITORY, "v2.1.0", "5bfe5ea735360165446dfe0da23074a1a0cc8b0a")
# The v1.1.3 tag commit; its tree holds only the README, licence, disclaimer and test archive - the code ships in the zip.
RELEASE_V1 = (REPOSITORY, "v1.1.3", "d7381efe0d1493c3d5f5c7857929e011378fd964")
BASE_URL = "https://github.com/m-malandro/composers-assistant-REAPER/releases/download/v2.1.0/"
VARIANT_FILES = {
    "composers-assistant-2.1-infill": {
        "release": RELEASE,
        "archive": ("composers.assistant.v.2.1.0.zip", 716_231_513, "2a17d0b12f17a5fc85f8d54c441e9a2d68b53e828115083942709aa676fac0b0"),
        "model_dir": "Scripts/composers_assistant_v2/models_permuted_labels/unjoined/infill/finetuned_epoch_49_0/model/",
        "members": ("config.json", "generation_config.json"),
        "weights": (769_602_209, "297bccb173b4497a3c3b6007422506dced88fd9f99f5c8a18481dedd9667d530"),
    },
    "composers-assistant-2.1-infill-small": {
        "release": RELEASE,
        "archive": ("CA.v2.1.0.small.model.optional.download.zip", 201_092_169, "2d41b078f33d12638ad705289dcd0c606a16d2544f48f839df2881836d1dc6c4"),
        "model_dir": "model/",
        "members": ("config.json", "generation_config.json"),
        "weights": (215_745_913, "cb0398a2dd87ef9eb579f7ff763eeb83a5dbd058c8b464f5c817b5d1ded6fce7"),
    },
    "composers-assistant-1.1.3-infill": {
        "release": RELEASE_V1,
        "archive": ("composers.assistant.v1.1.3.zip", 402_342_077, "977e56f8849073711f35a735cac281f928d095e8e6f71f0b266bcbe8591e3c6a"),
        "model_dir": "composer assistant/models/unjoined/infill/finetuned_epoch_50_0/model/",
        "members": ("config.json",),
        "weights": (215_743_915, "a8a1311da3f43e3aa98474943e14dd28b20fcc24bc96ff2be2c87ac4b5347795"),
    },
}
FILES = ("config.json", "generation_config.json", "model.safetensors", "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def release_for(variant: str) -> tuple[str, str, str]:
    return VARIANT_FILES[variant]["release"] if variant in VARIANT_FILES else RELEASE


def expected_files(variant: str) -> tuple[str, ...]:
    if variant not in VARIANT_FILES:
        return FILES
    return (*VARIANT_FILES[variant]["members"], "model.safetensors", "PROVENANCE.json")


def missing_composers_assistant_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in expected_files(variant) if not (target / name).is_file()]


def _sha256_stream(handle) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: handle.read(1 << 22), b""):
        digest.update(block)
        size += len(block)
    return size, digest.hexdigest()


def download_composers_assistant_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    if variant not in VARIANT_FILES:
        raise ValueError(f"Unknown Composer's Assistant variant: {variant}")
    spec = VARIANT_FILES[variant]
    repository, tag, commit = spec["release"]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    name, size, sha = spec["archive"]
    archive = target / name
    url = f"https://github.com/{repository}/releases/download/{tag}/{name}"
    with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 22)
    with archive.open("rb") as handle:
        actual = _sha256_stream(handle)
    if actual != (size, sha):
        archive.unlink()
        raise RuntimeError(f"{name} is {actual[0]} bytes with sha256 {actual[1]}; the pinned archive is {size} and {sha}. Removed.")
    staging = target / "staging"
    staging.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in (*spec["members"], "pytorch_model.bin"):
            with bundle.open(spec["model_dir"] + member) as source, (staging / member).open("wb") as sink:
                shutil.copyfileobj(source, sink, 1 << 22)
    with (staging / "pytorch_model.bin").open("rb") as handle:
        weights = _sha256_stream(handle)
    if weights != spec["weights"]:
        raise RuntimeError(f"{variant} weights are {weights}; the pinned file is {spec['weights']}")
    state = torch.load(str(staging / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    # The pickle stores the tied embedding once and lets `encoder.embed_tokens`, `decoder.embed_tokens` and `lm_head`
    # alias it; safetensors refuses aliases, so each storage is written once, under the first name that holds it.
    unique, aliases, seen = {}, [], {}
    for key in sorted(state, key=lambda k: (k != "shared.weight", k)):
        value = state[key]
        pointer = (value.untyped_storage().data_ptr(), value.storage_offset(), tuple(value.shape))
        if pointer in seen:
            aliases.append(f"{key} -> {seen[pointer]}")
            continue
        seen[pointer] = key
        unique[key] = value.contiguous()
    save_file(unique, str(target / "model.safetensors"), metadata={"format": "pt", "source": f"{repository} {tag} {name}"})
    for member in spec["members"]:
        shutil.move(str(staging / member), str(target / member))
    shutil.rmtree(staging)
    archive.unlink()
    provenance = {"release": f"{repository} {tag}", "code_commit": commit, "archive": name, "archive_sha256": sha,
                  "weights_sha256": spec["weights"][1], "tensors": len(unique), "tied_aliases": aliases, "terms": "MIT"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "tensors": str(len(unique))}
