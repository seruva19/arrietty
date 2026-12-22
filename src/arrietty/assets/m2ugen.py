"""Checkpoint provisioning for M2UGen (MuMu-LLaMA with MusicGen-medium).

The ungated release checkpoint is pinned by revision, size and SHA-256 and carries
the model together with optimizer state. It is read weights-only and memory-mapped,
and only the tensors consumed by this backend are published as safetensors:

* `llama.safetensors` - the 931 `llama.*` tensors (6,779,556,864 values; float16, the norms bfloat16, as stored);
* `bridges.safetensors` - `prefix_query.weight` and the 129 `output_projector.*` tensors;
* `musicgen/` - MusicGen-medium in the transformers 5 layout: the checkpoint's 997 `generation_model.*` tensors with
  EnCodec's `weight_g` / `weight_v` renamed to parametrizations and the sinusoidal position table dropped (it is a
  buffer transformers recomputes; it is checked equal first), beside `facebook/musicgen-medium`'s config, generation config,
  processor and T5 tokenizer files at a pinned revision.

The MERT, ViT and ViViT encoders and their inactive bridges are verified and omitted
from the runtime assets. The LLaMA-2 tokenizer is not in the model repository; it is taken from the
authors' demo Space (`ckpts/LLaMA-2/tokenizer.model`), whose blob is byte-identical to LLaMA-2's own tokenizer.

Every provisioning downloads into `<variant>/staging/`, checks each file's size and digest, converts, and removes the
staging directory - the raw checkpoint (with its optimiser state) is not kept beside the converted weights.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

MODEL_REPO = ("M2UGen/M2UGen-MusicGen-medium", "921d5a39d87a0ca5444f13a92a963f9c5dd829e2")
SPACE_REPO = ("M2UGen/M2UGen-Demo", "e7323f2043533e2e05c419a9510e5b4d632fd973")
MUSICGEN_REPO = ("facebook/musicgen-medium", "d3bd7b00761b78ad7a8a05145ee31e7832e9916c")
CODE = ("shansongliu/MuMu-LLaMA", "7bfc179380acc34f9434bce7e0153f118a8ab10e")
CHECKPOINT = ("checkpoint.pth", 30_637_911_016, "e67e91cb60047cd4165ad9a29e19529b8fce112f78a814d1f7677855319385ad")
TOKENIZER_PIN = ("ckpts/LLaMA-2/tokenizer.model", 499_723, "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347")
MUSICGEN_FILES = (
    ("config.json", 7_866, "5484e9b7f2789a77bcece6ed3b0d7c8a736e4ff4103e68724ae32e0e825eedfa"),
    ("generation_config.json", 224, "3126e10627aad71cce75772137b1043bae6a066751f0aaebf7a1ba440a5fc3c4"),
    ("preprocessor_config.json", 275, "3f820c9214aed413cde1d72fe2bed2f5ce5e5929d4ac2cc12bfddaf0ba0b8465"),
    ("special_tokens_map.json", 2_201, "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
    ("spiece.model", 791_656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    ("tokenizer.json", 2_422_095, "5f0ed8ab5b8cfa9812bb73752f1d80c292e52bcf5a87a144dc9ab2d251056cbb"),
    ("tokenizer_config.json", 2_366, "88922cb67999604f60f3176db748b20975efc9ea7f72d5c80211be02d93c3b92"),
)
# what the pinned checkpoint holds, by group: (tensors, values)
RELEASE_TENSORS, RELEASE_VALUES = 2_909, 9_801_370_344
LLAMA_COUNT = (931, 6_779_556_864)
BRIDGE_COUNT = (130, 32_058_624)  # prefix_query (1, 73,728) and output_projector (129, 31,984,896)
MUSICGEN_COUNT = (997, 2_035_176_518)
POSITIONS_KEY = "decoder.model.decoder.embed_positions.weights"

VARIANT_DIRS = {"m2ugen-musicgen-medium": "m2ugen-musicgen-medium"}
LLAMA = "llama.safetensors"
BRIDGES = "bridges.safetensors"
MUSICGEN_DIR = "musicgen"
TOKENIZER = "tokenizer.model"
STAGING = "staging"
FILES = (LLAMA, BRIDGES, TOKENIZER, f"{MUSICGEN_DIR}/model.safetensors", *(f"{MUSICGEN_DIR}/{pin[0]}" for pin in MUSICGEN_FILES), "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_m2ugen_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(staging: Path, repo: tuple[str, str], pin: tuple[str, int, str], repo_type: str = "model") -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, repo_type=repo_type,
                                local_dir=str(staging / repo[0].split("/")[1])))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        raise RuntimeError(f"{repo[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return path


def musicgen_key(name: str) -> str:
    """transformers 4.35 saved EnCodec's weight norm as `weight_g` / `weight_v`; 5.x keeps it as parametrizations."""
    return name.replace(".conv.weight_g", ".conv.parametrizations.weight.original0").replace(".conv.weight_v", ".conv.parametrizations.weight.original1")


def _count(state: dict, prefix: str) -> tuple[int, int]:
    chosen = [v for k, v in state.items() if k.startswith(prefix)]
    return len(chosen), sum(v.numel() for v in chosen)


def download_m2ugen_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown M2UGen variant: {variant}")
    target = variant_dir(root, variant)
    if not missing_m2ugen_checkpoints(root, variant):  # a finished provisioning is reused; its raw download is gone
        return {"variant_dir": str(target), "reused": "true"}
    staging = target / STAGING
    (target / MUSICGEN_DIR).mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)

    for pin in MUSICGEN_FILES:
        shutil.copyfile(_fetch(staging, MUSICGEN_REPO, pin), target / MUSICGEN_DIR / pin[0])
    shutil.copyfile(_fetch(staging, SPACE_REPO, TOKENIZER_PIN, repo_type="space"), target / TOKENIZER)

    checkpoint = torch.load(str(_fetch(staging, MODEL_REPO, CHECKPOINT)), map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["model"]
    totals = (len(state), sum(v.numel() for v in state.values()))
    counts = {"llama.": _count(state, "llama."), "bridges": (_count(state, "prefix_query.")[0] + _count(state, "output_projector.")[0],
                                                              _count(state, "prefix_query.")[1] + _count(state, "output_projector.")[1]),
              "generation_model.": _count(state, "generation_model.")}
    expected = {"llama.": LLAMA_COUNT, "bridges": BRIDGE_COUNT, "generation_model.": MUSICGEN_COUNT}
    if totals != (RELEASE_TENSORS, RELEASE_VALUES) or counts != expected:
        raise RuntimeError(f"M2UGen's checkpoint holds {totals} (tensors, values) grouped as {counts}; the pinned release holds "
                           f"{(RELEASE_TENSORS, RELEASE_VALUES)} grouped as {expected}")
    gates = torch.stack([state[f"llama.layers.{i}.attention.gate"].float() for i in range(32)])
    source = f"{MODEL_REPO[0]}@{MODEL_REPO[1]} {CHECKPOINT[0]} sha256 {CHECKPOINT[2]}"

    save_file({k: v.contiguous() for k, v in state.items() if k.startswith("llama.")},
              str(target / LLAMA), metadata={"source": source})
    save_file({k: v.contiguous() for k, v in state.items() if k.startswith(("prefix_query.", "output_projector."))},
              str(target / BRIDGES), metadata={"source": source})

    from transformers.models.musicgen.modeling_musicgen import MusicgenSinusoidalPositionalEmbedding

    music = {musicgen_key(k[len("generation_model."):]): v for k, v in state.items() if k.startswith("generation_model.")}
    positions = music.pop(POSITIONS_KEY)
    recomputed = MusicgenSinusoidalPositionalEmbedding.get_embedding(positions.shape[0], positions.shape[1])
    # fp32 stored vs fp32 recomputed sinusoid: upstream generated the table under
    # a different precision path, so agreement is exact only to ~3e-5; 1e-4 still
    # rejects any learned or shuffled table decisively.
    if not torch.allclose(positions.float(), recomputed.float(), atol=1e-4):
        raise RuntimeError("MusicGen's stored position table is not the sinusoid transformers recomputes")
    seen: set[int] = set()
    for key in sorted(music):  # T5's `shared` and `encoder.embed_tokens` are one tensor in the pickle; safetensors wants two
        pointer = music[key].untyped_storage().data_ptr()
        if pointer in seen:
            music[key] = music[key].clone()
        seen.add(pointer)
    save_file({k: v.contiguous() for k, v in music.items()}, str(target / MUSICGEN_DIR / "model.safetensors"),
              metadata={"source": source, "format": "pt"})
    skipped = {group: _count(state, group) for group in ("mert_model.", "mu_mert_", "vit_model.", "iu_vit_", "vivit_model.", "iu_vivit_")}
    del checkpoint, state, music
    shutil.rmtree(staging)  # the raw checkpoint (with its optimiser state) is not kept

    provenance = {
        "checkpoint": {"repo": MODEL_REPO[0], "revision": MODEL_REPO[1], "file": CHECKPOINT[0], "bytes": CHECKPOINT[1], "sha256": CHECKPOINT[2],
                       "tensors": RELEASE_TENSORS, "values": RELEASE_VALUES},
        "written": {LLAMA: LLAMA_COUNT, BRIDGES: BRIDGE_COUNT, f"{MUSICGEN_DIR}/model.safetensors": (MUSICGEN_COUNT[0] - 1, MUSICGEN_COUNT[1] - positions.numel())},
        "not_written": {k.rstrip("._"): v for k, v in skipped.items()},
        "attention_gates_nonzero": int((gates != 0).sum()),
        "tokenizer": {"repo": SPACE_REPO[0], "revision": SPACE_REPO[1], "file": TOKENIZER_PIN[0], "bytes": TOKENIZER_PIN[1], "sha256": TOKENIZER_PIN[2]},
        "musicgen_files": {"repo": MUSICGEN_REPO[0], "revision": MUSICGEN_REPO[1], "files": {p[0]: {"bytes": p[1], "sha256": p[2]} for p in MUSICGEN_FILES}},
        "code": {"repo": CODE[0], "commit": CODE[1]},
        "terms": ("M2UGen checkpoint: card tag MIT, but it contains LLaMA-2 7B (Llama 2 Community License and Acceptable Use Policy apply), "
                  "MusicGen-medium (CC BY-NC 4.0) and MERT-v1-330M (CC BY-NC 4.0): non-commercial use only."),
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "llama_tensors": str(LLAMA_COUNT[0]), "musicgen_tensors": str(MUSICGEN_COUNT[0] - 1)}
