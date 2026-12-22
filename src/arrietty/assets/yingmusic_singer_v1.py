"""Checkpoint provisioning for YingMusic-Singer (V1).

The authors' Hugging Face repository `GiantAILab/YingMusic-Singer`, pinned by revision and file digest. Its four pickled
checkpoints load with `weights_only=True` and are rewritten here as safetensors, one file per owner and terms:

* `dit.safetensors` - the 24-layer flow-matching DiT (`singer.v1.pt`), CC BY-NC 4.0 per the model card;
* `vae.safetensors` and `vae.json` - the 48 kHz, 1920x Stable Audio-style VAE (`autoencoder_music_dsp1920.ckpt`), byte-identical
  to the VAE Tencent released with SongBloom, whose licence restricts use to academic purposes;
* `melody_extractor.safetensors` - openvpi's SOME MIDI extractor (`some.pt`, MIT), byte-identical to the checkpoint
  YingMusic-Singer-Plus ships as `model_ckpt_steps_100000_simplified.ckpt`.

The Chinese polyphone model `poly_bert_model.onnx` the lyric tokenizer opens is byte-identical to the copy in the upstream git
tree; it is fetched from the Hugging Face Space the YingMusic-Singer-Plus backend pins, at the same revision and digest.
Not fetched: the deprecated `beta/yingsinger.dev.pt`, and `rmvpe.pt`, the RMVPE pitch estimator upstream uses only to mark
voiced frames for SOME's notes. Its weights (byte-identical to yxlllc/RMVPE release 230917) publish no licence, so Arrietty
marks voiced frames with pyworld's harvest instead; see the vendored notice for this explicit substitution.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO = ("GiantAILab/YingMusic-Singer", "8368debf7ec29754be883eda0ffb905ff098a18b")
CODE = ("GiantAILab/YingMusic-Singer", "6d7c453781cdaf286227ba7a51e79d57b19fad71")
SPACE = ("ASLP-lab/YingMusic-Singer-Plus", "92715003f208d5c05d625c1736ff03125a014ee8")
DIT_PT = ("singer.v1.pt", 1_316_346_039, "7b7f2e939af6e1bac06e1f14bf1e9a66628eb748c3a62420213983f6c08fe3a1")
VAE_PT = ("autoencoder_music_dsp1920.ckpt", 674_920_616, "10ccb6c83613781ad32e998a90597ba7eb9292911a224598da1fd53728eb4cd3")
VAE_CONFIG_PIN = ("stable_audio_1920_vae.json", 3_613, "5cd2859efe00bc2b0f6f9bdac738ad11822a36473d6d810427b60efd057c538b")
SOME_PT = ("some.pt", 470_801_253, "aa710fce920b4dae281b0e6cc2acba83345d82ee62d51f7bafeb29636f28f97c")
G2P_ONNX = ("src/YingMusicSinger/utils/f5_tts/g2p/sources/g2p_chinese_model/poly_bert_model.onnx", 76_583_333,
            "8765d835ffdf9811c832d4dc7b6a552757aa8615c01d1184db716a50c20aebbc")

DIT_SAFETENSORS = "dit.safetensors"
VAE_SAFETENSORS = "vae.safetensors"
VAE_CONFIG = "vae.json"
MELODY_SAFETENSORS = "melody_extractor.safetensors"
G2P_FILE = "poly_bert_model.onnx"
# checkpoint -> (output, the dict holding the tensors, prefix kept in the checkpoint, prefix written in its place, tensor count)
CONVERT = {
    DIT_PT[0]: (DIT_SAFETENSORS, None, "decoder.", "", 470),
    VAE_PT[0]: (VAE_SAFETENSORS, "state_dict", "", "", 365),
    SOME_PT[0]: (MELODY_SAFETENSORS, "state_dict", "model.model.", "midi_conform.", 634),
}
TERMS = {
    DIT_SAFETENSORS: "CC BY-NC 4.0 (GiantAILab model card)",
    VAE_SAFETENSORS: "License Terms of SongBloom (Tencent): academic use only",
    VAE_CONFIG: "License Terms of SongBloom (Tencent): academic use only",
    MELODY_SAFETENSORS: "MIT (openvpi SOME)",
    G2P_FILE: "MIT (Amphion front end)",
}
VARIANT_DIRS = {"yingmusic-singer-v1": "yingmusic-singer-v1"}
FILES = (DIT_SAFETENSORS, VAE_SAFETENSORS, VAE_CONFIG, MELODY_SAFETENSORS, G2P_FILE, "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_yingmusic_singer_v1_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(staging: Path, repo: tuple[str, str], pin: tuple[str, int, str], repo_type: str = "model") -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, repo_type=repo_type, local_dir=str(staging)))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{repo[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
    return path


def convert_checkpoint(checkpoint: Path, target: Path, source: str) -> int:
    """Load one pickled checkpoint weights-only and write its tensors as safetensors; nothing may be left over."""
    import torch
    from safetensors.torch import save_file

    output, container, kept, written, expected = CONVERT[checkpoint.name]
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    tensors = payload[container] if container else payload
    stray = [key for key in tensors if not key.startswith(kept) or not torch.is_tensor(tensors[key])]
    if stray:
        raise RuntimeError(f"{checkpoint.name}: {len(stray)} entries outside {kept!r} (e.g. {stray[:2]})")
    state = {written + key[len(kept):]: value.contiguous() for key, value in tensors.items()}
    if len(state) != expected:
        raise RuntimeError(f"{checkpoint.name}: {len(state)} tensors; the pinned release has {expected}")
    save_file(state, str(target / output), metadata={"source": source, "terms": TERMS[output]})
    return len(state)


def download_yingmusic_singer_v1_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown YingMusic-Singer variant: {variant}")
    from arrietty.yingmusic_singer_v1_dependencies import prepare_yingmusic_singer_v1_espeak

    prepare_yingmusic_singer_v1_espeak()
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    counts = {}
    for pin in (DIT_PT, VAE_PT, SOME_PT):
        path = _fetch(staging, REPO, pin)
        counts[CONVERT[pin[0]][0]] = convert_checkpoint(path, target, f"{REPO[0]}@{REPO[1]} {pin[0]} sha256 {pin[2]}")
        path.unlink()
    shutil.copyfile(_fetch(staging, REPO, VAE_CONFIG_PIN), target / VAE_CONFIG)
    shutil.copyfile(_fetch(staging, SPACE, G2P_ONNX, repo_type="space"), target / G2P_FILE)
    shutil.rmtree(staging)
    provenance = {
        "repo": REPO[0], "revision": REPO[1], "code_commit": CODE[1],
        "files": {pin[0]: {"sha256": pin[2], "bytes": pin[1], "written": CONVERT[pin[0]][0], "tensors": counts[CONVERT[pin[0]][0]],
                           "terms": TERMS[CONVERT[pin[0]][0]]} for pin in (DIT_PT, VAE_PT, SOME_PT)},
        "vae_config": {"file": VAE_CONFIG_PIN[0], "sha256": VAE_CONFIG_PIN[2]},
        "g2p": {"space": SPACE[0], "revision": SPACE[1], "file": G2P_ONNX[0], "sha256": G2P_ONNX[2], "terms": TERMS[G2P_FILE]},
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{name: str(count) for name, count in counts.items()}}
