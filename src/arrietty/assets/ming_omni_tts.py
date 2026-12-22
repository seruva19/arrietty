"""Checkpoint provisioning for Ming-omni-tts.

`inclusionAI/Ming-omni-tts-0.5B` (Hugging Face, ungated; card licence Apache-2.0), pinned by revision, every file by size
and sha256. `model.safetensors` holds the whole model: the Qwen2.5-0.5B LLM (Apache-2.0 base), the 12.5 Hz audio VAE
(the same weights `inclusionAI/Ming-omni-tts-tokenizer-12Hz` publishes separately, also Apache-2.0), the patch
aggregator, the DiT flow head, the stop head and the speaker projection. The tokenizer files are Qwen2's with upstream's
added audio tokens. `campplus.onnx` (a speaker-embedding network used only for voice cloning) is not fetched.

The code repository `inclusionAI/Ming-omni-tts` is MIT; its needed modules are vendored in vendor/MingOmniTTS.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = ("inclusionAI/Ming-omni-tts-0.5B", "9154772e7fbc585907b6237e3190790676f28975")
CODE = ("inclusionAI/Ming-omni-tts", "200a1562e33492e786c23174985bb14f8e012cc6")
# file -> (bytes, sha256)
FILES = {
    "model.safetensors": (3_231_324_920, "987df9fa037d16b168da9bdf0845c87f06a58c1601d31a1585d7b9ab3b24eb2e"),
    "config.json": (3_999, "31f880bf8a6e60361dbf8d626988789143a5f1709b55bf266c68a811303bdae3"),
    "tokenizer.json": (11_431_389, "87d54ca3b44ea2f822ba39a0a45cb1b61644bd6606d9d3536dea75367bffb06d"),
    "tokenizer_config.json": (13_640, "005ab957ad0d917879a0456b5ddb42cacc0e3600b96f5eebf9c2711b451b7ec2"),
    "added_tokens.json": (1_785, "34394b1e16d7da2db16618bd43a0f970902ade0075480bcd812fe62d559ec319"),
    "special_tokens_map.json": (584, "237d4ccfdbe0a14965c937d424b2f080cd9c0216e3a6a4f0408cdb016cf7009d"),
    "vocab.json": (2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "merges.txt": (1_671_853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
}
VARIANT_DIRS = {"ming-omni-tts-0.5b": "ming-omni-tts-0.5b"}
TERMS = ("Apache-2.0 weights (inclusionAI/Ming-omni-tts-0.5B model card; Qwen2.5-0.5B base Apache-2.0); MIT code "
         "(inclusionAI/Ming-omni-tts)")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_ming_omni_tts_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in (*FILES, "PROVENANCE.json") if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download_ming_omni_tts_checkpoints(root: Path, variant: str) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown Ming-omni-tts variant: {variant}")
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, (size, sha) in FILES.items():
        path = Path(hf_hub_download(repo_id=REPO[0], revision=REPO[1], filename=name, local_dir=str(target)))
        actual_size, actual = path.stat().st_size, _sha256(path)
        if (actual_size, actual) != (size, sha):
            path.unlink()
            raise RuntimeError(f"{REPO[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
        digests[name] = actual
    provenance = {"repo_id": REPO[0], "revision": REPO[1], "code": f"{CODE[0]}@{CODE[1]}", "sha256": digests, "terms": TERMS}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "repo_id": REPO[0], "revision": REPO[1]}
