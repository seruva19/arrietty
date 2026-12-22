from __future__ import annotations

import hashlib
import os
import shutil
import stat
import uuid
from pathlib import Path

from huggingface_hub import hf_hub_download

from arrietty.configs.fluxmusic import require_fluxmusic_weights

FLUXMUSIC_REPO = "feizhengcong/FluxMusic"
FLUXMUSIC_REVISION = "372f49fc93da9556a9edbdf6b3414b70206febe7"
AUDIOLDM2_REPO = "cvssp/audioldm2"
AUDIOLDM2_REVISION = "c8e7e189d324425c05c4c2f81214041ef4107983"
T5_REPO = "google/t5-v1_1-xxl"
T5_REVISION = "b87b840b2ad9e215609f12c77cf62063120c3fd4"
CLAP_REPO = "laion/larger_clap_music"
CLAP_REVISION = "a0b4534a14f58e20944452dff00a22a06ce629d1"

# The registered biggiant architecture has no matching pinned release.
# Upstream musicflow_g.pt is Giant (1408-wide), not biggiant (2048-wide).
WEIGHTS = {
    "small": "musicflow_s.pt", "base": "musicflow_b.pt", "large": "musicflow_l.pt",
    "giant_full": "musicflow_g_full.pt",
}

# Exact files consumed by the FluxMusic runtime at immutable upstream revisions.
FILE_PINS = {'musicflow_b.pt': {'repo': 'feizhengcong/FluxMusic', 'revision': '372f49fc93da9556a9edbdf6b3414b70206febe7', 'filename': 'musicflow_b.pt', 'bytes': 1896071458, 'sha256': '8c5a91c6f2d48ccf6c731226de6be07582958ad5f4640764807310acd0a35e98', 'role': 'model'}, 'musicflow_g.pt': {'repo': 'feizhengcong/FluxMusic', 'revision': '372f49fc93da9556a9edbdf6b3414b70206febe7', 'filename': 'musicflow_g.pt', 'bytes': 8439866222, 'sha256': '2b7e7f403f8040a70d61ce2a98218191754adcd212be0d2506db05ead4896766', 'role': 'model'}, 'musicflow_g_full.pt': {'repo': 'feizhengcong/FluxMusic', 'revision': '372f49fc93da9556a9edbdf6b3414b70206febe7', 'filename': 'musicflow_g_full.pt', 'bytes': 6345140358, 'sha256': '6aa66dfd2adf460b73fd68a5d84a0b02f2fba56527cdea78c975c1fe860ec571', 'role': 'model'}, 'musicflow_l.pt': {'repo': 'feizhengcong/FluxMusic', 'revision': '372f49fc93da9556a9edbdf6b3414b70206febe7', 'filename': 'musicflow_l.pt', 'bytes': 3362699554, 'sha256': 'd83d18727443458564b9cf161299a9ebda8bc8095f1b66fc57d3446b812db6ba', 'role': 'model'}, 'musicflow_s.pt': {'repo': 'feizhengcong/FluxMusic', 'revision': '372f49fc93da9556a9edbdf6b3414b70206febe7', 'filename': 'musicflow_s.pt', 'bytes': 569462050, 'sha256': '3c80113c169b4f655cfbd84caff7536c94548696fb6e9524fb1dca31459743ce', 'role': 'model'}, 'audioldm2/vae/config.json': {'repo': 'cvssp/audioldm2', 'revision': 'c8e7e189d324425c05c4c2f81214041ef4107983', 'filename': 'vae/config.json', 'bytes': 559, 'sha256': '260633c192a61d95d6d6b61ccf34ffe28957a5cee87ccf1db5bdc07ea0f50f70', 'role': 'audioldm2'}, 'audioldm2/vae/diffusion_pytorch_model.safetensors': {'repo': 'cvssp/audioldm2', 'revision': 'c8e7e189d324425c05c4c2f81214041ef4107983', 'filename': 'vae/diffusion_pytorch_model.safetensors', 'bytes': 221530308, 'sha256': '5f8ddddc5c45eddaab38a67a434e8a64486964540ba3fc248a0da7cbd599d4ad', 'role': 'audioldm2'}, 'audioldm2/vocoder/config.json': {'repo': 'cvssp/audioldm2', 'revision': 'c8e7e189d324425c05c4c2f81214041ef4107983', 'filename': 'vocoder/config.json', 'bytes': 654, 'sha256': 'fbee5b8848af276ca526792091fa7bd7ce68941343be9accd6ca77013215c738', 'role': 'audioldm2'}, 'audioldm2/vocoder/model.safetensors': {'repo': 'cvssp/audioldm2', 'revision': 'c8e7e189d324425c05c4c2f81214041ef4107983', 'filename': 'vocoder/model.safetensors', 'bytes': 221079092, 'sha256': 'd9dc6513c30a5b86c2497712690c04fe74b4aa79fdab6d490b34fcb4e24c590c', 'role': 'audioldm2'}, 't5-v1_1-xxl/config.json': {'repo': 'google/t5-v1_1-xxl', 'revision': 'b87b840b2ad9e215609f12c77cf62063120c3fd4', 'filename': 'config.json', 'bytes': 593, 'sha256': 'a58c2192a7166501ad2382c3d7ca3d694a1259b71a23a1925887e5afe7adcbd8', 'role': 't5'}, 't5-v1_1-xxl/pytorch_model.bin': {'repo': 'google/t5-v1_1-xxl', 'revision': 'b87b840b2ad9e215609f12c77cf62063120c3fd4', 'filename': 'pytorch_model.bin', 'bytes': 44541587809, 'sha256': 'c8407a9ae21075667be98f84f4c93e8a7bfc772a352cd2e6998f5916f7181db8', 'role': 't5'}, 't5-v1_1-xxl/special_tokens_map.json': {'repo': 'google/t5-v1_1-xxl', 'revision': 'b87b840b2ad9e215609f12c77cf62063120c3fd4', 'filename': 'special_tokens_map.json', 'bytes': 1786, 'sha256': '4720c0fddbe4c5991334f85ad7073d9bd0a294a8ba4641a2f8dab614ca825949', 'role': 't5'}, 't5-v1_1-xxl/spiece.model': {'repo': 'google/t5-v1_1-xxl', 'revision': 'b87b840b2ad9e215609f12c77cf62063120c3fd4', 'filename': 'spiece.model', 'bytes': 791656, 'sha256': 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86', 'role': 't5'}, 't5-v1_1-xxl/tokenizer_config.json': {'repo': 'google/t5-v1_1-xxl', 'revision': 'b87b840b2ad9e215609f12c77cf62063120c3fd4', 'filename': 'tokenizer_config.json', 'bytes': 1857, 'sha256': 'b971dce1d2805c2a66da8657156e7114a30501c6ba602fc947c8bf607a3ead2d', 'role': 't5'}, 'clap/config.json': {'repo': 'laion/larger_clap_music', 'revision': 'a0b4534a14f58e20944452dff00a22a06ce629d1', 'filename': 'config.json', 'bytes': 628, 'sha256': '2d7722d338bb83ea8824272b1431f088954d3425d79eb3c2d39489478516dc03', 'role': 'clap'}, 'clap/merges.txt': {'repo': 'laion/larger_clap_music', 'revision': 'a0b4534a14f58e20944452dff00a22a06ce629d1', 'filename': 'merges.txt', 'bytes': 456318, 'sha256': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5', 'role': 'clap'}, 'clap/pytorch_model.bin': {'repo': 'laion/larger_clap_music', 'revision': 'a0b4534a14f58e20944452dff00a22a06ce629d1', 'filename': 'pytorch_model.bin', 'bytes': 776444665, 'sha256': '5c289311f4a030d768af7ffbfdecd01b008aa64824211899a4e59f4f9d154fd1', 'role': 'clap'}, 'clap/special_tokens_map.json': {'repo': 'laion/larger_clap_music', 'revision': 'a0b4534a14f58e20944452dff00a22a06ce629d1', 'filename': 'special_tokens_map.json', 'bytes': 280, 'sha256': '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f', 'role': 'clap'}, 'clap/tokenizer.json': {'repo': 'laion/larger_clap_music', 'revision': 'a0b4534a14f58e20944452dff00a22a06ce629d1', 'filename': 'tokenizer.json', 'bytes': 2108774, 'sha256': 'dc239041d98de27ffc3975473a1a23e3db4c937b23c138c38bbc66588bd247e5', 'role': 'clap'}, 'clap/tokenizer_config.json': {'repo': 'laion/larger_clap_music', 'revision': 'a0b4534a14f58e20944452dff00a22a06ce629d1', 'filename': 'tokenizer_config.json', 'bytes': 1362, 'sha256': 'e2eb445cfdbf4711de620cbdf10478b0423950799e85652d9f28da47066ab86d', 'role': 'clap'}, 'clap/vocab.json': {'repo': 'laion/larger_clap_music', 'revision': 'a0b4534a14f58e20944452dff00a22a06ce629d1', 'filename': 'vocab.json', 'bytes': 798293, 'sha256': 'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e', 'role': 'clap'}}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_unlinked_ancestors(path: Path) -> None:
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        attributes = int(getattr(metadata, "st_file_attributes", 0))
        if stat.S_ISLNK(metadata.st_mode) or attributes & int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
            raise RuntimeError(f"FluxMusic asset path contains a link or reparse point: {current}")


def _valid(path: Path, pin: dict[str, object]) -> bool:
    _assert_unlinked_ancestors(path)
    return (path.is_file() and not path.is_symlink() and path.stat().st_size == pin["bytes"]
            and _sha256(path) == pin["sha256"])


def _required(variant: str) -> dict[str, dict[str, object]]:
    require_fluxmusic_weights(variant)
    if variant not in WEIGHTS:
        raise ValueError(f"unsupported FluxMusic variant: {variant}")
    names = {WEIGHTS[variant]}
    names.update(name for name in FILE_PINS if not name.startswith("musicflow_"))
    return {name: FILE_PINS[name] for name in sorted(names)}


def missing_fluxmusic_checkpoints(root: Path, variant: str) -> list[str]:
    required = _required(variant)
    root = Path(os.path.abspath(root)); _assert_unlinked_ancestors(root)
    missing: list[str] = []
    for relative, pin in required.items():
        path = root / relative
        try:
            valid = _valid(path, pin)
        except OSError:
            valid = False
        if not valid:
            role = str(pin["role"])
            label = relative if role == "model" else "t5-v1_1-xxl" if role == "t5" else "clap" if role == "clap" else relative.rsplit("/", 1)[0]
            if label not in missing:
                missing.append(label)
    return missing


def _rename_noreplace(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing FluxMusic asset: {destination}")
    source.rename(destination)


def download_fluxmusic_checkpoints(root: Path, variant: str) -> dict[str, str]:
    required = _required(variant)
    root = Path(os.path.abspath(root)); _assert_unlinked_ancestors(root)
    root.mkdir(parents=True, exist_ok=True); _assert_unlinked_ancestors(root)
    invalid = [name for name, pin in required.items() if (root / name).exists() or (root / name).is_symlink() if not _valid(root / name, pin)]
    if invalid:
        raise RuntimeError("Refusing to overwrite corrupt or linked FluxMusic assets: " + ", ".join(invalid))
    missing = {name: pin for name, pin in required.items() if not (root / name).exists()}
    if not missing:
        return {}
    nonce = uuid.uuid4().hex
    stage = root.parent / f".{root.name}.fluxmusic-{nonce}.partial"
    _assert_unlinked_ancestors(stage); stage.mkdir(mode=0o700)
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    try:
        for relative, pin in missing.items():
            download_root = stage / "downloads" / hashlib.sha256(relative.encode()).hexdigest()
            download_root.mkdir(parents=True)
            cached = Path(hf_hub_download(repo_id=str(pin["repo"]), revision=str(pin["revision"]),
                                          filename=str(pin["filename"]), local_dir=str(download_root)))
            if not _valid(cached, pin):
                raise RuntimeError(f"FluxMusic downloaded asset failed size/sha256 verification: {relative}")
            copied = stage / "publish" / relative; copied.parent.mkdir(parents=True, exist_ok=True)
            with cached.open("rb") as source, copied.open("xb") as sink:
                shutil.copyfileobj(source, sink, length=1024 * 1024)
            if not _valid(copied, pin):
                raise RuntimeError(f"FluxMusic staged asset failed size/sha256 verification: {relative}")
        if (stage.stat().st_dev, stage.stat().st_ino) != identity or stage.is_symlink():
            raise RuntimeError("FluxMusic staging directory identity changed")
        # Verify every byte before publishing any final path.
        for relative, pin in missing.items():
            if not _valid(stage / "publish" / relative, pin):
                raise RuntimeError(f"FluxMusic staged closure changed before publication: {relative}")
        results: dict[str, str] = {}
        for relative, pin in missing.items():
            destination = root / relative; destination.parent.mkdir(parents=True, exist_ok=True)
            _assert_unlinked_ancestors(destination.parent)
            _rename_noreplace(stage / "publish" / relative, destination)
            results.setdefault(str(pin["role"]), str(destination if pin["role"] == "model" else destination.parent))
        return results
    finally:
        if stage.exists() or stage.is_symlink():
            current = os.lstat(stage)
            if (current.st_dev, current.st_ino) != identity or stage.is_symlink():
                raise RuntimeError(f"Refusing to remove unowned FluxMusic staging path: {stage}")
            shutil.rmtree(stage)

