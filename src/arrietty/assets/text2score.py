"""Checkpoint provisioning for Text2Score.

**The weights and the code carry different terms, and only one of them has any.** The
Hugging Face repository's card metadata says `license: apache-2.0`, which covers the
checkpoints this module downloads. The GitHub repository has **no LICENSE file at all** -
its own `pyproject.toml` declares `license = {file = "LICENSE"}` pointing at a file that
does not exist, and GitHub's API reports no licence for it.

Nothing from that repository is vendored. The model is NotaGen, and Arrietty
vendors NotaGen under MIT. Text2Score's
`Patchilizer` matches NotaGen's implementation - `split_bars`
differs by one trailing space - and its `CharLevelDecoder` differs only by comments and
one `gradient_checkpointing_enable` call. What Text2Score adds is a frozen text encoder
and cross-attention into the patch decoder, and that part is written from the
architecture rather than copied. See `training/text2score_model.py`.

The repository provides two 3.4 GB checkpoints: `_finetune_` is the released model and
`_pretrain_` is its pretraining checkpoint. Both are selectable variants, and asset
provisioning fetches only the selected checkpoint.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from huggingface_hub import hf_hub_download

REPO_ID = "keshavbhandari/Text2Score"
REVISION = "59624e15f33d09a6435a51a09e5b7dcbc97aa033"

# The filename IS the architecture: patch size 16, patch length 2048, 20 patch layers,
# 6 character layers, hidden size 768. There is no config.json in the repository.
_STEM = "weights_text2score_{stage}_p_size_16_p_length_2048_p_layers_20_c_layers_6_h_size_768_lr_0.0001_batch_16.pth"

REPOS = {
    "text2score-finetune": (REPO_ID, REVISION),
    "text2score-pretrain": (REPO_ID, REVISION),
}
UPSTREAM_WEIGHTS = {
    "text2score-finetune": _STEM.format(stage="finetune"),
    "text2score-pretrain": _STEM.format(stage="pretrain"),
}
WEIGHT_FILES = {
    "text2score-finetune": {
        "bytes": 3_417_540_361,
        "sha256": "a396bca3595a69c47657a2245329edfd1efaac269798afc91b283d123d88f708",
    },
    "text2score-pretrain": {
        "bytes": 3_417_534_133,
        "sha256": "4095003de0423d5b99a5de67b344c44eb2f648828e391121a7ee85e2a3445f02",
    },
}
MODEL_CARD = {
    "filename": "README.md",
    "local_name": "UPSTREAM_MODEL_CARD.md",
    "bytes": 4_956,
    "sha256": "ecb084b681f36812aa3c8216ab431691145474bda06e0d524279af941ff6ab07",
}

# The frozen text encoder, fetched separately because it is a different project under
# its own terms (Apache-2.0).
# The complete immutable revision is required so every encoder file resolves to the
# recorded identity.
TEXT_ENCODER_REPO = ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8")
TEXT_ENCODER_FILES = {
    "config.json": (1_193, "1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f"),
    "model.safetensors": (598_635_032, "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9"),
    "special_tokens_map.json": (694, "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049"),
    "tokenizer.json": (2_132_967, "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1"),
    "tokenizer_config.json": (20_810, "3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2"),
}

STATE_DICT = "model_state.pt"
FILES = (STATE_DICT, "PROVENANCE.json", MODEL_CARD["local_name"])

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_text2score_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    missing = [name for name in FILES if not (target / name).is_file()]
    missing.extend(
        f"text_encoder/{name}" for name in TEXT_ENCODER_FILES
        if not (target / "text_encoder" / name).is_file()
    )
    if missing:
        return missing
    try:
        validate_text2score_snapshot(target, variant)
    except RuntimeError as exc:
        return [str(exc)]
    return []


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"Text2Score asset is missing or unsafe: {path}")
    if path.stat().st_size != expected_bytes or _sha256(path) != expected_sha256:
        raise RuntimeError(f"Text2Score asset identity mismatch: {path}")


def reduce_checkpoint(source: Path, target: Path, *, variant: str) -> dict[str, Any]:
    """Keep the model weights, drop anything else, and record what was dropped.

    The released file is a training checkpoint. Reducing it removes an arbitrary pickle
    from the runtime path - everything after this reads `model_state.pt` with
    `weights_only=True`.
    """
    import torch

    expected = WEIGHT_FILES[variant]
    _validate_file(source, int(expected["bytes"]), str(expected["sha256"]))
    digest = str(expected["sha256"])
    checkpoint = torch.load(str(source), map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict) or not state:
        raise RuntimeError(
            f"{source.name} did not contain a state dict; got {type(checkpoint)!r}"
        )
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    torch.save(state, str(target))

    dropped = (
        sorted(key for key in checkpoint if key != "model")
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else []
    )
    return {
        "source_sha256": digest,
        "source_bytes": source.stat().st_size,
        "dropped": dropped,
        "tensors": len(state),
        "values": sum(int(tensor.numel()) for tensor in state.values()),
        "state_dict_bytes": target.stat().st_size,
        "state_dict_sha256": _sha256(target),
    }


def validate_text2score_snapshot(target: Path, variant: str) -> dict[str, Any]:
    """Validate the complete reduced checkpoint, model card and frozen encoder."""
    provenance_path = target / "PROVENANCE.json"
    if provenance_path.is_symlink() or not provenance_path.is_file():
        raise RuntimeError(f"Text2Score provenance is missing or unsafe: {provenance_path}")
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Text2Score provenance is invalid: {provenance_path}") from exc
    if not isinstance(provenance, dict):
        raise RuntimeError(f"Text2Score provenance must be an object: {provenance_path}")
    expected_weight = WEIGHT_FILES[variant]
    expected = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "source": UPSTREAM_WEIGHTS[variant],
        "source_sha256": expected_weight["sha256"],
        "source_bytes": expected_weight["bytes"],
        "model_card_sha256": MODEL_CARD["sha256"],
        "text_encoder": TEXT_ENCODER_REPO[0],
        "text_encoder_revision": TEXT_ENCODER_REPO[1],
        "text_encoder_files": {
            name: {"bytes": size, "sha256": digest}
            for name, (size, digest) in TEXT_ENCODER_FILES.items()
        },
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Text2Score provenance identity mismatch: {provenance_path}")
    state = target / STATE_DICT
    try:
        state_bytes = int(provenance.get("state_dict_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Text2Score reduced-state provenance is invalid: {provenance_path}") from exc
    _validate_file(state, state_bytes, str(provenance.get("state_dict_sha256", "")))
    _validate_file(
        target / str(MODEL_CARD["local_name"]), int(MODEL_CARD["bytes"]),
        str(MODEL_CARD["sha256"]),
    )
    for name, (size, digest) in TEXT_ENCODER_FILES.items():
        _validate_file(target / "text_encoder" / name, size, digest)
    expected_paths = {
        STATE_DICT, "PROVENANCE.json", str(MODEL_CARD["local_name"]),
        *(f"text_encoder/{name}" for name in TEXT_ENCODER_FILES),
    }
    actual_paths = {
        path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()
    }
    if actual_paths != expected_paths:
        raise RuntimeError(
            f"Text2Score asset inventory mismatch: missing={sorted(expected_paths - actual_paths)}, "
            f"unexpected={sorted(actual_paths - expected_paths)}"
        )
    return provenance


def download_text2score_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=root))
    backup = root / f".{target.name}.replaced"
    try:
        downloaded = Path(hf_hub_download(
            repo_id=repo_id, revision=revision, filename=UPSTREAM_WEIGHTS[variant],
            local_dir=str(staging),
        ))
        provenance = reduce_checkpoint(downloaded, staging / STATE_DICT, variant=variant)
        downloaded.unlink()
        card = Path(hf_hub_download(
            repo_id=repo_id, revision=revision, filename=str(MODEL_CARD["filename"]),
            local_dir=str(staging),
        ))
        _validate_file(card, int(MODEL_CARD["bytes"]), str(MODEL_CARD["sha256"]))
        card.rename(staging / str(MODEL_CARD["local_name"]))
        encoder_dir = staging / "text_encoder"
        encoder_dir.mkdir()
        for name, (size, digest) in TEXT_ENCODER_FILES.items():
            path = Path(hf_hub_download(
                repo_id=TEXT_ENCODER_REPO[0], revision=TEXT_ENCODER_REPO[1],
                filename=name, local_dir=str(encoder_dir),
            ))
            _validate_file(path, size, digest)
        shutil.rmtree(staging / ".cache", ignore_errors=True)
        shutil.rmtree(encoder_dir / ".cache", ignore_errors=True)
        provenance.update({
            "repo_id": repo_id, "revision": revision,
            "source": UPSTREAM_WEIGHTS[variant],
            "terms": "Apache-2.0 (pinned Hugging Face model card metadata)",
            "model_card_sha256": MODEL_CARD["sha256"],
            "text_encoder": TEXT_ENCODER_REPO[0],
            "text_encoder_revision": TEXT_ENCODER_REPO[1],
            "text_encoder_files": {
                name: {"bytes": size, "sha256": digest}
                for name, (size, digest) in TEXT_ENCODER_FILES.items()
            },
        })
        (staging / "PROVENANCE.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        validate_text2score_snapshot(staging, variant)
        if backup.exists() or backup.is_symlink():
            raise RuntimeError(f"Refusing unsafe Text2Score backup path: {backup}")
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise RuntimeError(f"Refusing unsafe Text2Score target path: {target}")
        if target.exists():
            target.rename(backup)
        try:
            staging.rename(target)
        except Exception:
            if backup.exists() and not target.exists():
                backup.rename(target)
            raise
        shutil.rmtree(backup, ignore_errors=False) if backup.exists() else None
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "variant_dir": str(target),
        "repo_id": repo_id,
        "revision": revision,
        "tensors": str(provenance["tensors"]),
        "text_encoder": str(target / "text_encoder"),
    }


def text_encoder_dir(root: Path, variant: str) -> Path:
    return variant_dir(root, variant) / "text_encoder"
