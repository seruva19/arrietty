"""Provision the pinned Ultimate Drums v4 RST VEL 4L release from local bytes."""
from __future__ import annotations

import argparse
from pathlib import Path

from arrietty.configs.ultimate_drums import (
    CHECKPOINT_BYTES as CHECKPOINT_SIZE, CHECKPOINT_FILENAME as CHECKPOINT_NAME,
    CHECKPOINT_REVISION as MODEL_REVISION, CHECKPOINT_SHA256,  # noqa: F401
    SOURCE_REVISION as SOURCE_COMMIT,  # noqa: F401
)
from arrietty.assets.ultimate_drums import (
    _sha256, provision_ultimate_drums_from_local,
)


def verify_checkpoint(path: Path) -> None:
    if not path.is_file() or path.name != CHECKPOINT_NAME:
        raise ValueError(f"Expected the selected checkpoint filename: {CHECKPOINT_NAME}")
    if path.stat().st_size != CHECKPOINT_SIZE:
        raise ValueError("Checkpoint size does not match the pinned release")
    if _sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the pinned release")


def provision(destination: Path, checkpoint: Path, *, source_repository: Path | None = None) -> Path:
    verify_checkpoint(checkpoint)
    return provision_ultimate_drums_from_local(
        destination, checkpoint, source_repository=source_repository,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source-repository", type=Path)
    args = parser.parse_args()
    print(provision(args.destination, args.checkpoint, source_repository=args.source_repository))
