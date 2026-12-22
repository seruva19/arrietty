"""Provision a pinned MIDI-GPT layout from an already downloaded checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

from arrietty.configs.midigpt import MODEL_VARIANT
from arrietty.assets.midigpt import CHECKPOINTS, provision_midigpt_from_local, verify_checkpoint as verify_checkpoint


def provision(destination: Path, checkpoint: Path, *, variant: str = MODEL_VARIANT,
              source_repository: Path | None = None) -> Path:
    """Compatibility wrapper for the original local provisioning API."""
    return provision_midigpt_from_local(
        destination, checkpoint, variant=variant, source_repository=source_repository,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--variant", choices=CHECKPOINTS, default=MODEL_VARIANT)
    parser.add_argument("--source-repository", type=Path)
    args = parser.parse_args()
    print(provision(
        args.destination, args.checkpoint, variant=args.variant,
        source_repository=args.source_repository,
    ))


if __name__ == "__main__":
    main()
