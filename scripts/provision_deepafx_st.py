"""Provision the pinned DeepAFx-ST Jamendo release from verified archive bytes."""

from __future__ import annotations

import argparse
from pathlib import Path

from arrietty.assets.deepafx import provision_deepafx_from_local


def provision(destination: Path, *, archive: Path, source_repository: Path | None = None) -> Path:
    return provision_deepafx_from_local(
        destination, archive, source_repository=source_repository,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--archive", required=True, type=Path,
                        help="Previously downloaded official v0.1.0 release archive")
    parser.add_argument("--source-repository", type=Path, help="Previously cloned official Git repository")
    arguments = parser.parse_args()
    print(provision(arguments.destination.resolve(), archive=arguments.archive.resolve(),
              source_repository=arguments.source_repository.resolve() if arguments.source_repository else None)
          )
