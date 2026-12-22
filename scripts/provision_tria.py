"""Provision a pinned TRIA release from caller-owned verified LFS payloads."""
from __future__ import annotations

import argparse
from pathlib import Path

from arrietty.config_base import ConfigError
from arrietty.assets.tria import DAC, MODELS, SOURCE_COMMIT as SOURCE_COMMIT, UPSTREAM_VARIANTS, _sha256, provision_tria_from_local

MODEL_RELATIVE = MODELS["tria-fsl"].relative
ASSETS = {
    "model": (MODEL_RELATIVE, MODELS["tria-fsl"].size, MODELS["tria-fsl"].sha256),
    "dac": (DAC.relative, DAC.size, DAC.sha256),
}
MODEL_ASSETS = {
    UPSTREAM_VARIANTS[name]: (asset.relative, asset.size, asset.sha256)
    for name, asset in MODELS.items()
}
PUBLIC_VARIANTS = {upstream: public for public, upstream in UPSTREAM_VARIANTS.items()}


def verify_asset(path: Path, kind: str, *, variant: str = "small_musdb_moises_fsl_2b") -> None:
    relative, size, digest = ASSETS["dac"] if kind == "dac" else MODEL_ASSETS[variant]
    del relative
    if not path.is_file() or path.stat().st_size != size:
        raise ConfigError(f"TRIA {kind} has the wrong size: {path}")
    if _sha256(path) != digest:
        raise ConfigError(f"TRIA {kind} has the wrong SHA-256: {path}")


def provision(destination: Path, model: Path, dac: Path, *,
              variant: str = "tria-fsl", source_repository: Path | None = None) -> Path:
    public_variant = PUBLIC_VARIANTS.get(variant, variant)
    return provision_tria_from_local(destination, model, dac, model_variant=public_variant,
                                     source_repository=source_repository)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dac", required=True, type=Path)
    parser.add_argument("--variant", choices=tuple(MODELS) + tuple(PUBLIC_VARIANTS), default="tria-fsl")
    parser.add_argument("--source-repository", type=Path)
    args = parser.parse_args()
    print(provision(args.destination, args.model, args.dac, variant=args.variant,
                    source_repository=args.source_repository))
