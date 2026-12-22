#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib
import json
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe one isolated Arrietty backend environment.")
    parser.add_argument("backend")
    args = parser.parse_args()

    from arrietty.production_specs import BACKEND_PRODUCTION_SPECS

    spec = BACKEND_PRODUCTION_SPECS[args.backend]
    imported: list[str] = []
    failures: dict[str, str] = {}
    for module_name in spec.imports:
        try:
            importlib.import_module(module_name)
            imported.append(module_name)
        except Exception as exc:  # Import probes should report every broken dependency.
            failures[module_name] = f"{type(exc).__name__}: {exc}"

    cuda = False
    torch_version = None
    try:
        import torch

        torch_version = torch.__version__
        cuda = torch.cuda.is_available()
    except Exception as exc:
        failures["torch"] = f"{type(exc).__name__}: {exc}"

    report = {
        "backend": args.backend,
        "python": sys.version.split()[0],
        "torch": torch_version,
        "cuda": cuda,
        "imports": imported,
        "failures": failures,
        "ok": cuda and not failures,
    }
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
