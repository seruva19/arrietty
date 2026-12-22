#!/usr/bin/env python
"""Build the factual backend/variant readiness inventory.

The catalog is derived from the installed runtime declarations.  Execution
results are deliberately absent: a newly generated matrix starts at
``not-run`` and can only be advanced by a separate acceptance process.
"""

from __future__ import annotations

import argparse
import csv
from importlib import metadata
import importlib.util
import json
from pathlib import Path
import re
import sys
import sysconfig
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, supported by the package.
    from setuptools._vendor import tomli as tomllib
from typing import Any, Iterable


SCHEMA_VERSION = 1
VALID_STATUSES = {"not-run", "pass", "fail", "blocked-external", "not-applicable"}


def _prepare_imports(source_root: Path | None) -> Path | None:
    """Make a source checkout importable, while preferring an installed package."""
    if importlib.util.find_spec("arrietty") is not None:
        return source_root
    candidates = [source_root] if source_root else []
    candidates.append(Path(__file__).resolve().parent.parent)
    for candidate in candidates:
        if candidate is not None and (candidate / "src" / "arrietty").is_dir():
            sys.path.insert(0, str(candidate / "src"))
            return candidate.resolve()
    raise RuntimeError("arrietty is not installed and no source checkout was found; pass --source-root")


def _project_metadata(source_root: Path | None) -> tuple[dict[str, list[str]], str | None]:
    if source_root is None:
        distribution = metadata.distribution("arrietty")
        requirements = distribution.requires or []
        extras: dict[str, list[str]] = {name: [] for name in distribution.metadata.get_all("Provides-Extra") or []}
        for requirement in requirements:
            for extra in extras:
                if f'extra == "{extra}"' in requirement or f"extra == '{extra}'" in requirement:
                    extras[extra].append(requirement)
        return extras, distribution.metadata.get("Requires-Python")
    path = source_root / "pyproject.toml"
    if not path.is_file():
        return {}, None
    project = tomllib.loads(path.read_text(encoding="utf-8")).get("project", {})
    extras = project.get("optional-dependencies", {})
    python = project.get("requires-python")
    return ({str(key): list(value) for key, value in extras.items()}, str(python) if python else None)


def _config_root(source_root: Path | None) -> Path | None:
    candidates: list[Path] = []
    if source_root is not None:
        candidates.append(source_root / "configs")
    candidates.extend([
        Path(sys.prefix) / "share" / "arrietty" / "configs",
        Path(sysconfig.get_path("data")) / "share" / "arrietty" / "configs",
    ])
    return next((path.resolve() for path in candidates if path.is_dir()), None)


def _relative(path: Path, source_root: Path | None) -> str:
    if source_root is not None:
        try:
            return path.resolve().relative_to(source_root.resolve()).as_posix()
        except ValueError:
            pass
    return path.resolve().as_posix()


def _find_model_variants(value: Any) -> set[str]:
    if isinstance(value, dict):
        found = {str(value["model_variant"])} if isinstance(value.get("model_variant"), str) else set()
        for child in value.values():
            found.update(_find_model_variants(child))
        return found
    if isinstance(value, list):
        found: set[str] = set()
        for child in value:
            found.update(_find_model_variants(child))
        return found
    return set()


def _declared_variants(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        try:
            return _find_model_variants(json.loads(text))
        except json.JSONDecodeError:
            return set()
    return {
        match.group(1).strip().strip("'\"")
        for match in re.finditer(r"(?m)^\s*model_variant\s*:\s*([^#\r\n]+)", text)
    }


def _config_files(
    root: Path | None, backend: str, variant: str, source_root: Path | None,
) -> dict[str, Any]:
    directory = root / backend if root is not None else None
    files = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.json")) if directory and directory.is_dir() else []
    cli_available = [path for path in files if not path.name.startswith("workflow-")]
    workflows_available = [path for path in files if path.name.startswith("workflow-")]
    cli = [path for path in cli_available if variant in _declared_variants(path)]
    workflows = [path for path in workflows_available if variant in _declared_variants(path)]
    return {
        "directory": _relative(directory, source_root) if directory else None,
        "cli_configs": [_relative(path, source_root) for path in cli],
        "workflows": [_relative(path, source_root) for path in workflows],
        "available_cli_configs": [_relative(path, source_root) for path in cli_available],
        "available_workflows": [_relative(path, source_root) for path in workflows_available],
        "example_complete": bool(cli),
        "training_workflow_complete": any("training" in path.stem for path in workflows),
        "inference_workflow_complete": any("inference" in path.stem for path in workflows),
        "runnable_fixture_available": False,
    }


def _model_definition(definitions: dict[str, dict[str, Any]], module: Any) -> dict[str, Any]:
    declared = getattr(module, "MODEL_NODE_TYPE", None)
    if declared and str(declared) in definitions:
        return definitions[str(declared)]
    candidates = [
        value for value in definitions.values()
        if value.get("backend") == module.BACKEND
        and any(field.get("key") == "model_variant" for field in value.get("fields", []))
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"{module.BACKEND}: expected one model declaration, found {len(candidates)}")
    return candidates[0]


def _variants(definition: dict[str, Any], backend: str) -> tuple[list[str], str]:
    fields = [field for field in definition.get("fields", []) if field.get("key") == "model_variant"]
    if len(fields) != 1:
        raise RuntimeError(f"{backend}: model declaration has {len(fields)} model_variant fields")
    field = fields[0]
    options = field.get("options")
    default = field.get("default")
    if not isinstance(options, list) or not options or any(not isinstance(item, str) or not item for item in options):
        raise RuntimeError(f"{backend}: model_variant must declare non-empty string options")
    if default not in options:
        raise RuntimeError(f"{backend}: model_variant default is not one of its options")
    return list(dict.fromkeys(options)), str(default)


def _install(backend: str, extras: dict[str, list[str]], source_root: Path | None) -> dict[str, Any]:
    lock = source_root / "environments" / f"{backend}.txt" if source_root else None
    return {
        "extra": backend if backend in extras else None,
        "extra_declared": backend in extras,
        "lock_file": _relative(lock, source_root) if lock and lock.is_file() else None,
        "installer": "python -m pip install 'arrietty[%s]'" % backend if backend in extras else None,
        "complete": backend in extras,
    }


def build_inventory(source_root: Path | None = None) -> dict[str, Any]:
    source_root = _prepare_imports(source_root.resolve() if source_root else None)
    from arrietty.backend_readiness import backend_release_readiness
    from arrietty.graph_catalog import _backend_node_map
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends.registry import iter_backend_modules

    extras, requires_python = _project_metadata(source_root)
    configs = _config_root(source_root)
    catalog_root = source_root or Path.cwd()
    definitions = _backend_node_map(catalog_root, _default_paths(catalog_root))
    rows: list[dict[str, Any]] = []
    backend_summaries: list[dict[str, Any]] = []
    for module in iter_backend_modules():
        backend = str(module.BACKEND)
        variants, default = _variants(_model_definition(definitions, module), backend)
        contract = getattr(module, "RUNTIME_CONTRACT", {})
        if not isinstance(contract, dict) or not contract:
            raise RuntimeError(f"{backend}: missing RUNTIME_CONTRACT")
        operations = sorted(str(operation) for operation in contract)
        readiness = backend_release_readiness(backend)
        readme = source_root / "docs" / "backends" / backend / "README.md" if source_root else None
        install = _install(backend, extras, source_root)
        symbolic = bool(getattr(module, "SYMBOLIC_DATA_ONLY", False))
        backend_summaries.append({
            "backend": backend,
            "module": module.__name__,
            "family": str(getattr(module, "GRAPH_NAME", backend)),
            "variant_count": len(variants),
            "operation_count": len(operations),
            "variants": variants,
            "operations": operations,
        })
        for variant in variants:
            for operation in operations:
                config = _config_files(configs, backend, variant, source_root)
                runtime = contract[operation]
                validator = (
                    "adapter.validation.json" if operation == "train" else
                    "symbolic-artifact-index" if symbolic else
                    "audio.validation.json"
                )
                rows.append({
                    "id": f"{backend}:{variant}:{operation}",
                    "backend": backend,
                    "module": module.__name__,
                    "family": str(getattr(module, "GRAPH_NAME", backend)),
                    "variant": variant,
                    "variant_is_default": variant == default,
                    "operation": operation,
                    "runtime_contract": list(runtime) if isinstance(runtime, tuple) else runtime,
                    "source_revision": None,
                    "weights_revision": None,
                    "install": install,
                    "python": requires_python,
                    "configs": config,
                    "documentation": {
                        "readme": _relative(readme, source_root) if readme and readme.is_file() else None,
                        "complete": bool(readme and readme.is_file()),
                    },
                    "assets": {
                        "provisioner_node": f"assets_{backend}",
                        "download_default": bool(getattr(module, "ASSET_DOWNLOAD_DEFAULT", True)),
                        "complete": f"assets_{backend}" in definitions,
                    },
                    "terms": {
                        "gated": readiness["gated"],
                        "non_commercial": readiness["non_commercial"],
                        "summary": readiness["terms"],
                    },
                    "support": {
                        "classification": readiness["support"],
                        "note": readiness["note"],
                    },
                    "output_validator": validator,
                    "acceptance": {
                        "status": "not-run",
                        "reason": "No execution evidence is recorded by inventory generation.",
                        "command": None,
                        "budget_seconds": None,
                        "result": None,
                        "evidence_path": None,
                    },
                    "incomplete": [
                        name for name, missing in (
                            ("install-extra", not install["complete"]),
                            ("cli-example", not config["example_complete"]),
                            (f"{operation}-workflow", not config[f"{'training' if operation == 'train' else 'inference'}_workflow_complete"]),
                            ("source-revision", True),
                            ("weights-revision", True),
                            ("acceptance-command", True),
                            ("acceptance-budget", True),
                            ("runnable-fixture-assets", not config["runnable_fixture_available"]),
                            ("backend-readme", not bool(readme and readme.is_file())),
                            ("execution-evidence", True),
                        ) if missing
                    ],
                })
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_from": "current runtime declarations",
        "status_policy": sorted(VALID_STATUSES),
        "counts": {
            "backends": len(backend_summaries),
            "variants": sum(item["variant_count"] for item in backend_summaries),
            "rows": len(rows),
            "operations": {name: sum(name in item["operations"] for item in backend_summaries)
                           for name in sorted({op for item in backend_summaries for op in item["operations"]})},
        },
        "backends": backend_summaries,
        "rows": rows,
    }


CSV_COLUMNS = (
    "id", "backend", "module", "family", "variant", "variant_is_default", "operation",
    "runtime_contract", "install_extra", "python", "cli_configs", "workflows", "output_validator",
    "gated", "non_commercial", "status", "evidence_path", "incomplete",
)


def write_inventory(inventory: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "backend-matrix.json"
    csv_path = output_dir / "backend-matrix.csv"
    json_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in inventory["rows"]:
            writer.writerow({
                "id": row["id"], "backend": row["backend"], "module": row["module"],
                "family": row["family"], "variant": row["variant"],
                "variant_is_default": row["variant_is_default"], "operation": row["operation"],
                "runtime_contract": json.dumps(row["runtime_contract"], separators=(",", ":")),
                "install_extra": row["install"]["extra"], "python": row["python"],
                "cli_configs": ";".join(row["configs"]["cli_configs"]),
                "workflows": ";".join(row["configs"]["workflows"]),
                "output_validator": row["output_validator"], "gated": row["terms"]["gated"],
                "non_commercial": row["terms"]["non_commercial"],
                "status": row["acceptance"]["status"], "evidence_path": row["acceptance"]["evidence_path"],
                "incomplete": ";".join(row["incomplete"]),
            })
    return json_path, csv_path


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the backend/variant readiness inventory and CSV matrix.")
    parser.add_argument("--source-root", type=Path, help="Source checkout used before installation or for source metadata.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    inventory = build_inventory(args.source_root)
    json_path, csv_path = write_inventory(inventory, args.output_dir.resolve())
    print(json.dumps({"counts": inventory["counts"], "inventory": str(json_path), "csv": str(csv_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
