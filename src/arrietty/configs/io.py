from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from arrietty.config_base import ConfigError
from arrietty.graph_execution import MANAGED_WORKFLOW_MARKER

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)

if TYPE_CHECKING:
    from arrietty.config_run import RunConfig


def load_run_config(
    path: str | Path, *, base_dir: Path | None = None,
    run_mode: str | None = None, validate: bool = True,
) -> "RunConfig":
    from arrietty.config_run import RunConfig

    source_path = Path(path).resolve()
    if not source_path.exists():
        raise ConfigError(f"Config file does not exist: {source_path}")
    payload = yaml.load(source_path.read_text(encoding="utf-8"), Loader=_YAML_LOADER) or {}
    if not isinstance(payload, dict):
        raise ConfigError(f"Config must deserialize to a mapping: {source_path}")
    if MANAGED_WORKFLOW_MARKER in payload:
        raise ConfigError("This config requires its workflow.graph.json snapshot. Launch through Studio or arrietty generate.")
    if run_mode is not None:
        payload["run_mode"] = run_mode
    return RunConfig.from_dict(payload, source_path=source_path, base_dir=base_dir, validate=validate)


def dump_run_config(config: "RunConfig") -> str:
    return yaml.dump(config.to_dict(), Dumper=_YAML_DUMPER, sort_keys=False, allow_unicode=False)
