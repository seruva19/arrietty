from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sysconfig


@dataclass(slots=True)
class ProjectPaths:
    root: Path
    configs: Path
    graph_configs: Path
    docs: Path
    src: Path
    web: Path
    examples: Path


def discover_project_paths(start: Path | None = None) -> ProjectPaths:
    root = _workspace_root(start)
    resources = _resource_root(root)
    return ProjectPaths(
        root=root,
        configs=_config_root(root / "configs", resources / "configs"),
        # Saved workflows are mutable user data. Never route them into the
        # installed, potentially read-only resource tree.
        graph_configs=root / "configs" / "graphs",
        docs=_prefer_existing(root / "docs", resources / "docs"),
        src=(root / "src") if (root / "src").is_dir() else Path(__file__).resolve().parent.parent,
        web=_prefer_existing(root / "web", resources / "web"),
        examples=_prefer_existing(root / "examples", resources / "examples"),
    )


def _workspace_root(start: Path | None) -> Path:
    if start is not None:
        return start.resolve()
    configured = os.environ.get("ARRIETTY_PROJECT_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    # Only fall back to the package's source tree when __file__ actually lives
    # under <repo>/src/arrietty; never walk out of an installed wheel's
    # site-packages directory into an enclosing repository checkout.
    package_file = Path(__file__).resolve()
    origins: list[Path] = [Path.cwd()]
    source_candidate = package_file.parents[2]
    if (
        package_file.parent.parent == source_candidate / "src"
        and (source_candidate / "pyproject.toml").is_file()
        and (source_candidate / "src" / "arrietty").is_dir()
    ):
        origins.append(source_candidate)
    for origin in origins:
        for candidate in (origin, *origin.parents):
            if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "arrietty").is_dir():
                return candidate.resolve()
    # An installed CLI treats the current directory as its writable workspace;
    # read-only package resources are resolved independently below.
    return Path.cwd().resolve()


def _resource_root(workspace: Path) -> Path:
    if (workspace / "pyproject.toml").is_file() and (workspace / "src" / "arrietty").is_dir():
        return workspace
    installed = Path(sysconfig.get_path("data")) / "share" / "arrietty"
    return installed if installed.is_dir() else workspace


def _prefer_existing(primary: Path, fallback: Path) -> Path:
    return primary if primary.exists() else fallback


def _config_root(primary: Path, fallback: Path) -> Path:
    # Installed presets remain the primary read-only catalog even after users add
    # workspace configs; the API merges both roots and lets workspace files win.
    if fallback.is_dir() and fallback.resolve() != primary.resolve():
        return fallback
    return primary
