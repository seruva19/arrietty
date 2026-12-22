from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.checkpoints import missing_checkpoints
from arrietty.config import load_run_config
from arrietty.contracts import ProjectPaths


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def trusted_config_path(raw_path: object, paths: ProjectPaths) -> Path:
    candidate = Path(str(raw_path))
    if not candidate.is_absolute():
        candidate = paths.root / candidate
    resolved = candidate.resolve()
    trusted_roots = (paths.root.resolve(), paths.configs.resolve())
    if not any(is_relative_to(resolved, trusted) for trusted in trusted_roots):
        raise ValueError("Config path must stay inside the project or bundled config roots.")
    return resolved


def load_project_config(path: Path, paths: ProjectPaths) -> Any:
    resolved = path.resolve()
    config_root = paths.configs.resolve()
    workspace_root = paths.root.resolve()
    logical_base: Path | None = None
    if not is_relative_to(resolved, workspace_root) and is_relative_to(resolved, config_root):
        logical_base = workspace_root / "configs" / resolved.parent.relative_to(config_root)
    return load_run_config(resolved, base_dir=logical_base)


def list_config_payloads(paths: ProjectPaths, *, backend: str | None = None) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for path in _config_paths(paths):
        if backend is not None and path.parent.name != backend:
            continue
        try:
            config = load_project_config(path, paths)
            if backend is not None and config.trainer.backend != backend:
                continue
            if config.trainer.backend in {"minimax_music3", "acemusic_flash"}:
                if config.trainer.backend == "minimax_music3":
                    from arrietty.assets.minimax_music3 import missing_minimax_music3_assets as missing_backend_assets
                else:
                    from arrietty.assets.acemusic_flash import missing_acemusic_flash_assets as missing_backend_assets

                config_missing = missing_backend_assets(config)
            else:
                config_missing = missing_checkpoints(
                    config.trainer.checkpoints_dir,
                    config.trainer.model_variant,
                    backend=config.trainer.backend,
                    config=config,
                )
            payloads.append(
                {
                    "path": str(path),
                    "project_name": config.project_name,
                    "backend": config.trainer.backend,
                    "model_variant": config.trainer.model_variant,
                    "checkpoints_dir": str(config.trainer.checkpoints_dir),
                    "dataset_manifest": str(config.dataset.manifest_csv) if config.dataset.manifest_csv else None,
                    "dataset_json": str(config.dataset.dataset_json) if config.dataset.dataset_json else None,
                    "missing_checkpoints": config_missing,
                }
            )
        except Exception as exc:
            payloads.append({"path": str(path), "error": str(exc)})
    return payloads


def _config_paths(paths: ProjectPaths) -> list[Path]:
    selected: dict[str, Path] = {}
    roots = (paths.root / "configs", paths.configs)
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.yaml")):
            relative_key = path.relative_to(root).as_posix().casefold()
            selected.setdefault(relative_key, path)
    return list(selected.values())
