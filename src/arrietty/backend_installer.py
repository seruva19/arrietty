from __future__ import annotations

from importlib import metadata
from pathlib import Path
from typing import Callable


EXPECTED_UV_VERSION = "0.12.13"
EXPECTED_UV_DISTRIBUTION = "uv"


class BackendInstallerError(RuntimeError):
    """Raised when a managed backend installer cannot be used safely."""


def _uv_locator() -> Callable[[], str]:
    try:
        from uv import find_uv_bin
    except (ImportError, AttributeError) as exc:
        raise BackendInstallerError(
            "The installed uv package does not expose its executable locator."
        ) from exc
    return find_uv_bin


def _owned_distribution_paths(
    distribution: metadata.Distribution,
) -> frozenset[Path]:
    files = distribution.files
    if files is None:
        raise BackendInstallerError(
            "The installed uv distribution has no file inventory."
        )
    return frozenset(
        Path(distribution.locate_file(file)).resolve(strict=False) for file in files
    )


def owned_uv_executable() -> Path:
    """Return the exact uv executable owned by the supported distribution."""

    try:
        distribution = metadata.distribution(EXPECTED_UV_DISTRIBUTION)
    except metadata.PackageNotFoundError as exc:
        raise BackendInstallerError(
            f"uv {EXPECTED_UV_VERSION} is required for this backend install policy."
        ) from exc

    distribution_name = distribution.metadata.get("Name", "")
    if distribution_name.casefold() != EXPECTED_UV_DISTRIBUTION:
        raise BackendInstallerError(
            f"Unexpected installer distribution identity: {distribution_name or 'missing'}."
        )
    if distribution.version != EXPECTED_UV_VERSION:
        raise BackendInstallerError(
            "Unsupported uv version: "
            f"expected {EXPECTED_UV_VERSION}, found {distribution.version}."
        )

    try:
        located_path = Path(_uv_locator()())
    except (FileNotFoundError, OSError) as exc:
        raise BackendInstallerError(
            "The installed uv distribution could not locate its executable."
        ) from exc

    if located_path.is_symlink():
        raise BackendInstallerError(
            "The installed uv executable must be a regular, non-symlink file."
        )
    located = located_path.resolve(strict=False)
    if located not in _owned_distribution_paths(distribution):
        raise BackendInstallerError(
            "The uv executable is not owned by the installed uv distribution."
        )
    if not located.is_file():
        raise BackendInstallerError(
            "The installed uv executable must be a regular, non-symlink file."
        )
    return located


def owned_uv_command(*arguments: str) -> tuple[str, ...]:
    """Build argv for the validated uv executable without invoking a shell."""

    return (str(owned_uv_executable()), *arguments)
