"""Pinned upstream preparation with strict SHA, containment, dual-auth, and GPL isolation."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Any

from arrietty.assets.vendor import VENDOR_SOURCES
from arrietty.backend_manifest import (
    BACKEND_MANIFESTS,
    UpstreamPin,
    is_copyleft_license,
    validate_commit_sha,
    validate_repo_url,
)
from arrietty.config_base import ConfigError
from arrietty.server_security import project_scoped_path

__all__ = [
    "UpstreamPrepareResult",
    "is_copyleft_license",
    "prepare_pinned_upstream",
    "resolve_upstream_pin",
    "validate_commit_sha",
    "validate_project_contained_path",
    "validate_repo_url",
]

_WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _is_reparse_or_symlink(path: Path) -> bool:
    """Return True if ``path`` is a symlink, Windows junction, or reparse point."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            if isjunction(path):
                return True
        except OSError:
            return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if getattr(st, "st_file_attributes", 0) & reparse_flag:
        return True
    return stat.S_ISLNK(st.st_mode)


@dataclass(frozen=True, slots=True)
class UpstreamPrepareResult:
    backend_id: str
    repo_url: str
    commit_sha: str
    spdx_license: str
    isolation_policy: str
    target_dir: Path
    dry_run: bool
    actions: tuple[str, ...]
    verified_head: str | None = None


def validate_project_contained_path(raw_path: str | Path, project_root: Path, *, label: str = "Path") -> Path:
    """Validate that ``raw_path`` stays canonically inside ``project_root`` with no traversal/UNC/device/symlink."""
    text = str(raw_path)
    if not text or not text.strip():
        raise ConfigError(f"{label} must be a non-empty path")
    if "\x00" in text:
        raise ConfigError(f"{label} contains NUL byte")
    # Reject Windows UNC paths (\\server\share, //server/share) and device prefixes (\\?\, \\.\)
    if text.startswith("\\\\") or text.startswith("//"):
        raise ConfigError(f"{label} must not be a UNC or Windows device path: {text!r}")

    normalized_slashes = text.replace("\\", "/")
    for segment in normalized_slashes.split("/"):
        if not segment or segment in (".", ".."):
            continue
        stem = segment.split(".", 1)[0].rstrip(" ").upper()
        if stem in _WINDOWS_RESERVED_DEVICE_NAMES:
            raise ConfigError(f"{label} contains reserved Windows device name: {segment!r}")

    root = project_root.resolve()
    candidate_raw = Path(text)
    combined = candidate_raw if candidate_raw.is_absolute() else (root / candidate_raw)

    # Check lexical/resolved containment first
    try:
        resolved = project_scoped_path(combined, root, label=label)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    # Verify zero symlinks / junctions / reparse points along every segment inside project_root
    rel = resolved.relative_to(root)
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.exists() or cur.is_symlink():
            if _is_reparse_or_symlink(cur):
                raise ConfigError(f"{label} traverses a symlink or Windows junction inside project root: {cur}")

    # Also check unnormalized combined ancestors inside root before resolve() collapsed symlinks
    if not candidate_raw.is_absolute():
        cur_raw = root
        for part in candidate_raw.parts:
            if part in ("", "."):
                continue
            if part == "..":
                cur_raw = cur_raw.parent
                continue
            cur_raw = cur_raw / part
            if (cur_raw.exists() or cur_raw.is_symlink()) and _is_reparse_or_symlink(cur_raw):
                raise ConfigError(f"{label} traverses a symlink or Windows junction: {cur_raw}")

    return resolved


def _infer_spdx_hint(manifest: Any) -> str:
    note = str(getattr(manifest.license, "note", "") or "")
    terms = str(getattr(manifest.readiness, "terms", "") or "") if manifest.readiness else ""
    combined = f"{terms} {note}"
    if is_copyleft_license(combined):
        return "GPL-3.0-only"
    for token in ("Apache-2.0", "MIT", "BSD-3-Clause", "BSD-2-Clause", "CC-BY-NC-4.0", "CC-BY-4.0"):
        if token.lower() in combined.lower():
            return token
    return "Conditional"


def _infer_weight_access(manifest: Any) -> str:
    if getattr(manifest.license, "gated", False):
        return "gated_hf_token"
    supply_mode = str((manifest.weights or {}).get("supply_mode") or "")
    if supply_mode in ("manual", "manual_local", "user_supplied"):
        return "manual_local"
    if supply_mode == "bundled":
        return "bundled"
    return "public_hf"


def resolve_upstream_pin(backend_id: str) -> UpstreamPin | None:
    """Resolve the verified ``UpstreamPin`` for ``backend_id`` from manifests or pinned VENDOR_SOURCES."""
    manifest = BACKEND_MANIFESTS.get(backend_id)
    if manifest is None:
        return None
    if manifest.upstream_pin is not None:
        return manifest.upstream_pin

    vendor = VENDOR_SOURCES.get(backend_id)
    if vendor is None or not vendor.revision:
        return None

    return UpstreamPin(
        repo_url=vendor.repository,
        commit_sha=vendor.revision,
        spdx_license=_infer_spdx_hint(manifest),
        isolation_policy="isolated_uv_subprocess",
        weight_access=_infer_weight_access(manifest),  # type: ignore[arg-type]
        allow_auto_fetch=True,
    )


def _run_git(args: list[str], *, cwd: Path | None = None) -> str:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args[:2])} failed (exit {proc.returncode}): {detail}")
    return proc.stdout.strip()


def prepare_pinned_upstream(
    backend_id: str,
    target_root: Path,
    *,
    project_root: Path,
    confirmed: bool = False,
    dry_run: bool = False,
    isolated_env_root: Path | None = None,
) -> UpstreamPrepareResult:
    """Prepare a strictly commit-pinned upstream checkout under ``project_root``.

    - ``dry_run=True`` returns planned actions with ZERO filesystem mutations.
    - ``dry_run=False`` requires explicit ``confirmed=True`` and ``pin.allow_auto_fetch``.
    - Copyleft licenses strictly require ``isolated_uv_subprocess`` isolation policy.
    """
    pin = resolve_upstream_pin(backend_id)
    if pin is None:
        raise ConfigError(f"Backend {backend_id!r} has no pinned upstream repository.")

    # Re-validate pin invariants defensively
    repo_url = validate_repo_url(pin.repo_url)
    commit_sha = validate_commit_sha(pin.commit_sha)
    if is_copyleft_license(pin.spdx_license) and pin.isolation_policy != "isolated_uv_subprocess":
        raise ConfigError(
            f"Backend {backend_id!r} uses copyleft license {pin.spdx_license!r} and must stay isolated."
        )

    target_dir = validate_project_contained_path(target_root, project_root, label="Upstream target directory")
    if isolated_env_root is not None:
        validate_project_contained_path(isolated_env_root, project_root, label="Isolated environment root")

    actions = (
        f"git clone --no-checkout --filter=blob:none {repo_url} {target_dir}",
        f"git -C {target_dir} fetch --depth 1 origin {commit_sha}",
        f"git -C {target_dir} checkout --detach {commit_sha}",
        f"verify git -C {target_dir} rev-parse HEAD == {commit_sha}",
    )

    if dry_run:
        return UpstreamPrepareResult(
            backend_id=backend_id,
            repo_url=repo_url,
            commit_sha=commit_sha,
            spdx_license=pin.spdx_license,
            isolation_policy=pin.isolation_policy,
            target_dir=target_dir,
            dry_run=True,
            actions=actions,
            verified_head=None,
        )

    if not confirmed:
        raise PermissionError(
            f"Preparing pinned upstream for {backend_id!r} requires explicit confirmation (confirmed=True)."
        )
    if not pin.allow_auto_fetch:
        raise PermissionError(
            f"Upstream pin for {backend_id!r} disables auto-fetch; manual preparation is required."
        )

    # Check if already checked out at exact commit with a clean working tree and matching origin
    if (target_dir / ".git").exists():
        origin_url = _run_git(["remote", "get-url", "origin"], cwd=target_dir)
        head = _run_git(["rev-parse", "HEAD"], cwd=target_dir)
        dirty = _run_git(["status", "--porcelain", "--untracked-files=all"], cwd=target_dir)
        if dirty:
            raise RuntimeError(
                f"Existing upstream checkout at {target_dir} has modified or untracked files; "
                "refusing to reuse dirty working tree."
            )
        if origin_url.rstrip("/") == repo_url.rstrip("/") and head == commit_sha:
            return UpstreamPrepareResult(
                backend_id=backend_id,
                repo_url=repo_url,
                commit_sha=commit_sha,
                spdx_license=pin.spdx_license,
                isolation_policy=pin.isolation_policy,
                target_dir=target_dir,
                dry_run=False,
                actions=("already checked out cleanly at pinned commit",),
                verified_head=head,
            )
        raise ConfigError(
            f"Target directory {target_dir} already contains a different git checkout "
            f"(origin={origin_url!r}, head={head!r}); refusing to overwrite."
        )

    if target_dir.exists():
        if not target_dir.is_dir() or any(target_dir.iterdir()):
            raise ConfigError(
                f"Target directory {target_dir} already exists and is non-empty; "
                "refusing to overwrite unverified directory contents."
            )

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".upstream-{backend_id}-", dir=str(target_dir.parent)))
    try:
        _run_git(["clone", "--no-checkout", "--filter=blob:none", repo_url, str(stage_dir)])
        _run_git(["fetch", "--depth", "1", "origin", commit_sha], cwd=stage_dir)
        _run_git(["checkout", "--detach", commit_sha], cwd=stage_dir)
        verified_head = _run_git(["rev-parse", "HEAD"], cwd=stage_dir)
        if verified_head != commit_sha:
            raise RuntimeError(
                f"Upstream HEAD mismatch for {backend_id!r}: expected {commit_sha}, got {verified_head}"
            )
        if target_dir.exists():
            # Only an empty directory can reach here due to the guard above.
            target_dir.rmdir()
        stage_dir.rename(target_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return UpstreamPrepareResult(
        backend_id=backend_id,
        repo_url=repo_url,
        commit_sha=commit_sha,
        spdx_license=pin.spdx_license,
        isolation_policy=pin.isolation_policy,
        target_dir=target_dir,
        dry_run=False,
        actions=actions,
        verified_head=verified_head,
    )
