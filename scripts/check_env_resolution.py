#!/usr/bin/env python3
"""Validate Arrietty dependency pyramid (`environments/*-uv.toml` + `pyproject.toml` extras).

Supports:
  --all          Validate every `environments/*-uv.toml` profile and all `pyproject.toml` extras.
  --diff         Validate only changed environment profiles / pyproject.toml from `git diff` (falls back to --all if none).
  --dry-compile  Also run `uv pip compile --dry-run` (no wheel downloads) when `uv` is available on PATH.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]


REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_DIR = REPO_ROOT / "environments"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
_REQ_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def _load_toml(path: Path) -> dict:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected TOML table at root")
    return data


def _changed_env_profiles() -> list[Path]:
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    profiles: list[Path] = []
    for line in proc.stdout.splitlines():
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        candidate = (REPO_ROOT / rel).resolve()
        if candidate.parent == ENV_DIR.resolve() and candidate.name.endswith("-uv.toml") and candidate.is_file():
            profiles.append(candidate)
    return sorted(set(profiles))


def validate_pyproject_extras(pyproject_path: Path = PYPROJECT_PATH) -> list[str]:
    errors: list[str] = []
    data = _load_toml(pyproject_path)
    project = data.get("project") or {}
    opt = project.get("optional-dependencies") or {}
    if not isinstance(opt, dict) or not opt:
        return [f"{pyproject_path}: missing [project.optional-dependencies]"]
    for extra_name, deps in opt.items():
        if not isinstance(deps, list):
            errors.append(f"pyproject extra {extra_name!r}: expected list of requirement strings")
            continue
        for item in deps:
            if not isinstance(item, str) or not item.strip():
                errors.append(f"pyproject extra {extra_name!r}: empty or non-string requirement {item!r}")
                continue
            token = item.strip()
            if not _REQ_NAME_RE.match(token):
                errors.append(f"pyproject extra {extra_name!r}: malformed requirement {token!r}")
    return errors


_VALID_INDEX_STRATEGIES = {"first-index", "unsafe-first-match", "unsafe-best-match"}


def _extract_req_name(spec: str) -> str:
    match = _REQ_NAME_RE.match(spec.strip())
    return match.group(0).lower().replace("_", "-") if match else ""


def _parse_uv_profile(profile_path: Path, data: dict) -> tuple[list[str], list[str], list[str]]:
    """Parse real uv TOML profile schema and return (requirements, constraints_and_overrides, errors)."""
    errors: list[str] = []
    env_table = data.get("environment") if isinstance(data.get("environment"), dict) else data
    pkgs: list[str] = []
    constraints: list[str] = []

    strategy = data.get("index-strategy")
    if strategy is not None and strategy not in _VALID_INDEX_STRATEGIES:
        errors.append(f"{profile_path.name}: unsupported index-strategy {strategy!r}")

    indexes = data.get("index")
    if indexes is not None:
        if not isinstance(indexes, list) or not indexes:
            errors.append(f"{profile_path.name}: [[index]] must be a non-empty array of tables")
        else:
            for idx_entry in indexes:
                if not isinstance(idx_entry, dict) or not isinstance(idx_entry.get("url"), str) or not idx_entry["url"].strip():
                    errors.append(f"{profile_path.name}: [[index]] entry missing valid url")

    for key in ("packages", "dependencies", "pip_packages", "requirements"):
        val = env_table.get(key)
        if val is None and key in data:
            val = data.get(key)
        if isinstance(val, list):
            for entry in val:
                if not isinstance(entry, str) or not entry.strip() or not _REQ_NAME_RE.match(entry.strip()):
                    errors.append(f"{profile_path.name}: invalid requirement in {key}: {entry!r}")
                else:
                    pkgs.append(entry.strip())

    for key in ("constraint-dependencies", "override-dependencies"):
        val = data.get(key)
        if val is not None:
            if not isinstance(val, list):
                errors.append(f"{profile_path.name}: {key} must be a list of requirement strings")
            else:
                for entry in val:
                    if not isinstance(entry, str) or not entry.strip() or not _REQ_NAME_RE.match(entry.strip()):
                        errors.append(f"{profile_path.name}: malformed requirement in {key}: {entry!r}")
                    else:
                        constraints.append(entry.strip())

    extra_build = data.get("extra-build-dependencies")
    if extra_build is not None:
        if not isinstance(extra_build, dict):
            errors.append(f"{profile_path.name}: extra-build-dependencies must be a table")
        else:
            for pkg_name, build_deps in extra_build.items():
                if not isinstance(build_deps, list):
                    errors.append(f"{profile_path.name}: extra-build-dependencies[{pkg_name!r}] must be a list")
                    continue
                for entry in build_deps:
                    req_str = entry.get("requirement") if isinstance(entry, dict) else entry
                    if not isinstance(req_str, str) or not req_str.strip() or not _REQ_NAME_RE.match(req_str.strip()):
                        errors.append(f"{profile_path.name}: malformed extra-build-dependencies entry for {pkg_name!r}: {entry!r}")

    py_ver = env_table.get("python") or data.get("python") or env_table.get("python_version")
    if py_ver is not None and (not isinstance(py_ver, str) or not re.match(r"^3\.\d+(\.\d+)?$", py_ver.strip())):
        errors.append(f"{profile_path.name}: unexpected python version pin {py_ver!r}")

    return pkgs, constraints, errors


def _policy_profile_extras_map() -> dict[str, tuple[str, ...]]:
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from arrietty.backend_install_policy import (
        BACKEND_INSTALL_POLICIES,
        BLACKWELL_INSTALL_POLICIES,
        PROFILE_FILES,
    )

    mapping: dict[str, set[str]] = {}
    for table in (BACKEND_INSTALL_POLICIES, BLACKWELL_INSTALL_POLICIES):
        for policy in table.values():
            if not policy.profile or not policy.extra:
                continue
            entry = PROFILE_FILES.get(policy.profile)
            if entry is None:
                continue
            mapping.setdefault(entry[0], set()).add(policy.extra)
    return {name: tuple(sorted(extras)) for name, extras in mapping.items()}


_POLICY_PROFILE_EXTRAS: dict[str, tuple[str, ...]] | None = None


def _matched_pyproject_extra_groups(
    profile_path: Path,
    pyproject_extras: dict[str, list[str]],
) -> list[tuple[str, list[str]]]:
    global _POLICY_PROFILE_EXTRAS
    if _POLICY_PROFILE_EXTRAS is None:
        _POLICY_PROFILE_EXTRAS = _policy_profile_extras_map()
    matched_extras = _POLICY_PROFILE_EXTRAS.get(profile_path.name, ())
    groups: list[tuple[str, list[str]]] = []
    for extra in matched_extras:
        reqs = list(pyproject_extras.get(extra, ()))
        if reqs:
            groups.append((extra, reqs))
    if groups:
        return groups
    stem = profile_path.name.removesuffix("-uv.toml").lower()
    candidates = [stem, stem.replace("-", "_"), stem.split("-")[0], stem.split("-")[0].replace("_", "-")]
    for cand in candidates:
        if cand in pyproject_extras and pyproject_extras[cand]:
            return [(cand, list(pyproject_extras[cand]))]
    return []


def _matched_pyproject_extra(profile_path: Path, pyproject_extras: dict[str, list[str]]) -> list[str]:
    reqs: list[str] = []
    seen: set[str] = set()
    for _extra, extra_reqs in _matched_pyproject_extra_groups(profile_path, pyproject_extras):
        for req in extra_reqs:
            if req not in seen:
                seen.add(req)
                reqs.append(req)
    return reqs


def _build_profile_compile_units(
    profile_path: Path,
    pkgs: list[str],
    constraints: list[str],
    pyproject_extras: dict[str, list[str]],
) -> list[tuple[str, list[str]]]:
    """Build independent requirement compile units per backend extra.

    Shared profiles (e.g. ``torch-cu128-uv.toml``) host many mutually independent
    backend extras whose pins (such as ``transformers`` versions) intentionally differ
    across isolated venvs, so each backend extra must resolve independently rather
    than being merged into one conflicting input.
    """
    extra_groups = _matched_pyproject_extra_groups(profile_path, pyproject_extras)
    raw_units: list[tuple[str, list[str]]] = extra_groups if extra_groups else [("profile", [])]
    compile_units: list[tuple[str, list[str]]] = []
    for label, extra_reqs in raw_units:
        compile_reqs: list[str] = []
        seen_reqs: set[str] = set()
        for req in [*pkgs, *extra_reqs]:
            if req.startswith(("-", "git+", "http://", "https://")) or " @ " in req:
                continue
            if req not in seen_reqs:
                seen_reqs.add(req)
                compile_reqs.append(req)
        for c_req in constraints:
            pkg_name = _extract_req_name(c_req)
            if pkg_name and pkg_name not in seen_reqs:
                seen_reqs.add(pkg_name)
                compile_reqs.append(pkg_name)
        if compile_reqs:
            compile_units.append((label, compile_reqs))
    return compile_units


def validate_env_profile(
    profile_path: Path,
    *,
    dry_compile: bool = False,
    pyproject_extras: dict[str, list[str]] | None = None,
) -> list[str]:
    try:
        data = _load_toml(profile_path)
    except Exception as exc:
        return [f"{profile_path.name}: invalid TOML ({exc})"]

    pkgs, constraints, errors = _parse_uv_profile(profile_path, data)
    if pyproject_extras is None and PYPROJECT_PATH.is_file():
        pyproject_extras = (_load_toml(PYPROJECT_PATH).get("project") or {}).get("optional-dependencies") or {}
    compile_units = _build_profile_compile_units(profile_path, pkgs, constraints, pyproject_extras or {})

    if dry_compile and compile_units and not errors:
        uv_bin = shutil.which("uv")
        if uv_bin is None:
            errors.append(f"{profile_path.name}: --dry-compile requested but `uv` binary not found on PATH")
        else:
            for unit_label, compile_reqs in compile_units:
                with tempfile.NamedTemporaryFile("w", suffix=".in", encoding="utf-8", delete=False) as tf:
                    tf.write("\n".join(compile_reqs) + "\n")
                    req_in = Path(tf.name)
                try:
                    cmd = [
                        uv_bin, "pip", "compile",
                        "--config-file", str(profile_path),
                        "--no-header", "--quiet",
                        str(req_in),
                    ]
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=90,
                        check=False,
                    )
                    if proc.returncode != 0:
                        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
                        errors.append(f"{profile_path.name}[{unit_label}]: uv pip compile failed: {' | '.join(tail)}")
                except (OSError, subprocess.TimeoutExpired) as exc:
                    errors.append(f"{profile_path.name}[{unit_label}]: uv pip compile error ({exc})")
                finally:
                    req_in.unlink(missing_ok=True)
    return errors


def check_all(*, diff_only: bool = False, dry_compile: bool = False) -> tuple[int, list[str]]:
    errors = validate_pyproject_extras(PYPROJECT_PATH)
    pyproject_extras = (_load_toml(PYPROJECT_PATH).get("project") or {}).get("optional-dependencies") or {}
    profiles = _changed_env_profiles() if diff_only else []
    if not profiles:
        profiles = sorted(ENV_DIR.glob("*-uv.toml"))
    for profile in profiles:
        errors.extend(validate_env_profile(profile, dry_compile=dry_compile, pyproject_extras=pyproject_extras))
    return len(profiles), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Arrietty dependency pyramid and uv environment profiles.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Validate all environments/*-uv.toml profiles.")
    group.add_argument("--diff", action="store_true", help="Validate changed profiles (or all if none changed).")
    parser.add_argument("--dry-compile", action="store_true", help="Run dry `uv pip compile` on requirement specs.")
    args = parser.parse_args(argv)

    count, errors = check_all(diff_only=bool(args.diff), dry_compile=bool(args.dry_compile))
    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        print(f"Environment resolution check FAILED ({len(errors)} errors across {count} profiles).", file=sys.stderr)
        return 1
    print(f"Environment resolution check PASSED ({count} profiles + pyproject.toml extras verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
