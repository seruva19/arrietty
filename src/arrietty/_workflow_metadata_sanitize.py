from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

_SENSITIVE_SINGLE_SEGMENTS = frozenset({
    "secret", "secrets", "password", "passwords", "passwd", "pwd",
    "apikey", "authorization", "cookie", "cookies", "bearer",
    "credential", "credentials",
})
_SENSITIVE_COMPOUND_PAIRS = frozenset({
    ("api", "key"), ("private", "key"), ("access", "key"), ("secret", "key"),
    ("signing", "key"), ("auth", "token"), ("access", "token"), ("refresh", "token"),
    ("api", "token"), ("hf", "token"), ("session", "token"), ("bearer", "token"),
    ("oauth", "token"), ("client", "secret"), ("webhook", "secret"),
})
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_SEG_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_AUTH_URL_RE = re.compile(r"(?i)\b(https?|ftp|s3|gs|ssh)://[^\s/@]+@")
_SAFE_URI_RE = re.compile(r"(?i)^(?:https?|ftp|s3|gs|ssh|arrietty-quickstart)://")
_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_PATH_KEY_SUFFIXES = (
    "_path", "_paths", "_dir", "_dirs", "_file", "_files",
    "_csv", "_json", "_jsonl", "_checkpoint", "_model", "_root",
)


def _is_sensitive_key(key: str) -> bool:
    low = key.strip().lower()
    if low == "token":
        return True
    camel = _CAMEL_SPLIT_RE.sub(r"\1_\2", key)
    segs = [s for s in _SEG_SPLIT_RE.split(camel.lower()) if s]
    if any(s in _SENSITIVE_SINGLE_SEGMENTS for s in segs):
        return True
    return any((segs[i], segs[i + 1]) in _SENSITIVE_COMPOUND_PAIRS for i in range(len(segs) - 1))


def _is_path_key(key: str) -> bool:
    low = key.strip().lower()
    return low == "path" or low.endswith(_PATH_KEY_SUFFIXES)


def _scrub_auth_urls(text: str) -> str:
    return _AUTH_URL_RE.sub(r"\1://", text)


def _is_windows_style_path(value: str) -> bool:
    return bool(_WIN_DRIVE_PREFIX_RE.match(value)) or value.startswith("\\\\") or "\\" in value


def _is_home_path(value: str) -> bool:
    return value == "~" or value.startswith("~/") or value.startswith("~\\")


def _is_relative_escape(value: str) -> bool:
    parts = re.split(r"[\\/]+", value)
    depth = 0
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        else:
            depth += 1
    return False


def _looks_like_external_path(value: str) -> bool:
    if not value or _SAFE_URI_RE.match(value):
        return False
    if _WIN_DRIVE_PREFIX_RE.match(value) or value.startswith("\\\\"):
        return True
    if _is_home_path(value):
        return True
    if (
        value.startswith("/")
        and len(value) > 1
        and not value.startswith("//")
        and not value[1].isspace()
        and "\n" not in value
    ):
        return True
    return _is_relative_escape(value)


def _try_project_relative(value: str, project_root: Path | None) -> str | None:
    if project_root is None or not value or _SAFE_URI_RE.match(value):
        return None
    if _is_home_path(value):
        return None
    root_resolved = project_root.resolve()
    if _WIN_DRIVE_PREFIX_RE.match(value) or value.startswith("\\\\"):
        p_win = PureWindowsPath(value)
        root_win = PureWindowsPath(str(root_resolved))
        if p_win.is_absolute() and root_win.is_absolute():
            p_parts = tuple(part.lower() for part in p_win.parts)
            r_parts = tuple(part.lower() for part in root_win.parts)
            if len(p_parts) >= len(r_parts) and p_parts[: len(r_parts)] == r_parts:
                rel_parts = p_win.parts[len(r_parts) :]
                if not any(part == ".." for part in rel_parts):
                    return "/".join(rel_parts) if rel_parts else "."
        return None
    if value.startswith("/"):
        p_posix = PurePosixPath(value)
        root_posix = PurePosixPath(root_resolved.as_posix())
        if len(p_posix.parts) >= len(root_posix.parts) and p_posix.parts[: len(root_posix.parts)] == root_posix.parts:
            rel_parts = p_posix.parts[len(root_posix.parts) :]
            if not any(part == ".." for part in rel_parts):
                return "/".join(rel_parts) if rel_parts else "."
        return None
    if not _is_relative_escape(value):
        clean = "/".join(part for part in re.split(r"[\\/]+", value) if part and part != ".")
        return clean
    return None


def _cross_platform_basename(value: str) -> str:
    stripped = value.rstrip("/\\")
    if not stripped:
        return ""
    if _is_windows_style_path(stripped):
        return PureWindowsPath(stripped).name
    return PurePosixPath(stripped).name


def _sanitize_single_path_line(
    line: str,
    *,
    mode: str,
    project_root: Path | None,
    force_path_context: bool,
) -> tuple[str, bool]:
    cleaned = _scrub_auth_urls(line)
    trimmed = cleaned.strip()
    if not trimmed or _SAFE_URI_RE.match(trimmed):
        return cleaned, False
    is_ext = _looks_like_external_path(trimmed)
    if not is_ext and not force_path_context:
        return cleaned, False
    rel = _try_project_relative(trimmed, project_root)
    if rel is not None:
        return rel, False
    if is_ext and mode == "portable":
        return _cross_platform_basename(trimmed), True
    return cleaned, False


def _sanitize_value(
    value: Any,
    *,
    node_id: str,
    param_path: str,
    key_name: str,
    mode: str,
    project_root: Path | None,
    redacted_fields: set[str],
) -> Any:
    if isinstance(value, str):
        if "\n" in value:
            lines = value.splitlines()
            out_lines: list[str] = []
            redacted = False
            force = _is_path_key(key_name)
            for line in lines:
                new_line, did_redact = _sanitize_single_path_line(
                    line, mode=mode, project_root=project_root, force_path_context=force,
                )
                out_lines.append(new_line)
                redacted = redacted or did_redact
            if redacted:
                redacted_fields.add(f"{node_id}.{param_path}")
            return "\n".join(out_lines)
        new_val, did_redact = _sanitize_single_path_line(
            value, mode=mode, project_root=project_root, force_path_context=_is_path_key(key_name),
        )
        if did_redact:
            redacted_fields.add(f"{node_id}.{param_path}")
        return new_val
    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k)
            if _is_sensitive_key(k_str):
                out_dict[k_str] = ""
            else:
                out_dict[k_str] = _sanitize_value(
                    v,
                    node_id=node_id,
                    param_path=f"{param_path}.{k_str}" if param_path else k_str,
                    key_name=k_str,
                    mode=mode,
                    project_root=project_root,
                    redacted_fields=redacted_fields,
                )
        return out_dict
    if isinstance(value, list):
        return [
            _sanitize_value(
                item,
                node_id=node_id,
                param_path=param_path,
                key_name=key_name,
                mode=mode,
                project_root=project_root,
                redacted_fields=redacted_fields,
            )
            for item in value
        ]
    return value
