"""Interactive AI-DAW project schema (`arrietty.daw.v1`), strict slug isolation, and atomic storage."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from types import MappingProxyType
from typing import Any, Literal, Mapping
import uuid

from arrietty.config_base import ConfigError
from arrietty.upstream_prepare import validate_project_contained_path

DAW_SCHEMA_VERSION = "arrietty.daw.v1"

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        "CLOCK$",
        *(f"COM{i}" for i in range(0, 10)),
        *(f"LPT{i}" for i in range(0, 10)),
        *(f"COM{sup}" for sup in ("\u00b9", "\u00b2", "\u00b3")),
        *(f"LPT{sup}" for sup in ("\u00b9", "\u00b2", "\u00b3")),
    }
)
_WRITABLE_SUBDIRS = frozenset({"takes", "bounces", "exports", "staging"})
_WRITABLE_EXTENSIONS = frozenset({".wav", ".flac", ".mid", ".dawproject", ".rpp"})
_IMPORTABLE_EXTENSIONS = frozenset({".wav", ".flac", ".mid", ".midi"})
_ALLOWED_TIME_SIG_DEN = frozenset({1, 2, 4, 8, 16})
_AUTOMATION_BOUNDS: dict[str, tuple[float, float]] = {
    "volume": (-60.0, 12.0),
    "pan": (-1.0, 1.0),
    "send_reverb": (-60.0, 12.0),
    "send_delay": (-60.0, 12.0),
}
_DOC_ALLOWED_KEYS = frozenset(
    {
        "slug",
        "title",
        "schema_version",
        "revision",
        "updated_at",
        "bpm",
        "time_sig_num",
        "time_sig_den",
        "sample_rate_hz",
        "master_gain_db",
        "markers",
        "tracks",
        "reverb_decay_sec",
        "delay_subdivision",
        "delay_feedback",
    }
)

_SLUG_LOCKS_GUARD = threading.Lock()
_SLUG_LOCKS: dict[tuple[str, str], threading.RLock] = {}


class DawRevisionConflictError(ConfigError):
    """Raised when optimistic concurrency check fails on `save_daw_project`."""

    def __init__(self, slug: str, expected_revision: int, current_revision: int) -> None:
        self.slug = slug
        self.expected_revision = expected_revision
        self.current_revision = current_revision
        super().__init__(
            f"Revision conflict for DAW project {slug!r}: expected {expected_revision}, current is {current_revision}"
        )


def get_project_lock(project_root: Path, slug: str) -> threading.RLock:
    """Return a per-(project_root, slug) reentrant mutex protecting manifest and take mutations."""
    validated_slug = validate_daw_slug(slug)
    key = (str(Path(project_root).resolve()), validated_slug)
    with _SLUG_LOCKS_GUARD:
        lock = _SLUG_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SLUG_LOCKS[key] = lock
        return lock


def _is_windows_reserved_component(component: str) -> bool:
    stem = component.split(".", 1)[0].rstrip(" .").upper()
    return stem in _WINDOWS_RESERVED_NAMES


def validate_daw_slug(slug: str) -> str:
    """Validate a project slug or canonical DAW identifier."""
    if not isinstance(slug, str) or not _ID_RE.fullmatch(slug):
        raise ConfigError(f"Invalid DAW identifier {slug!r}: must match ^[a-z0-9][a-z0-9_-]{{0,63}}$")
    if _is_windows_reserved_component(slug):
        raise ConfigError(f"Reserved Windows device name not permitted as DAW identifier: {slug!r}")
    return slug


def _validate_id(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ConfigError(f"Invalid {label} {value!r}: must match ^[a-z0-9][a-z0-9_-]{{0,63}}$")
    if _is_windows_reserved_component(value):
        raise ConfigError(f"Reserved Windows device name not permitted as {label}: {value!r}")
    return value


def _validate_label(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{label} must be a string")
    if not (1 <= len(value) <= 128):
        raise ConfigError(f"{label} length must be 1..128 characters, got {len(value)}")
    if any(ord(ch) < 32 for ch in value):
        raise ConfigError(f"{label} must not contain control characters")
    return value


def _validate_color(value: Any, *, label: str = "color") -> str:
    if not isinstance(value, str) or not _COLOR_RE.fullmatch(value):
        raise ConfigError(f"Invalid {label} {value!r}: expected #RRGGBB")
    return value


def _validate_finite_float(
    value: Any,
    *,
    label: str,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ConfigError(f"{label} must be a finite number, got {type(value).__name__}")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(num):
        raise ConfigError(f"{label} must be finite, got {value!r}")
    if strictly_positive and num <= 0.0:
        raise ConfigError(f"{label} must be > 0, got {num}")
    if min_val is not None and num < min_val:
        raise ConfigError(f"{label} must be >= {min_val}, got {num}")
    if max_val is not None and num > max_val:
        raise ConfigError(f"{label} must be <= {max_val}, got {num}")
    return num


def _validate_int(
    value: Any,
    *,
    label: str,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer, got {value!r}")
    if min_val is not None and value < min_val:
        raise ConfigError(f"{label} must be >= {min_val}, got {value}")
    if max_val is not None and value > max_val:
        raise ConfigError(f"{label} must be <= {max_val}, got {value}")
    return value


def _freeze_json_value(value: Any, *, label: str = "metadata") -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        if isinstance(value, str) and "\x00" in value:
            raise ConfigError(f"{label} must not contain NUL bytes")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"{label} contains non-finite float: {value!r}")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ConfigError(f"{label} keys must be strings, got {type(k).__name__}")
            frozen[k] = _freeze_json_value(v, label=f"{label}.{k}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item, label=label) for item in value)
    raise ConfigError(f"{label} contains non-JSON-compatible type {type(value).__name__}")


def _unfreeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _unfreeze_json_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze_json_value(item) for item in value]
    return value


def _validate_path_component(part: str, *, label: str) -> None:
    if not part or part in (".", ".."):
        raise ConfigError(f"Unsafe path component {part!r} in {label}")
    if "\x00" in part:
        raise ConfigError(f"NUL byte rejected in {label}")
    if ":" in part:
        raise ConfigError(f"Drive or NTFS ADS ':' rejected in {label}: {part!r}")
    if part.endswith(" ") or part.endswith("."):
        raise ConfigError(f"Trailing dot or space rejected in {label}: {part!r}")
    if _is_windows_reserved_component(part):
        raise ConfigError(f"Reserved Windows device name rejected in {label}: {part!r}")


def _assert_contained_no_symlink_escape(
    candidate: Path,
    boundary: Path,
    *,
    label: str,
    root: Path | None = None,
) -> Path:
    anchor = (root if root is not None else boundary).resolve()
    # Walk every existing ancestor from candidate up to anchor so symlinks/junctions at
    # projects/, projects/<slug>, or projects/<slug>/<subdir> cannot redefine the boundary.
    current = candidate
    checked_parts: list[Path] = []
    while True:
        checked_parts.append(current)
        if current == anchor or current.parent == current:
            break
        current = current.parent
    for part in reversed(checked_parts):
        if part.exists() or part.is_symlink():
            resolved_part = part.resolve()
            if not resolved_part.is_relative_to(anchor):
                raise ConfigError(f"{label} escapes project boundary via symlink/junction: {candidate}")
    boundary_resolved = boundary.resolve()
    if not boundary_resolved.is_relative_to(anchor):
        raise ConfigError(f"{label} boundary escapes project root: {boundary}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(boundary_resolved) or not resolved.is_relative_to(anchor):
        raise ConfigError(f"{label} escapes project boundary: {candidate}")
    return resolved


def resolve_project_read_path(
    project_root: Path,
    slug: str,
    rel_path: str,
    *,
    allowed_subdirs: tuple[str, ...] | frozenset[str] | None = None,
) -> Path:
    """Resolve a project-relative media path strictly inside `<project_root>/projects/<slug>/`."""
    validated_slug = validate_daw_slug(slug)
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ConfigError("Project media path must be a non-empty string")
    if "\x00" in rel_path:
        raise ConfigError("NUL byte rejected in project media path")
    if rel_path.startswith("/") or rel_path.startswith("\\"):
        raise ConfigError(f"Absolute or UNC path rejected: {rel_path!r}")
    if ":" in rel_path:
        raise ConfigError(f"Drive letter or NTFS ADS rejected: {rel_path!r}")

    normalized = rel_path.replace("\\", "/")
    parts = [p for p in normalized.split("/")]
    if any(p == "" for p in parts):
        raise ConfigError(f"Empty path segment rejected: {rel_path!r}")
    for part in parts:
        _validate_path_component(part, label="project read path")

    # Permit either `takes/foo.wav` or `projects/<slug>/takes/foo.wav`
    if len(parts) >= 3 and parts[0] == "projects" and parts[1] == validated_slug:
        parts = parts[2:]
    elif parts[0] == "projects":
        raise ConfigError(f"Cross-project path rejected: {rel_path!r}")

    root_resolved = Path(project_root).resolve()
    slug_dir = root_resolved / "projects" / validated_slug
    if allowed_subdirs is not None:
        if len(parts) < 2 or parts[0] not in allowed_subdirs:
            raise ConfigError(
                f"Project read path {rel_path!r} must reside in one of {sorted(allowed_subdirs)}"
            )
        subdir_dir = slug_dir / parts[0]
        candidate = slug_dir.joinpath(*parts)
        resolved = _assert_contained_no_symlink_escape(
            candidate, subdir_dir, label="Project read path", root=root_resolved
        )
        if "staging" not in allowed_subdirs:
            staging_resolved = (slug_dir / "staging").resolve()
            if resolved.is_relative_to(staging_resolved):
                raise ConfigError(f"Project read path resolves into staging directory: {rel_path!r}")
        return resolved

    candidate = slug_dir.joinpath(*parts)
    return _assert_contained_no_symlink_escape(
        candidate, slug_dir, label="Project read path", root=root_resolved
    )


def resolve_project_write_path(
    project_root: Path,
    slug: str,
    subdir: str,
    filename: str,
    *,
    overwrite: bool = False,
) -> Path:
    """Resolve a writable path strictly inside `<project_root>/projects/<slug>/{takes,bounces,exports,staging}/`."""
    validated_slug = validate_daw_slug(slug)
    if subdir not in _WRITABLE_SUBDIRS:
        raise ConfigError(f"Unsupported DAW project write subdir {subdir!r}; allowed: {sorted(_WRITABLE_SUBDIRS)}")
    if not isinstance(filename, str) or not filename.strip():
        raise ConfigError("Filename must be a non-empty string")
    if "\x00" in filename:
        raise ConfigError("NUL byte rejected in filename")
    if "/" in filename or "\\" in filename:
        raise ConfigError(f"Path separator rejected in filename: {filename!r}")
    _validate_path_component(filename, label="project write filename")

    ext = os.path.splitext(filename)[1].lower()
    if ext not in _WRITABLE_EXTENSIONS:
        raise ConfigError(
            f"Unsupported DAW write extension {ext!r}; allowed: {sorted(_WRITABLE_EXTENSIONS)}"
        )

    root_resolved = Path(project_root).resolve()
    slug_dir = root_resolved / "projects" / validated_slug
    target_dir = slug_dir / subdir
    candidate = target_dir / filename
    resolved = _assert_contained_no_symlink_escape(
        candidate, target_dir, label="Project write path", root=root_resolved
    )
    if not overwrite and resolved.exists():
        raise ConfigError(f"Target file already exists and overwrite=False: {resolved.name}")
    return resolved


def _validate_param_id(param_id: Any) -> tuple[float, float]:
    if not isinstance(param_id, str) or not param_id:
        raise ConfigError(f"Invalid automation param_id: {param_id!r}")
    if param_id in _AUTOMATION_BOUNDS:
        return _AUTOMATION_BOUNDS[param_id]
    if param_id.startswith("rfm_steering:"):
        slot_id = param_id.split(":", 1)[1]
        _validate_id(slot_id, label="rfm_steering slot_id")
        return (-2.0, 2.0)
    raise ConfigError(
        f"Unsupported automation param_id {param_id!r}; expected volume, pan, send_reverb, send_delay, or rfm_steering:<slot_id>"
    )


def _normalize_rel_optional(path_val: str | None, *, label: str) -> str | None:
    if path_val is None:
        return None
    if not isinstance(path_val, str) or not path_val.strip():
        raise ConfigError(f"{label} must be a non-empty string or None")
    if "\x00" in path_val or path_val.startswith("/") or path_val.startswith("\\") or ":" in path_val:
        raise ConfigError(f"Unsafe {label}: {path_val!r}")
    parts = path_val.replace("\\", "/").split("/")
    for part in parts:
        _validate_path_component(part, label=label)
    return "/".join(parts)


@dataclass(frozen=True, slots=True)
class DawTake:
    id: str
    label: str
    kind: Literal["audio", "midi"] = "audio"
    audio_path: str | None = None
    midi_path: str | None = None
    notes: tuple[Mapping[str, Any], ...] = ()
    created_at: str = ""
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _validate_id(self.id, label="take.id")
        _validate_label(self.label, label="take.label")
        if self.kind not in ("audio", "midi"):
            raise ConfigError(f"Invalid take.kind: {self.kind!r}")
        audio_p = _normalize_rel_optional(self.audio_path, label="take.audio_path")
        midi_p = _normalize_rel_optional(self.midi_path, label="take.midi_path")
        object.__setattr__(self, "audio_path", audio_p)
        object.__setattr__(self, "midi_path", midi_p)
        if not isinstance(self.created_at, str) or "\x00" in self.created_at:
            raise ConfigError("take.created_at must be a valid string")

        frozen_notes: list[Mapping[str, Any]] = []
        for idx, note in enumerate(self.notes):
            if isinstance(note, Mapping):
                frozen_notes.append(_freeze_json_value(note, label=f"take.notes[{idx}]"))
            else:
                raise ConfigError(f"take.notes[{idx}] must be a mapping")
        object.__setattr__(self, "notes", tuple(frozen_notes))

        if not isinstance(self.metadata, Mapping):
            raise ConfigError("take.metadata must be a mapping")
        object.__setattr__(self, "metadata", _freeze_json_value(self.metadata, label="take.metadata"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "audio_path": self.audio_path,
            "midi_path": self.midi_path,
            "notes": [_unfreeze_json_value(n) for n in self.notes],
            "created_at": self.created_at,
            "metadata": _unfreeze_json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DawTake":
        if not isinstance(data, Mapping):
            raise ConfigError("DawTake must be an object")
        return cls(
            id=data.get("id", ""),
            label=data.get("label", ""),
            kind=data.get("kind", "audio"),
            audio_path=data.get("audio_path"),
            midi_path=data.get("midi_path"),
            notes=tuple(data.get("notes") or ()),
            created_at=str(data.get("created_at", "")),
            metadata=data.get("metadata") or {},
        )


@dataclass(frozen=True, slots=True)
class DawClip:
    id: str
    name: str
    kind: Literal["audio", "midi"]
    start_sec: float = 0.0
    offset_sec: float = 0.0
    duration_sec: float = 1.0
    fade_in_sec: float = 0.0
    fade_out_sec: float = 0.0
    gain_db: float = 0.0
    active_take_id: str = ""
    takes: tuple[DawTake, ...] = ()

    def __post_init__(self) -> None:
        _validate_id(self.id, label="clip.id")
        _validate_label(self.name, label="clip.name")
        if self.kind not in ("audio", "midi"):
            raise ConfigError(f"Invalid clip.kind: {self.kind!r}")
        object.__setattr__(self, "start_sec", _validate_finite_float(self.start_sec, label="clip.start_sec", min_val=0.0))
        object.__setattr__(self, "offset_sec", _validate_finite_float(self.offset_sec, label="clip.offset_sec", min_val=0.0))
        object.__setattr__(
            self, "duration_sec", _validate_finite_float(self.duration_sec, label="clip.duration_sec", strictly_positive=True)
        )
        object.__setattr__(self, "fade_in_sec", _validate_finite_float(self.fade_in_sec, label="clip.fade_in_sec", min_val=0.0))
        object.__setattr__(
            self, "fade_out_sec", _validate_finite_float(self.fade_out_sec, label="clip.fade_out_sec", min_val=0.0)
        )
        object.__setattr__(
            self, "gain_db", _validate_finite_float(self.gain_db, label="clip.gain_db", min_val=-60.0, max_val=24.0)
        )
        takes_tuple = tuple(self.takes)
        seen_take_ids: set[str] = set()
        for take in takes_tuple:
            if not isinstance(take, DawTake):
                raise ConfigError("clip.takes entries must be DawTake instances")
            if take.id in seen_take_ids:
                raise ConfigError(f"Duplicate take.id {take.id!r} in clip {self.id!r}")
            seen_take_ids.add(take.id)
            if take.kind != self.kind:
                raise ConfigError(
                    f"Take {take.id!r} kind {take.kind!r} does not match clip {self.id!r} kind {self.kind!r}"
                )
        object.__setattr__(self, "takes", takes_tuple)

        if takes_tuple:
            if self.active_take_id not in seen_take_ids:
                raise ConfigError(
                    f"clip.active_take_id {self.active_take_id!r} does not match any take in clip {self.id!r}"
                )
        else:
            if self.active_take_id != "":
                raise ConfigError(
                    f"clip.active_take_id must be '' when takes is empty, got {self.active_take_id!r}"
                )

    @property
    def active_take(self) -> DawTake | None:
        for take in self.takes:
            if take.id == self.active_take_id:
                return take
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "start_sec": self.start_sec,
            "offset_sec": self.offset_sec,
            "duration_sec": self.duration_sec,
            "fade_in_sec": self.fade_in_sec,
            "fade_out_sec": self.fade_out_sec,
            "gain_db": self.gain_db,
            "active_take_id": self.active_take_id,
            "takes": [t.to_dict() for t in self.takes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DawClip":
        if not isinstance(data, Mapping):
            raise ConfigError("DawClip must be an object")
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            kind=data.get("kind", "audio"),
            start_sec=data.get("start_sec", 0.0),
            offset_sec=data.get("offset_sec", 0.0),
            duration_sec=data.get("duration_sec", 1.0),
            fade_in_sec=data.get("fade_in_sec", 0.0),
            fade_out_sec=data.get("fade_out_sec", 0.0),
            gain_db=data.get("gain_db", 0.0),
            active_take_id=str(data.get("active_take_id", "")),
            takes=tuple(DawTake.from_dict(t) for t in (data.get("takes") or ())),
        )


@dataclass(frozen=True, slots=True)
class DawChannelStrip:
    eq_low_db: float = 0.0
    eq_mid_db: float = 0.0
    eq_high_db: float = 0.0
    comp_threshold_db: float = -18.0
    comp_ratio: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "eq_low_db", _validate_finite_float(self.eq_low_db, label="eq_low_db", min_val=-18.0, max_val=18.0)
        )
        object.__setattr__(
            self, "eq_mid_db", _validate_finite_float(self.eq_mid_db, label="eq_mid_db", min_val=-18.0, max_val=18.0)
        )
        object.__setattr__(
            self, "eq_high_db", _validate_finite_float(self.eq_high_db, label="eq_high_db", min_val=-18.0, max_val=18.0)
        )
        object.__setattr__(
            self,
            "comp_threshold_db",
            _validate_finite_float(self.comp_threshold_db, label="comp_threshold_db", min_val=-60.0, max_val=0.0),
        )
        object.__setattr__(
            self, "comp_ratio", _validate_finite_float(self.comp_ratio, label="comp_ratio", min_val=1.0, max_val=20.0)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "eq_low_db": self.eq_low_db,
            "eq_mid_db": self.eq_mid_db,
            "eq_high_db": self.eq_high_db,
            "comp_threshold_db": self.comp_threshold_db,
            "comp_ratio": self.comp_ratio,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "DawChannelStrip":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ConfigError("DawChannelStrip must be an object")
        return cls(
            eq_low_db=data.get("eq_low_db", 0.0),
            eq_mid_db=data.get("eq_mid_db", 0.0),
            eq_high_db=data.get("eq_high_db", 0.0),
            comp_threshold_db=data.get("comp_threshold_db", -18.0),
            comp_ratio=data.get("comp_ratio", 1.0),
        )


@dataclass(frozen=True, slots=True)
class DawTrackSends:
    reverb_db: float = -60.0
    delay_db: float = -60.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reverb_db", _validate_finite_float(self.reverb_db, label="sends.reverb_db", min_val=-60.0, max_val=12.0)
        )
        object.__setattr__(
            self, "delay_db", _validate_finite_float(self.delay_db, label="sends.delay_db", min_val=-60.0, max_val=12.0)
        )

    def to_dict(self) -> dict[str, Any]:
        return {"reverb_db": self.reverb_db, "delay_db": self.delay_db}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "DawTrackSends":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ConfigError("DawTrackSends must be an object")
        return cls(
            reverb_db=data.get("reverb_db", -60.0),
            delay_db=data.get("delay_db", -60.0),
        )


@dataclass(frozen=True, slots=True)
class DawAutomationLane:
    id: str
    param_id: str
    points: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        _validate_id(self.id, label="lane.id")
        lo, hi = _validate_param_id(self.param_id)
        normalized: list[tuple[float, float]] = []
        prev_t = -1.0
        for idx, pt in enumerate(self.points):
            if not isinstance(pt, (tuple, list)) or len(pt) != 2:
                raise ConfigError(f"Automation point [{idx}] must be a (time_sec, value) pair")
            t_sec = _validate_finite_float(pt[0], label=f"lane.points[{idx}].time_sec", min_val=0.0)
            val = _validate_finite_float(pt[1], label=f"lane.points[{idx}].value", min_val=lo, max_val=hi)
            if t_sec < prev_t:
                raise ConfigError(
                    f"Automation timestamps must be non-decreasing in lane {self.id!r}: {t_sec} < {prev_t}"
                )
            prev_t = t_sec
            normalized.append((t_sec, val))
        object.__setattr__(self, "points", tuple(normalized))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "param_id": self.param_id,
            "points": [[t, v] for t, v in self.points],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DawAutomationLane":
        if not isinstance(data, Mapping):
            raise ConfigError("DawAutomationLane must be an object")
        raw_pts = data.get("points") or ()
        return cls(
            id=data.get("id", ""),
            param_id=data.get("param_id", ""),
            points=tuple((p[0], p[1]) for p in raw_pts),
        )


@dataclass(frozen=True, slots=True)
class DawTrack:
    id: str
    name: str
    kind: Literal["audio", "midi", "send_return"]
    color: str = "#38bdf8"
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False
    invert_phase: bool = False
    armed: bool = False
    send_bus: Literal["reverb", "delay"] | None = None
    channel_strip: DawChannelStrip = field(default_factory=DawChannelStrip)
    sends: DawTrackSends = field(default_factory=DawTrackSends)
    clips: tuple[DawClip, ...] = ()
    automation_lanes: tuple[DawAutomationLane, ...] = ()

    def __post_init__(self) -> None:
        _validate_id(self.id, label="track.id")
        _validate_label(self.name, label="track.name")
        if self.kind not in ("audio", "midi", "send_return"):
            raise ConfigError(f"Invalid track.kind: {self.kind!r}")
        _validate_color(self.color, label="track.color")
        object.__setattr__(
            self, "gain_db", _validate_finite_float(self.gain_db, label="track.gain_db", min_val=-60.0, max_val=12.0)
        )
        object.__setattr__(
            self, "pan", _validate_finite_float(self.pan, label="track.pan", min_val=-1.0, max_val=1.0)
        )
        object.__setattr__(self, "mute", bool(self.mute))
        object.__setattr__(self, "solo", bool(self.solo))
        object.__setattr__(self, "invert_phase", bool(self.invert_phase))
        object.__setattr__(self, "armed", bool(self.armed))

        if self.kind == "send_return":
            if self.send_bus not in ("reverb", "delay"):
                raise ConfigError(f"send_return track {self.id!r} requires send_bus in ('reverb', 'delay')")
            if len(self.clips) > 0:
                raise ConfigError(f"send_return track {self.id!r} must have no clips")
        else:
            if self.send_bus is not None:
                raise ConfigError(f"Non-return track {self.id!r} must have send_bus=None, got {self.send_bus!r}")

        if not isinstance(self.channel_strip, DawChannelStrip):
            raise ConfigError("track.channel_strip must be a DawChannelStrip")
        if not isinstance(self.sends, DawTrackSends):
            raise ConfigError("track.sends must be a DawTrackSends")

        clips_tuple = tuple(self.clips)
        seen_clip_ids: set[str] = set()
        for clip in clips_tuple:
            if not isinstance(clip, DawClip):
                raise ConfigError("track.clips entries must be DawClip")
            if clip.id in seen_clip_ids:
                raise ConfigError(f"Duplicate clip.id {clip.id!r} in track {self.id!r}")
            seen_clip_ids.add(clip.id)
            if clip.kind != self.kind:
                raise ConfigError(
                    f"Clip {clip.id!r} kind {clip.kind!r} does not match track {self.id!r} kind {self.kind!r}"
                )
        object.__setattr__(self, "clips", clips_tuple)

        lanes_tuple = tuple(self.automation_lanes)
        seen_lane_ids: set[str] = set()
        seen_param_ids: set[str] = set()
        for lane in lanes_tuple:
            if not isinstance(lane, DawAutomationLane):
                raise ConfigError("track.automation_lanes entries must be DawAutomationLane")
            if lane.id in seen_lane_ids:
                raise ConfigError(f"Duplicate lane.id {lane.id!r} in track {self.id!r}")
            seen_lane_ids.add(lane.id)
            if lane.param_id in seen_param_ids:
                raise ConfigError(f"Duplicate automation lane for param_id {lane.param_id!r} in track {self.id!r}")
            seen_param_ids.add(lane.param_id)
        object.__setattr__(self, "automation_lanes", lanes_tuple)

    def get_automation_lane(self, param_id: str) -> DawAutomationLane | None:
        for lane in self.automation_lanes:
            if lane.param_id == param_id:
                return lane
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "color": self.color,
            "gain_db": self.gain_db,
            "pan": self.pan,
            "mute": self.mute,
            "solo": self.solo,
            "invert_phase": self.invert_phase,
            "armed": self.armed,
            "send_bus": self.send_bus,
            "channel_strip": self.channel_strip.to_dict(),
            "sends": self.sends.to_dict(),
            "clips": [c.to_dict() for c in self.clips],
            "automation_lanes": [l.to_dict() for l in self.automation_lanes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DawTrack":
        if not isinstance(data, Mapping):
            raise ConfigError("DawTrack must be an object")
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            kind=data.get("kind", "audio"),
            color=data.get("color", "#38bdf8"),
            gain_db=data.get("gain_db", 0.0),
            pan=data.get("pan", 0.0),
            mute=bool(data.get("mute", False)),
            solo=bool(data.get("solo", False)),
            invert_phase=bool(data.get("invert_phase", False)),
            armed=bool(data.get("armed", False)),
            send_bus=data.get("send_bus"),
            channel_strip=DawChannelStrip.from_dict(data.get("channel_strip")),
            sends=DawTrackSends.from_dict(data.get("sends")),
            clips=tuple(DawClip.from_dict(c) for c in (data.get("clips") or ())),
            automation_lanes=tuple(DawAutomationLane.from_dict(l) for l in (data.get("automation_lanes") or ())),
        )


@dataclass(frozen=True, slots=True)
class DawMarkerSpec:
    id: str
    name: str
    time_sec: float
    color: str = "#38bdf8"
    prompt: str | None = None
    lora: str | None = None

    def __post_init__(self) -> None:
        _validate_id(self.id, label="marker.id")
        _validate_label(self.name, label="marker.name")
        object.__setattr__(
            self, "time_sec", _validate_finite_float(self.time_sec, label="marker.time_sec", min_val=0.0)
        )
        _validate_color(self.color, label="marker.color")
        if self.prompt is not None and (not isinstance(self.prompt, str) or "\x00" in self.prompt):
            raise ConfigError("marker.prompt must be a string or None")
        if self.lora is not None and (not isinstance(self.lora, str) or "\x00" in self.lora):
            raise ConfigError("marker.lora must be a string or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "time_sec": self.time_sec,
            "color": self.color,
            "prompt": self.prompt,
            "lora": self.lora,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DawMarkerSpec":
        if not isinstance(data, Mapping):
            raise ConfigError("DawMarkerSpec must be an object")
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            time_sec=data.get("time_sec", 0.0),
            color=data.get("color", "#38bdf8"),
            prompt=data.get("prompt"),
            lora=data.get("lora"),
        )


@dataclass(frozen=True, slots=True)
class DawProjectDocument:
    slug: str
    title: str
    schema_version: Literal["arrietty.daw.v1"] = DAW_SCHEMA_VERSION
    revision: int = 0
    updated_at: str = ""
    bpm: float = 120.0
    time_sig_num: int = 4
    time_sig_den: int = 4
    sample_rate_hz: int = 48000
    master_gain_db: float = 0.0
    markers: tuple[DawMarkerSpec, ...] = ()
    tracks: tuple[DawTrack, ...] = ()
    reverb_decay_sec: float = 1.6
    delay_subdivision: float = 0.5
    delay_feedback: float = 0.35

    def __post_init__(self) -> None:
        validate_daw_slug(self.slug)
        _validate_label(self.title, label="project.title")
        if self.schema_version != DAW_SCHEMA_VERSION:
            raise ConfigError(
                f"Unsupported DAW schema_version {self.schema_version!r}; expected {DAW_SCHEMA_VERSION!r}"
            )
        object.__setattr__(self, "revision", _validate_int(self.revision, label="project.revision", min_val=0))
        if not isinstance(self.updated_at, str) or "\x00" in self.updated_at:
            raise ConfigError("project.updated_at must be a string")
        object.__setattr__(
            self, "bpm", _validate_finite_float(self.bpm, label="project.bpm", min_val=20.0, max_val=300.0)
        )
        object.__setattr__(
            self, "time_sig_num", _validate_int(self.time_sig_num, label="project.time_sig_num", min_val=1, max_val=16)
        )
        sig_den = _validate_int(self.time_sig_den, label="project.time_sig_den")
        if sig_den not in _ALLOWED_TIME_SIG_DEN:
            raise ConfigError(f"project.time_sig_den must be in {sorted(_ALLOWED_TIME_SIG_DEN)}, got {sig_den}")
        object.__setattr__(self, "time_sig_den", sig_den)
        object.__setattr__(
            self,
            "sample_rate_hz",
            _validate_int(self.sample_rate_hz, label="project.sample_rate_hz", min_val=8000, max_val=192000),
        )
        object.__setattr__(
            self,
            "master_gain_db",
            _validate_finite_float(self.master_gain_db, label="project.master_gain_db", min_val=-60.0, max_val=12.0),
        )
        object.__setattr__(
            self,
            "reverb_decay_sec",
            _validate_finite_float(self.reverb_decay_sec, label="project.reverb_decay_sec", min_val=0.1, max_val=8.0),
        )
        object.__setattr__(
            self,
            "delay_subdivision",
            _validate_finite_float(self.delay_subdivision, label="project.delay_subdivision", min_val=0.125, max_val=2.0),
        )
        object.__setattr__(
            self,
            "delay_feedback",
            _validate_finite_float(self.delay_feedback, label="project.delay_feedback", min_val=0.0, max_val=0.85),
        )

        markers_list = list(self.markers)
        seen_marker_ids: set[str] = set()
        for m in markers_list:
            if not isinstance(m, DawMarkerSpec):
                raise ConfigError("project.markers entries must be DawMarkerSpec")
            if m.id in seen_marker_ids:
                raise ConfigError(f"Duplicate marker.id {m.id!r}")
            seen_marker_ids.add(m.id)
        markers_list.sort(key=lambda item: (item.time_sec, item.id))
        object.__setattr__(self, "markers", tuple(markers_list))

        tracks_tuple = tuple(self.tracks)
        seen_track_ids: set[str] = set()
        seen_return_buses: set[str] = set()
        for trk in tracks_tuple:
            if not isinstance(trk, DawTrack):
                raise ConfigError("project.tracks entries must be DawTrack")
            if trk.id in seen_track_ids:
                raise ConfigError(f"Duplicate track.id {trk.id!r}")
            seen_track_ids.add(trk.id)
            if trk.kind == "send_return" and trk.send_bus is not None:
                if trk.send_bus in seen_return_buses:
                    raise ConfigError(f"At most one send_return track allowed per bus ({trk.send_bus!r})")
                seen_return_buses.add(trk.send_bus)
        object.__setattr__(self, "tracks", tracks_tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "title": self.title,
            "schema_version": self.schema_version,
            "revision": self.revision,
            "updated_at": self.updated_at,
            "bpm": self.bpm,
            "time_sig_num": self.time_sig_num,
            "time_sig_den": self.time_sig_den,
            "sample_rate_hz": self.sample_rate_hz,
            "master_gain_db": self.master_gain_db,
            "markers": [m.to_dict() for m in self.markers],
            "tracks": [t.to_dict() for t in self.tracks],
            "reverb_decay_sec": self.reverb_decay_sec,
            "delay_subdivision": self.delay_subdivision,
            "delay_feedback": self.delay_feedback,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DawProjectDocument":
        if not isinstance(data, Mapping):
            raise ConfigError("DawProjectDocument must be a JSON object")
        unknown = set(data.keys()) - _DOC_ALLOWED_KEYS
        if unknown:
            raise ConfigError(f"Unknown top-level keys in DawProjectDocument: {sorted(unknown)}")
        schema_ver = data.get("schema_version", DAW_SCHEMA_VERSION)
        if schema_ver != DAW_SCHEMA_VERSION:
            raise ConfigError(f"Unsupported DAW schema_version {schema_ver!r}; expected {DAW_SCHEMA_VERSION!r}")
        return cls(
            slug=data.get("slug", ""),
            title=data.get("title", ""),
            schema_version=schema_ver,
            revision=data.get("revision", 0),
            updated_at=str(data.get("updated_at", "")),
            bpm=data.get("bpm", 120.0),
            time_sig_num=data.get("time_sig_num", 4),
            time_sig_den=data.get("time_sig_den", 4),
            sample_rate_hz=data.get("sample_rate_hz", 48000),
            master_gain_db=data.get("master_gain_db", 0.0),
            markers=tuple(DawMarkerSpec.from_dict(m) for m in (data.get("markers") or ())),
            tracks=tuple(DawTrack.from_dict(t) for t in (data.get("tracks") or ())),
            reverb_decay_sec=data.get("reverb_decay_sec", 1.6),
            delay_subdivision=data.get("delay_subdivision", 0.5),
            delay_feedback=data.get("delay_feedback", 0.35),
        )


def _project_manifest_path(project_root: Path, slug: str) -> Path:
    validated_slug = validate_daw_slug(slug)
    root_resolved = Path(project_root).resolve()
    slug_dir = root_resolved / "projects" / validated_slug
    manifest = slug_dir / "daw_project.json"
    return _assert_contained_no_symlink_escape(
        manifest, slug_dir, label="DAW project manifest", root=root_resolved
    )


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".dawproj-", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        last_err: OSError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def save_daw_project(
    project_root: Path,
    doc: DawProjectDocument,
    *,
    expected_revision: int | None = None,
    create_only: bool = False,
) -> DawProjectDocument:
    """Atomically save a DAW project manifest with per-slug lock and optimistic revision increment."""
    if not isinstance(doc, DawProjectDocument):
        raise ConfigError("doc must be a DawProjectDocument")
    lock = get_project_lock(project_root, doc.slug)
    with lock:
        manifest_path = _project_manifest_path(project_root, doc.slug)
        current_revision = 0
        exists = manifest_path.is_file()
        if exists:
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                current_revision = int(existing.get("revision", 0))
            except Exception as exc:
                raise ConfigError(f"Failed to read existing DAW project manifest {doc.slug!r}: {exc}") from exc

        if create_only and exists:
            raise DawRevisionConflictError(doc.slug, 0, current_revision)

        if expected_revision is not None and current_revision != int(expected_revision):
            raise DawRevisionConflictError(doc.slug, int(expected_revision), current_revision)

        for sub in _WRITABLE_SUBDIRS:
            (manifest_path.parent / sub).mkdir(parents=True, exist_ok=True)

        updated = replace(
            doc,
            revision=current_revision + 1,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        _atomic_write_json(manifest_path, updated.to_dict())
        return updated


def load_daw_project(project_root: Path, slug: str) -> DawProjectDocument:
    """Load and validate a DAW project manifest from `<project_root>/projects/<slug>/daw_project.json`."""
    validated_slug = validate_daw_slug(slug)
    manifest_path = _project_manifest_path(project_root, validated_slug)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"DAW project not found: {validated_slug!r}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Malformed DAW project JSON for {validated_slug!r}: {exc}") from exc
    doc = DawProjectDocument.from_dict(raw)
    if doc.slug != validated_slug:
        raise ConfigError(f"Manifest slug {doc.slug!r} does not match directory slug {validated_slug!r}")
    return doc


def list_daw_projects(project_root: Path) -> list[dict[str, Any]]:
    """List valid saved DAW projects under `<project_root>/projects/`."""
    projects_dir = Path(project_root).resolve() / "projects"
    if not projects_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for child in sorted(projects_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        manifest = child / "daw_project.json"
        if not manifest.is_file():
            continue
        try:
            doc = load_daw_project(project_root, child.name)
        except (ConfigError, FileNotFoundError):
            continue
        items.append(
            {
                "slug": doc.slug,
                "title": doc.title,
                "revision": doc.revision,
                "updated_at": doc.updated_at,
                "bpm": doc.bpm,
                "track_count": len(doc.tracks),
            }
        )
    return items


def import_media_into_project(project_root: Path, slug: str, source_path: str) -> Path:
    """Copy a validated workspace media file into `projects/<slug>/takes/<server_generated_id>.<ext>`."""
    validated_slug = validate_daw_slug(slug)
    src = validate_project_contained_path(source_path, project_root, label="import media source")
    if not src.is_file():
        raise ConfigError(f"Source media file not found: {source_path!r}")
    ext = src.suffix.lower()
    if ext not in _IMPORTABLE_EXTENSIONS:
        raise ConfigError(
            f"Unsupported import media extension {ext!r}; allowed: {sorted(_IMPORTABLE_EXTENSIONS)}"
        )
    out_ext = ".mid" if ext == ".midi" else ext
    server_filename = f"take_{uuid.uuid4().hex[:12]}{out_ext}"
    dest = resolve_project_write_path(project_root, validated_slug, "takes", server_filename, overwrite=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest
