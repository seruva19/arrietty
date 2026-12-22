"""Small, scoped evidence helpers for opt-in preprocessing caches.

A file snapshot is not proof of loaded state. A prepared argument is not proof
that an arbitrary callback used it. NumPy objects, paths as decoded inputs,
non-CPU tensors, opaque objects and unsupported tensor layouts are rejected.
Torch is imported only when a tensor tree is inspected or copied.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from arrietty.artifact_contracts import ValidationReport
from arrietty.cache_integrity import canonical_bytes, file_fingerprint, normalize_json


_UNKNOWN_LABELS = frozenset({"", "unknown", "unspecified", "unresolved", "partial", "none", "null", "declared-only"})
_UNKNOWN_VALUES = frozenset({"", "unknown", "unspecified", "unresolved", "partial"})
_REVISION_NAMES = frozenset({"source_revision", "model_revision"})


def _label(name: str, value: str | None) -> dict[str, Any]:
    if value is not None and type(value) is not str:
        raise TypeError(f"{name} must be a string or None")
    known = value is not None and value.strip().lower() not in _UNKNOWN_LABELS
    return {"status": "declared" if known else "unknown", "value": value}


def _names(value: Any, name: str) -> list[str]:
    if type(value) not in (list, tuple):
        raise TypeError(f"{name} must be a list or tuple")
    if any(type(item) is not str or not item.strip() for item in value):
        raise TypeError(f"{name} must contain nonempty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} contains duplicates")
    return sorted(value)


@dataclass(frozen=True, slots=True)
class RevisionEvidence:
    """Canonical immutable snapshot; as_dict returns a fresh JSON-safe copy."""
    _canonical: bytes

    def __post_init__(self) -> None:
        if type(self._canonical) is not bytes:
            raise TypeError("revision evidence must contain immutable bytes")
        document = json.loads(self._canonical.decode("utf-8"))
        if canonical_bytes(document) != self._canonical:
            raise ValueError("revision evidence is not canonical JSON")

    @property
    def canonical(self) -> bytes:
        return self._canonical

    def as_dict(self) -> dict[str, Any]:
        return json.loads(self._canonical.decode("utf-8"))

    def revision_report(self) -> ValidationReport:
        document = self.as_dict()
        issues: list[str] = []
        incomplete = False
        required_roles = document["required_roles"]
        required_revisions = document["required_revisions"]
        if not required_roles:
            incomplete = True
            issues.append("no required source/revision file roles were selected")
        if not required_revisions:
            incomplete = True
            issues.append("no required revision labels were selected")
        for role, item in document["roles"].items():
            if item["status"] != "complete":
                incomplete = True
                kind = "required" if role in required_roles else "selected"
                issues.append(f"{kind} source/revision role {role!r} is {item['status']}")
                for failure in item["failures"]:
                    issues.append(f"role {role!r} file {failure['path']} unavailable: {failure['error']}")
        for name, label in document["revisions"].items():
            if label["status"] == "declared":
                issues.append(f"{name} label is declared-only; it does not attest loaded bytes")
            elif name in required_revisions:
                incomplete = True
                issues.append(f"{name} is unknown")
            else:
                issues.append(f"{name} is unknown and was not selected as required")
        return ValidationReport("unknown" if incomplete else "valid", tuple(issues))

    def transform_report(self) -> ValidationReport:
        document = self.as_dict()["transform"]
        issues: list[str] = []
        revision = document["revision"]
        if revision["status"] != "declared":
            issues.append("transform revision is unknown")
        parameters = document["parameters"]
        if parameters is None:
            issues.append("transform parameters and crop evidence are missing")
        else:
            issues.extend(_unknown_values(parameters, "transform"))
            crop = parameters.get("crop")
            if not isinstance(crop, dict):
                issues.append("crop evidence is missing or partial")
            else:
                mode = crop.get("mode")
                if mode in ("none", "not_applicable"):
                    pass
                elif mode in ("fixed", "random"):
                    for field in ("start", "length"):
                        if field not in crop:
                            issues.append(f"crop is partial: {field} is missing")
                            continue
                        value = crop[field]
                        if type(value) not in (int, float) or (
                            type(value) is float and not math.isfinite(value)
                        ):
                            issues.append(f"crop {field} must be a finite number")
                        elif field == "start" and value < 0:
                            issues.append("crop start must be nonnegative")
                        elif field == "length" and value <= 0:
                            issues.append("crop length must be positive")
                    if mode == "random":
                        seed = crop.get("seed")
                        if type(seed) not in (int, str) or (type(seed) is str and not seed.strip()):
                            issues.append("random crop is partial: a reproducible seed is missing")
                else:
                    issues.append("crop mode is unknown or partial; use none, fixed, or random")
        if issues:
            return ValidationReport("unknown", tuple(issues))
        return ValidationReport("valid", (
            "transform revision and parameters are declarations; the producer owns their completeness",
        ))


def _unknown_values(value: Any, path: str) -> list[str]:
    if value is None:
        return [f"{path} is unknown"]
    if type(value) is str and value.strip().lower() in _UNKNOWN_VALUES:
        return [f"{path} is unknown or partial"]
    if isinstance(value, dict):
        return [issue for key, item in value.items() for issue in _unknown_values(item, f"{path}.{key}")]
    if isinstance(value, list):
        return [issue for index, item in enumerate(value) for issue in _unknown_values(item, f"{path}[{index}]")]
    return []


def capture_revision_evidence(
    roles_to_files: dict[str, Any], *, required_roles: tuple[str, ...],
    source_revision: str | None, model_revision: str | None,
    transform_revision: str | None, transform_parameters: dict[str, Any] | None,
    required_revisions: tuple[str, ...] = ("source_revision", "model_revision"),
) -> RevisionEvidence:
    """Snapshot explicitly selected files once; do not traverse a model tree.

    A role may name one path or a list/tuple of paths. Missing and partially
    available roles are recorded, not silently omitted. Use required_revisions
    to exclude a genuinely irrelevant model label for a token-only product.
    For reusable transforms, include crop={'mode':'none'} or
    crop={'mode':'not_applicable'}, or fixed/random with finite JSON-number
    start >= 0 and length > 0 (not booleans or strings); random also needs a
    seed. Negative padded coordinates require a separate future representation.
    Non-finite selected values are recorded as JSON-safe invalid markers.
    Other output-affecting transform and sampling settings remain producer-owned.
    """
    if type(roles_to_files) is not dict:
        raise TypeError("roles_to_files must be a dictionary")
    if any(type(role) is not str or not role.strip() for role in roles_to_files):
        raise TypeError("file roles must be nonempty strings")
    required = _names(required_roles, "required_roles")
    revisions_required = _names(required_revisions, "required_revisions")
    if any(name not in _REVISION_NAMES for name in revisions_required):
        raise ValueError("unknown required revision name")
    if transform_parameters is not None and type(transform_parameters) is not dict:
        raise TypeError("transform_parameters must be a dictionary or None")
    parameters = transform_parameters
    if parameters is not None:
        crop = parameters.get("crop")
        if isinstance(crop, dict):
            mode = crop.get("mode")
            if type(mode) is str and mode in ("fixed", "random"):
                # Non-finite floats are not JSON numbers. Preserve a marker so
                # these selected declarations bypass rather than fail capture.
                replacements: dict[str, Any] = {}
                for field in ("start", "length"):
                    value = crop.get(field)
                    if type(value) is float and not math.isfinite(value):
                        replacements[field] = {"nonfinite_number": repr(value)}
                if replacements:
                    # Do not mutate caller-owned transform parameters or crop.
                    parameters = {**parameters, "crop": {**crop, **replacements}}
    parameters = normalize_json(parameters)

    roles: dict[str, Any] = {}
    for role in sorted(set(roles_to_files) | set(required)):
        selected = roles_to_files.get(role, ())
        if isinstance(selected, (str, Path)):
            paths = [selected]
        elif type(selected) in (list, tuple):
            paths = list(selected)
        else:
            raise TypeError(f"role {role!r} must select a path or a list/tuple of paths")
        snapshots = []
        failures = []
        for raw in paths:
            if not isinstance(raw, (str, Path)):
                raise TypeError(f"role {role!r} contains a non-path value")
            path = Path(raw)
            try:
                snapshots.append(file_fingerprint(path))
            except (OSError, ValueError, UnicodeError) as exc:
                failures.append({"path": str(path.absolute()), "error": type(exc).__name__})
        status = "complete" if paths and not failures else "partial" if snapshots else "missing"
        roles[role] = {"status": status, "selected": len(paths), "files": snapshots, "failures": failures}

    document = {
        "version": 1,
        "required_roles": required,
        "required_revisions": revisions_required,
        "roles": roles,
        "revisions": {
            "source_revision": _label("source_revision", source_revision),
            "model_revision": _label("model_revision", model_revision),
        },
        "transform": {
            "revision": _label("transform_revision", transform_revision),
            "parameters": parameters,
        },
    }
    return RevisionEvidence(canonical_bytes(document))


def evidence_changes(previous: RevisionEvidence, current: RevisionEvidence) -> tuple[str, ...]:
    """Describe differences from a previous lookup, not loaded-object changes."""
    first, second = previous.as_dict(), current.as_dict()
    issues: list[str] = []
    if first["required_roles"] != second["required_roles"]:
        issues.append("required source/revision roles changed since the previous lookup; earlier generations retained")
    if first["required_revisions"] != second["required_revisions"]:
        issues.append("required revision labels changed since the previous lookup; earlier generations retained")
    for role in sorted(set(first["roles"]) | set(second["roles"])):
        if canonical_bytes(first["roles"].get(role)) != canonical_bytes(second["roles"].get(role)):
            issues.append(f"source/revision file role {role!r} changed since the previous lookup; earlier generations retained")
    for name in sorted(_REVISION_NAMES):
        if first["revisions"][name] != second["revisions"][name]:
            issues.append(f"{name} changed since the previous lookup; earlier generations retained")
    if first["transform"]["revision"] != second["transform"]["revision"]:
        issues.append("transform revision changed since the previous lookup; earlier generations retained")
    if canonical_bytes(first["transform"]["parameters"]) != canonical_bytes(second["transform"]["parameters"]):
        issues.append("transform/crop parameters changed since the previous lookup; earlier generations retained")
    return tuple(issues)


class PreparedEvidenceChanged(RuntimeError):
    def __init__(self, dimension: str, message: str) -> None:
        super().__init__(message)
        self.dimension = dimension


def _unsupported(value: Any) -> None:
    if isinstance(value, os.PathLike):
        raise TypeError("a path is not decoded or prepared input")
    name = type(value).__module__ + "." + type(value).__qualname__
    if type(value).__module__.split(".", 1)[0] == "numpy":
        raise TypeError("NumPy inputs are unsupported; explicitly convert them before capture")
    raise TypeError(f"unsupported opaque input type: {name}")


def _check_key(value: Any) -> None:
    if value is None or type(value) in (bool, int, float, complex, str, bytes):
        return
    if type(value) is tuple:
        for item in value:
            _check_key(item)
        return
    raise TypeError("input dictionary keys must be supported immutable scalars or tuples")


def _check_tensor(value: Any, torch: Any) -> Any:
    if type(value) is not torch.Tensor:
        raise TypeError("tensor subclasses are unsupported")
    if getattr(value, "is_nested", False):
        raise TypeError("nested tensors are unsupported")
    if value.layout != torch.strided:
        raise TypeError(f"unsupported tensor layout: {value.layout}")
    if value.device.type != "cpu":
        raise TypeError(f"unsupported tensor device: {value.device.type}; CPU input is required")
    if value.is_quantized:
        raise TypeError("quantized tensors are unsupported")
    if value.is_conj() or getattr(value, "is_neg", lambda: False)():
        raise TypeError("conjugate or negative tensor views are unsupported")
    if getattr(value, "is_inference", lambda: False)():
        raise TypeError("inference tensors are unsupported; prepare a regular CPU tensor")
    if any(name is not None for name in value.names):
        raise TypeError("named tensors are unsupported")
    dtype_names = (
        "bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64",
        "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
    )
    allowed = {getattr(torch, name) for name in dtype_names if hasattr(torch, name)}
    if value.dtype not in allowed:
        raise TypeError(f"unsupported tensor dtype: {value.dtype}")
    storage = value.untyped_storage()
    if not storage.resizable():
        raise TypeError("externally backed or non-resizable tensor storage is unsupported")
    if value.is_floating_point() or value.is_complex():
        if not bool(torch.isfinite(value.detach()).all().item()):
            raise ValueError("non-finite tensor input")
    return storage


@dataclass(frozen=True, slots=True)
class _TreeState:
    sha256: str
    identities: tuple[tuple[Any, ...], ...]


def _tree_state(tree: Any) -> _TreeState:
    import torch

    digest = hashlib.sha256(b"arrietty.input-tree.v1\0")
    seen: dict[int, int] = {}
    active: set[int] = set()
    storage_groups: dict[int, int] = {}
    identities: list[tuple[Any, ...]] = []

    def emit(tag: bytes, data: bytes) -> None:
        digest.update(tag)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    def enter(value: Any, tag: bytes, token: tuple[Any, ...]) -> bool:
        marker = id(value)
        identities.append(token)
        if marker in active:
            raise ValueError("cyclic input tree")
        if marker in seen:
            emit(b"r", seen[marker].to_bytes(8, "big"))
            return False
        seen[marker] = len(seen)
        emit(tag, seen[marker].to_bytes(8, "big"))
        active.add(marker)
        return True

    def walk(value: Any, depth: int) -> None:
        if depth > 100:
            raise ValueError("input tree nesting is too deep")
        kind = type(value)
        if value is None:
            emit(b"n", b"")
        elif kind is bool:
            emit(b"b", b"1" if value else b"0")
        elif kind is int:
            magnitude = abs(value)
            raw = magnitude.to_bytes((magnitude.bit_length() + 7) // 8, "big")
            emit(b"i", (b"-" if value < 0 else b"+") + raw)
        elif kind is float:
            if not math.isfinite(value):
                raise ValueError("non-finite scalar input")
            emit(b"f", struct.pack(">d", value))
        elif kind is complex:
            if not math.isfinite(value.real) or not math.isfinite(value.imag):
                raise ValueError("non-finite scalar input")
            emit(b"c", struct.pack(">dd", value.real, value.imag))
        elif kind is str:
            emit(b"s", value.encode("utf-8"))
        elif kind is bytes:
            emit(b"y", value)
        elif isinstance(value, torch.Tensor):
            storage = _check_tensor(value, torch)
            token = ("tensor", id(value), value._version, int(storage._cdata))
            if not enter(value, b"x", token):
                return
            try:
                storage_key = int(storage._cdata)
                if storage_key not in storage_groups:
                    storage_groups[storage_key] = len(storage_groups)
                metadata = {
                    "dtype": str(value.dtype), "shape": list(value.shape), "layout": str(value.layout),
                    "stride": list(value.stride()), "storage_offset": int(value.storage_offset()),
                    "requires_grad": bool(value.requires_grad), "storage_group": storage_groups[storage_key],
                    "byteorder": sys.byteorder,
                }
                emit(b"m", canonical_bytes(metadata))
                contiguous = value.detach().contiguous()
                size = contiguous.numel() * contiguous.element_size()
                digest.update(b"v")
                digest.update(size.to_bytes(8, "big"))
                pointer = contiguous.data_ptr()
                for offset in range(0, size, 1024 * 1024):
                    digest.update(ctypes.string_at(pointer + offset, min(1024 * 1024, size - offset)))
            finally:
                active.remove(id(value))
        elif kind in (dict, list, tuple):
            tag = {dict: b"d", list: b"l", tuple: b"t"}[kind]
            if not enter(value, tag, (kind.__name__, id(value))):
                return
            try:
                emit(b"#", len(value).to_bytes(8, "big"))
                if kind is dict:
                    for key, item in value.items():
                        _check_key(key)
                        walk(key, depth + 1)
                        walk(item, depth + 1)
                else:
                    for item in value:
                        walk(item, depth + 1)
            finally:
                active.remove(id(value))
        else:
            _unsupported(value)

    walk(tree, 0)
    return _TreeState(digest.hexdigest(), tuple(identities))


def input_tree_sha256(tree: Any) -> str:
    """Hash typed logical values, ordering, tensor layout and contiguous bytes.

    Tensor aliases are represented by traversal-local group numbers, never by
    persisted addresses. This does not bind bytes outside the logical tensor
    views. Strings are text values, not an implicit file-decoding operation.
    """
    return _tree_state(tree).sha256


def _clone_tree(tree: Any) -> Any:
    import torch

    memo: dict[int, Any] = {}
    storages: dict[int, Any] = {}

    def clone(value: Any) -> Any:
        kind = type(value)
        if value is None or kind in (bool, int, float, complex, str, bytes):
            return value
        marker = id(value)
        if marker in memo:
            return memo[marker]
        if isinstance(value, torch.Tensor):
            storage = _check_tensor(value, torch)
            if value.requires_grad:
                raise TypeError("prepared snapshots do not support requires_grad tensors")
            storage_key = int(storage._cdata)
            if storage_key not in storages:
                storages[storage_key] = storage.clone()
            with torch.no_grad():
                result = torch.empty(0, dtype=value.dtype, device=value.device)
                result.set_(storages[storage_key], value.storage_offset(), tuple(value.shape), tuple(value.stride()))
            memo[marker] = result
            return result
        if kind is dict:
            result_dict: dict[Any, Any] = {}
            memo[marker] = result_dict
            for key, item in value.items():
                _check_key(key)
                result_dict[clone(key)] = clone(item)
            return result_dict
        if kind is list:
            result_list: list[Any] = []
            memo[marker] = result_list
            result_list.extend(clone(item) for item in value)
            return result_list
        if kind is tuple:
            result_tuple = tuple(clone(item) for item in value)
            memo[marker] = result_tuple
            return result_tuple
        _unsupported(value)

    return clone(tree)


@dataclass(slots=True)
class PreparedSnapshot:
    value: Any
    sha256: str
    _original: Any
    _original_state: _TreeState
    _captured_state: _TreeState

    def assert_unchanged(self) -> None:
        try:
            original = _tree_state(self._original)
            captured = _tree_state(self.value)
        except Exception as exc:
            raise PreparedEvidenceChanged(
                "input", "prepared input mutated or became unsupported; no generation published",
            ) from exc
        if original != self._original_state:
            raise PreparedEvidenceChanged("input", "original prepared input changed during lookup/build; no generation published")
        if captured != self._captured_state:
            raise PreparedEvidenceChanged("input", "captured prepared input mutated during lookup/build; no generation published")


def capture_prepared(tree: Any) -> PreparedSnapshot:
    """Copy supported CPU data while preserving container and tensor view semantics."""
    before = _tree_state(tree)
    copied = _clone_tree(tree)
    captured = _tree_state(copied)
    after = _tree_state(tree)
    if before != after or before.sha256 != captured.sha256:
        raise PreparedEvidenceChanged("input", "prepared input changed during capture; no generation published")
    return PreparedSnapshot(copied, captured.sha256, tree, after, captured)


@dataclass(frozen=True, slots=True)
class PreparedCacheReport:
    """Separate scoped claims; this generic helper can never verify loaded state."""
    decision: Literal["bypassed", "built", "reused"]
    payload_integrity: ValidationReport
    expected_schema: ValidationReport
    input_binding: ValidationReport
    revision_binding: ValidationReport
    transform_binding: ValidationReport
    candidate: str | None = None
    published: str | None = None
    reasons: tuple[str, ...] = ()

    @property
    def loaded_model_provenance(self) -> ValidationReport:
        return ValidationReport("unknown", (
            "file snapshots and caller declarations do not prove what an in-memory model loaded",
        ))

    @property
    def status(self) -> Literal["unknown", "invalid"]:
        reports = (self.payload_integrity, self.expected_schema, self.input_binding,
                   self.revision_binding, self.transform_binding)
        return "invalid" if any(report.status == "invalid" for report in reports) else "unknown"

    @property
    def verified(self) -> bool:
        return False

    @property
    def usable_unverified(self) -> bool:
        return self.decision == "reused" and all(report.valid for report in (
            self.payload_integrity, self.expected_schema, self.input_binding,
            self.revision_binding, self.transform_binding,
        ))

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision, "status": self.status, "verified": self.verified,
            "usable_unverified": self.usable_unverified,
            "payload_integrity": self.payload_integrity.to_dict(),
            "expected_schema": self.expected_schema.to_dict(),
            "input_binding": self.input_binding.to_dict(),
            "revision_binding": self.revision_binding.to_dict(),
            "transform_binding": self.transform_binding.to_dict(),
            "loaded_model_provenance": self.loaded_model_provenance.to_dict(),
            "candidate": self.candidate, "published": self.published, "reasons": list(self.reasons),
        }
