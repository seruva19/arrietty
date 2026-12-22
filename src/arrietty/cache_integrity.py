"""Standard-library cache contracts and scoped integrity reports.

A valid manifest report checks its structure and declared identity, not payload
bytes. A file fingerprint measures one file at a point in time. Metadata passed
by a caller remains a declaration and does not prove which model was loaded.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from arrietty.artifact_contracts import CompatibilityReport, ValidationReport


MANIFEST_FORMAT = "arrietty.precompute"
MANIFEST_VERSION = 1
IDENTITY_VERSION = 1
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GENERATION = re.compile(r"[0-9a-f]{32}")
_SCALARS = frozenset({"none", "bool", "int", "float", "str", "bytes"})


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def normalize_json(value: Any, depth: int = 0) -> Any:
    """Copy JSON values without ambiguous keys, non-finite numbers or cycles."""
    if depth > 100:
        raise ValueError("JSON nesting is too deep")
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return value
    if isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise TypeError("JSON object keys must be strings")
        return {key: normalize_json(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json(item, depth + 1) for item in value]
    raise TypeError(f"not JSON-compatible: {type(value).__name__}")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        normalize_json(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def validate_identity(value: Any) -> ValidationReport:
    try:
        value = normalize_json(value)
        canonical_bytes(value)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        return ValidationReport("invalid", (f"identity is not canonical JSON: {exc}",))
    names = {"version", "namespace", "caller", "input_sha256", "model", "policy", "metadata"}
    if not isinstance(value, dict) or set(value) != names:
        return ValidationReport("invalid", ("identity fields are missing or unexpected",))
    if type(value["version"]) is not int or value["version"] != IDENTITY_VERSION:
        return ValidationReport("invalid", ("unsupported identity version",))
    if not isinstance(value["namespace"], str) or not value["namespace"]:
        return ValidationReport("invalid", ("identity namespace is missing",))
    if any(not isinstance(value[name], dict) for name in ("caller", "model", "policy")):
        return ValidationReport("invalid", ("caller, model and policy must be objects",))
    if value["metadata"] is not None and not isinstance(value["metadata"], dict):
        return ValidationReport("invalid", ("identity metadata must be an object or null",))
    if value["input_sha256"] is not None and not is_sha256(value["input_sha256"]):
        return ValidationReport("invalid", ("input_sha256 must be lowercase SHA-256 hexadecimal",))
    return ValidationReport("valid")


def make_identity(
    *, namespace: str, caller: dict[str, Any], model: dict[str, Any], policy: dict[str, Any],
    metadata: dict[str, Any] | None = None, input_sha256: str | None = None,
) -> dict[str, Any]:
    if input_sha256 is not None:
        if not isinstance(input_sha256, str):
            raise TypeError("input_sha256 must be a string")
        input_sha256 = input_sha256.lower()
    document = normalize_json({
        "version": IDENTITY_VERSION, "namespace": namespace, "caller": caller,
        "input_sha256": input_sha256, "model": model, "policy": policy, "metadata": metadata,
    })
    report = validate_identity(document)
    if not report.valid:
        raise ValueError("invalid cache identity: " + "; ".join(report.issues))
    return document


def identity_digest(identity: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(identity)).hexdigest()


def compare_identities(stored: Any, current: Any) -> CompatibilityReport:
    """Report which declaration changed; equality is not proof of model bytes."""
    first = validate_identity(stored)
    second = validate_identity(current)
    if not first.valid or not second.valid:
        issues = tuple(
            f"{side}: {issue}" for side, report in (("stored", first), ("current", second)) for issue in report.issues
        )
        return CompatibilityReport("invalid", issues)
    differences = tuple(
        f"{name} differs" for name in ("namespace", "caller", "input_sha256", "model", "policy", "metadata")
        if canonical_bytes(stored[name]) != canonical_bytes(current[name])
    )
    return CompatibilityReport("incompatible", differences) if differences else CompatibilityReport("compatible")


def _schema_issue(value: Any, depth: int = 0) -> str | None:
    if depth > 100:
        return "schema nesting is too deep"
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        return "schema node must have a type"
    kind = value["type"]
    if kind in _SCALARS:
        return None if set(value) == {"type"} else "scalar schema has unexpected fields"
    if kind == "tensor":
        if set(value) != {"type", "shape", "dtype", "layout"}:
            return "tensor schema fields are missing or unexpected"
        if not isinstance(value["shape"], list) or any(type(dim) is not int or dim < 0 for dim in value["shape"]):
            return "tensor shape must contain nonnegative integer dimensions"
        if any(not isinstance(value[name], str) or not value[name] for name in ("dtype", "layout")):
            return "tensor dtype and layout must be nonempty strings"
        return None
    if kind == "dict":
        if set(value) != {"type", "items"} or not isinstance(value["items"], dict):
            return "dictionary schema requires an items object"
        for key, child in value["items"].items():
            if type(key) is not str:
                return "dictionary schema keys must be strings"
            issue = _schema_issue(child, depth + 1)
            if issue:
                return f"item {key!r}: {issue}"
        return None
    if kind in {"list", "tuple"}:
        if set(value) != {"type", "items"} or not isinstance(value["items"], list):
            return "sequence schema requires an items list"
        for child in value["items"]:
            issue = _schema_issue(child, depth + 1)
            if issue:
                return issue
        return None
    return "unknown schema type"


def validate_schema(value: Any) -> ValidationReport:
    try:
        canonical_bytes(value)
        issue = _schema_issue(value)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        return ValidationReport("invalid", (f"schema is not canonical JSON: {exc}",))
    return ValidationReport("invalid", (issue,)) if issue else ValidationReport("valid")


def validate_manifest(data: Any, expected_identity: dict[str, Any], generation: str) -> ValidationReport:
    """Validate only the manifest and its identity binding, not payload bytes."""
    names = {"format", "version", "identity", "identity_sha256", "generation", "payload", "schema"}
    if not isinstance(data, dict) or set(data) != names:
        return ValidationReport("invalid", ("manifest fields are missing or unexpected",))
    if data["format"] != MANIFEST_FORMAT:
        return ValidationReport("invalid", ("unrecognized manifest format",))
    if type(data["version"]) is not int or data["version"] != MANIFEST_VERSION:
        return ValidationReport("invalid", ("unsupported or invalid manifest version",))
    if not isinstance(generation, str) or not _GENERATION.fullmatch(generation) or data["generation"] != generation:
        return ValidationReport("invalid", ("manifest generation differs from its filename",))
    payload = data["payload"]
    if not isinstance(payload, dict) or set(payload) != {"file", "sha256", "bytes"}:
        return ValidationReport("invalid", ("payload declaration is malformed",))
    if payload["file"] != f"{generation}.pt":
        return ValidationReport("invalid", ("payload filename does not match generation",))
    if not is_sha256(payload["sha256"]) or type(payload["bytes"]) is not int or payload["bytes"] < 0:
        return ValidationReport("invalid", ("payload digest or size is invalid",))
    schema_report = validate_schema(data["schema"])
    if not schema_report.valid:
        return schema_report
    if data["schema"]["type"] != "dict":
        return ValidationReport("invalid", ("payload schema must describe a dictionary",))
    identity_report = validate_identity(data["identity"])
    if not identity_report.valid:
        return identity_report
    if not is_sha256(data["identity_sha256"]) or identity_digest(data["identity"]) != data["identity_sha256"]:
        return ValidationReport("invalid", ("manifest identity digest differs",))
    comparison = compare_identities(data["identity"], expected_identity)
    if comparison.status != "compatible":
        return ValidationReport("invalid", comparison.issues)
    return ValidationReport("valid")


def make_manifest(
    identity: dict[str, Any], generation: str, payload_sha256: str, payload_bytes: int, schema: dict[str, Any],
) -> dict[str, Any]:
    manifest = {
        "format": MANIFEST_FORMAT, "version": MANIFEST_VERSION,
        "identity": normalize_json(identity), "identity_sha256": identity_digest(identity),
        "generation": generation,
        "payload": {"file": f"{generation}.pt", "sha256": payload_sha256, "bytes": payload_bytes},
        "schema": normalize_json(schema),
    }
    report = validate_manifest(manifest, identity, generation)
    if not report.valid:
        raise ValueError("invalid manifest: " + "; ".join(report.issues))
    return manifest


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def parse_manifest(raw: bytes) -> Any:
    if not isinstance(raw, bytes) or len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("manifest is not bytes or exceeds size limit")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def file_fingerprint(path: str | Path) -> dict[str, Any]:
    """Hash one explicit file, detecting ordinary changes during the snapshot.

    Call once when appropriate rather than traversing or hashing a model tree on
    each batch. The result does not establish that these bytes were loaded.
    """
    resolved = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    size = 0
    with resolved.open("rb") as handle:
        before = os.fstat(handle.fileno())
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(handle.fileno())
    current = resolved.stat()

    def stamp(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    if stamp(before) != stamp(after) or stamp(after) != stamp(current) or size != before.st_size:
        raise OSError("file changed while hashing")
    return {"kind": "file_sha256_snapshot", "path": str(resolved), "sha256": digest.hexdigest(), "bytes": size}


@dataclass(frozen=True, slots=True)
class CacheReport:
    """Scoped decision report; verified requires integrity, schema and provenance."""
    decision: Literal["bypassed", "built", "reused"]
    integrity: ValidationReport
    schema: ValidationReport
    provenance: ValidationReport
    candidate: str | None = None
    published: str | None = None

    @property
    def status(self) -> Literal["valid", "unknown", "invalid"]:
        reports = (self.integrity, self.schema, self.provenance)
        if any(report.status == "invalid" for report in reports):
            return "invalid"
        if any(report.status == "unknown" for report in reports):
            return "unknown"
        return "valid"

    @property
    def verified(self) -> bool:
        return self.status == "valid"

    @property
    def payload_verified(self) -> bool:
        """The reused bytes and recorded schema match, not necessarily an expected shape."""
        return self.decision == "reused" and self.integrity.valid and self.schema.status != "invalid"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision, "status": self.status, "verified": self.verified,
            "payload_verified": self.payload_verified, "integrity": self.integrity.to_dict(),
            "schema": self.schema.to_dict(), "provenance": self.provenance.to_dict(),
            "candidate": self.candidate, "published": self.published,
        }
