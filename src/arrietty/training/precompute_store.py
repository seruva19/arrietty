from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import time
import uuid
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import torch

from arrietty.artifact_contracts import ValidationReport
from arrietty.cache_integrity import (
    CacheReport,
    MANIFEST_VERSION,
    MAX_MANIFEST_BYTES,
    canonical_bytes,
    file_fingerprint,
    identity_digest,
    make_identity,
    make_manifest,
    normalize_json,
    parse_manifest,
    validate_manifest,
    validate_schema,
)
from arrietty.config import RunConfig
from arrietty.training.cache_evidence import (
    PreparedCacheReport,
    PreparedEvidenceChanged,
    RevisionEvidence,
    capture_prepared,
    evidence_changes,
)


BuildFn = Callable[[], dict[str, Any]]


def precompute_requested(config: RunConfig) -> bool:
    return config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings


def source_signature(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(resolved), "sha256": digest.hexdigest(), "bytes": resolved.stat().st_size}


_MODEL_FIELDS = ("backend", "model_variant", "base_model", "checkpoints_dir", "resume_from", "vendor_repo")
_POLICY_FIELDS = (
    "device", "precision", "batch_size", "precompute_vae_latents",
    "precompute_conditioning_embeddings", "quantization_mode", "quantize_frozen_only",
    "cfg_ratio", "offload_encoder", "phase_offload_mode",
)
_MANIFEST_NAME = re.compile(r"([0-9]{20})-([0-9a-f]{32})[.]manifest[.]json")


def _config_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _config_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, SimpleNamespace):
        return {key: _config_value(item) for key, item in vars(value).items()}
    if isinstance(value, dict):
        return {key: _config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config_value(item) for item in value]
    return value


def _path_observation(value: Any) -> dict[str, Any] | None:
    """Cheap change hints, not a digest or proof of model bytes."""
    if not isinstance(value, (str, Path)) or not str(value):
        return None
    try:
        info = Path(value).stat()
    except (OSError, ValueError):
        return {"status": "unavailable"}
    kind = "file" if stat.S_ISREG(info.st_mode) else "directory" if stat.S_ISDIR(info.st_mode) else "other"
    return {
        "status": "observed", "kind": kind, "bytes": info.st_size,
        "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns,
        "device": info.st_dev, "inode": info.st_ino,
    }


def _configuration_identity(config: RunConfig, namespace: str) -> tuple[dict[str, Any], dict[str, Any]]:
    trainer = config.trainer
    model = {name: _config_value(getattr(trainer, name, None)) for name in _MODEL_FIELDS}
    model["path_observations"] = {
        name: _path_observation(getattr(trainer, name, None))
        for name in ("base_model", "checkpoints_dir", "resume_from", "vendor_repo")
    }
    names = {namespace}
    backend = getattr(trainer, "backend", None)
    if isinstance(backend, str) and backend:
        names.add(backend)
    if namespace.endswith("_encoded"):
        names.add("audio_diffusion")
    backend_config = {
        name: _config_value(getattr(config, name)) for name in sorted(names) if hasattr(config, name)
    }
    policy = {
        "version": 1,
        "torch_version": str(torch.__version__),
        "trainer": {name: _config_value(getattr(trainer, name, None)) for name in _POLICY_FIELDS},
        "dataset": _config_value(getattr(config, "dataset", None)),
        "backend_config": backend_config,
    }
    return model, policy


def payload_schema(payload: Any) -> dict[str, Any]:
    """Describe supported weights-only payloads, including tensor shape and dtype."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dictionary")
    active: set[int] = set()

    def describe(value: Any, depth: int) -> dict[str, Any]:
        if depth > 100:
            raise ValueError("payload nesting is too deep")
        if isinstance(value, torch.Tensor):
            return {
                "type": "tensor", "shape": [int(dim) for dim in value.shape],
                "dtype": str(value.dtype), "layout": str(value.layout),
            }
        if value is None:
            return {"type": "none"}
        if type(value) in (bool, int, float, str, bytes):
            return {"type": type(value).__name__}
        if isinstance(value, (dict, list, tuple)):
            marker = id(value)
            if marker in active:
                raise ValueError("cyclic payload")
            active.add(marker)
            try:
                if isinstance(value, dict):
                    if any(type(key) is not str for key in value):
                        raise TypeError("payload dictionary keys must be strings")
                    return {"type": "dict", "items": {key: describe(item, depth + 1) for key, item in value.items()}}
                kind = "list" if isinstance(value, list) else "tuple"
                return {"type": kind, "items": [describe(item, depth + 1) for item in value]}
            finally:
                active.remove(marker)
        raise TypeError(f"unsupported payload value: {type(value).__name__}")

    return describe(payload, 0)


def _unknown(issue: str) -> ValidationReport:
    return ValidationReport("unknown", (issue,))


def _invalid(issue: str) -> ValidationReport:
    return ValidationReport("invalid", (issue,))


def _add_unknown(report: ValidationReport, issue: str) -> ValidationReport:
    status = "invalid" if report.status == "invalid" else "unknown"
    return ValidationReport(status, report.issues + (issue,))


def _provenance_report(metadata: dict[str, Any] | None) -> ValidationReport:
    if metadata and any(metadata.get(name) is not None for name in ("model", "checkpoint")):
        model_issue = "model/checkpoint metadata is caller-declared; loaded bytes were not independently verified"
    else:
        model_issue = "model/checkpoint bytes are unknown; configuration paths and names are declarations only"
    return ValidationReport("unknown", (model_issue, "caller input identity is not independently bound to the build function"))


def _weak_batch_identity(namespace: str, caller: dict[str, Any]) -> bool:
    # The real audio-diffusion caller supplies only a shape and sum for fbank.
    return namespace.endswith("_encoded") and {
        "batch", "captions", "shape", "sum", "vae", "conditioning"
    }.issubset(caller)


def _open_regular(path: Path):
    if path.is_symlink():
        raise OSError("cache file is a symlink")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("cache file is not regular")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _sync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        try:
            os.fsync(fd)
        except OSError:
            pass
    finally:
        os.close(fd)


def _publish_link(temporary: Path, destination: Path) -> None:
    # Exclusive publication cannot replace an older generation. Both paths are
    # on the same filesystem. Only the successfully published temporary alias
    # is removed; failed writes and old cache records remain in place.
    os.link(temporary, destination)
    try:
        temporary.unlink()
    except OSError:
        pass


def _next_manifest_path(entry: Path, generation: str) -> Path:
    latest = 0
    for child in entry.iterdir():
        match = _MANIFEST_NAME.fullmatch(child.name)
        if match:
            latest = max(latest, int(match.group(1)))
    stamp = max(time.time_ns(), latest + 1, 0)
    if stamp >= 10 ** 20:
        raise ValueError("manifest generation timestamp is out of range")
    return entry / f"{stamp:020d}-{generation}.manifest.json"


class _CacheInvalid(Exception):
    pass


class PrecomputeStore:
    """Persist immutable generations while retaining the existing get API.

    identity_metadata may declare model, checkpoint and transform revisions. A
    caller may use file_fingerprint once for a checkpoint snapshot; this store
    does not rehash model trees or verify that declarations match loaded models.
    Matching declarations can be reused for compatibility, but last_report
    keeps provenance unknown. expected_schema and input_sha256 are optional
    per-get declarations; the latter should cover the complete input encoding.
    """

    def __init__(
        self, config: RunConfig, namespace: str, *, identity_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.namespace = namespace
        self.identity_metadata = identity_metadata
        self.enabled = precompute_requested(config)
        self.reuse = config.trainer.precompute_reuse
        self.rebuild = config.trainer.precompute_rebuild
        self.root = config.trainer.precompute_cache_dir / namespace / config.trainer.model_variant
        self.last_report: CacheReport | None = None
        self.last_prepared_report: PreparedCacheReport | None = None
        # Bounded, process-local diagnostics only; this is not a persistent index.
        self._prepared_previous: tuple[bytes, str, RevisionEvidence, bytes | None] | None = None
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    def _identity(self, caller: dict[str, Any], input_sha256: str | None) -> dict[str, Any]:
        model, policy = _configuration_identity(self.config, self.namespace)
        return make_identity(
            namespace=self.namespace, caller=caller, model=model, policy=policy,
            metadata=self.identity_metadata, input_sha256=input_sha256,
        )

    def _read_candidate(
        self, entry: Path, identity: dict[str, Any], expected_schema: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, ValidationReport, ValidationReport, str | None]:
        unchecked = _unknown("payload schema not checked")
        try:
            if not entry.exists():
                entries = []
            elif not entry.is_dir():
                return None, _invalid("cache entry is not a directory"), unchecked, str(entry)
            else:
                entries = list(entry.iterdir())
        except OSError as exc:
            return None, _invalid(f"cache entry unreadable: {type(exc).__name__}"), unchecked, str(entry)
        candidates = sorted((path for path in entries if _MANIFEST_NAME.fullmatch(path.name)), key=lambda path: path.name)
        if not candidates:
            if entries:
                return None, _invalid("manifest missing or incomplete; existing files were preserved"), unchecked, None
            legacy_encoded = json.dumps(identity["caller"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            legacy = self.root / f"{hashlib.sha256(legacy_encoded).hexdigest()[:32]}.pt"
            if legacy.is_file():
                return None, _unknown("legacy unmanifested cache ignored and preserved"), unchecked, str(legacy)
            return None, _unknown("no manifest for current identity"), unchecked, None

        candidate = candidates[-1]
        match = _MANIFEST_NAME.fullmatch(candidate.name)
        assert match is not None
        try:
            with _open_regular(candidate) as handle:
                manifest = parse_manifest(handle.read(MAX_MANIFEST_BYTES + 1))
        except Exception as exc:
            return None, _invalid(f"manifest unreadable or malformed: {type(exc).__name__}"), unchecked, str(candidate)
        report = validate_manifest(manifest, identity, match.group(2))
        if not report.valid:
            return None, report, unchecked, str(candidate)
        if expected_schema is not None and canonical_bytes(expected_schema) != canonical_bytes(manifest["schema"]):
            return None, _unknown("payload not read"), _invalid("expected schema differs from manifest"), str(candidate)

        declaration = manifest["payload"]
        try:
            with _open_regular(entry / declaration["file"]) as source:
                if os.fstat(source.fileno()).st_size != declaration["bytes"]:
                    raise _CacheInvalid("payload size differs")
                # Hash and deserialize the same snapshot, even if the original
                # file is concurrently modified. Large snapshots spill to disk.
                with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b", dir=self.root) as snapshot:
                    digest = hashlib.sha256()
                    size = 0
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        size += len(chunk)
                        if size > declaration["bytes"]:
                            raise _CacheInvalid("payload size differs")
                        digest.update(chunk)
                        snapshot.write(chunk)
                    if size != declaration["bytes"]:
                        raise _CacheInvalid("payload size differs")
                    if digest.hexdigest() != declaration["sha256"]:
                        raise _CacheInvalid("payload sha256 differs")
                    snapshot.seek(0)
                    try:
                        payload = torch.load(snapshot, map_location="cpu", weights_only=True)
                    except Exception as exc:
                        raise _CacheInvalid(f"payload cannot be loaded with weights_only: {type(exc).__name__}") from exc
        except _CacheInvalid as exc:
            return None, _invalid(str(exc)), unchecked, str(candidate)
        except Exception as exc:
            return None, _invalid(f"payload unreadable: {type(exc).__name__}"), unchecked, str(candidate)

        try:
            actual_schema = payload_schema(payload)
        except Exception as exc:
            return None, ValidationReport("valid"), _invalid(f"unsupported loaded payload schema: {type(exc).__name__}"), str(candidate)
        if canonical_bytes(actual_schema) != canonical_bytes(manifest["schema"]):
            return None, ValidationReport("valid"), _invalid("payload schema differs from recorded schema"), str(candidate)
        schema_report = ValidationReport("valid") if expected_schema is not None else _unknown(
            "no expected schema supplied; only the recorded schema was checked"
        )
        return payload, ValidationReport("valid"), schema_report, str(candidate)

    def _publish(
        self, entry: Path, identity: dict[str, Any], schema: dict[str, Any], payload: dict[str, Any], *,
        before_manifest: Callable[[], None] | None = None,
    ) -> Path:
        entry.mkdir(parents=True, exist_ok=True)
        generation = uuid.uuid4().hex
        fd, name = tempfile.mkstemp(prefix=f".{generation}.payload-", suffix=".tmp", dir=entry)
        temporary_payload = Path(name)
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        fingerprint = file_fingerprint(temporary_payload)
        _publish_link(temporary_payload, entry / f"{generation}.pt")
        _sync_directory(entry)

        manifest = make_manifest(identity, generation, fingerprint["sha256"], fingerprint["bytes"], schema)
        encoded = canonical_bytes(manifest)
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise ValueError("manifest exceeds size limit")
        fd, name = tempfile.mkstemp(prefix=f".{generation}.manifest-", suffix=".tmp", dir=entry)
        temporary_manifest = Path(name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        destination = _next_manifest_path(entry, generation)
        # A failed guard leaves an unreferenced payload/debris, never a readable
        # generation. Old manifests and payloads are not removed.
        if before_manifest is not None:
            before_manifest()
        _publish_link(temporary_manifest, destination)
        _sync_directory(entry)
        return destination

    def get(
        self, identity: dict[str, Any], build: BuildFn, *,
        expected_schema: dict[str, Any] | None = None, input_sha256: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        self.last_prepared_report = None
        return self._get(identity, build, expected_schema=expected_schema, input_sha256=input_sha256)

    def _get(
        self, identity: dict[str, Any], build: BuildFn, *,
        expected_schema: dict[str, Any] | None = None, input_sha256: str | None = None,
        _guard: Callable[[], None] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        if not self.enabled:
            self.last_report = CacheReport(
                "bypassed", _unknown("precompute disabled"), _unknown("schema not checked"),
                _unknown("provenance not checked"),
            )
            return build(), False

        expected = None
        if expected_schema is not None:
            schema_validation = validate_schema(expected_schema)
            if not schema_validation.valid:
                raise ValueError("invalid expected schema: " + "; ".join(schema_validation.issues))
            if expected_schema["type"] != "dict":
                raise ValueError("expected payload schema must describe a dictionary")
            expected = normalize_json(expected_schema)
        document = self._identity(identity, input_sha256)
        key = identity_digest(document)
        entry = self.root / f"v{MANIFEST_VERSION}" / key
        provenance = _provenance_report(document["metadata"])
        schema_report = _unknown("payload schema not checked")
        candidate = None
        skip_write = False

        if _weak_batch_identity(self.namespace, document["caller"]) and document["input_sha256"] is None:
            integrity = _unknown("batch shape/sum is not a content digest; caching bypassed")
            skip_write = True
        elif self.rebuild:
            integrity = _unknown("forced rebuild")
        elif not self.reuse:
            integrity = _unknown("reuse disabled")
        else:
            cached, integrity, schema_report, candidate = self._read_candidate(entry, document, expected)
            if cached is not None:
                try:
                    unchanged = identity_digest(self._identity(identity, input_sha256)) == key
                except Exception:
                    unchanged = False
                if unchanged:
                    self.last_report = CacheReport("reused", integrity, schema_report, provenance, candidate)
                    if _guard is not None:
                        _guard()
                    return cached, True
                integrity = _unknown("identity changed during lookup; candidate discarded")
                schema_report = _unknown("candidate discarded")

        if _guard is not None:
            # Preserve the rejected candidate in diagnostics if the builder fails.
            self.last_report = CacheReport("built", integrity, schema_report, provenance, candidate)
        payload = build()
        try:
            built_schema = payload_schema(payload)
        except Exception as exc:
            self.last_report = CacheReport(
                "built", integrity, _invalid(f"unsupported built payload schema: {type(exc).__name__}"),
                provenance, candidate,
            )
            return payload, False
        if expected is not None and canonical_bytes(built_schema) != canonical_bytes(expected):
            self.last_report = CacheReport(
                "built", integrity, _invalid("built payload does not match expected schema"), provenance, candidate,
            )
            return payload, False
        if schema_report.status != "invalid":
            schema_report = ValidationReport("valid") if expected is not None else _unknown(
                "no expected schema supplied; built payload was described"
            )
        if skip_write:
            self.last_report = CacheReport("built", integrity, schema_report, provenance, candidate)
            return payload, False

        try:
            unchanged = identity_digest(self._identity(identity, input_sha256)) == key
        except Exception:
            unchanged = False
        if not unchanged:
            integrity = _add_unknown(integrity, "identity changed during build; payload was not published")
            self.last_report = CacheReport("built", integrity, schema_report, provenance, candidate)
            return payload, False
        try:
            if _guard is None:
                published = self._publish(entry, document, built_schema, payload)
            else:
                published = self._publish(entry, document, built_schema, payload, before_manifest=_guard)
        except Exception as exc:
            failure = ValidationReport("invalid", integrity.issues + (f"publication failed: {type(exc).__name__}",))
            self.last_report = CacheReport("built", failure, schema_report, provenance, candidate)
            raise
        self.last_report = CacheReport("built", integrity, schema_report, provenance, candidate, str(published))
        return payload, False

    def _record_prepared(
        self, report: CacheReport, input_binding: ValidationReport, revision_binding: ValidationReport,
        transform_binding: ValidationReport, reasons: list[str],
    ) -> None:
        self.last_report = report
        self.last_prepared_report = PreparedCacheReport(
            report.decision, report.integrity, report.schema, input_binding, revision_binding,
            transform_binding, report.candidate, report.published, tuple(reasons),
        )

    def get_prepared(
        self, identity: dict[str, Any], prepared: Any, build: Callable[[Any], dict[str, Any]], *,
        evidence: RevisionEvidence, expected_schema: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Bind one captured CPU sample to its builder; never attest callback or model state.

        Capture selected asset files once before per-item calls. Raw source-file
        fingerprints belong separately in identity. A missing producer schema or
        incomplete revision/crop declaration bypasses persistent reads and writes.
        The callback must not retain or asynchronously mutate its argument.
        """
        self.last_report = None
        self.last_prepared_report = None
        provenance = _unknown("loaded-model provenance and callback consumption are unknown")
        input_report = _unknown("prepared input not captured")
        revision_report = _unknown("revision evidence not captured")
        transform_report = _unknown("transform/crop evidence not captured")
        schema_report = _unknown("expected schema not checked")
        reasons: list[str] = []

        try:
            if not isinstance(evidence, RevisionEvidence):
                raise TypeError("evidence must come from capture_revision_evidence")
            evidence_document = evidence.as_dict()
            revision_report = evidence.revision_report()
            transform_report = evidence.transform_report()
        except Exception as exc:
            issue = f"revision evidence invalid: {type(exc).__name__}: {exc}"
            self._record_prepared(
                CacheReport("bypassed", _unknown("persistent reuse bypassed"), schema_report, provenance),
                input_report, _invalid(issue), transform_report, [issue],
            )
            raise

        expected = None
        expected_bytes = None
        if expected_schema is not None:
            validation = validate_schema(expected_schema)
            if not validation.valid:
                issue = "invalid expected schema: " + "; ".join(validation.issues)
            elif expected_schema["type"] != "dict":
                issue = "expected payload schema must describe a dictionary"
            else:
                issue = None
            if issue is not None:
                self._record_prepared(
                    CacheReport("bypassed", _unknown("persistent reuse bypassed"), _invalid(issue), provenance),
                    input_report, revision_report, transform_report, [issue],
                )
                raise ValueError(issue)
            expected = normalize_json(expected_schema)
            expected_bytes = canonical_bytes(expected)

        try:
            if type(identity) is not dict:
                raise TypeError("prepared caller identity must be a dictionary")
            caller_bytes = canonical_bytes(identity)
        except Exception as exc:
            issue = f"caller/source identity invalid: {type(exc).__name__}: {exc}"
            self._record_prepared(
                CacheReport("bypassed", _invalid(issue), schema_report, provenance),
                input_report, revision_report, transform_report, [issue],
            )
            raise

        try:
            snapshot = capture_prepared(prepared)
        except Exception as exc:
            issue = f"prepared input rejected: {type(exc).__name__}: {exc}"
            self._record_prepared(
                CacheReport("bypassed", _unknown("persistent reuse bypassed"), schema_report, provenance),
                _invalid(issue), revision_report, transform_report, [issue],
            )
            raise

        wrapped_identity = {"prepared_v1": {"caller": identity, "revision_evidence": evidence_document}}
        try:
            initial_key = identity_digest(self._identity(wrapped_identity, snapshot.sha256))
        except Exception as exc:
            issue = f"caller/source/config identity invalid: {type(exc).__name__}: {exc}"
            self._record_prepared(
                CacheReport("bypassed", _invalid(issue), schema_report, provenance),
                input_report, revision_report, transform_report, [issue],
            )
            raise

        previous = self._prepared_previous
        if previous is not None:
            previous_caller, previous_input, previous_evidence, previous_schema = previous
            if previous_caller != caller_bytes:
                reasons.append("caller/source identity changed compared with the previous prepared lookup; previous generations retained")
            else:
                if previous_input != snapshot.sha256:
                    reasons.append("prepared input bytes, types or layout changed since the previous lookup; previous generations retained")
                reasons.extend(evidence_changes(previous_evidence, evidence))
                if previous_schema != expected_bytes:
                    reasons.append("producer expected schema changed since the previous lookup; previous generations retained")
        self._prepared_previous = (caller_bytes, snapshot.sha256, RevisionEvidence(evidence.canonical), expected_bytes)
        evidence_bytes = evidence.canonical

        def guard() -> None:
            snapshot.assert_unchanged()
            if evidence.canonical != evidence_bytes:
                raise PreparedEvidenceChanged("revision", "captured revision/transform evidence changed; no generation published")
            try:
                current_caller = canonical_bytes(identity)
            except Exception as exc:
                raise PreparedEvidenceChanged("identity", "caller/source identity became invalid; no generation published") from exc
            if current_caller != caller_bytes:
                raise PreparedEvidenceChanged("identity", "caller/source identity changed; no generation published")
            if expected_schema is not None:
                try:
                    current_schema = canonical_bytes(expected_schema)
                except Exception as exc:
                    raise PreparedEvidenceChanged("schema", "producer expected schema became invalid; no generation published") from exc
                if current_schema != expected_bytes:
                    raise PreparedEvidenceChanged("schema", "producer expected schema changed; no generation published")
            try:
                current_key = identity_digest(self._identity(wrapped_identity, snapshot.sha256))
            except Exception as exc:
                raise PreparedEvidenceChanged("identity", "caller/source/config identity became invalid; no generation published") from exc
            if current_key != initial_key:
                raise PreparedEvidenceChanged("identity", "caller/source/config identity changed; no generation published")

        bound = ValidationReport("valid", (
            "typed prepared snapshot is bound to the builder argument; callback consumption is not attested",
        ))
        bypass: list[str] = []
        if not self.enabled:
            bypass.append("precompute disabled")
        if expected is None:
            bypass.append("producer expected schema missing")
        if not revision_report.valid:
            bypass.append("required source/revision evidence incomplete")
        if not transform_report.valid:
            bypass.append("transform/crop evidence incomplete")

        try:
            guard()
            if bypass:
                payload = build(snapshot.value)
                guard()
                try:
                    built_schema = payload_schema(payload)
                except Exception as exc:
                    schema_report = _invalid(f"unsupported built payload schema: {type(exc).__name__}")
                else:
                    if expected is None:
                        schema_report = _unknown("no producer expected schema; built payload was described only")
                    elif canonical_bytes(built_schema) != expected_bytes:
                        schema_report = _invalid("built payload does not match expected schema")
                    else:
                        schema_report = ValidationReport("valid")
                details = reasons + bypass
                if not revision_report.valid:
                    details.extend(revision_report.issues)
                if not transform_report.valid:
                    details.extend(transform_report.issues)
                details.append("persistent reuse and publication bypassed; previous generations retained")
                self._record_prepared(
                    CacheReport("bypassed", _unknown("; ".join(bypass)), schema_report, provenance),
                    bound, revision_report, transform_report, details,
                )
                return payload, False

            def checked_build() -> dict[str, Any]:
                guard()
                result = build(snapshot.value)
                guard()
                return result

            payload, reused = self._get(
                wrapped_identity, checked_build, expected_schema=expected,
                input_sha256=snapshot.sha256, _guard=guard,
            )
        except PreparedEvidenceChanged as exc:
            previous_report = self.last_report
            candidate = previous_report.candidate if previous_report is not None else None
            current_schema = previous_report.schema if previous_report is not None else schema_report
            input_result = _invalid(str(exc)) if exc.dimension == "input" else input_report
            revision_result = _invalid(str(exc)) if exc.dimension in {"revision", "identity"} else revision_report
            transform_result = _invalid(str(exc)) if exc.dimension == "revision" else transform_report
            if exc.dimension == "schema":
                current_schema = _invalid(str(exc))
            self._record_prepared(
                CacheReport("bypassed", _invalid(str(exc)), current_schema, provenance, candidate),
                input_result, revision_result, transform_result,
                reasons + [str(exc), "no new manifest published; previous generations retained"],
            )
            raise
        except Exception as exc:
            previous_report = self.last_report
            candidate = previous_report.candidate if previous_report is not None else None
            current_schema = previous_report.schema if previous_report is not None else schema_report
            issue = f"prepared builder or cache operation failed: {type(exc).__name__}"
            self._record_prepared(
                CacheReport("bypassed", _invalid(issue), current_schema, provenance, candidate),
                _unknown("build or lookup did not complete"), revision_report, transform_report,
                reasons + [issue, "previous generations retained"],
            )
            raise

        report = self.last_report
        assert report is not None
        if any("identity changed" in issue for issue in report.integrity.issues):
            revision_report = _invalid("caller/source/config identity changed; no generation published")
        if reused:
            reasons.append("payload integrity, expected schema and supplied input/revision/transform matched; loaded-model provenance remains unknown")
        else:
            reasons.extend(report.integrity.issues)
            reasons.extend(report.schema.issues)
            if report.candidate is not None:
                reasons.append(f"rejected or legacy candidate retained: {report.candidate}")
            else:
                reasons.append("prior input/source/revision/transform generations, if any, were retained")
            if report.published is not None:
                reasons.append(f"fresh immutable generation published: {report.published}")
            else:
                reasons.append("no new generation was published")
        self._record_prepared(report, bound, revision_report, transform_report, reasons)
        return payload, reused
