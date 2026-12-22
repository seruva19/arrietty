from __future__ import annotations

import json
import os
import tempfile
import wave
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

from arrietty.artifact_contracts import AudioRef, Provenance, run_ref_from_record
from arrietty.config_base import ConfigError
from arrietty.configs.eval import BACKEND_OUTPUT_FIELDS, backend_output_fields, run_relative_output
from arrietty.music_captioning import MANIFEST_NAME
from arrietty.training.artifact_index import (
    _AUDIO_SUFFIXES, _JSON_SAMPLE_KINDS, _SAMPLE_SUFFIXES, _identity, _is_internal_run_audio_path,
    _is_sample, _json_sample_kind, annotation_manifest_ref,
)


_MEDIA_SUFFIXES = _SAMPLE_SUFFIXES | {".abc"}


def _is_media(path: Path, *, allow_tokens: bool = False) -> bool:
    return path.suffix.lower() == ".abc" or (allow_tokens and path.suffix.lower() == ".npy") or _is_sample(path)


def _safe_run_path(root: Path, path: Path) -> Path:
    if not path.is_absolute():
        raise ConfigError("Run output destination must be absolute after binding")
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ConfigError("Run output destination escapes the managed run") from exc
    if ".." in relative.parts:
        raise ConfigError("Run output destination escapes the managed run")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ConfigError(f"Run output destination must not traverse a symlink: {current}")
        try:
            current.resolve().relative_to(root)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ConfigError("Run output destination resolves outside the managed run") from exc
    return path


def _reject_existing_destination(root: Path, target: Path, *, allow_tokens: bool = False) -> None:
    _safe_run_path(root, target)
    if target.is_file():
        raise ConfigError(f"Run output already exists: {target}; use a fresh run directory")
    if target.is_dir():
        for path in target.rglob("*"):
            if path.is_symlink():
                raise ConfigError(f"Run output destination contains a symlink: {path}")
            if path.is_file() and _is_media(path, allow_tokens=allow_tokens):
                raise ConfigError(f"Run output already exists: {path}; use a fresh run directory")
    # Several native generators interpret a suffixless target as a file stem.
    suffixes = _MEDIA_SUFFIXES | _JSON_SAMPLE_KINDS.keys() | ({".npy"} if allow_tokens else set())
    for suffix in suffixes:
        sibling = target.with_suffix(suffix)
        if sibling != target and (sibling.exists() or sibling.is_symlink()):
            raise ConfigError(f"Run output already exists: {sibling}; use a fresh run directory")


def _snapshot(root: Path, scope: Path | None = None, *, allow_tokens: bool = False) -> dict[str, tuple[int, int, int]]:
    result: dict[str, tuple[int, int, int]] = {}
    directory = root if scope is None else _safe_run_path(root, scope)
    if not directory.exists():
        return result
    if not directory.is_dir():
        raise ConfigError(f"Output inspection scope is not a directory: {directory}")
    for path in directory.rglob("*"):
        if _is_internal_run_audio_path(path, root) or not _is_media(path, allow_tokens=allow_tokens):
            continue
        if path.is_symlink():
            raise ConfigError(f"Generated media must not be a symlink: {path}")
        if not path.is_file():
            continue
        try:
            path.resolve().relative_to(root)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ConfigError("Generated media resolves outside the managed run") from exc
        stat = path.stat()
        result[path.relative_to(root).as_posix()] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return result


def _wav_metadata(path: Path) -> tuple[int | None, int | None]:
    if path.suffix.lower() != ".wav":
        return None, None
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getframerate(), handle.getnchannels()
    except (OSError, EOFError, ValueError, wave.Error):
        return None, None


class GenerationOutputs:
    """Journal generation results, not the later run/quality lifecycle."""

    def __init__(self, managed: Any, config: Any, root: Path, requested: Path, target: Path,
                 *, resume: bool = False) -> None:
        self.managed = managed
        self.root = root
        self.path = root / "eval.outputs.json"
        self._allow_token_outputs = (
            config.trainer.backend == "lada_band"
            and getattr(getattr(config, "lada_band", None), "output_mode", None) == "tokens"
        )
        if self.path.exists() or self.path.is_symlink():
            if not resume or self.path.is_symlink() or not self.path.is_file():
                raise ConfigError("Evaluation output manifest already exists; use a fresh run directory")
            try:
                previous = json.loads(self.path.read_text(encoding="utf-8"))
                reference = previous.get("run_ref")
                attempts = previous.get("attempts")
                outputs = previous.get("outputs")
                valid = (previous.get("version") == 1
                         and previous.get("kind") == "standalone_evaluation_outputs"
                         and isinstance(reference, dict) and reference.get("run_id") == managed.record.run_id
                         and reference.get("path") == str(root)
                         and isinstance(attempts, list) and isinstance(outputs, list)
                         and all(isinstance(item, dict) and item.get("index") == index
                                 for index, item in enumerate(attempts)))
            except (OSError, ValueError, TypeError, AttributeError):
                valid = False
            if not valid:
                raise ConfigError("Existing evaluation output manifest cannot be resumed safely")
            self.payload = previous
            self._start_index = len(attempts)
            self.payload["status"] = "running"
            self.payload.pop("error", None)
            self._write()
            return
        self._start_index = 0
        record = managed.record
        run_ref = run_ref_from_record({
            "run_id": record.run_id,
            "project_name": record.project_name,
            "model_variant": record.model_variant,
            "backend": record.backend or config.trainer.backend,
            "output_dir": str(root),
        })
        section = getattr(config, config.trainer.backend, None)
        selected_adapter = getattr(section, "adapter_path", None) or config.eval.adapter_path
        reference = config.eval.reference_audio
        self.payload: dict[str, Any] = {
            "version": 1,
            "kind": "standalone_evaluation_outputs",
            "status": "running",
            "status_scope": "generation",
            "run_ref": run_ref.to_dict(),
            "output_policy": "run_relative",
            "requested_output": str(requested),
            "resolved_output": str(target),
            "lineage": {
                "backend": config.trainer.backend,
                "model_variant": config.trainer.model_variant,
                "adapter_path": str(selected_adapter) if selected_adapter else None,
                "ar_adapter_path": str(config.eval.ar_adapter_path) if config.eval.ar_adapter_path else None,
                "nar_adapter_path": str(config.eval.nar_adapter_path) if config.eval.nar_adapter_path else None,
                "checkpoint_step": config.eval.checkpoint_step,
                "prompt_id": config.eval.prompt_id,
                "lyrics": config.eval.lyrics,
                "style_prompt": config.eval.style_prompt,
                "reference_audio": AudioRef(path=str(reference)).to_dict() if reference else None,
                "duration_seconds": config.eval.duration_seconds,
                "seed": config.eval.seed,
                "steps": config.eval.steps,
                "cfg_strength": config.eval.cfg_strength,
                "candidate_count": config.eval.candidate_count,
                "compare_base": config.eval.compare_base,
            },
            "attempts": [],
            "outputs": [],
        }
        self._write()

    def _write(self) -> None:
        if self.path.is_symlink():
            raise ConfigError("Evaluation output manifest must not be a symlink")
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.root, prefix=".eval-outputs-", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(self.payload, handle, indent=2, allow_nan=False)
                handle.write("\n")
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def route_config(self, config: Any) -> Any:
        target = config.eval.audio_output
        if not isinstance(target, Path):
            raise ConfigError("Run-relative output was not bound to a managed run")
        _reject_existing_destination(self.root, target, allow_tokens=self._allow_token_outputs)
        backend = config.trainer.backend
        fields = BACKEND_OUTPUT_FIELDS.get(backend, {})
        if not fields:
            return config
        section = getattr(config, backend)
        updates: dict[str, Path] = {}
        for key, suffix in fields.items():
            destination = target.with_suffix(suffix) if target.suffix else target / f"generated{suffix}"
            _reject_existing_destination(self.root, destination, allow_tokens=self._allow_token_outputs)
            updates[key] = destination
        return replace(config, **{backend: replace(section, **updates)})

    def _entry(self, relative: str, status: str, attempt: dict[str, Any]) -> dict[str, Any]:
        path = self.root / relative
        artifact_id = _identity(relative)
        present = path.is_file() and not path.is_symlink() and path.stat().st_size > 0
        reference: dict[str, Any] | None = None
        if not present:
            status = "missing"
        elif path.suffix.lower() in _AUDIO_SUFFIXES:
            rate, channels = _wav_metadata(path)
            reference = AudioRef(
                path=str(path), artifact_id=artifact_id, sample_rate_hz=rate, channels=channels,
                provenance=(Provenance() if attempt.get("grid") else
                            Provenance(model=self.payload["lineage"]["model_variant"])),
            ).to_dict()
        elif path.name == MANIFEST_NAME:
            reference = annotation_manifest_ref(
                path, path_text=str(path), artifact_id=artifact_id,
                provenance=(Provenance() if attempt.get("grid") else
                            Provenance(model=self.payload["lineage"]["model_variant"])),
            )
            if reference is not None:
                reference = reference.to_dict()
        else:
            json_kind = _json_sample_kind(path)
            suffix_lower = path.suffix.lower()
            reference = {
                "schema": "arrietty-symbolic-output/1", "version": 1,
                "kind": json_kind or ("score" if suffix_lower == ".abc" else ("tokens" if suffix_lower == ".npy" else "midi")),
                "path": str(path), "artifact_id": artifact_id,
                "format": suffix_lower.lstrip("."),
            }
        return {
            "status": status,
            "path": str(path),
            "relative_path": relative,
            "artifact_id": artifact_id,
            "artifact_kind": "score" if path.suffix.lower() == ".abc" else "sample",
            "artifact_ref": reference,
            "lineage": {
                **{key: attempt[key] for key in ("index", "variant", "candidate", "seed")},
                **({"grid": dict(attempt["grid"])} if "grid" in attempt else {}),
            },
        }

    def _finish_attempt(self, item: dict[str, Any], before: dict[str, tuple[int, int, int]],
                        error: BaseException | None, *, scope: Path | None = None,
                        allow_missing: bool = False, require_sample: bool = False) -> None:
        try:
            after = _snapshot(self.root, scope, allow_tokens=self._allow_token_outputs)
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = f"Output inspection failed: {exc}"
            self._write()
            if error is None:
                raise
            return
        changed = sorted(relative for relative, stat in after.items() if before.get(relative) != stat)
        overwritten = [relative for relative in changed if relative in before]
        cancelled = self.managed.stop_event.is_set() or self.managed.record.status in {"cancelled", "stopped"}
        issue: str | None = None
        if error is not None:
            status = "failed"
            item["error"] = str(error)
        elif self.managed.record.status == "failed":
            status = "failed"
            issue = "Backend marked the run failed during generation"
        elif cancelled:
            status = "cancelled"
        elif overwritten:
            status = "failed"
            issue = "Generation overwrote an existing run output; use a fresh run directory"
        elif (not changed or any(after[relative][0] <= 0 for relative in changed)
              or (require_sample and not any(
                  _is_sample(Path(relative)) or (self._allow_token_outputs and Path(relative).suffix.lower() == ".npy")
                  for relative in changed
              ))):
            status = "missing"
            issue = "Generation did not produce nonempty run-owned media"
        else:
            status = "generated"
        entries = [self._entry(relative, status, item) for relative in changed]
        if status == "generated" and any(entry["status"] == "missing" for entry in entries):
            status = "missing"
            issue = "A generated output disappeared before it could be recorded"
        item["status"] = status
        item["outputs"] = [entry["artifact_id"] for entry in entries]
        if issue:
            item["error"] = issue
        self.payload["outputs"].extend(entries)
        self._write()
        if issue and error is None and not (allow_missing and status == "missing"):
            raise ConfigError(issue)

    @contextmanager
    def attempt(self, config: Any, *, variant: str | None, candidate: int | None,
                scope: Path | None = None, grid: dict[str, Any] | None = None,
                allow_missing: bool = False, require_sample: bool = False) -> Iterator[None]:
        before = _snapshot(self.root, scope, allow_tokens=self._allow_token_outputs)
        backend = config.trainer.backend
        section = getattr(config, backend, None)
        seed = config.audiox.seed if backend == "audiox" else config.eval.seed
        item = {
            "index": len(self.payload["attempts"]),
            "variant": variant,
            "candidate": candidate,
            "seed": seed,
            "requested_path": str(config.eval.audio_output),
            "backend_outputs": {
                key: str(getattr(section, key)) for key in BACKEND_OUTPUT_FIELDS.get(backend, {})
                if getattr(section, key, None) is not None
            },
            "status": "running",
            "outputs": [],
        }
        if grid is not None:
            item["grid"] = dict(grid)
        self.payload["attempts"].append(item)
        self._write()
        try:
            yield
        except BaseException as exc:
            try:
                self._finish_attempt(item, before, exc, scope=scope, allow_missing=allow_missing,
                                     require_sample=require_sample)
            except Exception:
                item["status"] = "failed"
                item["error"] = str(exc)
                try:
                    self._write()
                except Exception:
                    pass
            raise
        else:
            self._finish_attempt(item, before, None, scope=scope, allow_missing=allow_missing,
                                 require_sample=require_sample)

    def reconcile_grid_attempt(self, render_id: str, status: str) -> None:
        if status not in {"failed", "missing", "cancelled", "evidence_invalidated"}:
            return
        final = "failed" if status == "evidence_invalidated" else status
        for item in reversed(self.payload["attempts"][self._start_index:]):
            if item.get("grid", {}).get("render_id") != render_id:
                continue
            item["status"] = final
            for output in self.payload["outputs"]:
                if output.get("lineage", {}).get("index") == item["index"]:
                    output["status"] = final
            self._write()
            return

    def record_grid_execution(self, event: Any, data: dict[str, Any]) -> None:
        row = {
            "execution_id": event.execution_id, "manifest_path": str(event.manifest_path),
            "suite_id": event.suite_id, "suite_revision": event.suite_revision,
            "status": data["status"], "counts": data["counts"],
        }
        rows = self.payload.setdefault("grid_executions", [])
        rows[:] = [item for item in rows if item.get("execution_id") != event.execution_id]
        rows.append(row)
        self._write()

    def finish(self, *, error: BaseException | None = None) -> None:
        attempts = self.payload["attempts"][self._start_index:]
        if error is not None:
            self.payload["status"] = "missing" if attempts and attempts[-1]["status"] == "missing" else "failed"
            self.payload["error"] = str(error)
        elif self.managed.record.status == "failed":
            self.payload["status"] = "failed"
        elif self.managed.stop_event.is_set() or self.managed.record.status in {"cancelled", "stopped"}:
            self.payload["status"] = "cancelled"
        elif not attempts or any(item["status"] != "generated" for item in attempts):
            self.payload["status"] = "missing"
            self.payload["error"] = "Generation did not finish every output attempt"
            self._write()
            raise ConfigError(self.payload["error"])
        else:
            # This does not certify subsequent audio quality or final run status.
            self.payload["status"] = "generated"
        self._write()


def prepare_standalone_outputs(managed: Any, config: Any) -> GenerationOutputs:
    raw_run = Path(managed.record.output_dir)
    if not raw_run.is_absolute() or raw_run.is_symlink():
        raise ConfigError("Managed run directory must be an absolute non-symlink directory")
    root = raw_run.resolve()
    output_root = Path(config.output_dir).resolve()
    if not root.is_dir() or root == output_root or output_root not in root.parents:
        raise ConfigError("Run-relative output requires a managed run inside the workflow output target")
    raw_samples = Path(managed.record.sample_dir)
    try:
        sample_relative = raw_samples.relative_to(raw_run)
    except ValueError as exc:
        raise ConfigError("Managed samples directory escapes the run") from exc
    if ".." in sample_relative.parts:
        raise ConfigError("Managed samples directory escapes the run")
    samples = _safe_run_path(root, root / sample_relative)
    requested = (config.eval._requested_audio_output if config.eval._output_bound else config.eval.audio_output)
    relative = run_relative_output(requested) or Path("inference")
    target = _safe_run_path(root, samples / relative)

    backend = config.trainer.backend
    section = getattr(config, backend, None)
    for key in sorted(backend_output_fields(backend)):
        value = getattr(section, key, None)
        if value is not None and str(value).strip():
            raise ConfigError(
                f"{backend}.{key} is an explicit output destination; clear it for run-relative output "
                "or select legacy_explicit."
            )
    journal = GenerationOutputs(managed, config, root, relative, target)
    # The manager's later validation sees the actual destination. Serialization
    # still writes the original relative request rather than this runtime binding.
    config.eval._requested_audio_output = requested
    config.eval._output_bound = True
    config.eval.audio_output = target
    return journal


def prepare_grid_outputs(managed: Any, config: Any) -> tuple[GenerationOutputs, Path]:
    """Create or resume the run journal without changing the source config."""
    raw_run = Path(managed.record.output_dir)
    if not raw_run.is_absolute() or raw_run.is_symlink():
        raise ConfigError("Managed run directory must be an absolute non-symlink directory")
    root = raw_run.resolve()
    output_root = Path(config.output_dir).resolve()
    if not root.is_dir() or root == output_root or output_root not in root.parents:
        raise ConfigError("Grid output requires a managed run inside the workflow output target")
    raw_samples = Path(managed.record.sample_dir)
    try:
        relative_samples = raw_samples.relative_to(raw_run)
    except ValueError as exc:
        raise ConfigError("Managed samples directory escapes the run") from exc
    if ".." in relative_samples.parts:
        raise ConfigError("Managed samples directory escapes the run")
    samples = _safe_run_path(root, root / relative_samples)
    if managed.record.run_mode == "generate" and config.eval.output_policy == "run_relative":
        requested = config.eval._requested_audio_output if config.eval._output_bound else config.eval.audio_output
        relative = run_relative_output(requested) or Path("inference")
    else:
        relative = Path("evaluation")
    target = _safe_run_path(root, samples / relative / "evaluation-grid")
    journal = GenerationOutputs(managed, config, root, relative, target, resume=True)
    return journal, target
