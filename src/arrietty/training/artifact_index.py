from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

from arrietty.artifact_contracts import AdapterRef, AnnotationRef, AudioRef, MidiRef, Provenance, parse_reference
from arrietty.config_base import ConfigError
from arrietty.music_captioning import MANIFEST_COLUMNS, MANIFEST_NAME, SIDECAR_SUFFIX


_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}
_SYMBOLIC_SAMPLE_SUFFIXES = {".mid", ".midi"}
_SAMPLE_SUFFIXES = _AUDIO_SUFFIXES | _SYMBOLIC_SAMPLE_SUFFIXES
_JSON_SAMPLE_KINDS = {".embedding.json": "embedding", ".lead-sheet.json": "lead_sheet",
                      SIDECAR_SUFFIX: "music_caption", ".analysis.json": "audio_analysis",
                      ".inspection.json": "audio_inspection", ".alignment.json": "lyrics_alignment",
                      ".dataset-validation.json": "dataset_validation"}
_WEIGHT_SUFFIXES = {".pt", ".ckpt", ".safetensors", ".bin"}
_GENERATED_ASSET_DIRS = {"comparison", "inference", "sample", "samples"}
_INTERNAL_RUN_AUDIO_DIRS = {"lada-audio", "audio-preparation"}
_EPOCH_RE = re.compile(r"epoch[-_ =]?(\d+)", re.IGNORECASE)
_STEP_RE = re.compile(r"step[-_ =]?(\d+)", re.IGNORECASE)
_INDEX_VERSION = 4


def _json_sample_kind(path: Path) -> str | None:
    return next((kind for suffix, kind in _JSON_SAMPLE_KINDS.items() if path.name.endswith(suffix)), None)


def _is_sample(path: Path) -> bool:
    if path.name == MANIFEST_NAME:
        try:
            with path.open(encoding="utf-8-sig") as stream:
                return _annotation_header(next(csv.reader(stream), []))
        except (OSError, UnicodeError, csv.Error):
            return False
    return (path.suffix.lower() in _SAMPLE_SUFFIXES | {".lrc", ".srt"}
            or path.name.endswith(".inspection.svg") or _json_sample_kind(path) is not None)


def _annotation_header(fields):
    return (bool(fields) and tuple(fields[:len(MANIFEST_COLUMNS)]) == MANIFEST_COLUMNS
            and len(fields) == len(set(fields)))


def _identity(relative_path: str) -> str:
    return hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:16]


def annotation_manifest_ref(
    path: Path, *, path_text: str, artifact_id: str, provenance: Provenance | None = None,
) -> AnnotationRef | None:
    """Read the prompt/lyrics summary of a music-caption or audio collection manifest."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not _annotation_header(reader.fieldnames):
                return None
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error):
        return None
    if not rows:
        return None
    first = rows[0]
    return AnnotationRef(
        path=path_text, artifact_id=artifact_id, provenance=provenance,
        prompt=str(first.get("caption") or ""), lyrics=str(first.get("lyrics") or ""),
        row_count=len(rows),
    )


def _is_internal_run_audio_path(path: Path, run_dir: Path) -> bool:
    try:
        relative = path.relative_to(run_dir)
    except ValueError:
        return False
    return bool(relative.parts) and relative.parts[0] in _INTERNAL_RUN_AUDIO_DIRS


def _number(pattern: re.Pattern[str], value: str) -> int | None:
    match = pattern.search(value)
    return int(match.group(1)) if match else None


def _artifact(path: Path, run_dir: Path, kind: str) -> dict[str, Any]:
    relative = path.relative_to(run_dir).as_posix()
    stat = path.stat()
    return {
        "artifact_id": _identity(relative),
        "kind": kind,
        "name": path.name,
        "relative_path": relative,
        "path": str(path),
        "size_bytes": stat.st_size if path.is_file() else 0,
        "modified_at": stat.st_mtime,
        "epoch": _number(_EPOCH_RE, relative),
        "step": _number(_STEP_RE, relative),
    }


def _plain_peft_adapter(path: Path, run_dir: Path) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    try:
        path.resolve().relative_to(run_dir)
        if any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(run_dir)):
            return False
        config = path / "adapter_config.json"
        if config.is_symlink() or not config.is_file() or not 0 < config.stat().st_size <= 1024 * 1024:
            return False
        metadata = json.loads(config.read_text(encoding="utf-8"))
        peft_type = metadata.get("peft_type") if isinstance(metadata, dict) else None
        if not isinstance(peft_type, str) or not peft_type:
            return False
        return any(
            weight.is_file() and not weight.is_symlink() and weight.stat().st_size > 0
            for weight in (path / "adapter_model.safetensors", path / "adapter_model.bin")
        )
    except (OSError, ValueError, TypeError):
        return False


def _plain_minimax_bundle(path: Path, run_dir: Path) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    try:
        path.resolve().relative_to(run_dir)
        if any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(run_dir)):
            return False
        manifest = path / "adapter_bundle.json"
        if manifest.is_symlink() or not manifest.is_file() or not 0 < manifest.stat().st_size <= 1024 * 1024:
            return False
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("backend") != "minimax_music3":
            return False
        if type(metadata.get("format_version")) is not int or metadata["format_version"] != 1:
            return False
        components = metadata.get("components")
        if not isinstance(components, list) or any(not isinstance(item, str) for item in components):
            return False
        names = set(components)
        if len(names) != len(components) or "ar" not in names or not names <= {"ar", "depth", "renderer"}:
            return False
        if any(child.is_symlink() for child in path.rglob("*")):
            return False
        for name in ("ar", "depth", "renderer"):
            child = path / name
            if name not in names:
                if child.exists() or child.is_symlink():
                    return False
                continue
            if child.is_symlink() or not child.is_dir():
                return False
            config, weight = child / "adapter_config.json", child / "adapter_model.safetensors"
            if (config.is_symlink() or not config.is_file() or not 0 < config.stat().st_size <= 1024 * 1024
                    or weight.is_symlink() or not weight.is_file() or weight.stat().st_size <= 0):
                return False
            spec = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(spec, dict) or spec.get("backend") != "minimax_music3":
                return False
            if type(spec.get("format_version")) is not int or spec["format_version"] != 1:
                return False
            if any(type(spec.get(key)) is not int or spec[key] <= 0 for key in ("rank", "alpha")):
                return False
            dropout = spec.get("dropout")
            if type(dropout) not in (int, float) or not 0 <= dropout < 1:
                return False
            targets = spec.get("target_modules")
            if not isinstance(targets, list) or any(not isinstance(item, str) for item in targets):
                return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def _claims_minimax_bundle(path: Path) -> bool:
    candidates = [path / "adapter_bundle.json"] + [
        path / name / "adapter_config.json" for name in ("ar", "depth", "renderer")
    ]
    for candidate in candidates:
        try:
            if (path.is_symlink() or candidate.is_symlink()
                    or any(parent.is_symlink() for parent in candidate.parents if parent.is_relative_to(path))
                    or not candidate.is_file() or not 0 < candidate.stat().st_size <= 1024 * 1024):
                continue
            metadata = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(metadata, dict) and metadata.get("backend") == "minimax_music3":
                return True
        except (OSError, ValueError, TypeError):
            continue
    return False


_AUDIO_MIDI_PRESET_FILE = "audio-midi-preset.json"
_CPU_CAPTION_ADAPTER_FILE = "caption-projection.json"


def _validate_audio_midi_preset(path: Path) -> None:
    try:
        from arrietty.training.audio_midi import read_preset
    except ModuleNotFoundError:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("backend"), str) or not payload["backend"]:
            raise ValueError("invalid audio-midi preset")
        return
    read_preset(path)


def _validate_cpu_caption_adapter(path: Path) -> None:
    try:
        from arrietty.training.music_captioning import read_cpu_adapter
    except ModuleNotFoundError:
        payload = json.loads(path.read_text(encoding="utf-8"))
        required = ("backend", "variant", "left", "right", "labels", "scale")
        if not isinstance(payload, dict) or any(key not in payload for key in required):
            raise ValueError("invalid caption projection adapter")
        return
    read_cpu_adapter(path)


def _adapter_format(path: Path, run_dir: Path) -> str | None:
    if (path / _CPU_CAPTION_ADAPTER_FILE).is_file():
        try:
            _validate_cpu_caption_adapter(path / _CPU_CAPTION_ADAPTER_FILE)
        except (OSError, ValueError, TypeError, ConfigError):
            return None
        return "music_caption_projection"
    if _claims_minimax_bundle(path):
        return 'minimax_music3_bundle' if _plain_minimax_bundle(path, run_dir) else None
    if (
        not path.is_symlink()
        and _plain_peft_adapter(path / 'transformer', run_dir)
        and _plain_peft_adapter(path / 'transformer2', run_dir)
    ):
        return 'paired_peft'
    return 'peft' if _plain_peft_adapter(path, run_dir) else None


def _annotate_artifact(item: dict[str, Any], root: Path) -> dict[str, Any]:
    relative = item.get('relative_path')
    path_text = item.get('path')
    artifact_id = item.get('artifact_id')
    if not all(isinstance(value, str) and value for value in (relative, path_text, artifact_id)):
        return item
    relative_path = Path(relative)
    if relative_path.is_absolute() or '..' in relative_path.parts:
        return item
    path = root / relative_path
    try:
        resolved = path.resolve()
        resolved.relative_to(root)
        stored_path = Path(path_text)
        if not stored_path.is_absolute():
            stored_path = root / stored_path
        if stored_path.resolve() != resolved:
            return item
        item = {**item, "is_directory": resolved.is_dir()}
        if item.get('kind') == 'sample' and path.name == MANIFEST_NAME and path.is_file():
            expected_kind = 'music_annotation'
            ref = annotation_manifest_ref(path, path_text=path_text, artifact_id=artifact_id)
            if ref is None:
                return item
        elif item.get('kind') == 'sample' and path.suffix.lower() in _AUDIO_SUFFIXES and path.is_file():
            expected_kind = 'audio'
            ref = AudioRef(path=path_text, artifact_id=artifact_id)
        elif item.get('kind') == 'sample' and path.suffix.lower() in _SYMBOLIC_SAMPLE_SUFFIXES and path.is_file():
            expected_kind = 'midi'
            ref = MidiRef(path=path_text, artifact_id=artifact_id)
        elif item.get('kind') == 'adapter' and path.is_dir():
            adapter_format = _adapter_format(path, root)
            if adapter_format is None:
                return item
            expected_kind = 'adapter'
            ref = AdapterRef(path=path_text, artifact_id=artifact_id, adapter_format=adapter_format)
        else:
            return item

        if 'artifact_ref' in item:
            existing = parse_reference(item['artifact_ref'], kind=expected_kind)
            if existing.path is None:
                existing.path = path_text
            else:
                if not isinstance(existing.path, str) or not existing.path.strip():
                    return item
                existing_path = Path(existing.path)
                if not existing_path.is_absolute():
                    existing_path = root / existing_path
                if existing_path.resolve() != resolved:
                    return item
            if existing.artifact_id not in (None, artifact_id):
                return item
            existing.artifact_id = artifact_id
            if isinstance(existing, AdapterRef):
                if existing.adapter_format is None:
                    existing.adapter_format = adapter_format
                elif existing.adapter_format != adapter_format:
                    return item
            ref = existing
        return {**item, 'artifact_ref': ref.to_dict()}
    except (OSError, ValueError, TypeError, RuntimeError):
        return item


def _grid_case_media(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    for index, part in enumerate(parts):
        if (index > 0 and parts[index - 1] == 'evaluation-grid'
                and re.fullmatch('generation-[0-9a-f]{32}', part)
                and len(parts) > index + 2 and parts[index + 1] == 'cases'
                and re.fullmatch('[0-9a-f]{64}', parts[index + 2])):
            return True
    return False


def _grid_report(path: Path) -> bool:
    return (path.name in {'manifest.json', 'suite.json'}
            and path.parent.parent.name == 'evaluation-grid'
            and re.fullmatch('generation-[0-9a-f]{32}', path.parent.name) is not None)


def _grid_output_lineages(root: Path) -> dict[str, dict[str, Any]]:
    path = root / 'eval.outputs.json'
    try:
        if path.is_symlink() or not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding='utf-8'))
        ref = data.get('run_ref')
        attempts, outputs = data.get('attempts'), data.get('outputs')
        if (data.get('version') != 1 or data.get('kind') != 'standalone_evaluation_outputs'
                or not isinstance(ref, dict) or ref.get('path') != str(root)
                or not isinstance(attempts, list) or not isinstance(outputs, list)):
            return {}
        by_index = {item['index']: item for item in attempts
                    if isinstance(item, dict) and type(item.get('index')) is int}
        result: dict[str, dict[str, Any]] = {}
        ambiguous: set[str] = set()
        for output in outputs:
            if not isinstance(output, dict) or not isinstance(output.get('lineage'), dict):
                continue
            lineage = output['lineage']
            grid = lineage.get('grid')
            attempt = by_index.get(lineage.get('index'))
            relative = output.get('relative_path')
            if (not isinstance(grid, dict) or not isinstance(attempt, dict)
                    or attempt.get('grid') != grid or output.get('status') != attempt.get('status')
                    or not isinstance(relative, str) or not relative
                    or not isinstance(grid.get('prompt_id'), str) or type(grid.get('seed')) is not int
                    or not isinstance(grid.get('checkpoint_identity'), str)):
                continue
            rel = Path(relative)
            if rel.is_absolute() or '..' in rel.parts or output.get('artifact_id') != _identity(relative):
                continue
            candidate = root / rel
            if Path(str(output.get('path', ''))).resolve() != candidate.resolve():
                continue
            candidate.resolve().relative_to(root)
            if relative in result or relative in ambiguous:
                result.pop(relative, None)
                ambiguous.add(relative)
                continue
            result[relative] = {**grid, 'status': output.get('status')}
        return result
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError):
        return {}


def _annotate_index(index: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    root = run_dir.resolve()
    lineages = _grid_output_lineages(root)
    workflow_outputs = {}
    workflow_report = root / 'workflow.lineage.json'
    try:
        if workflow_report.is_file() and not workflow_report.is_symlink():
            report = json.loads(workflow_report.read_text(encoding='utf-8'))
            if (isinstance(report, dict) and report.get('version') == 1
                    and report.get('run_id') == root.name and isinstance(report.get('outputs'), dict)):
                workflow_outputs = report['outputs']
    except (OSError, ValueError):
        pass
    result = dict(index)
    artifacts = []
    for raw in index['artifacts']:
        if not isinstance(raw, dict):
            artifacts.append(raw)
            continue
        item = _annotate_artifact(raw, root)
        output = workflow_outputs.get(item.get('relative_path'))
        if (item.get('kind') == 'sample' and isinstance(output, dict)
                and isinstance(output.get('sweep_label'), str) and isinstance(output.get('sweep_id'), str)):
            item = {**item, 'sweep_label': output['sweep_label'], 'sweep_id': output['sweep_id']}
        lineage = lineages.get(item.get('relative_path'))
        if lineage is not None:
            item = {**item, 'evaluation': dict(lineage)}
            reference = item.get('artifact_ref')
            if isinstance(reference, dict) and reference.get('kind') == 'audio':
                item['artifact_ref'] = {**reference, 'evaluation': dict(lineage)}
        artifacts.append(item)
    result['artifacts'] = artifacts
    return result


def _artifact_key(item: dict[str, Any]) -> tuple[str, ...] | None:
    values = tuple(item.get(key) for key in ('artifact_id', 'kind', 'relative_path', 'path'))
    return values if all(isinstance(value, str) for value in values) else None


def _historical_artifact_key(item: dict[str, Any], root: Path) -> tuple[str, str, str] | None:
    kind, path_text = item.get('kind'), item.get('path')
    if not isinstance(kind, str) or not isinstance(path_text, str) or not path_text:
        return None
    try:
        stored = Path(path_text)
        if not stored.is_absolute():
            stored = root / stored
        relative_text = item.get('relative_path')
        relative = Path(relative_text) if isinstance(relative_text, str) and relative_text else stored.relative_to(root)
        if relative.is_absolute() or not relative.parts or '..' in relative.parts:
            return None
        resolved = (root / relative).resolve()
        resolved.relative_to(root)
        if stored.resolve() != resolved:
            return None
        return kind, relative.as_posix(), str(resolved)
    except (OSError, ValueError, RuntimeError):
        return None


def _rebuild_old_index(payload: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    # Preserve opaque historical IDs only for unique, confined paths whose
    # classification still exists. Never serve a path supplied by the cache.
    root = run_dir.resolve()
    index = build_artifact_index(root)
    old_items: dict[tuple[str, str, str], dict[str, Any] | None] = {}
    id_counts: dict[str, int] = {}
    for item in payload['artifacts']:
        if not isinstance(item, dict):
            continue
        old_id = item.get('artifact_id')
        if isinstance(old_id, str) and old_id:
            id_counts[old_id] = id_counts.get(old_id, 0) + 1
        key = _historical_artifact_key(item, root)
        if key is not None:
            old_items[key] = None if key in old_items else item
    reserved = {item['artifact_id'] for item in index['artifacts']}
    for item in index['artifacts']:
        old = old_items.get(_historical_artifact_key(item, root))
        if old is None:
            continue
        old_id = old.get('artifact_id')
        current_id = item['artifact_id']
        if (isinstance(old_id, str) and old_id and id_counts.get(old_id) == 1
                and (old_id == current_id or old_id not in reserved)):
            reserved.discard(current_id)
            reserved.add(old_id)
            item['artifact_id'] = old_id
            if isinstance(item.get('artifact_ref'), dict):
                item['artifact_ref'] = {**item['artifact_ref'], 'artifact_id': old_id}
        for key, value in old.items():
            if key not in item and key != 'artifact_ref':
                item[key] = value
        if 'artifact_ref' in old:
            candidate = {**item, 'artifact_ref': old['artifact_ref']}
            annotated = _annotate_artifact(candidate, root)
            if annotated is not candidate:
                item['artifact_ref'] = annotated['artifact_ref']
    for key, value in payload.items():
        if key not in index:
            index[key] = value
    return index


def _conditioning_preset_dirs(paths: list[Path], run_dir: Path) -> set[Path]:
    from arrietty.config import ConfigError
    from arrietty.assets.magenta_rt import PRESET_FILE, read_conditioning_preset

    presets = set()
    readers = {
        PRESET_FILE: read_conditioning_preset,
        _AUDIO_MIDI_PRESET_FILE: _validate_audio_midi_preset,
        _CPU_CAPTION_ADAPTER_FILE: _validate_cpu_caption_adapter,
    }
    for path in paths:
        if path.name not in readers or path.is_symlink() or not path.is_file():
            continue
        if any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(run_dir)):
            continue
        try:
            path.resolve().relative_to(run_dir)
            readers[path.name](path)
        except (OSError, ValueError, TypeError, ConfigError):
            continue
        presets.add(path.parent)
    return presets


def build_artifact_index(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    artifacts: list[dict[str, Any]] = []
    checkpoint_dirs: set[Path] = set()
    adapter_dirs: set[Path] = set()
    rejected_roots: set[Path] = set()
    if run_dir.is_dir():
        grid_outputs = _grid_output_lineages(run_dir)
        paths = [path for path in run_dir.rglob("*") if not _is_internal_run_audio_path(path, run_dir)]
        adapter_dirs = {
            path.parent
            for path in paths
            if path.is_file()
            and path.name == "adapter_config.json"
            and any(
                sibling.is_file() and sibling.suffix.lower() in _WEIGHT_SUFFIXES
                for sibling in path.parent.iterdir()
            )
        }
        paired_roots = {
            path.parent for path in adapter_dirs
            if path.name == "transformer"
            and path.parent / "transformer2" in adapter_dirs
            and _plain_peft_adapter(path, run_dir)
            and _plain_peft_adapter(path.parent / "transformer2", run_dir)
        }
        claimed_minimax_roots = {
            path.parent for path in paths
            if path.name == "adapter_bundle.json" and _claims_minimax_bundle(path.parent)
        }
        minimax_roots = {path for path in claimed_minimax_roots if _plain_minimax_bundle(path, run_dir)}
        rejected_roots = claimed_minimax_roots - minimax_roots
        roots = {
            path for path in paired_roots | minimax_roots
            if path not in rejected_roots and not any(parent in rejected_roots for parent in path.parents)
        }
        collection_roots = {path for path in roots if not any(parent in roots for parent in path.parents)}
        adapter_dirs = {
            path for path in adapter_dirs
            if not any(parent in collection_roots for parent in path.parents)
            and path not in rejected_roots and not any(parent in rejected_roots for parent in path.parents)
        } | collection_roots | _conditioning_preset_dirs(paths, run_dir)
        checkpoint_candidates = {
            path
            for path in paths
            if path.is_dir()
            and not any(parent in collection_roots for parent in path.parents)
            and path not in rejected_roots and not any(parent in rejected_roots for parent in path.parents)
            and (
                "checkpoint" in path.relative_to(run_dir).as_posix().lower()
                or _EPOCH_RE.search(path.name)
                or _STEP_RE.search(path.name)
            )
        }
        checkpoint_dirs = {
            path
            for path in checkpoint_candidates
            if not any(path != other and path in other.parents for other in checkpoint_candidates)
        } - adapter_dirs
        for path in paths:
            relative = path.relative_to(run_dir).as_posix()
            lowered = relative.lower()
            if not path.is_file():
                continue
            is_sample = _is_sample(path)
            if ((is_sample or path.suffix.lower() == ".abc")
                    and _grid_case_media(path, run_dir) and relative not in grid_outputs):
                continue
            if path.name.lower() == "trainer_state.pt":
                continue
            if path.suffix.lower() in _WEIGHT_SUFFIXES and any(parent in rejected_roots for parent in path.parents):
                continue
            if is_sample:
                artifacts.append(_artifact(path, run_dir, "sample"))
            elif path.suffix.lower() == ".abc":
                artifacts.append(_artifact(path, run_dir, "score"))
            elif (
                path.suffix.lower() in _WEIGHT_SUFFIXES
                and not any(parent in checkpoint_dirs or parent in adapter_dirs for parent in path.parents)
                and not any(part.lower() in _GENERATED_ASSET_DIRS for part in path.relative_to(run_dir).parts[:-1])
            ):
                kind = "adapter" if any(token in lowered for token in ("adapter", "lora", "final")) else "weights"
                artifacts.append(_artifact(path, run_dir, kind))
            elif path.suffix.lower() == ".zip" and ("packages" in path.parts or "bundle" in path.parts):
                artifacts.append(_artifact(path, run_dir, "package"))
            elif (
                path.name in {
                    "config.resolved.yaml",
                    "provenance.json",
                    "audio.validation.json",
                    "adapter.validation.json",
                    "dataset.pipeline.json",
                    "run.json",
                    "eval.outputs.json",
                    "workflow.lineage.json",
                    "batch.report.json",
                }
                or (path.name == "manifest.json" and "bundle" in path.parts)
                or path.name.endswith(".summary.json")
                or path.name.endswith(".output-manifest.csv")
                or _grid_report(path)
            ):
                artifacts.append(_artifact(path, run_dir, "report"))
    artifacts.extend(_artifact(path, run_dir, "checkpoint") for path in sorted(checkpoint_dirs))
    artifacts.extend(_artifact(path, run_dir, "adapter") for path in sorted(adapter_dirs))
    artifacts.sort(key=lambda item: (str(item["kind"]), item.get("epoch") or -1, item.get("step") or -1, str(item["name"])))
    return _annotate_index(
        {"version": _INDEX_VERSION, "run_dir": str(run_dir), "artifacts": artifacts,
         "rejected_adapter_roots": [str(path) for path in sorted(rejected_roots)]},
        run_dir,
    )


def _identical_file_contents(first: Path, second: Path) -> bool:
    if first.stat().st_size != second.stat().st_size:
        return False
    with first.open("rb") as left, second.open("rb") as right:
        while True:
            left_block = left.read(1024 * 1024)
            right_block = right.read(1024 * 1024)
            if left_block != right_block:
                return False
            if not left_block:
                return True


def _accept_existing_run_output(source: Path, target: Path) -> None:
    if target.is_symlink():
        raise ConfigError(f"Run sample destination must not be a symlink: {target}; use a fresh run directory")
    if not target.is_file() or not (source.samefile(target) or _identical_file_contents(source, target)):
        raise ConfigError(f"Run sample already exists with different contents: {target}; use a fresh run directory")


def retain_generated_output_files(run_dir: Path, paths: list[Path]) -> list[Path]:
    """Retain explicitly produced files inside the run without scanning their source directory."""
    root = run_dir.resolve()
    if not root.is_dir():
        raise ConfigError(f"Run directory does not exist: {root}")
    retained: list[Path] = []
    for path in paths:
        source = Path(path).resolve()
        if not source.is_file():
            raise ConfigError(f"Generated output is missing: {path}")
        try:
            source.relative_to(root)
        except ValueError:
            samples = root / "samples"
            if samples.is_symlink():
                raise ConfigError("Run samples directory must not be a symlink; use a fresh run directory")
            try:
                samples.resolve().relative_to(root)
            except ValueError as exc:
                raise ConfigError("Run samples directory resolves outside the run") from exc
            samples.mkdir(parents=True, exist_ok=True)
            if samples.is_symlink():
                raise ConfigError("Run samples directory must not be a symlink; use a fresh run directory")
            target = samples / source.name
            if target.is_symlink():
                raise ConfigError(f"Run sample destination must not be a symlink: {target}; use a fresh run directory")
            try:
                target.resolve().relative_to(root)
            except ValueError as exc:
                raise ConfigError("Run sample destination resolves outside the run") from exc
            if target.exists():
                _accept_existing_run_output(source, target)
            else:
                try:
                    output = target.open("xb")
                except FileExistsError:
                    _accept_existing_run_output(source, target)
                else:
                    with output, source.open("rb") as input_file:
                        shutil.copyfileobj(input_file, output)
            retained.append(target)
        else:
            retained.append(source)
    return retained


def materialize_declared_outputs(run_dir: Path, declared_output: Path | None) -> list[Path]:
    """Copy event-reported generated media into the run for safe Arrietty access.

    CLI and graph configs may intentionally write a requested output beside the
    project rather than inside the immutable run directory.  Arrietty serves run
    artifacts only from that directory, so retain a run-owned copy of files
    reported by sample events.  Restrict candidates to the declared output
    location (or same-stem siblings such as Magenta's ``.mid`` next to ``.wav``)
    and known media suffixes; an event cannot make Arrietty copy an arbitrary file.
    """
    if declared_output is None:
        return []
    run_dir = run_dir.resolve()
    declared = Path(declared_output).resolve()
    event_path = run_dir / "events.jsonl"
    if not event_path.is_file():
        return []
    output_is_file = bool(declared.suffix)
    allowed_root = declared.parent if output_is_file else declared

    def strings(value: Any):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for child in value.values():
                yield from strings(child)
        elif isinstance(value, list):
            for child in value:
                yield from strings(child)

    candidates: set[Path] = set()
    for line in event_path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        if event.get("kind") != "sample":
            continue
        for value in strings(event.get("payload", {})):
            candidate = Path(value)
            if not candidate.is_absolute():
                continue
            candidate = candidate.resolve()
            if not candidate.is_file() or candidate.suffix.lower() not in _SAMPLE_SUFFIXES:
                continue
            try:
                candidate.relative_to(allowed_root)
            except ValueError:
                continue
            if output_is_file and (candidate.parent != allowed_root or candidate.stem != declared.stem):
                continue
            candidates.add(candidate)

    return retain_generated_output_files(run_dir, sorted(candidates))


def write_artifact_index(run_dir: Path) -> dict[str, Any]:
    index = build_artifact_index(run_dir)
    (run_dir / "artifacts.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


def load_artifact_index(run_dir: Path, *, refresh: bool = False) -> dict[str, Any]:
    path = run_dir / "artifacts.json"
    if path.is_file() and not refresh:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("artifacts"), list):
                if payload.get("version") == _INDEX_VERSION:
                    return _annotate_index(payload, run_dir)
                # Reinterpret old layouts without rewriting the completed run's cache.
                return _rebuild_old_index(payload, run_dir)
        except (OSError, ValueError, TypeError):
            pass
    return write_artifact_index(run_dir)


def artifact_path(run_dir: Path, artifact_id: str) -> Path | None:
    index = load_artifact_index(run_dir)
    for artifact in index["artifacts"]:
        if artifact.get("artifact_id") == artifact_id:
            candidate = Path(str(artifact["path"])).resolve()
            try:
                candidate.relative_to(run_dir.resolve())
            except ValueError:
                return None
            return candidate if candidate.is_file() else None
    return None


def metric_history(run_dir: Path) -> list[dict[str, Any]]:
    event_path = run_dir / "events.jsonl"
    if not event_path.is_file():
        return []

    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_number(value: Any) -> bool:
        if type(value) not in (int, float):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False

    try:
        lines = event_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return []
    history: list[dict[str, Any]] = []
    for line in lines:
        try:
            event = json.loads(line, parse_constant=reject_constant)
            if not isinstance(event, dict):
                continue
            # JSONResponse must not be given non-finite numbers or unpaired surrogates.
            json.dumps(event, ensure_ascii=False, allow_nan=False).encode("utf-8")
            index = event.get("index")
            if index is not None and (type(index) is not int or index < 0):
                continue
            if any(event.get(key) is not None and not isinstance(event.get(key), str)
                   for key in ("timestamp", "kind", "message")):
                continue
        except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
            continue
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        metrics = {key: value for key, value in payload.items() if finite_number(value)}
        if metrics or event.get("kind") in {"epoch", "checkpoint"}:
            history.append(
                {
                    "index": event.get("index"),
                    "timestamp": event.get("timestamp"),
                    "kind": event.get("kind"),
                    "message": event.get("message"),
                    "metrics": metrics,
                }
            )
    return history
