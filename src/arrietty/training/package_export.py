from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.training.artifact_index import load_artifact_index
from arrietty.training.package_metadata import (
    aggregate_sample_terms,
    model_card,
    model_projection,
    portable_text,
    read_run_metadata,
    review_metadata,
    sample_provenance,
    terms_for,
    validate_component_terms,
    validate_sample_refs,
)
from arrietty.training.review_store import validate_ref, validate_workflow


_SAFE_NAME = re.compile(r'[^A-Za-z0-9._-]+')


def _safe_name(value: str) -> str:
    return _SAFE_NAME.sub('-', value).strip('-.')[:80] or 'adapter-package'


def _plain(path: Path, root: Path) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ConfigError('Package source escapes its run.') from exc
    current = root
    for part in relative.parts:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except OSError as exc:
            raise ConfigError('Package source is missing or unreadable.') from exc
        if stat.S_ISLNK(mode):
            raise ConfigError('Package sources and package directories must not contain symlinks.')
    try:
        path.resolve(strict=True).relative_to(root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ConfigError('Package source is missing or escapes its run.') from exc


def refresh_package_index(run_dir: Path) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise ConfigError('Package run directory is missing.')
    cache = root / 'artifacts.json'
    try:
        if cache.is_symlink():
            raise ConfigError('Artifact index must not be a symlink.')
        if cache.exists():
            info = cache.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ConfigError('Artifact index must be a regular, unshared file.')
        return load_artifact_index(root, refresh=True)
    except OSError as exc:
        raise ConfigError('Could not refresh the run artifact index.') from exc


def _find(index: dict[str, Any], artifact_id: str, kinds: set[str]) -> dict[str, Any]:
    matches = [item for item in index.get('artifacts', [])
               if isinstance(item, dict) and item.get('artifact_id') == artifact_id]
    if len(matches) != 1 or matches[0].get('kind') not in kinds:
        raise ConfigError('Selected artifact is missing, ambiguous, or has the wrong kind.')
    return matches[0]


def _indexed_path(root: Path, item: dict[str, Any]) -> Path:
    relative = item.get('relative_path')
    declared = item.get('path')
    if not isinstance(relative, str) or not relative or not isinstance(declared, str):
        raise ConfigError('Indexed artifact has an invalid path.')
    parts = relative.split('/')
    if any(not part or part in {'.', '..'} or chr(92) in part for part in parts):
        raise ConfigError('Indexed artifact has an unsafe path.')
    path = root.joinpath(*parts)
    if declared != str(path):
        raise ConfigError('Indexed artifact path does not match the refreshed index.')
    _plain(path, root)
    return path


def _member(parts: tuple[str, ...]) -> str:
    for part in parts:
        stem = part.split('.')[0].upper()
        if (not part or part in {'.', '..'} or part.endswith((' ', '.'))
                or any(char in part for char in '<>:"|?*' + chr(92) + '/')
                or any(ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF for char in part)
                or stem in {'CON', 'PRN', 'AUX', 'NUL'}
                or re.fullmatch(r'(COM|LPT)[1-9]', stem)):
            raise ConfigError('Checkpoint or sample contains an unsafe ZIP member name.')
    return '/'.join(parts)


def _tree_nodes(source: Path, root: Path) -> tuple[list[Path], list[Path]]:
    _plain(source, root)
    if source.is_file():
        return [], [source]
    if not source.is_dir():
        raise ConfigError('Checkpoint must be a regular file or directory.')
    directories: list[Path] = []
    files: list[Path] = []

    def visit(directory: Path) -> None:
        _plain(directory, root)
        directories.append(directory)
        try:
            children = sorted(directory.iterdir(), key=lambda child: child.name)
        except OSError as exc:
            raise ConfigError('Checkpoint directory is unreadable.') from exc
        for child in children:
            _plain(child, root)
            try:
                mode = child.lstat().st_mode
            except OSError as exc:
                raise ConfigError('Checkpoint entry disappeared.') from exc
            if stat.S_ISDIR(mode):
                visit(child)
            elif stat.S_ISREG(mode):
                files.append(child)
            else:
                raise ConfigError('Checkpoint contains a non-regular entry.')

    visit(source)
    if not files:
        raise ConfigError('Selected checkpoint contains no files.')
    return directories, files


def _file_inventory(root: Path, files: list[Path]) -> dict[Path, tuple[int, int, int, int, int, int]]:
    # Detect ordinary edits and replacements without reading unexported files.
    inventory: dict[Path, tuple[int, int, int, int, int, int]] = {}
    for path in files:
        _plain(path, root)
        try:
            info = path.lstat()
        except OSError as exc:
            raise ConfigError('Checkpoint entry disappeared.') from exc
        if not stat.S_ISREG(info.st_mode):
            raise ConfigError('Checkpoint contains a non-regular entry.')
        inventory[path] = (
            info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
        )
    return inventory


def _stream_file(root: Path, path: Path, sink: Any = None) -> tuple[int, str]:
    _plain(path, root)
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    try:
        with os.fdopen(os.open(path, flags), 'rb') as stream:
            opened = os.fstat(stream.fileno())
            current = path.lstat()
            if (not stat.S_ISREG(opened.st_mode)
                    or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
                raise ConfigError('Package source changed while opening.')
            _plain(path, root)
            digest = hashlib.sha256()
            size = 0
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                size += len(block)
                if sink is not None:
                    sink.write(block)
            return size, digest.hexdigest()
    except OSError as exc:
        raise ConfigError('Could not safely read or write package bytes.') from exc


def create_adapter_package(
    run_dir: Path,
    *,
    source_run_id: str,
    artifact_id: str,
    package_name: str,
    sample_refs: list[dict[str, str]],
    sample_run_roots: Mapping[str, Path],
    workflow: str,
    license_note: str = '',
    component_terms: dict[str, str] | None = None,
    review_store: Any = None,
) -> dict[str, Any]:
    try:
        source_run_id, artifact_id = validate_ref(source_run_id, artifact_id)
        workflow = validate_workflow(workflow)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    workflow = portable_text(workflow, 'workflow', limit=512)
    package_name = portable_text(package_name, 'package name', limit=128)
    license_note = portable_text(license_note, 'license note', limit=2048, allow_empty=True, multiline=True)
    refs = validate_sample_refs(sample_refs)
    declared_terms = validate_component_terms(component_terms)
    if not isinstance(sample_run_roots, Mapping):
        raise ConfigError('Sample run roots must be resolved by the caller.')

    root = Path(run_dir).resolve()
    source_index = refresh_package_index(root)
    source = _find(source_index, artifact_id, {'checkpoint', 'adapter', 'weights'})
    source_path = _indexed_path(root, source)
    directories, inventory_files = _tree_nodes(source_path, root)
    file_inventory = _file_inventory(root, inventory_files)
    # Retain the full inventory for mutation checks, independent of export selection.
    export_files = [
        path for path in inventory_files
        if source['kind'] != 'adapter' or path.name != 'trainer_state.pt'
    ]
    source_ref = {'run_id': source_run_id, 'artifact_id': artifact_id}
    source_root = _member(('adapter', source_path.name))
    directory_names = [
        _member(('adapter', source_path.name, *directory.relative_to(source_path).parts)) + '/'
        for directory in directories
    ]
    names = {'manifest.json', 'model-card.md'}

    def reserve(name: str) -> None:
        key = name.rstrip('/').casefold()
        if key in names:
            raise ConfigError('Package would contain duplicate ZIP members.')
        names.add(key)

    for name in directory_names:
        reserve(name)
    entries: list[dict[str, Any]] = []
    for path in export_files:
        relative = path.relative_to(source_path).parts if source_path.is_dir() else ()
        member = _member(('adapter', source_path.name, *relative))
        reserve(member)
        entries.append({'root': root, 'path': path, 'member': member, 'role': 'checkpoint', 'ref': source_ref})

    config, provenance = read_run_metadata(root)
    indexes = {source_run_id: source_index}
    metadata_by_run = {source_run_id: (config, provenance)}
    samples: list[dict[str, Any]] = []
    for ref in refs:
        run_id = ref['run_id']
        raw_root = sample_run_roots.get(run_id)
        if not isinstance(raw_root, (str, Path)) or not str(raw_root).strip():
            raise ConfigError('A selected sample run was not resolved.')
        sample_root = Path(raw_root).resolve()
        if run_id == source_run_id and sample_root != root:
            raise ConfigError('Sample run root conflicts with the checkpoint run.')
        if run_id not in indexes:
            indexes[run_id] = refresh_package_index(sample_root)
            metadata_by_run[run_id] = read_run_metadata(sample_root)
        item = _find(indexes[run_id], ref['artifact_id'], {'sample'})
        path = _indexed_path(sample_root, item)
        if not path.is_file():
            raise ConfigError('Selected sample must be a regular file.')
        token = hashlib.sha256(json.dumps([run_id, ref['artifact_id']], ensure_ascii=True,
                                           separators=(',', ':')).encode('ascii')).hexdigest()
        member = _member(('samples', token, path.name))
        reserve(member)
        entries.append({'root': sample_root, 'path': path, 'member': member, 'role': 'sample', 'ref': ref})
        samples.append({
            'ref': ref,
            'path': member,
            'provenance': sample_provenance(item),
            'terms': terms_for('samples', metadata_by_run[run_id][1], declared_terms),
        })

    model, lora = model_projection(config, provenance)
    terms = {key: terms_for(key, provenance, declared_terms) for key in ('code', 'weights', 'adapter')}
    terms['samples'] = aggregate_sample_terms(samples)
    source_metadata = {
        'ref': source_ref,
        'kind': source['kind'],
        'archive_root': source_root,
        'provenance': {
            'status': 'known',
            'source': 'refreshed_artifact_index',
            'reason': 'The selected index identity and exported bytes are checked; training and model identity are not attested.',
        },
    }
    manifest: dict[str, Any] = {
        'schema': 'arrietty.adapter-package',
        'version': 1,
        'source': source_metadata,
        'samples': samples,
        'model': model,
        'lora': lora,
        'component_terms': terms,
        'license_note': {'status': 'user_note', 'text': license_note, 'permission_grant': False},
        'review': review_metadata(review_store, workflow, refs),
        'directories': directory_names,
        'files': [],
        'digest_scope': 'SHA-256 covers each regular member except manifest.json. Digests prove bytes, not quality or provenance.',
    }
    before = {entry['member']: _stream_file(entry['root'], entry['path']) for entry in entries}

    package_dir = root / 'packages'
    try:
        if package_dir.is_symlink():
            raise ConfigError('Package directory must not be a symlink.')
        package_dir.mkdir(exist_ok=True)
        _plain(package_dir, root)
        fd, pending_name = tempfile.mkstemp(prefix='.adapter-package-', suffix='.pending', dir=package_dir)
        pending = Path(pending_name)
        with os.fdopen(fd, 'w+b') as output:
            with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                for name in directory_names:
                    archive.writestr(name, b'')
                for entry in entries:
                    with archive.open(entry['member'], 'w', force_zip64=True) as sink:
                        size, digest = _stream_file(entry['root'], entry['path'], sink)
                    if (size, digest) != before[entry['member']]:
                        raise ConfigError('Package source changed while being exported.')
                    manifest['files'].append({
                        'path': entry['member'], 'role': entry['role'], 'ref': entry['ref'],
                        'size_bytes': size, 'sha256': digest,
                    })
                card = model_card(manifest)
                archive.writestr('model-card.md', card)
                manifest['files'].append({
                    'path': 'model-card.md', 'role': 'model_card', 'size_bytes': len(card),
                    'sha256': hashlib.sha256(card).hexdigest(),
                })
                encoded = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True,
                                      allow_nan=False) + chr(10)).encode('utf-8')
                archive.writestr('manifest.json', encoded)
            output.flush()
            os.fsync(output.fileno())
    except OSError as exc:
        raise ConfigError('Package write failed; any incomplete pending file was retained.') from exc

    current_directories, current_files = _tree_nodes(source_path, root)
    current_inventory = _file_inventory(root, current_files)
    if (current_directories != directories or current_files != inventory_files
            or current_inventory != file_inventory):
        raise ConfigError('Checkpoint tree changed while being exported; pending file was retained.')
    for entry in entries:
        if _stream_file(entry['root'], entry['path']) != before[entry['member']]:
            raise ConfigError('Package source changed while being exported; pending file was retained.')
    size, digest = _stream_file(package_dir, pending)
    _plain(package_dir, root)
    target: Path | None = None
    for _ in range(16):
        candidate = package_dir / f'{_safe_name(package_name)}-{secrets.token_hex(16)}.zip'
        try:
            os.link(pending, candidate)
        except FileExistsError:
            continue
        except OSError as exc:
            raise ConfigError('Could not publish package exclusively; pending file was retained.') from exc
        target = candidate
        break
    if target is None:
        raise ConfigError('Could not allocate a unique package name; pending file was retained.')
    try:
        pending.unlink()
    except OSError:
        pass
    return {
        'package_path': str(target),
        'package_name': target.name,
        'source': source_metadata,
        'sample_refs': refs,
        'size_bytes': size,
        'sha256': digest,
    }
