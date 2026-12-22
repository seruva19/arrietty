"""Pinned, ownership-safe assets for the official Lumina-T2Music release."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from pathlib import Path

from huggingface_hub import hf_hub_download

from arrietty.assets.musicgen_style import _rename_noreplace

MODEL_REPO = 'Alpha-VLLM/Lumina-T2Music'
MODEL_REVISION = '79615fdfa80ca1b74b71b4d3f809f3fb4aa20c50'
TEXT_ENCODER_REPO = 'google/flan-t5-large'
TEXT_ENCODER_REVISION = '0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a'
MODEL_TERMS = 'Apache-2.0 repository license; upstream model-card misuse disclaimer applies.'
TEXT_ENCODER_TERMS = 'Apache-2.0'
VARIANT = 'lumina-t2music'
PROVENANCE_FILE = 'PROVENANCE.json'
FILE_PINS = {
    'music_generation/119.ckpt': (4592631803, '988e12b6ac963968a9214a5ec6a91abb1904b299639c54173a6432ea1f3631c8'),
    'maa2/maa2.ckpt': (7308070914, '7621db6654b1a96398cf20edd6bc783ba8b7d4bc074e2ac42d609f0426480f19'),
    'bigvnat/best_netG.pt': (449217313, '970ca75ee4d5ce583e9396a4534acb14971ea2b4f1c22e038f476680c868a789'),
    'bigvnat/args.yml': (682, '6b6b2ccc1b236d901195efa4341df9912a79ae08e24c348f0bb8142beefefbd1'),
}
VOCODER_CONFIG = 'bigvnat/args.yml'
TEXT_ENCODER_FILE_PINS = {
    'config.json': (662, 'bfa5beeb5a4630a97f043f071b9b5d858c842604cff5db874680f33b56090c8c'),
    'generation_config.json': (147, 'f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a'),
    'model.safetensors': (3132668804, 'a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e'),
    'special_tokens_map.json': (2201, '5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f'),
    'spiece.model': (791656, 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
    'tokenizer.json': (2424064, 'fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a'),
    'tokenizer_config.json': (2539, '5d19985330a9123285cc583fc60616d083aa9df7435812b5d8bb3e749f435d56'),
}

def variant_dir(root: Path, variant: str=VARIANT) -> Path:
    if variant != VARIANT:
        raise ValueError(f'Unknown Lumina-T2Music variant: {variant}')
    return Path(root) / variant

def text_encoder_dir(root: Path) -> Path:
    return Path(root) / 'flan-t5-large'

def _sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda : f.read(8 << 20), b''):
            d.update(block)
    return d.hexdigest()

def _linked(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, 'is_junction', None)
    if junction is not None and junction():
        return True
    try:
        return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, FileNotFoundError, OSError):
        return False

def _assert_unlinked_ancestors(path: Path) -> None:
    for candidate in (path.absolute(), *path.absolute().parents):
        if _linked(candidate):
            raise RuntimeError(f'Lumina-T2Music asset path is linked: {candidate}')

def verify_release_file(path: Path, size: int, sha256: str) -> bool:
    return path.is_file() and (not _linked(path)) and (path.stat().st_size == size) and (_sha256(path) == sha256)

def _inventory(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob('*')}

def _provenance(nonce: str) -> dict:
    return {'format': 'arrietty-lumina-t2music-assets-v1', 'publication_nonce': nonce, 'model': {'repo': MODEL_REPO, 'revision': MODEL_REVISION, 'terms': MODEL_TERMS, 'files': {n: {'size': s, 'sha256': h} for (n, (s, h)) in FILE_PINS.items()}}, 'text_encoder': {'repo': TEXT_ENCODER_REPO, 'revision': TEXT_ENCODER_REVISION, 'terms': TEXT_ENCODER_TERMS, 'directory': 'flan-t5-large', 'files': {n: {'size': s, 'sha256': h} for (n, (s, h)) in TEXT_ENCODER_FILE_PINS.items()}}, 'safe_loading': 'Verify pickle-backed checkpoints before torch.load.'}

def _read_json(path: Path) -> dict | None:
    if _linked(path) or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None

def _invalid(root: Path, pins: dict[str, tuple[int, str]], extras: set[str]) -> list[str]:
    if not root.is_dir() or _linked(root):
        return sorted(set(pins) | extras)
    expected = set(pins) | extras
    expected_dirs = {parent.as_posix() for name in expected for parent in Path(name).parents if parent != Path('.')}
    bad = {
        name
        for name in expected_dirs
        if not (root / name).is_dir() or _linked(root / name)
    }
    linked_files = set()
    for name in expected:
        for parent in (root / name).parents:
            if parent == root:
                break
            if _linked(parent):
                linked_files.add(name)
                break
    bad.update(linked_files)
    bad.update(
        name
        for name, pin in pins.items()
        if name not in linked_files and not verify_release_file(root / name, *pin)
    )
    bad.update(_inventory(root) - (expected | expected_dirs))
    return sorted(bad)

def _provenance_valid(path: Path) -> bool:
    data = _read_json(path)
    nonce = data.get('publication_nonce') if data else None
    return isinstance(nonce, str) and re.fullmatch('[0-9a-f]{32}', nonce) is not None and (data == _provenance(nonce))

def missing_lumina_t2music_checkpoints(root: Path, variant: str) -> list[str]:
    root = Path(root).absolute()
    model = variant_dir(root, variant)
    encoder = text_encoder_dir(root)
    _assert_unlinked_ancestors(model)
    _assert_unlinked_ancestors(encoder)
    missing = [f'{variant}/{n}' for n in _invalid(model, FILE_PINS, {PROVENANCE_FILE})]
    if not _provenance_valid(model / PROVENANCE_FILE):
        missing.append(f'{variant}/{PROVENANCE_FILE}')
    missing += [f'flan-t5-large/{n}' for n in _invalid(encoder, TEXT_ENCODER_FILE_PINS, set())]
    return sorted(set(missing))

def verify_lumina_t2music_assets(checkpoints_dir: Path, variant: str=VARIANT) -> dict[str, Path]:
    missing = missing_lumina_t2music_checkpoints(checkpoints_dir, variant)
    if missing:
        raise RuntimeError('Lumina-T2Music assets failed pinned integrity/completeness verification: ' + ', '.join(missing))
    target = variant_dir(checkpoints_dir, variant)
    return {'model_checkpoint': target / 'music_generation/119.ckpt', 'vae_checkpoint': target / 'maa2/maa2.ckpt', 'vocoder_checkpoint': target / 'bigvnat/best_netG.pt', 'vocoder_config': target / VOCODER_CONFIG, 'text_encoder': text_encoder_dir(checkpoints_dir)}

def _copy(repo: str, revision: str, name: str, pin: tuple[int, str], target: Path) -> None:
    returned = Path(hf_hub_download(repo_id=repo, revision=revision, filename=name, repo_type='model'))
    try:
        cached = returned.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(f'Pinned Lumina-T2Music cache path is invalid: {name}') from exc
    if cached.is_symlink() or not verify_release_file(cached, *pin):
        raise RuntimeError(f'Pinned Lumina-T2Music download mismatch: {name}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with cached.open('rb') as source, target.open('xb') as destination:
        shutil.copyfileobj(source, destination, 1 << 20)
        destination.flush()
        os.fsync(destination.fileno())
    if not verify_release_file(target, *pin):
        raise RuntimeError(f'Copied Lumina-T2Music asset mismatch: {name}')

def _owned(path: Path, identity: tuple[int, int], fd: int | None) -> bool:
    try:
        current = os.lstat(path)
        same = not _linked(path) and (current.st_dev, current.st_ino) == identity
        if fd is not None:
            same = same and (os.fstat(fd).st_dev, os.fstat(fd).st_ino) == identity
        return same and path.is_dir()
    except OSError:
        return False

def _cleanup(path: Path, marker: Path, nonce: str, identity: tuple[int, int], fd: int | None) -> None:
    if not (path.exists() or _linked(path)):
        return
    if not _owned(path, identity, fd) or (_read_json(marker) or {}).get('publication_nonce') != nonce:
        raise RuntimeError(f'Refusing to remove unowned Lumina-T2Music staging path: {path}')
    shutil.rmtree(path)

def _cleanup_initial(path: Path, marker: Path, identity: tuple[int, int], fd: int | None) -> None:
    if not _owned(path, identity, fd):
        return
    try:
        children = list(path.iterdir())
    except OSError:
        return
    if children and children != [marker]:
        return
    try:
        if marker.is_file() and (not _linked(marker)):
            marker.unlink()
        path.rmdir()
    except OSError:
        return

def download_lumina_t2music_checkpoints(root: Path, variant: str) -> dict[str, str]:
    root = Path(root).absolute()
    model = variant_dir(root, variant)
    encoder = text_encoder_dir(root)
    _assert_unlinked_ancestors(model)
    _assert_unlinked_ancestors(encoder)
    if model.exists() or encoder.exists():
        verify_lumina_t2music_assets(root, variant)
        return {'variant_dir': str(model), 'repo_id': MODEL_REPO, 'revision': MODEL_REVISION}
    root.mkdir(parents=True, exist_ok=True)
    _assert_unlinked_ancestors(model)
    nonce = uuid.uuid4().hex
    stage = root / f'.{variant}.{nonce}.partial'
    staged_model = stage / variant
    staged_encoder = stage / 'flan-t5-large'
    marker = stage / '.ownership.json'
    stage.mkdir()
    identity_stat = os.lstat(stage)
    identity = (identity_stat.st_dev, identity_stat.st_ino)
    fd = None
    if os.name != 'nt':
        fd = os.open(stage, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    try:
        try:
            marker.write_text(json.dumps({'publication_nonce': nonce}) + '\n', encoding='utf-8')
        except BaseException:
            _cleanup_initial(stage, marker, identity, fd)
            raise
        staged_model.mkdir()
        staged_encoder.mkdir()
        for (name, pin) in FILE_PINS.items():
            _copy(MODEL_REPO, MODEL_REVISION, name, pin, staged_model / name)
        for (name, pin) in TEXT_ENCODER_FILE_PINS.items():
            _copy(TEXT_ENCODER_REPO, TEXT_ENCODER_REVISION, name, pin, staged_encoder / name)
        (staged_model / PROVENANCE_FILE).write_text(json.dumps(_provenance(nonce), indent=2, sort_keys=True) + '\n', encoding='utf-8')
        if _invalid(staged_model, FILE_PINS, {PROVENANCE_FILE}) or _invalid(staged_encoder, TEXT_ENCODER_FILE_PINS, set()) or (not _provenance_valid(staged_model / PROVENANCE_FILE)):
            raise RuntimeError('Staged Lumina-T2Music inventory is invalid')
        if not _owned(stage, identity, fd):
            raise RuntimeError('Lumina-T2Music staging ownership changed before publication')
        _assert_unlinked_ancestors(model)
        _rename_noreplace(staged_encoder, encoder)
        encoder_stat = os.lstat(encoder)
        encoder_identity = (encoder_stat.st_dev, encoder_stat.st_ino)
        try:
            _rename_noreplace(staged_model, model)
        except BaseException:
            try:
                current_encoder = os.lstat(encoder)
            except OSError:
                current_encoder = None
            if current_encoder is not None and (current_encoder.st_dev, current_encoder.st_ino) == encoder_identity and (not _linked(encoder)):
                shutil.rmtree(encoder)
            raise
        verify_lumina_t2music_assets(root, variant)
    finally:
        try:
            _cleanup(stage, marker, nonce, identity, fd)
        finally:
            if fd is not None:
                os.close(fd)
    return {'variant_dir': str(model), 'repo_id': MODEL_REPO, 'revision': MODEL_REVISION}
