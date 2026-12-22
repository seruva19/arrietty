"""Exact immutable assets for the native MusicLDM Diffusers pipeline."""
from __future__ import annotations
import hashlib, json, os, shutil, stat, uuid
from pathlib import Path
from huggingface_hub import hf_hub_download
from arrietty.assets.musicgen_style import _rename_noreplace
REPO_ID = 'ircam-reach/musicldm'
REVISION = 'b8135e32e6b85e752c513d2e2ad44269e46024f7'
TERMS = 'cc-by-nc-sa-4.0'
FILE_PINS = {
    '.gitattributes': (1519, '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
    'README.md': (4977, '3e768f356626aad5769c6966c858da0bf703161f8876c2d0045817c7dbd0c0ef'),
    'feature_extractor/preprocessor_config.json': (541, '9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753'),
    'model_index.json': (521, '0b11c3f0bbf45f52bccfb60e0d1c0201a03f6148cc27558a52cbeaaf25ad54e7'),
    'scheduler/scheduler_config.json': (507, 'b6d79c593aa336438b0826c5c00273e3c773283f6df0f365d1e908a291ec5367'),
    'text_encoder/config.json': (801, '8680493b8b6622bf44565aaa69c80a9da28be20577bba2ef14095c845fdb1d17'),
    'text_encoder/model.safetensors': (776327432, 'ae69f555e7f1a2333b8e684c9fa8233f44a47bbadf76d484f941b74f74d2753d'),
    'tokenizer/merges.txt': (456318, '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'),
    'tokenizer/special_tokens_map.json': (280, '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f'),
    'tokenizer/tokenizer.json': (2108774, 'dc239041d98de27ffc3975473a1a23e3db4c937b23c138c38bbc66588bd247e5'),
    'tokenizer/tokenizer_config.json': (494, '41a59cba3ee32bd67c4822f8a4d715b980ac7050d82fa9161f7ed1ad40817dc5'),
    'tokenizer/vocab.json': (798293, 'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'),
    'unet/config.json': (1736, 'c33dd6f492a1645f761d3c73b00d84fc2bdb8f61d4db65cb075b2e4bcaa6e68f'),
    'unet/diffusion_pytorch_model.safetensors': (740228912, '853d0ef1d61cbf5d682872322ea8b761ba3d2f85bfbccd58363bd6b2f837268f'),
    'vae/config.json': (558, '0582bd9414e6f56234d8fe8c0ee356543341dfda54eea16ac93afaa7b88a30cc'),
    'vae/diffusion_pytorch_model.safetensors': (221530308, '16e0c6c7c34e459c19500cc15cf538e6331db14969ea15917caa9b0966e44fd4'),
    'vocoder/config.json': (654, 'fbee5b8848af276ca526792091fa7bd7ce68941343be9accd6ca77013215c738'),
    'vocoder/model.safetensors': (221079092, '96d71d2d13cb853f00f4f382fc1b338649ff458ee791c862443842a2223e7547'),
}
PROVENANCE_FILE = 'arrietty-musicldm-assets.json'

def model_dir(root: Path) -> Path:
    return Path(root) / 'musicldm'

def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, 'is_junction', None)
    if junction and junction():
        return True
    try:
        return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, OSError):
        return False

def _assert_unlinked(path: Path) -> None:
    if _is_link(path):
        raise RuntimeError(f'MusicLDM asset path is linked: {path}')

def _assert_ancestors_unlinked(path: Path) -> None:
    path = path.absolute()
    for candidate in (path, *path.parents):
        _assert_unlinked(candidate)

def _assert_layout_unlinked(directory: Path) -> None:
    _assert_ancestors_unlinked(directory)
    for name in ('feature_extractor', 'scheduler', 'text_encoder', 'tokenizer', 'unet', 'vae', 'vocoder'):
        path = directory / name
        _assert_ancestors_unlinked(path)

def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda : f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def _valid(path: Path, pin: tuple[int, str]) -> bool:
    return path.is_file() and (not path.is_symlink()) and (path.stat().st_size == pin[0]) and (_sha(path) == pin[1])

def missing_musicldm_checkpoints(root: Path) -> list[str]:
    d = model_dir(root)
    try:
        _assert_layout_unlinked(d)
    except RuntimeError:
        return [f'musicldm/{n}' for n in FILE_PINS]
    if not d.is_dir():
        return [f'musicldm/{n}' for n in FILE_PINS]
    return [f'musicldm/{n}' for (n, p) in FILE_PINS.items() if not _valid(d / n, p)]

def verify_musicldm_assets(directory: Path) -> None:
    d = Path(directory)
    _assert_layout_unlinked(d)
    invalid = [n for (n, p) in FILE_PINS.items() if not d.is_dir() or not _valid(d / n, p)]
    if invalid:
        raise RuntimeError('MusicLDM snapshot is incomplete or invalid: ' + ', '.join(invalid))

def download_musicldm_checkpoints(root: Path) -> dict[str, str]:
    target = model_dir(root).absolute()
    _assert_ancestors_unlinked(target)
    if target.exists() or target.is_symlink():
        verify_musicldm_assets(target)
        return {'model': str(target), 'revision': REVISION}
    target.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex
    stage = target.parent / f'.{target.name}.{nonce}.partial'
    stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    marker = stage / PROVENANCE_FILE
    try:
        marker.write_text(json.dumps({'nonce': nonce, 'state': 'staging'}) + '\n')
        for (name, pin) in FILE_PINS.items():
            returned = Path(hf_hub_download(repo_id=REPO_ID, revision=REVISION, filename=name, repo_type='model'))
            try:
                cached = returned.resolve(strict=True)
            except OSError as exc:
                raise RuntimeError(f'Pinned MusicLDM cache path is invalid: {name}') from exc
            if cached.is_symlink() or not _valid(cached, pin):
                raise RuntimeError(f'Pinned MusicLDM download mismatch: {name}')
            out = stage / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with cached.open('rb') as source, out.open('xb') as destination:
                shutil.copyfileobj(source, destination, 1 << 20)
                destination.flush()
                os.fsync(destination.fileno())
            if not _valid(out, pin):
                raise RuntimeError(f'Copied MusicLDM asset mismatch: {name}')
        marker.write_text(json.dumps({'format': 'arrietty-musicldm-assets-v1', 'nonce': nonce, 'repo_id': REPO_ID, 'revision': REVISION, 'terms': TERMS, 'terms_evidence': {'file': 'README.md', 'sha256': FILE_PINS['README.md'][1]}, 'files': {n: {'bytes': p[0], 'sha256': p[1]} for (n, p) in FILE_PINS.items()}}, indent=2, sort_keys=True) + '\n')
        _rename_noreplace(stage, target)
        verify_musicldm_assets(target)
    finally:
        if stage.exists() or stage.is_symlink():
            same_identity = False
            try:
                stat = os.lstat(stage)
                same_identity = (stat.st_dev, stat.st_ino) == identity and (not stage.is_symlink())
                owned = same_identity and marker.is_file() and (not marker.is_symlink()) and (json.loads(marker.read_text()).get('nonce') == nonce)
            except (OSError, UnicodeError, json.JSONDecodeError):
                owned = False
            if not owned and same_identity:
                try:
                    owned = all((path == marker for path in stage.iterdir()))
                except OSError:
                    owned = False
            if not owned:
                raise RuntimeError(f'Refusing to remove unowned MusicLDM staging path: {stage}')
            shutil.rmtree(stage)
    return {'model': str(target), 'revision': REVISION}
