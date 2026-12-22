"""Exact immutable assets for the three native AudioLDM variants."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from huggingface_hub import hf_hub_download

from arrietty.assets.musicldm import _assert_ancestors_unlinked, _rename_noreplace, _sha

VARIANTS = {'audioldm-s-full-v2': {'repo_id': 'cvssp/audioldm-s-full-v2',
                        'revision': 'feeb3d14203495a4b6ac0893cbdedb2159b4819c',
                        'terms': 'cc-by-nc-sa-4.0',
                        'use_safetensors': True,
                        'files': {'.gitattributes': (1477,
                                                     'db7c0371f46f0840b8f25794c1e3321c9b5820a8cb6ba9694a46fc64b8fae5a6'),
                                  'README.md': (4485,
                                                'a419b5904b79f3e60cfaca53017567f14ceb180fad3b9374b387da8445b1b4a8'),
                                  'model_index.json': (462,
                                                       '66f90a3cc3640a52739671cf91b9b09ba8ac706b0dc0101c015d1ffbe700e0bf'),
                                  'scheduler/scheduler_config.json': (439,
                                                                      '8a20af1fe8c736b49c9e973e1c97b7d0f77221eadbab60320a623f7d6adac081'),
                                  'text_encoder/config.json': (843,
                                                               'dec4be062bf66fc27e63631766df669cc6667f956c54edaa51b4b5463d95f1ea'),
                                  'tokenizer/merges.txt': (456356,
                                                           'fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862'),
                                  'tokenizer/special_tokens_map.json': (280,
                                                                        '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f'),
                                  'tokenizer/tokenizer.json': (2108746,
                                                               '77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729'),
                                  'tokenizer/tokenizer_config.json': (424,
                                                                      '09b4ccdfb7bbbd10cbdb995d3f56a8bccc333643d145a9cd5af408c0d33e3631'),
                                  'tokenizer/vocab.json': (798293,
                                                           'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'),
                                  'unet/config.json': (1300,
                                                       'ba61a2d78df750b7f646f38854d253a7d4fb72b0ea04ce177cc6628ee0ac89bc'),
                                  'vae/config.json': (534,
                                                      '8d59926a140f7c5bb7b208c43234887d756e7fcc89bb3c942eb156d887d42417'),
                                  'vocoder/config.json': (654,
                                                          '225e7d9c5a6c8900292882766c0cb1431b3d95524a2cd5d578cf3d4b0ad63b9c'),
                                  'text_encoder/model.safetensors': (501241456,
                                                                     'c92b5a2bee69ff5dd05820d9e0a5cddbc9c9b9dd19a6cb3214f0cf4f29a4d1b0'),
                                  'unet/diffusion_pytorch_model.safetensors': (740228912,
                                                                               'fc30d5b5a3bb8d08672736efb1fff10755ba7024dace39b2dcb579a105aa2a5a'),
                                  'vae/diffusion_pytorch_model.safetensors': (221530316,
                                                                              '42f64f7565b23eabde68c9694e39f18b8bba5f7a14f477e7ed4b51e0ea7de8a5'),
                                  'vocoder/model.safetensors': (221079092,
                                                                'd9dc6513c30a5b86c2497712690c04fe74b4aa79fdab6d490b34fcb4e24c590c')}},
 'audioldm-m-full': {'repo_id': 'cvssp/audioldm-m-full',
                     'revision': 'af776f973dbb56a13f3713267131fc6dd972b405',
                     'terms': 'cc-by-nc-sa-4.0',
                     'use_safetensors': True,
                     'files': {'.gitattributes': (1477,
                                                  'db7c0371f46f0840b8f25794c1e3321c9b5820a8cb6ba9694a46fc64b8fae5a6'),
                               'README.md': (4487, '073678158e3bcc2cee1dc87367d826aee9472f56ec677ad993439c1b6691bd16'),
                               'model_index.json': (462,
                                                    '66f90a3cc3640a52739671cf91b9b09ba8ac706b0dc0101c015d1ffbe700e0bf'),
                               'scheduler/scheduler_config.json': (439,
                                                                   '8a20af1fe8c736b49c9e973e1c97b7d0f77221eadbab60320a623f7d6adac081'),
                               'text_encoder/config.json': (843,
                                                            'dec4be062bf66fc27e63631766df669cc6667f956c54edaa51b4b5463d95f1ea'),
                               'tokenizer/merges.txt': (456356,
                                                        'fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862'),
                               'tokenizer/special_tokens_map.json': (280,
                                                                     '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f'),
                               'tokenizer/tokenizer.json': (2108746,
                                                            '77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729'),
                               'tokenizer/tokenizer_config.json': (424,
                                                                   '09b4ccdfb7bbbd10cbdb995d3f56a8bccc333643d145a9cd5af408c0d33e3631'),
                               'tokenizer/vocab.json': (798293,
                                                        'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'),
                               'unet/config.json': (1300,
                                                    'f0c58b72902b998776426fd2236dbb879745bb108b6c5bc3f83f80d175003f4d'),
                               'vae/config.json': (534,
                                                   '9463a997590eb3b6f64c37d37458288ee9cdd1e7c9d6d7212bd90f6f47622200'),
                               'vocoder/config.json': (654,
                                                       '225e7d9c5a6c8900292882766c0cb1431b3d95524a2cd5d578cf3d4b0ad63b9c'),
                               'text_encoder/model.safetensors': (501241456,
                                                                  'ad7cf108002ef1517c08b65916510f9c233dfd8f95b8b9806ab85c06c558b24a'),
                               'unet/diffusion_pytorch_model.safetensors': (1663901744,
                                                                            'cf7376697c31e9a4fcb717a1debd23a12022509ac7a3b4a826ed02fd539d2973'),
                               'vae/diffusion_pytorch_model.safetensors': (221530316,
                                                                           '42f64f7565b23eabde68c9694e39f18b8bba5f7a14f477e7ed4b51e0ea7de8a5'),
                               'vocoder/model.safetensors': (221079092,
                                                             'd9dc6513c30a5b86c2497712690c04fe74b4aa79fdab6d490b34fcb4e24c590c')}},
 'audioldm-l-full': {'repo_id': 'cvssp/audioldm-l-full',
                     'revision': '26aec6fc5bb4f855a11e8357e0d69c8dc9d0ab95',
                     'terms': 'cc-by-nc-sa-4.0',
                     'use_safetensors': False,
                     'files': {'.gitattributes': (1477,
                                                  'db7c0371f46f0840b8f25794c1e3321c9b5820a8cb6ba9694a46fc64b8fae5a6'),
                               'README.md': (4480, 'a8bbf253c99773d904402e6d747990af7cff4ac404a2e95e4eb1406d0a6aaffe'),
                               'model_index.json': (462,
                                                    '66f90a3cc3640a52739671cf91b9b09ba8ac706b0dc0101c015d1ffbe700e0bf'),
                               'scheduler/scheduler_config.json': (439,
                                                                   '8a20af1fe8c736b49c9e973e1c97b7d0f77221eadbab60320a623f7d6adac081'),
                               'text_encoder/config.json': (843,
                                                            'dec4be062bf66fc27e63631766df669cc6667f956c54edaa51b4b5463d95f1ea'),
                               'tokenizer/merges.txt': (456356,
                                                        'fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862'),
                               'tokenizer/special_tokens_map.json': (280,
                                                                     '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f'),
                               'tokenizer/tokenizer.json': (2108746,
                                                            '77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729'),
                               'tokenizer/tokenizer_config.json': (424,
                                                                   '09b4ccdfb7bbbd10cbdb995d3f56a8bccc333643d145a9cd5af408c0d33e3631'),
                               'tokenizer/vocab.json': (798293,
                                                        'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'),
                               'unet/config.json': (1302,
                                                    '3391ddaaa1b6b237d55c55de4a9f03d033a1bf57b2693e94cc0d413b65c78551'),
                               'vae/config.json': (534,
                                                   'ae00b9f8e7ad258231b1f3225009968657d8837183a891c0c79da36e72fa092f'),
                               'vocoder/config.json': (654,
                                                       '225e7d9c5a6c8900292882766c0cb1431b3d95524a2cd5d578cf3d4b0ad63b9c'),
                               'text_encoder/pytorch_model.bin': (501284353,
                                                                  '0292e65e99024f2d21f0a59b718f0e4914546e4287e2dabdd2d7e4a95c169f7b'),
                               'unet/diffusion_pytorch_model.bin': (2956840221,
                                                                    '060bbc49e8afc88664d6871ef0dd465fc2788226a07315ab2d114b5c0ee6d8a5'),
                               'vae/diffusion_pytorch_model.bin': (221586505,
                                                                   'e3fc8ccecb1849c8a23cd4f9dd959eb7aaa203cc010386288418dbc551cdaaf7'),
                               'vocoder/pytorch_model.bin': (221120349,
                                                             'f9fbefc2b31c85d1dabe98e53d09ac88039af411162a7e641040a9c2b5f62364')}}}
PROVENANCE_FILE = "arrietty-audioldm-assets.json"
_COMPONENT_DIRS = ("scheduler", "text_encoder", "tokenizer", "unet", "vae", "vocoder")


def variant_spec(variant: str) -> dict[str, object]:
    try:
        return VARIANTS[variant]
    except KeyError as exc:
        raise ValueError(f"Unsupported exact AudioLDM variant: {variant}") from exc


def _valid(path: Path, pin: tuple[int, str]) -> bool:
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == pin[0]
        and _sha(path) == pin[1]
    )


def _assert_layout_unlinked(directory: Path) -> None:
    _assert_ancestors_unlinked(directory)
    for name in _COMPONENT_DIRS:
        _assert_ancestors_unlinked(directory / name)


def missing_audioldm_assets(root: Path, variant: str) -> list[str]:
    spec = variant_spec(variant)
    directory = Path(root) / variant
    files = spec["files"]
    assert isinstance(files, dict)
    try:
        _assert_layout_unlinked(directory)
    except RuntimeError:
        return [f"{variant}/{name}" for name in files]
    if not directory.is_dir():
        return [f"{variant}/{name}" for name in files]
    return [f"{variant}/{name}" for name, pin in files.items() if not _valid(directory / name, pin)]


def verify_audioldm_assets(directory: Path, variant: str) -> None:
    spec = variant_spec(variant)
    files = spec["files"]
    assert isinstance(files, dict)
    directory = Path(directory)
    _assert_layout_unlinked(directory)
    invalid = [name for name, pin in files.items() if not directory.is_dir() or not _valid(directory / name, pin)]
    if invalid:
        raise RuntimeError("AudioLDM snapshot is incomplete or invalid: " + ", ".join(invalid))


def download_audioldm_assets(root: Path, variant: str) -> dict[str, str]:
    spec = variant_spec(variant)
    files = spec["files"]
    assert isinstance(files, dict)
    target = (Path(root) / variant).absolute()
    _assert_ancestors_unlinked(target)
    if target.exists() or target.is_symlink():
        verify_audioldm_assets(target, variant)
        return {"variant": str(target), "repo_id": str(spec["repo_id"]), "revision": str(spec["revision"])}

    target.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex
    stage = target.parent / f".{target.name}.{nonce}.partial"
    stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    marker = stage / PROVENANCE_FILE
    try:
        marker.write_text(json.dumps({"nonce": nonce, "state": "staging"}) + "\n", encoding="utf-8")
        for name, pin in files.items():
            returned = Path(hf_hub_download(
                repo_id=str(spec["repo_id"]), revision=str(spec["revision"]),
                filename=name, repo_type="model",
            ))
            try:
                cached = returned.resolve(strict=True)
            except OSError as exc:
                raise RuntimeError(f"Pinned AudioLDM cache path is invalid: {name}") from exc
            if cached.is_symlink() or not _valid(cached, pin):
                raise RuntimeError(f"Pinned AudioLDM download mismatch: {name}")
            output = stage / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with cached.open("rb") as source, output.open("xb") as destination:
                shutil.copyfileobj(source, destination, 1 << 20)
                destination.flush()
                os.fsync(destination.fileno())
            if not _valid(output, pin):
                raise RuntimeError(f"Copied AudioLDM asset mismatch: {name}")
        marker.write_text(json.dumps({
            "format": "arrietty-audioldm-assets-v1", "nonce": nonce,
            "variant": variant, "repo_id": spec["repo_id"], "revision": spec["revision"],
            "terms": spec["terms"],
            "terms_evidence": {"file": "README.md", "sha256": files["README.md"][1]},
            "use_safetensors": spec["use_safetensors"],
            "files": {name: {"bytes": pin[0], "sha256": pin[1]} for name, pin in files.items()},
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _rename_noreplace(stage, target)
        verify_audioldm_assets(target, variant)
    finally:
        if stage.exists() or stage.is_symlink():
            same_identity = False
            owned = False
            try:
                current = os.lstat(stage)
                same_identity = (current.st_dev, current.st_ino) == identity and not stage.is_symlink()
                owned = (
                    same_identity and marker.is_file() and not marker.is_symlink()
                    and json.loads(marker.read_text(encoding="utf-8")).get("nonce") == nonce
                )
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass
            if not owned and same_identity:
                try:
                    owned = all(path == marker for path in stage.iterdir())
                except OSError:
                    pass
            if not owned:
                raise RuntimeError(f"Refusing to remove unowned AudioLDM staging path: {stage}")
            shutil.rmtree(stage)
    return {"variant": str(target), "repo_id": str(spec["repo_id"]), "revision": str(spec["revision"])}
