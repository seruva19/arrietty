"""Exact immutable assets for the three native AudioLDM2 variants."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from huggingface_hub import hf_hub_download

from arrietty.assets.musicldm import _assert_ancestors_unlinked, _rename_noreplace, _sha

VARIANTS = {'audioldm2-full': {'files': {'.gitattributes': (1519,
                                                 '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                              'README.md': (5376,
                                            'ea09e056e8ef02ee75eb86e8052bf3bd9b36417f2b7b3090f3b1595c1da64aed'),
                              'feature_extractor/preprocessor_config.json': (541,
                                                                             '9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753'),
                              'language_model/config.json': (902,
                                                             'dfd666349774232748f24a9fcc71c1cec577af0b9a1a18846cedbc37bbbf87bb'),
                              'language_model/model.safetensors': (497772432,
                                                                   '925012ada53083b40604540406b53570066b6d218380af45dd426fa531b875fb'),
                              'model_index.json': (805,
                                                   'b79d5e17a8ba73e1131c98daf52e9fab18f9dfa98648a13fbfe1ab79b5c0752e'),
                              'projection_model/config.json': (173,
                                                               '78d94ba74ecacd622e206e6d751810c7bebd46a70632c318ae159056f100058a'),
                              'projection_model/diffusion_pytorch_model.safetensors': (4737688,
                                                                                       '8d4d8b1233e8193c784ac7c99aed9f76b66312a9ddfe8b1bbad68fe03dd71bde'),
                              'scheduler/scheduler_config.json': (507,
                                                                  'b6d79c593aa336438b0826c5c00273e3c773283f6df0f365d1e908a291ec5367'),
                              'text_encoder/config.json': (801,
                                                           '8680493b8b6622bf44565aaa69c80a9da28be20577bba2ef14095c845fdb1d17'),
                              'text_encoder/model.safetensors': (776327432,
                                                                 'a4a47b4a637dd58e9edb7b64a06acf37328b7cc3eafb0b8a85df895cc9e45d09'),
                              'text_encoder_2/config.json': (766,
                                                             '45c375b0b91e81ff41960cac9e9c7bef294ca637fee1e3c40a8c12001190a0fd'),
                              'text_encoder_2/model.safetensors': (1364951064,
                                                                   'c1d0c8f1c739db9343c12ea4b0e3f2c97a833b3c072c251e91d97b7326fefb4e'),
                              'tokenizer/merges.txt': (456318,
                                                       '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'),
                              'tokenizer/special_tokens_map.json': (280,
                                                                    '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f'),
                              'tokenizer/tokenizer.json': (2108774,
                                                           'dc239041d98de27ffc3975473a1a23e3db4c937b23c138c38bbc66588bd247e5'),
                              'tokenizer/tokenizer_config.json': (494,
                                                                  '41a59cba3ee32bd67c4822f8a4d715b980ac7050d82fa9161f7ed1ad40817dc5'),
                              'tokenizer/vocab.json': (798293,
                                                       'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'),
                              'tokenizer_2/special_tokens_map.json': (2201,
                                                                      '5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f'),
                              'tokenizer_2/spiece.model': (791656,
                                                           'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
                              'tokenizer_2/tokenizer.json': (2422164,
                                                             'd7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335'),
                              'tokenizer_2/tokenizer_config.json': (2349,
                                                                    'a02a72019d4f2b43d4f3b438c653051f846ceab9fa71d8dbaa04aed12c62cd56'),
                              'unet/config.json': (1514,
                                                   'c5fbbbbe20b03c44e59c43176f806a28ff16c0c199f142fafb2173a50d09a23d'),
                              'unet/diffusion_pytorch_model.safetensors': (1387964784,
                                                                           '359a5ffb89a844beb2fcfac584aae2cd7cd6e87c3ab1ec4e892ef45d91db77c2'),
                              'vae/config.json': (559,
                                                  '260633c192a61d95d6d6b61ccf34ffe28957a5cee87ccf1db5bdc07ea0f50f70'),
                              'vae/diffusion_pytorch_model.safetensors': (221530308,
                                                                          '5f8ddddc5c45eddaab38a67a434e8a64486964540ba3fc248a0da7cbd599d4ad'),
                              'vocoder/config.json': (654,
                                                      'fbee5b8848af276ca526792091fa7bd7ce68941343be9accd6ca77013215c738'),
                              'vocoder/model.safetensors': (221079092,
                                                            'd9dc6513c30a5b86c2497712690c04fe74b4aa79fdab6d490b34fcb4e24c590c')},
                    'repo_id': 'cvssp/audioldm2',
                    'revision': 'c8e7e189d324425c05c4c2f81214041ef4107983',
                    'terms': 'cc-by-nc-sa-4.0',
                    'use_safetensors': True},
 'audioldm2-full-large-1150k': {'files': {'.gitattributes': (1519,
                                                             '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                                          'README.md': (5407,
                                                        '0467682d7daa00ce0a5371713295081af883c5c618f6e8444217176e2d95a568'),
                                          'feature_extractor/preprocessor_config.json': (541,
                                                                                         '9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753'),
                                          'language_model/config.json': (902,
                                                                         'dfd666349774232748f24a9fcc71c1cec577af0b9a1a18846cedbc37bbbf87bb'),
                                          'language_model/model.safetensors': (497772432,
                                                                               '350bb51cf4f23502f239009d12ce0230d166f9d3f5752196505c0a6d841a5514'),
                                          'model_index.json': (805,
                                                               'b79d5e17a8ba73e1131c98daf52e9fab18f9dfa98648a13fbfe1ab79b5c0752e'),
                                          'projection_model/config.json': (173,
                                                                           '78d94ba74ecacd622e206e6d751810c7bebd46a70632c318ae159056f100058a'),
                                          'projection_model/diffusion_pytorch_model.safetensors': (4737688,
                                                                                                   'd41d9363c1e9f7c455d1ce9d60d3c888793e295128a1bc722be96b9f5718a4ed'),
                                          'scheduler/scheduler_config.json': (507,
                                                                              'b6d79c593aa336438b0826c5c00273e3c773283f6df0f365d1e908a291ec5367'),
                                          'text_encoder/config.json': (801,
                                                                       '8680493b8b6622bf44565aaa69c80a9da28be20577bba2ef14095c845fdb1d17'),
                                          'text_encoder/model.safetensors': (776327432,
                                                                             'a4a47b4a637dd58e9edb7b64a06acf37328b7cc3eafb0b8a85df895cc9e45d09'),
                                          'text_encoder_2/config.json': (766,
                                                                         '45c375b0b91e81ff41960cac9e9c7bef294ca637fee1e3c40a8c12001190a0fd'),
                                          'text_encoder_2/model.safetensors': (1364951064,
                                                                               'c1d0c8f1c739db9343c12ea4b0e3f2c97a833b3c072c251e91d97b7326fefb4e'),
                                          'tokenizer/merges.txt': (456318,
                                                                   '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'),
                                          'tokenizer/special_tokens_map.json': (280,
                                                                                '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f'),
                                          'tokenizer/tokenizer.json': (2108774,
                                                                       'dc239041d98de27ffc3975473a1a23e3db4c937b23c138c38bbc66588bd247e5'),
                                          'tokenizer/tokenizer_config.json': (494,
                                                                              '41a59cba3ee32bd67c4822f8a4d715b980ac7050d82fa9161f7ed1ad40817dc5'),
                                          'tokenizer/vocab.json': (798293,
                                                                   'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'),
                                          'tokenizer_2/special_tokens_map.json': (2201,
                                                                                  '5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f'),
                                          'tokenizer_2/spiece.model': (791656,
                                                                       'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
                                          'tokenizer_2/tokenizer.json': (2422164,
                                                                         'd7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335'),
                                          'tokenizer_2/tokenizer_config.json': (2349,
                                                                                'a02a72019d4f2b43d4f3b438c653051f846ceab9fa71d8dbaa04aed12c62cd56'),
                                          'unet/config.json': (1562,
                                                               '973744c4fbd99018233df31b20c3f42160b7b6e81762448ab7a06f91f1b0b96e'),
                                          'unet/diffusion_pytorch_model.safetensors': (2872468672,
                                                                                       'c58b1585fc87e9fb31cb16e049100c3626685ab418a4a1f48a370713f0131d13'),
                                          'vae/config.json': (558,
                                                              '5a90fafaac1c66a662c1dc8f0b103384d6df628d616ff44b74514a18ea075aee'),
                                          'vae/diffusion_pytorch_model.safetensors': (221530308,
                                                                                      '5f8ddddc5c45eddaab38a67a434e8a64486964540ba3fc248a0da7cbd599d4ad'),
                                          'vocoder/config.json': (654,
                                                                  'fbee5b8848af276ca526792091fa7bd7ce68941343be9accd6ca77013215c738'),
                                          'vocoder/model.safetensors': (221079092,
                                                                        'd9dc6513c30a5b86c2497712690c04fe74b4aa79fdab6d490b34fcb4e24c590c')},
                                'repo_id': 'cvssp/audioldm2-large',
                                'revision': '4b0b875a9e0c5305dfc917da808584e50e1c7ed4',
                                'terms': 'cc-by-nc-sa-4.0',
                                'use_safetensors': True},
 'audioldm2-music-665k': {'files': {'.gitattributes': (1519,
                                                       '11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361'),
                                    'README.md': (5435,
                                                  '3d0699096c0926c8044a0656c259229d1d39dc884a8e6fb518d27555764b1136'),
                                    'feature_extractor/preprocessor_config.json': (541,
                                                                                   '9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753'),
                                    'language_model/config.json': (902,
                                                                   'dfd666349774232748f24a9fcc71c1cec577af0b9a1a18846cedbc37bbbf87bb'),
                                    'language_model/model.safetensors': (497772432,
                                                                         '8c57787555e1feb378e69e676a9d4f384363150dee6eeef390c47c1a5a99525d'),
                                    'model_index.json': (805,
                                                         'b79d5e17a8ba73e1131c98daf52e9fab18f9dfa98648a13fbfe1ab79b5c0752e'),
                                    'projection_model/config.json': (173,
                                                                     '78d94ba74ecacd622e206e6d751810c7bebd46a70632c318ae159056f100058a'),
                                    'projection_model/diffusion_pytorch_model.safetensors': (4737688,
                                                                                             '2d58536f307aec6d114f8017c0c0e46762a35bce76f418f8ff7cee0c68ebc8f8'),
                                    'scheduler/scheduler_config.json': (507,
                                                                        'b6d79c593aa336438b0826c5c00273e3c773283f6df0f365d1e908a291ec5367'),
                                    'text_encoder/config.json': (801,
                                                                 '8680493b8b6622bf44565aaa69c80a9da28be20577bba2ef14095c845fdb1d17'),
                                    'text_encoder/model.safetensors': (776327432,
                                                                       'a4a47b4a637dd58e9edb7b64a06acf37328b7cc3eafb0b8a85df895cc9e45d09'),
                                    'text_encoder_2/config.json': (766,
                                                                   '45c375b0b91e81ff41960cac9e9c7bef294ca637fee1e3c40a8c12001190a0fd'),
                                    'text_encoder_2/model.safetensors': (1364951064,
                                                                         'c1d0c8f1c739db9343c12ea4b0e3f2c97a833b3c072c251e91d97b7326fefb4e'),
                                    'tokenizer/merges.txt': (456318,
                                                             '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'),
                                    'tokenizer/special_tokens_map.json': (280,
                                                                          '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f'),
                                    'tokenizer/tokenizer.json': (2108774,
                                                                 'dc239041d98de27ffc3975473a1a23e3db4c937b23c138c38bbc66588bd247e5'),
                                    'tokenizer/tokenizer_config.json': (494,
                                                                        '41a59cba3ee32bd67c4822f8a4d715b980ac7050d82fa9161f7ed1ad40817dc5'),
                                    'tokenizer/vocab.json': (798293,
                                                             'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'),
                                    'tokenizer_2/special_tokens_map.json': (2201,
                                                                            '5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f'),
                                    'tokenizer_2/spiece.model': (791656,
                                                                 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
                                    'tokenizer_2/tokenizer.json': (2422164,
                                                                   'd7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335'),
                                    'tokenizer_2/tokenizer_config.json': (2349,
                                                                          'a02a72019d4f2b43d4f3b438c653051f846ceab9fa71d8dbaa04aed12c62cd56'),
                                    'unet/config.json': (1514,
                                                         'c5fbbbbe20b03c44e59c43176f806a28ff16c0c199f142fafb2173a50d09a23d'),
                                    'unet/diffusion_pytorch_model.safetensors': (1387964784,
                                                                                 'c7c710e8f17631b6b04dd7d987a906a4ed26f7a699f7a50c11e90910958b081a'),
                                    'vae/config.json': (559,
                                                        '260633c192a61d95d6d6b61ccf34ffe28957a5cee87ccf1db5bdc07ea0f50f70'),
                                    'vae/diffusion_pytorch_model.safetensors': (221530308,
                                                                                '5f8ddddc5c45eddaab38a67a434e8a64486964540ba3fc248a0da7cbd599d4ad'),
                                    'vocoder/config.json': (654,
                                                            'fbee5b8848af276ca526792091fa7bd7ce68941343be9accd6ca77013215c738'),
                                    'vocoder/model.safetensors': (221079092,
                                                                  'd9dc6513c30a5b86c2497712690c04fe74b4aa79fdab6d490b34fcb4e24c590c')},
                          'repo_id': 'cvssp/audioldm2-music',
                          'revision': '0019cb0bd4d314accff72aee1c3abd6f22929ba5',
                          'terms': 'cc-by-nc-sa-4.0',
                          'use_safetensors': True}}
PROVENANCE_FILE = "arrietty-audioldm2-assets.json"
_COMPONENT_DIRS = ("feature_extractor", "language_model", "projection_model", "scheduler", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "unet", "vae", "vocoder")


def variant_spec(variant: str) -> dict[str, object]:
    try:
        return VARIANTS[variant]
    except KeyError as exc:
        raise ValueError(f"Unsupported exact AudioLDM2 variant: {variant}") from exc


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


def missing_audioldm2_assets(root: Path, variant: str) -> list[str]:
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


def verify_audioldm2_assets(directory: Path, variant: str) -> None:
    spec = variant_spec(variant)
    files = spec["files"]
    assert isinstance(files, dict)
    directory = Path(directory)
    _assert_layout_unlinked(directory)
    invalid = [name for name, pin in files.items() if not directory.is_dir() or not _valid(directory / name, pin)]
    if invalid:
        raise RuntimeError("AudioLDM2 snapshot is incomplete or invalid: " + ", ".join(invalid))


def download_audioldm2_assets(root: Path, variant: str) -> dict[str, str]:
    spec = variant_spec(variant)
    files = spec["files"]
    assert isinstance(files, dict)
    target = (Path(root) / variant).absolute()
    _assert_ancestors_unlinked(target)
    if target.exists() or target.is_symlink():
        verify_audioldm2_assets(target, variant)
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
                raise RuntimeError(f"Pinned AudioLDM2 cache path is invalid: {name}") from exc
            if cached.is_symlink() or not _valid(cached, pin):
                raise RuntimeError(f"Pinned AudioLDM2 download mismatch: {name}")
            output = stage / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with cached.open("rb") as source, output.open("xb") as destination:
                shutil.copyfileobj(source, destination, 1 << 20)
                destination.flush()
                os.fsync(destination.fileno())
            if not _valid(output, pin):
                raise RuntimeError(f"Copied AudioLDM2 asset mismatch: {name}")
        marker.write_text(json.dumps({
            "format": "arrietty-audioldm2-assets-v1", "nonce": nonce,
            "variant": variant, "repo_id": spec["repo_id"], "revision": spec["revision"],
            "terms": spec["terms"],
            "terms_evidence": {"file": "README.md", "sha256": files["README.md"][1]},
            "use_safetensors": spec["use_safetensors"],
            "files": {name: {"bytes": pin[0], "sha256": pin[1]} for name, pin in files.items()},
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _rename_noreplace(stage, target)
        verify_audioldm2_assets(target, variant)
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
                raise RuntimeError(f"Refusing to remove unowned AudioLDM2 staging path: {stage}")
            shutil.rmtree(stage)
    return {"variant": str(target), "repo_id": str(spec["repo_id"]), "revision": str(spec["revision"])}
