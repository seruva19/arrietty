"""Immutable automatic assets and bundled-source verification for EzAudio."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from importlib.resources import files
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from arrietty.assets.musicgen_style import _rename_noreplace

OPEN_REPO = "OpenSound/EzAudio"
OPEN_REVISION = "58579e864ba3220a2962d3db4e11f903272bc999"
SOURCE_COMMIT = "86f18268117dde73bb274401c610e639e4a8fae1"
SOURCE_MANIFEST_SHA256 = "9f6c1b6abe787951bd12b4af9a8084ee891dbcb8046950e750f98c178a48db70"
TEXT_REPOS = {"s3_l": "google/flan-t5-large", "s3_xl": "google/flan-t5-xl"}
TEXT_REVISIONS = {"s3_l": "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a", "s3_xl": "7d6315df2c2fb742f0f5b556879d730926ca9001"}
VARIANT_FILES = {
    "s3_l": {"model_checkpoint": "ckpts/s3/ezaudio_s3_l.pt", "model_config": "ckpts/ezaudio-l.yml"},
    "s3_xl": {"model_checkpoint": "ckpts/s3/ezaudio_s3_xl.pt", "model_config": "ckpts/ezaudio-xl.yml"},
}
SHARED_FILES = {"vae_checkpoint": "ckpts/vae/1m.pt", "vae_config": "ckpts/vae/config.json"}
PROVENANCE = "PROVENANCE.json"
_NONCE_RE = re.compile(r"[0-9a-f]{32}")

OPEN_PINS = {'README.md': (4795, '3418af8c3e44b5f68d4932866984b9b679a7e9aa988b8fdaf053341194ed62f1'),
 'ckpts/ezaudio-l.yml': (1143, '9d7f72d893a154154af95057daac6ec219b69314637438e9c33613c8c2561596'),
 'ckpts/ezaudio-xl.yml': (1141, 'e19494cca3d114e9b7e11de6dbfa6e47654ac3a5bc2391a400da67d00b09962a'),
 'ckpts/s3/ezaudio_s3_l.pt': (2387669060, 'eef9eb97ac411574c44ce3f34ce6ca034f65111923f3fdb4f75dc835db43d563'),
 'ckpts/s3/ezaudio_s3_xl.pt': (3499437603,
                               '97f0e5a2a000166dd4696d005b899321ab80ce9cda8bd912708cbc6761ea95a7'),
 'ckpts/vae/1m.pt': (183037614, '3cb13e2699fa922ce6a2b3b4f53c270ec64156e0cc3f3e3645e10cdf98b740dc'),
 'ckpts/vae/config.json': (3590, '732d5ff3dcb89db146cc535ca8e3e96ac7287e0dde2e3e23879f5dace60c8db7')}
TEXT_PINS = {'s3_l': {'README.md': (10820, 'a16c1cd524e581deea429ff4895d5822d4781df8e6f3c9ac1158d4103d4392d1'),
          'config.json': (662, 'bfa5beeb5a4630a97f043f071b9b5d858c842604cff5db874680f33b56090c8c'),
          'generation_config.json': (147, 'f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a'),
          'model.safetensors': (3132668804,
                                'a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e'),
          'special_tokens_map.json': (2201,
                                      '5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f'),
          'spiece.model': (791656, 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
          'tokenizer.json': (2424064, 'fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a'),
          'tokenizer_config.json': (2539,
                                    '5d19985330a9123285cc583fc60616d083aa9df7435812b5d8bb3e749f435d56')},
 's3_xl': {'README.md': (10747, 'c2210a137e81d30d03f2176cf6fba8132793d2f0286c38d944bd1b0122366515'),
           'config.json': (1438, 'ed9df0075dda91de9e9431f193203a3f869189e4effa3fc00cf9d41864f514ba'),
           'generation_config.json': (147,
                                      'f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a'),
           'model-00001-of-00002.safetensors': (9449619912,
                                                '99196ddfbe886e8ef860f52de979df64890edfc792c3d94ce0502991f347dd18'),
           'model-00002-of-00002.safetensors': (1949477672,
                                                'c0c677ddeb21009b6efd97146f37fc3a0396707fb5e63ade7aff64884dce9806'),
           'model.safetensors.index.json': (53032,
                                            '4af536474e3441bab3996748fcf730cd47bb4bd66842efda0acdcfdcaa7c7429'),
           'special_tokens_map.json': (2201,
                                       '5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f'),
           'spiece.model': (791656, 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
           'tokenizer.json': (2424064, 'fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a'),
           'tokenizer_config.json': (2539,
                                     'ef30e0628a2d067c5d9d02d98cbf9a2040f4a51883e5d16e1809eea548db0eff')}}
SOURCE_PINS = {'LICENSE': (1067, '1265290fd05283ade80b96e9101fc5e71ed87ed984b36993eb88a8932674b26a'),
 'src/configs/data_config.yml': (476, '96fb39e5dea66fd7ea8a65661c70ed8c6a9cd71d3d5aa7f710bcda1f6e339bb8'),
 'src/configs/ezaudio-l.yml': (1209, '99afde64d9a39022ce4f3bd668f2552ca93e38cf9f549953d3a2e0fd4b074d34'),
 'src/configs/opt_config.yml': (305, 'fd405b17d98f49e20735c1a889cc65dee924bcfaf3b21a32db31d6a7c4287703'),
 'src/dataset/audiocaps_v2.py': (4186, 'd25d7b29777737cefaebf3feac9a008891092ee44435fc8c490679683cb3447b'),
 'src/dataset/utils/tango_mix.py': (2197, '65e3cf8e1a0faa2348df83ecd4b92832b1aeac0481735230866339595b6354d0'),
 'src/dataset/utils/wav_aug.py': (3629, 'd2388ce82e5424dcc04e55be3aefe2354307392b73028de32c470589a6afcf94'),
 'src/inference.py': (7269, 'c6ae529352e658e752093ee71168d507579d08fc61d3fb8954493fcf59370a66'),
 'src/inference_controlnet.py': (5965, '6ce5ee0315756fbda4c30fd13b830b378d85cf889c04e9d6c255f8e7566b47f5'),
 'src/models/blocks.py': (8323, 'ad30ad69efb40eb426407a9a5388d0cb34024df8fbbcdd4ef318ebb4760203ed'),
 'src/models/conditioners.py': (6810, '6d2d0e171b48760e6f9a501bf5638d6bb288a419b4df8b2460e643d7260e78af'),
 'src/models/conditions/__init__.py': (42, '989884644b93595d4a0a0f8f7ae080954aef442126cc04408274552947153f0f'),
 'src/models/conditions/chroma.py': (3396, '749e65d60e3089f9fe63661a936c2ed5a0f561283d7bfe8361b2e6592f620f68'),
 'src/models/conditions/condition_wrapper.py': (1792,
                                                '1b1adfa36d2c496e07c17d905cb8d4922395eebd07a76834e6178e7e5e4a872e'),
 'src/models/conditions/energy.py': (3042, '230fd55eb8166478f902dfdacddbb9310e0a9f5a4e4a50a0079818ed80a1f7ce'),
 'src/models/conditions/mbenergy.py': (3600, 'b092cef5cf8c9731d9eca130fae34a857732eb844df8eb65ef17e20a1fe7b4ef'),
 'src/models/conditions/voice.py': (1629, 'a6c9479dcf5f39e59d45d661b305a0fb9f4c6d237d1c5f341be7e99b5cfff3ae'),
 'src/models/controlnet.py': (13103, '367b34f13b03a00a88b5b8a9f4d2f08bf4460fb7de3fff76c34e5ba4bc485d57'),
 'src/models/udit.py': (15272, '6d0949d2bed42c44347876321f97d3204a772307aab03027a20d58ff24c707ff'),
 'src/models/utils/__init__.py': (0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
 'src/models/utils/attention.py': (5407, '68437101fe8cbded9baef57375ffc9e98c4e8ee5ef5e3173bd7cd5c01e3e7862'),
 'src/models/utils/modules.py': (12334, '8fde45edba85f6af304e3b8d8b280197fe50a6be9509e602c3aa8b9f0d03014a'),
 'src/models/utils/rotary.py': (3319, '9411977556f852a8511dd16803a4aed90ca88c0ddbfad116d4439274e1fc2ba3'),
 'src/models/utils/span_mask.py': (5470, 'd56e039fb75d8782173a46576eb9c48718db18b1ebb505411cda0af6722d422b'),
 'src/models/utils/timm.py': (4131, '07fc99752889bf3a1e03dfeafa8d86ea94c989405827c18141cae98166797ccd'),
 'src/modules/autoencoder_wrapper.py': (3114, 'd66b6c2df07b8f401dbcf5107f9fbe054bbc69ec6a77a0be2a67fae568aaaa73'),
 'src/modules/clap_wrapper.py': (0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
 'src/modules/dac/__init__.py': (309, '0771946f314a03d9bad076da3afd614a0dd5ae7a4b84076574d447a0fa137161'),
 'src/modules/dac/__main__.py': (666, '94c3f738a79bdccaebfc1c92b015a46ddb9d9bbba1a41c29ef38d082b61dce6e'),
 'src/modules/dac/compare/__init__.py': (0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
 'src/modules/dac/compare/encodec.py': (1592, '1d05139a912522dd7793142f1917914187d531f3c818635979841727ffbcf704'),
 'src/modules/dac/model/__init__.py': (117, '19c5e09cc2236f7b32c3dcc4b8aaedf84e22bac100ddbd62fdd82b7bc702655b'),
 'src/modules/dac/model/base.py': (9384, '2361726838faae352f1265d514e3e2f8d978a2b278dcf66bb5799dfbd2ba7b83'),
 'src/modules/dac/model/dac.py': (11056, '4b60c1d9514d24242247d3f5f9acf65f82be2ccabb701aafcfcda88b286ca6e9'),
 'src/modules/dac/model/discriminator.py': (7056, '2fa20d5955c2402dc7ee204e1d86275074c475203b0ece97aafc934aab9ff6e1'),
 'src/modules/dac/nn/__init__.py': (63, '9c3815860820bc1ef0e10c71140c90634b9eeef2bbf2a00445763ed4552c149a'),
 'src/modules/dac/nn/layers.py': (806, 'f61aa8f12e2ee369d84d786f0ed44691ea9f83f53a38f8c4e6a409fb65bb5788'),
 'src/modules/dac/nn/loss.py': (12042, '47900c21076f850bf07fa9aa8b8a66b53613801d9ca3861867c35b3a6c8b3e70'),
 'src/modules/dac/nn/quantize.py': (9054, 'f14a4089264f2e6bb582d887e34988ce21660a44ae306fd7bdb29c4b89eff572'),
 'src/modules/dac/utils/__init__.py': (3283, 'b8eada0202a6f8a55c8b11a02a8a711c5afaa3a0c7f97f3b73e79bd3e3191b70'),
 'src/modules/dac/utils/decode.py': (2998, '8b64cc408e25f5b2dbab01cf787d456552901e887a88c8aae53ee3f6832bab17'),
 'src/modules/dac/utils/encode.py': (3117, '6052fd02ba78c37401c2b5087a8b50ea9e2be806975c317ba8534cdfc47f0f4c'),
 'src/modules/stable_vae/__init__.py': (1207, '44c7fbe3c0a7070665fc64e02f2a2823a5a073dde31de6431eb5b6123bafc012'),
 'src/modules/stable_vae/models/autoencoders.py': (27259,
                                                   '395a9c75797fa5d02f95eb062c266dd36efdb4604b4bc6e3cc9b2b6f5818af2e'),
 'src/modules/stable_vae/models/blocks.py': (11511, '6df3552fa20536f450bddc034e10b5bb193cbe59642a476619b2619bd5350207'),
 'src/modules/stable_vae/models/bottleneck.py': (9613,
                                                 '60911d9e7f0fa9ac041282aa207b621ddbd60aea779567a48668cd161a0da962'),
 'src/modules/stable_vae/models/factory.py': (6305, 'f105f50d953174c15e3b9e40ef0eb44560d506a6ae1cb8076bb09c6bcf7f0bc0'),
 'src/modules/stable_vae/models/nn/__init__.py': (63,
                                                  '9c3815860820bc1ef0e10c71140c90634b9eeef2bbf2a00445763ed4552c149a'),
 'src/modules/stable_vae/models/nn/layers.py': (797,
                                                'f38664785402d6a5bf06620de16670501831437441498f4725e026d3453173d8'),
 'src/modules/stable_vae/models/nn/loss.py': (12042,
                                              '47900c21076f850bf07fa9aa8b8a66b53613801d9ca3861867c35b3a6c8b3e70'),
 'src/modules/stable_vae/models/nn/quantize.py': (9054,
                                                  'f14a4089264f2e6bb582d887e34988ce21660a44ae306fd7bdb29c4b89eff572'),
 'src/modules/stable_vae/models/pretransforms.py': (7729,
                                                    '22c763d951a8fd327b71dc2c8d41fd621768ce207e1e0c3bd61bbb6993c6d990'),
 'src/modules/stable_vae/models/utils.py': (1505, 'f8540d03db9cd4a20dc5e06a09eac678d07f5a762f90e211cf3ef47d8e9e30ae'),
 'src/train.py': (14448, 'eb805a81566b2e01ba448a5c0585023bdf75b7dd8db4c2603707ac4272e37b52'),
 'src/utils/__init__.py': (20, 'a46f983d51b4809209eace31700cfd4bf0a7531a54733df7c25f5e3544a0c469'),
 'src/utils/utils.py': (3103, 'e887942c4ac59a2a2541436c265c44f28398d40922ae743b05c12e9682d7dc74')}

def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, "is_junction", None)
    if junction and junction():
        return True
    try:
        return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, OSError):
        return False


def _assert_unlinked(path: Path) -> None:
    path = path.absolute()
    for item in (path, *path.parents):
        if _is_link(item):
            raise RuntimeError(f"EzAudio asset path is linked: {item}")


def _valid(path: Path, pin: tuple[int, str]) -> bool:
    return path.is_file() and not _is_link(path) and path.stat().st_size == pin[0] and _sha(path) == pin[1]


def asset_root(checkpoints_dir: Path, variant: str) -> Path:
    return Path(checkpoints_dir) / variant


def _layout(variant: str) -> dict[str, tuple[str, tuple[int, str]]]:
    if variant not in VARIANT_FILES:
        raise RuntimeError(f"Unsupported EzAudio variant: {variant}")
    result = {key: (name, OPEN_PINS[name]) for key, name in {**VARIANT_FILES[variant], **SHARED_FILES}.items()}
    text_name = "flan-t5-large" if variant == "s3_l" else "flan-t5-xl"
    for name, pin in TEXT_PINS[variant].items():
        result[f"text:{name}"] = (f"{text_name}/{name}", pin)
    result["terms:README.md"] = ("terms/README.md", OPEN_PINS["README.md"])
    return result


def missing_ezaudio_assets(checkpoints_dir: Path, variant: str) -> list[str]:
    try:
        layout = _layout(variant)
        root = asset_root(checkpoints_dir, variant)
        _assert_unlinked(root)
    except RuntimeError as exc:
        return [str(exc)]
    missing = []
    for relative, pin in (entry for entry in layout.values()):
        path = root / relative
        try:
            _assert_unlinked(path)
        except RuntimeError:
            missing.append(relative)
            continue
        if not _valid(path, pin):
            missing.append(relative)
    if not (root / PROVENANCE).is_file() or _is_link(root / PROVENANCE):
        missing.append(PROVENANCE)
    return missing


def verify_ezaudio_assets(directory: Path, variant: str) -> dict[str, Path]:
    root = Path(directory)
    _assert_unlinked(root)
    layout = _layout(variant)
    invalid = []
    for relative, pin in (entry for entry in layout.values()):
        path = root / relative
        try:
            _assert_unlinked(path)
        except RuntimeError:
            invalid.append(relative)
            continue
        if not _valid(path, pin):
            invalid.append(relative)
    if invalid:
        raise RuntimeError("EzAudio assets are incomplete or invalid: " + ", ".join(invalid))
    provenance = root / PROVENANCE
    if not provenance.is_file() or _is_link(provenance):
        raise RuntimeError("EzAudio provenance is missing")
    try:
        record = json.loads(provenance.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("EzAudio provenance is invalid") from exc
    publication_nonce = record.get("publication_nonce")
    if not isinstance(publication_nonce, str) or _NONCE_RE.fullmatch(publication_nonce) is None:
        raise RuntimeError("EzAudio provenance publication nonce is invalid")
    if (record.get("format") != "arrietty-ezaudio-assets-v1"
            or record.get("variant") != variant or record.get("opensound_repo") != OPEN_REPO
            or record.get("opensound_revision") != OPEN_REVISION
            or record.get("text_repo") != TEXT_REPOS[variant]
            or record.get("text_revision") != TEXT_REVISIONS[variant]
            or record.get("source_commit") != SOURCE_COMMIT
            or record.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256):
        raise RuntimeError("EzAudio provenance identity mismatch")
    expected_files = {relative: {"bytes": pin[0], "sha256": pin[1]}
                      for relative, pin in (entry for entry in layout.values())}
    if record.get("files") != expected_files:
        raise RuntimeError("EzAudio provenance file inventory mismatch")
    entries = list(root.rglob("*"))
    if any(_is_link(path) for path in entries):
        raise RuntimeError("EzAudio published snapshot contains a linked path")
    actual_files = {path.relative_to(root).as_posix() for path in entries if path.is_file()}
    if actual_files != set(expected_files) | {PROVENANCE}:
        raise RuntimeError("EzAudio published file inventory mismatch")
    expected_directories = {
        parent.as_posix()
        for relative in (*expected_files, PROVENANCE)
        for parent in Path(relative).parents
        if parent.as_posix() != "."
    }
    actual_directories = {path.relative_to(root).as_posix() for path in entries if path.is_dir()}
    if actual_directories != expected_directories:
        raise RuntimeError("EzAudio published directory inventory mismatch")
    return {
        "model_checkpoint": root / VARIANT_FILES[variant]["model_checkpoint"],
        "model_config": root / VARIANT_FILES[variant]["model_config"],
        "vae_checkpoint": root / SHARED_FILES["vae_checkpoint"],
        "vae_config": root / SHARED_FILES["vae_config"],
        "text_encoder_snapshot": root / ("flan-t5-large" if variant == "s3_l" else "flan-t5-xl"),
        "asset_manifest": provenance,
    }


def _write_json_fsync(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and temporary.is_file() and not _is_link(temporary):
            temporary.unlink()


def _cleanup_failed_initial_marker(
    stage: Path,
    marker: Path,
    identity: tuple[int, int],
    directory_fd: int | None,
) -> None:
    try:
        current = os.lstat(stage)
        if _is_link(stage) or (current.st_dev, current.st_ino) != identity:
            return
        if directory_fd is not None:
            opened = os.fstat(directory_fd)
            if (opened.st_dev, opened.st_ino) != identity:
                return
        children = list(stage.iterdir())
        if children and children != [marker]:
            return
        if marker.exists() and marker.is_file() and not _is_link(marker):
            marker.unlink()
        stage.rmdir()
    except OSError:
        return


def _cleanup_owned_staging(
    stage: Path,
    marker: Path,
    nonce: str,
    identity: tuple[int, int],
    directory_fd: int | None,
    cleanup_allowed: bool,
) -> None:
    if not (stage.exists() or _is_link(stage)):
        return
    if not cleanup_allowed:
        return
    owned = False
    try:
        current = os.lstat(stage)
        same_directory = (current.st_dev, current.st_ino) == identity
        if directory_fd is not None:
            opened = os.fstat(directory_fd)
            same_directory = same_directory and (opened.st_dev, opened.st_ino) == identity
        if (same_directory and stage.is_dir() and not _is_link(stage)
                and marker.is_file() and not _is_link(marker)):
            record = json.loads(marker.read_text(encoding="utf-8"))
            owned = record.get("publication_nonce") == nonce
    except (OSError, UnicodeError, json.JSONDecodeError):
        pass
    if not owned:
        raise RuntimeError(f"Refusing to remove unowned EzAudio staging path: {stage}")
    shutil.rmtree(stage)


def _copy_pinned(repo: str, revision: str, name: str, pin: tuple[int, str], destination: Path,
                 cancel_requested: Any | None = None) -> None:
    if cancel_requested is not None and cancel_requested():
        raise RuntimeError("EzAudio asset download cancelled")
    returned = Path(hf_hub_download(repo_id=repo, revision=revision, filename=name, repo_type="model"))
    resolved = returned.resolve(strict=True)
    if resolved.is_symlink() or not _valid(resolved, pin):
        raise RuntimeError(f"Pinned EzAudio download mismatch: {repo}/{name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(destination.parent)
    with resolved.open("rb") as source, destination.open("xb") as target:
        shutil.copyfileobj(source, target, 1 << 20)
        target.flush()
        os.fsync(target.fileno())
    if not _valid(destination, pin):
        raise RuntimeError(f"Copied EzAudio asset mismatch: {name}")
    if cancel_requested is not None and cancel_requested():
        raise RuntimeError("EzAudio asset download cancelled")


def download_ezaudio_assets(checkpoints_dir: Path, variant: str, *,
                            cancel_requested: Any | None = None) -> dict[str, str]:
    _layout(variant)
    target = asset_root(checkpoints_dir, variant).absolute()
    _assert_unlinked(target)
    if target.exists() or target.is_symlink():
        return {key: str(value) for key, value in verify_ezaudio_assets(target, variant).items()}
    target.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(target.parent)
    nonce = uuid.uuid4().hex
    stage = target.parent / f".{target.name}.{nonce}.partial"
    stage.mkdir()
    stage_stat = os.lstat(stage)
    identity = (stage_stat.st_dev, stage_stat.st_ino)
    directory_fd = None
    if os.name != "nt":
        directory_fd = os.open(
            stage,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
    marker = stage / PROVENANCE
    try:
        _write_json_fsync(marker, {
            "format": "arrietty-ezaudio-assets-v1",
            "publication_nonce": nonce,
            "state": "staging",
        })
    except BaseException:
        try:
            _cleanup_failed_initial_marker(stage, marker, identity, directory_fd)
        finally:
            if directory_fd is not None:
                os.close(directory_fd)
        raise
    cleanup_allowed = True
    try:
        for relative in (*VARIANT_FILES[variant].values(), *SHARED_FILES.values()):
            _copy_pinned(OPEN_REPO, OPEN_REVISION, relative, OPEN_PINS[relative], stage / relative, cancel_requested)
        _copy_pinned(OPEN_REPO, OPEN_REVISION, "README.md", OPEN_PINS["README.md"],
                     stage / "terms" / "README.md", cancel_requested)
        text_name = "flan-t5-large" if variant == "s3_l" else "flan-t5-xl"
        for relative, pin in TEXT_PINS[variant].items():
            _copy_pinned(TEXT_REPOS[variant], TEXT_REVISIONS[variant], relative, pin,
                         stage / text_name / relative, cancel_requested)
        record: dict[str, Any] = {
            "format": "arrietty-ezaudio-assets-v1", "variant": variant,
            "publication_nonce": nonce,
            "opensound_repo": OPEN_REPO, "opensound_revision": OPEN_REVISION,
            "opensound_terms": "MIT", "opensound_terms_evidence": {"file": "terms/README.md", "sha256": OPEN_PINS["README.md"][1]},
            "text_repo": TEXT_REPOS[variant], "text_revision": TEXT_REVISIONS[variant], "text_terms": "Apache-2.0",
            "text_terms_evidence": {"file": f"{text_name}/README.md", "sha256": TEXT_PINS[variant]["README.md"][1]},
            "source_commit": SOURCE_COMMIT, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "files": {relative: {"bytes": pin[0], "sha256": pin[1]} for relative, pin in (entry for entry in _layout(variant).values())},
        }
        _write_json_fsync(marker, record)
        _assert_unlinked(target)
        current = os.lstat(stage)
        if _is_link(stage) or (current.st_dev, current.st_ino) != identity:
            raise RuntimeError("EzAudio staging directory ownership changed before publication")
        if directory_fd is not None:
            opened = os.fstat(directory_fd)
            if (opened.st_dev, opened.st_ino) != identity:
                raise RuntimeError("EzAudio staging descriptor identity changed")
        try:
            verify_ezaudio_assets(stage, variant)
        except BaseException:
            cleanup_allowed = False
            raise
        _rename_noreplace(stage, target)
        verified = verify_ezaudio_assets(target, variant)
    finally:
        try:
            _cleanup_owned_staging(
                stage, marker, nonce, identity, directory_fd, cleanup_allowed,
            )
        finally:
            if directory_fd is not None:
                os.close(directory_fd)
    return {key: str(value) for key, value in verified.items()}


def verify_source_dir(root: Path) -> Path:
    root = Path(root)
    manifest = root / "UPSTREAM_MANIFEST.json"
    _assert_unlinked(manifest)
    if not manifest.is_file() or _is_link(manifest) or _sha(manifest) != SOURCE_MANIFEST_SHA256:
        raise RuntimeError("Installed EzAudio source manifest is missing")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record.get("commit") != SOURCE_COMMIT:
        raise RuntimeError("Installed EzAudio source revision mismatch")
    declared = record.get("files")
    if not isinstance(declared, dict) or set(declared) != set(SOURCE_PINS):
        raise RuntimeError("Installed EzAudio source inventory mismatch")
    for name, pin in SOURCE_PINS.items():
        path = root / name
        _assert_unlinked(path)
        spec = declared[name]
        if spec.get("bytes") != pin[0] or spec.get("sha256") != pin[1] or not _valid(path, pin):
            raise RuntimeError(f"Installed EzAudio source mismatch: {name}")
    allowed = set(SOURCE_PINS) | {"__init__.py", "UPSTREAM_MANIFEST.json", "UPSTREAM_NOTICE.md"}
    entries = list(root.rglob("*"))
    if any(_is_link(path) for path in entries):
        raise RuntimeError("Installed EzAudio source contains a linked path")
    actual = {
        path.relative_to(root).as_posix()
        for path in entries
        if path.is_file() and not _is_verified_source_cache(root, path, allowed)
    }
    if actual != allowed:
        raise RuntimeError("Installed EzAudio source contains an unexpected file inventory")
    return root


_CACHE_FILE_RE = re.compile(r"(?P<stem>.+)\.cpython-\d+(?:\.opt-\d+)?\.pyc")


def _is_verified_source_cache(root: Path, path: Path, allowed: set[str]) -> bool:
    """Recognize ordinary CPython caches only when backed by a pinned source file."""
    relative = path.relative_to(root)
    if relative.parent.name != "__pycache__":
        return False
    match = _CACHE_FILE_RE.fullmatch(relative.name)
    if match is None:
        return False
    source = relative.parent.parent / f"{match.group('stem')}.py"
    return source.as_posix() in allowed


def bundled_source_dir() -> Path:
    return verify_source_dir(Path(str(files("arrietty.vendors.ezaudio"))))
