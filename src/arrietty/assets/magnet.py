"""Exact immutable MAGNeT and local T5 assets."""
from __future__ import annotations
import json
import os
import shutil
import uuid
from pathlib import Path
from huggingface_hub import hf_hub_download
from arrietty.assets.musicldm import _assert_ancestors_unlinked, _rename_noreplace, _sha
T5 = ('google-t5/t5-base',
 'a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1',
 {'.gitattributes': (537, '9cb6af9979ddc57566b17a283ee7e56957066c3646b3ca2b2d8f23646c51b02e'),
  'README.md': (8477, 'c43c23f205b6839a6adb10f0757265f76c1c6f96b7793a4e53582d3a61cbfb23'),
  'config.json': (1208, '46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033'),
  'generation_config.json': (147,
                             'f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a'),
  'model.safetensors': (891646390,
                        'a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4'),
  'spiece.model': (791656, 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
  'tokenizer.json': (1389353, 'd2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066')})
MODELS = {'magnet-small-10secs': ('facebook/magnet-small-10secs',
                         '2c9084771bd2e83c5c7e36303e24550da30da8e0',
                         840844851,
                         '0594e551ed9c40464b5918f5ddcce348e491e912e61d69f4d5d64d4ddd1a6ade'),
 'magnet-medium-10secs': ('facebook/magnet-medium-10secs',
                          '3a112c2c343d839b45137cf30be63dec09c3a237',
                          3677670163,
                          '6a7ed21fdfaf6360a71d70adea45ad48a034ce94fb38df047d1e4edafad59ae0'),
 'magnet-small-30secs': ('facebook/magnet-small-30secs',
                         '7d62a3ef839d51abb5f087ac72732d6f45301460',
                         840844851,
                         '965b4d537d691483918ccc6d97e738c0177191900c2e2cd3272d29fa3c9a44d0'),
 'magnet-medium-30secs': ('facebook/magnet-medium-30secs',
                          '2559c5978450f62782cf1d17826d384fb93fb64b',
                          3677670163,
                          '9bc89122b640f11394f51e6e77b4194d57da328ae81b2301ee316de916dbf4c5')}
COMP = (236003715, '91598c7da3d183eb8e0cc19cbbdc4f64f2d0c53069f9c8aa84185d0e33873c67')
READMES = {'magnet-small-10secs': (10693, 'e7fba2ce044a85fdcff253fa250e661044d9071d6f5033e5eab3f2ca42ce16e4'),
 'magnet-medium-10secs': (10694,
                          '7ca1af9bf0b7cb90ced093d9128ff42b50a903f992553118d963009f59542915'),
 'magnet-small-30secs': (10693, '0776242b5adc550a26082f01133f248fb817151f07f31c456a7b70038fee18dd'),
 'magnet-medium-30secs': (10695,
                          '85f191c1d886dc8e907986a100f0415751cb86479d18268d2cfacd614b5fd6db')}

def pins(variant: str) -> dict[str, tuple[int, str]]:
    if variant not in MODELS:
        raise ValueError(f"Unsupported MAGNeT variant: {variant}")
    return {
        "README.md": READMES[variant],
        "state_dict.bin": (MODELS[variant][2], MODELS[variant][3]),
        "compression_state_dict.bin": COMP,
        **{f"t5-base/{name}": pin for name, pin in T5[2].items()},
    }

def _valid(path: Path, pin: tuple[int, str]) -> bool:
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == pin[0]
        and _sha(path) == pin[1]
    )

def missing_magnet_assets(root: Path, variant: str) -> list[str]:
    try:
        _assert_ancestors_unlinked(root)
        _assert_ancestors_unlinked(Path(root) / "t5-base")
        return [
            f"{variant}/{name}"
            for name, pin in pins(variant).items()
            if not _valid(Path(root) / name, pin)
        ]
    except RuntimeError:
        return [f"{variant}/{name}" for name in pins(variant)]

def verify_magnet_assets(root: Path, variant: str) -> None:
    missing = missing_magnet_assets(root, variant)
    if missing:
        raise RuntimeError("MAGNeT snapshot is incomplete or invalid: " + ", ".join(missing))

def download_magnet_assets(root: Path, variant: str) -> dict[str, str]:
    inventory = pins(variant)
    root = Path(root).absolute()
    _assert_ancestors_unlinked(root)
    if root.exists() or root.is_symlink():
        verify_magnet_assets(root, variant)
        return {"variant": str(root)}
    root.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex
    stage = root.parent / f".{root.name}.{nonce}.partial"
    stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    marker = stage / 'arrietty-magnet-assets.json'
    try:
        marker.write_text(json.dumps({"nonce": nonce}) + "\n")
        downloads = [
            (
                MODELS[variant][0],
                MODELS[variant][1],
                {
                    "README.md": READMES[variant],
                    "state_dict.bin": inventory["state_dict.bin"],
                    "compression_state_dict.bin": COMP,
                },
                "",
            ),
            (T5[0], T5[1], T5[2], "t5-base"),
        ]
        for repo, revision, files, prefix in downloads:
            for name, pin in files.items():
                cached = Path(
                    hf_hub_download(
                        repo_id=repo,
                        revision=revision,
                        filename=name,
                        repo_type="model",
                    )
                ).resolve(strict=True)
                if not _valid(cached, pin):
                    raise RuntimeError(f'Pinned MAGNeT download mismatch: {name}')
                out = stage / prefix / name
                out.parent.mkdir(parents=True, exist_ok=True)
                with cached.open("rb") as source, out.open("xb") as destination:
                    shutil.copyfileobj(source, destination, 1 << 20)
                    destination.flush()
                    os.fsync(destination.fileno())
                if not _valid(out, pin):
                    raise RuntimeError(f'Copied MAGNeT asset mismatch: {name}')
        provenance = {
            "format": "arrietty-magnet-assets-v1",
            "nonce": nonce,
            "variant": variant,
            "repo_id": MODELS[variant][0],
            "revision": MODELS[variant][1],
            "license": "cc-by-nc-4.0",
            "terms_evidence": {
                "file": "README.md",
                "sha256": READMES[variant][1],
            },
            "t5": {
                "repo_id": T5[0],
                "revision": T5[1],
                "license": "apache-2.0",
                "terms_evidence": {
                    "file": "t5-base/README.md",
                    "sha256": T5[2]["README.md"][1],
                },
            },
            "files": inventory,
        }
        marker.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        _rename_noreplace(stage, root)
        verify_magnet_assets(root, variant)
    finally:
        if stage.exists():
            st = os.lstat(stage)
            same = (st.st_dev, st.st_ino) == identity and (not stage.is_symlink())
            owned = False
            if same and marker.is_file() and (not marker.is_symlink()):
                try:
                    owned = json.loads(marker.read_text()).get('nonce') == nonce
                except (OSError, UnicodeError, json.JSONDecodeError):
                    pass
            if not owned and same:
                try:
                    owned = all((path == marker for path in stage.iterdir()))
                except OSError:
                    pass
            if not owned:
                raise RuntimeError("Refusing to remove unowned MAGNeT staging path")
            shutil.rmtree(stage)
    return {"variant": str(root)}
