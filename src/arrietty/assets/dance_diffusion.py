"""Exact immutable assets for the six released Dance Diffusion variants."""

from __future__ import annotations
import hashlib, json, os, shutil, stat, uuid
from pathlib import Path
from huggingface_hub import hf_hub_download
from arrietty.assets.musicgen_style import _rename_noreplace

ASSETS = json.loads(r"""
{
  "jmann-large-580k": {
    "terms": "mit",
    "revision": "a12d17b44e5855b62a13f8e4d5298d4f65106cc0",
    "files": {
      "README.md": [
        1368,
        "3bb74864e77f51cb9d6054634102dd55adcb0e26627e71a881dc970f21051c52"
      ],
      "unet/diffusion_pytorch_model.safetensors": [
        885675136,
        "66789081c289dbe6c67c3db6b764ebeadb4e29230ba5855f8049507e2d746292"
      ],
      "model_index.json": [
        196,
        "3be1ff79a9445fe33827cb8da0b3fb205eae13ecd489c0dbece1c3d2ce215dad"
      ],
      "scheduler/scheduler_config.json": [
        106,
        "84a77740730502519476717b0abc4ddf58dbf3819fbefae855a125931fe63ed9"
      ],
      "unet/config.json": [
        1066,
        "ea3f5cd086d5f4d8da5045f89cd67c778afa2d8cd54fc58cc208796796538e70"
      ]
    },
    "repo_id": "harmonai/jmann-large-580k"
  },
  "unlocked-250k": {
    "terms": "mit",
    "revision": "d5d93678e9f8ddc56fdeb64d14a4b406b47d0457",
    "files": {
      "README.md": [
        1362,
        "2e19da25cdd6170490220b8bd491f646820ddb87e310e24f4cb3ebf06e715f67"
      ],
      "model_index.json": [
        196,
        "3be1ff79a9445fe33827cb8da0b3fb205eae13ecd489c0dbece1c3d2ce215dad"
      ],
      "unet/diffusion_pytorch_model.bin": [
        885945253,
        "2f301200659cfb31aa5192e407cab71759d8382aba5f7406fe7d31db90c445aa"
      ],
      "scheduler/scheduler_config.json": [
        106,
        "84a77740730502519476717b0abc4ddf58dbf3819fbefae855a125931fe63ed9"
      ],
      "unet/config.json": [
        1065,
        "ee50e225d63726b4e2550f1fcf42a0b14b0bb3d010ef4eddd36d3e4082e842cf"
      ]
    },
    "repo_id": "harmonai/unlocked-250k"
  },
  "jmann-small-190k": {
    "terms": "mit",
    "revision": "83caed041e5ac5da22bbf8c66ecbcae8fc594682",
    "files": {
      "README.md": [
        1368,
        "b4a74079c2a2a3d08dc1947de9cc7f6b7b7a4fb3bec8c036b07296fd1d6a8f30"
      ],
      "model_index.json": [
        196,
        "3be1ff79a9445fe33827cb8da0b3fb205eae13ecd489c0dbece1c3d2ce215dad"
      ],
      "unet/diffusion_pytorch_model.bin": [
        885945253,
        "6636c8e3cdb10313eb6bdf868394b3c8ea1ff8fd627439ca1f0e4d75938dac61"
      ],
      "scheduler/scheduler_config.json": [
        106,
        "84a77740730502519476717b0abc4ddf58dbf3819fbefae855a125931fe63ed9"
      ],
      "unet/config.json": [
        1065,
        "ffb572db37fc323fe08a009d179ccabe90794d6a2dc897c26e9e00fa2623d90f"
      ]
    },
    "repo_id": "harmonai/jmann-small-190k"
  },
  "glitch-440k": {
    "terms": "mit",
    "revision": "ccc9cd932fb448e204a4f3120b46f7b777eb6c2b",
    "files": {
      "README.md": [
        1358,
        "fb3ce16f5af383a9dc487940073934616a3ce50d05f62a151129a2d85db668e6"
      ],
      "model_index.json": [
        196,
        "3be1ff79a9445fe33827cb8da0b3fb205eae13ecd489c0dbece1c3d2ce215dad"
      ],
      "unet/diffusion_pytorch_model.bin": [
        885945253,
        "fe1680833cc02de80f762fe64d28d31d648e8a38ba4e9a55dfcf792ba3f83d1e"
      ],
      "scheduler/scheduler_config.json": [
        106,
        "84a77740730502519476717b0abc4ddf58dbf3819fbefae855a125931fe63ed9"
      ],
      "unet/config.json": [
        1065,
        "ffb572db37fc323fe08a009d179ccabe90794d6a2dc897c26e9e00fa2623d90f"
      ]
    },
    "repo_id": "harmonai/glitch-440k"
  },
  "maestro-150k": {
    "terms": "mit",
    "revision": "fd9b508aa66fb717fe59993eb0c7f33923f05f87",
    "files": {
      "README.md": [
        1381,
        "ea9a3b67b09e0948b7ee64a5726d25852dcc2bc7d79f5ea8b700ffa828c0bdb9"
      ],
      "model_index.json": [
        196,
        "3be1ff79a9445fe33827cb8da0b3fb205eae13ecd489c0dbece1c3d2ce215dad"
      ],
      "unet/diffusion_pytorch_model.bin": [
        885945253,
        "5d1a00adfc0452da32fb8fd381322a158e87a2c3afe248b4dd3f15f509690894"
      ],
      "scheduler/scheduler_config.json": [
        106,
        "84a77740730502519476717b0abc4ddf58dbf3819fbefae855a125931fe63ed9"
      ],
      "unet/config.json": [
        1065,
        "ee50e225d63726b4e2550f1fcf42a0b14b0bb3d010ef4eddd36d3e4082e842cf"
      ]
    },
    "repo_id": "harmonai/maestro-150k"
  },
  "honk-140k": {
    "terms": "mit",
    "revision": "10aeef067b48d646b56e5d34284ffc7edf24725a",
    "files": {
      "README.md": [
        1354,
        "b2fc7b649f140ef83fa5081cc835b4fc4a8e425ef62dc1a7a5b5a222b6de4a8f"
      ],
      "model_index.json": [
        196,
        "3be1ff79a9445fe33827cb8da0b3fb205eae13ecd489c0dbece1c3d2ce215dad"
      ],
      "unet/diffusion_pytorch_model.bin": [
        885945253,
        "fee9d67c981b8a360f7161af5088d0d0ab98e62d62dde1a9fcbb035c7fab4ff2"
      ],
      "scheduler/scheduler_config.json": [
        106,
        "84a77740730502519476717b0abc4ddf58dbf3819fbefae855a125931fe63ed9"
      ],
      "unet/config.json": [
        1065,
        "ee50e225d63726b4e2550f1fcf42a0b14b0bb3d010ef4eddd36d3e4082e842cf"
      ]
    },
    "repo_id": "harmonai/honk-140k"
  }
}
""")
REPOS = {name: (row["repo_id"], row["revision"]) for name, row in ASSETS.items()}
PROVENANCE_FILE = "arrietty-dance-diffusion-assets.json"


def variant_dir(root: Path, variant: str) -> Path:
    if variant not in ASSETS:
        raise ValueError(f"Unknown Dance Diffusion variant: {variant}")
    return Path(root) / variant


def pins(variant: str) -> dict[str, tuple[int, str]]:
    return {
        name: (int(pin[0]), pin[1]) for name, pin in ASSETS[variant]["files"].items()
    }


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _link(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, "is_junction", None)
    if junction and junction():
        return True
    try:
        return bool(
            os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
    except (AttributeError, OSError):
        return False


def _guard(path: Path) -> None:
    for item in (path.absolute(), *path.absolute().parents):
        if _link(item):
            raise RuntimeError(f"Dance Diffusion asset path is linked: {item}")


def _valid(path: Path, pin: tuple[int, str]) -> bool:
    return (
        path.is_file()
        and not _link(path)
        and path.stat().st_size == pin[0]
        and _sha(path) == pin[1]
    )


def verify_dance_diffusion_assets(directory: Path, variant: str) -> None:
    """Require the exact selected release files and publisher provenance."""
    target = Path(directory)
    _guard(target)
    for subdirectory in ("scheduler", "unet"):
        _guard(target / subdirectory)
    expected = pins(variant)
    invalid = [name for name, pin in expected.items() if not _valid(target / name, pin)]
    selected_weights = {
        name for name in expected if name.startswith("unet/diffusion_pytorch_model.")
    }
    present_weights = {
        path.relative_to(target).as_posix()
        for path in (target / "unet").glob("diffusion_pytorch_model.*")
        if path.is_file() or path.is_symlink()
    }
    if present_weights != selected_weights:
        invalid.extend(sorted(present_weights ^ selected_weights))
    marker = target / PROVENANCE_FILE
    try:
        provenance = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        provenance = None
    metadata = ASSETS[variant]
    expected_provenance = {
        "format": "arrietty-dance-diffusion-assets-v1",
        "repo_id": metadata["repo_id"],
        "revision": metadata["revision"],
        "terms": metadata["terms"],
        "terms_evidence": {"file": "README.md", "sha256": expected["README.md"][1]},
        "files": {
            name: {"bytes": pin[0], "sha256": pin[1]} for name, pin in expected.items()
        },
    }
    if not isinstance(provenance, dict) or any(
        provenance.get(key) != value for key, value in expected_provenance.items()
    ):
        invalid.append(PROVENANCE_FILE)
    if invalid:
        raise RuntimeError(
            "Dance Diffusion snapshot is incomplete or invalid: "
            + ", ".join(sorted(set(invalid)))
        )


def missing_dance_diffusion_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    try:
        verify_dance_diffusion_assets(target, variant)
        return []
    except RuntimeError:
        return [f"{variant}/{name}" for name in pins(variant)]


def download_dance_diffusion_checkpoints(root: Path, variant: str) -> dict[str, str]:
    meta = ASSETS[variant]
    target = variant_dir(root, variant).absolute()
    _guard(target)
    if target.exists() or target.is_symlink():
        verify_dance_diffusion_assets(target, variant)
        return {
            "variant_dir": str(target),
            "repo_id": meta["repo_id"],
            "revision": meta["revision"],
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex
    stage = target.parent / f".{target.name}.{nonce}.partial"
    stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    marker = stage / PROVENANCE_FILE
    try:
        marker.write_text(json.dumps({"nonce": nonce, "state": "staging"}) + "\n")
        for name, pin in pins(variant).items():
            returned = Path(
                hf_hub_download(
                    repo_id=meta["repo_id"],
                    revision=meta["revision"],
                    filename=name,
                    repo_type="model",
                )
            )
            cached = returned.resolve(strict=True)
            if cached.is_symlink() or not _valid(cached, pin):
                raise RuntimeError(f"Pinned Dance Diffusion download mismatch: {name}")
            out = stage / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with cached.open("rb") as source, out.open("xb") as destination:
                shutil.copyfileobj(source, destination, 1 << 20)
                destination.flush()
                os.fsync(destination.fileno())
            if not _valid(out, pin):
                raise RuntimeError(f"Copied Dance Diffusion asset mismatch: {name}")
        marker.write_text(
            json.dumps(
                {
                    "format": "arrietty-dance-diffusion-assets-v1",
                    "nonce": nonce,
                    "repo_id": meta["repo_id"],
                    "revision": meta["revision"],
                    "terms": meta["terms"],
                    "terms_evidence": {
                        "file": "README.md",
                        "sha256": pins(variant)["README.md"][1],
                    },
                    "files": {
                        n: {"bytes": p[0], "sha256": p[1]}
                        for n, p in pins(variant).items()
                    },
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        _rename_noreplace(stage, target)
        verify_dance_diffusion_assets(target, variant)
    finally:
        if stage.exists() or stage.is_symlink():
            try:
                st = os.lstat(stage)
                owned = (
                    (st.st_dev, st.st_ino) == identity
                    and not stage.is_symlink()
                    and marker.is_file()
                    and not marker.is_symlink()
                    and json.loads(marker.read_text()).get("nonce") == nonce
                )
            except (OSError, UnicodeError, json.JSONDecodeError):
                owned = False
            if not owned:
                try:
                    owned = (
                        (os.lstat(stage).st_dev, os.lstat(stage).st_ino) == identity
                        and not stage.is_symlink()
                        and all(path == marker for path in stage.iterdir())
                    )
                except OSError:
                    owned = False
            if not owned:
                raise RuntimeError(
                    f"Refusing to remove unowned Dance Diffusion staging path: {stage}"
                )
            shutil.rmtree(stage)
    return {
        "variant_dir": str(target),
        "repo_id": meta["repo_id"],
        "revision": meta["revision"],
    }
