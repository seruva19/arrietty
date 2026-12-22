"""Checkpoint provisioning for Theme Transformer.

The released checkpoint is committed inside the MIT GitHub repository. The
repository licence covers the checkpoint, and pinning a Git revision pins its bytes.

A raw GitHub URL is the available download source, so this module verifies it against
the pinned SHA-256 rather than relying on hub metadata.

`tempo_dict.json` is fetched alongside it. Upstream's inference script needs it, and
needs it in a way worth naming: it looks the tempo up by parsing a POP909 song id out
of the *theme file's name* (`os.path.basename(theme).split('.')[0].split('_')[0]`), so
a theme called anything other than `<id>_theme.mid` raises a `KeyError` from inside the
script. This backend takes the tempo as a setting and falls back to that table, with a
message that says what happened.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

VARIANTS = ("themetransformer-ep2311",)

UPSTREAM = (
    "https://github.com/atosystem/ThemeTransformer",
    "5713d73bb665995f5508a8222f760b118248c9ae",
)

_RAW = f"https://raw.githubusercontent.com/atosystem/ThemeTransformer/{UPSTREAM[1]}"

# (url, destination, expected bytes, what it is)
COMPONENTS = (
    (
        f"{_RAW}/trained_model/model_ep2311.pt",
        "model_ep2311.pt",
        87_383_134,
        "the trained model, epoch 2311 - a bare state dict, no config",
    ),
    (
        f"{_RAW}/tempo_dict.json",
        "tempo_dict.json",
        None,
        "POP909's original tempi, keyed by song id; the fallback for an unset tempo",
    ),
)

# Expected digest for the pinned revision; raw GitHub downloads provide no integrity metadata.
CHECKPOINT_SHA256 = "a3ccd62c732172e3123f75d34b1f5b223767f601573dc09e6f786a25d210d9d1"

CHECKPOINT = "model_ep2311.pt"
TEMPO_TABLE = "tempo_dict.json"
FILES = tuple(destination for _url, destination, _size, _what in COMPONENTS)

VARIANT_DIRS = {variant: variant for variant in VARIANTS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_themetransformer_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_themetransformer_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Theme Transformer variant: {variant}")
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)

    fetched = {}
    for url, destination, expected, _what in COMPONENTS:
        path = target / destination
        if not path.is_file():
            with urlopen(url) as response:  # noqa: S310 - a fixed, pinned raw URL
                path.write_bytes(response.read())
        size = path.stat().st_size
        if expected is not None and size != expected:
            path.unlink()
            raise RuntimeError(
                f"{destination} is {size} bytes, expected {expected}. A raw GitHub URL "
                f"can serve an HTML error page with a 200, so the size is checked "
                f"before the file is kept."
            )
        fetched[destination] = size

    digest = _sha256(target / CHECKPOINT)
    if digest != CHECKPOINT_SHA256:
        (target / CHECKPOINT).unlink()
        raise RuntimeError(
            f"{CHECKPOINT} hashes to {digest}, expected {CHECKPOINT_SHA256}. The file "
            f"has been removed; a raw GitHub URL carries no integrity metadata, so this "
            f"digest is the only check there is."
        )

    provenance = {
        "upstream_repo": UPSTREAM[0],
        "upstream_revision": UPSTREAM[1],
        "checkpoint_sha256": digest,
        "bytes": fetched,
        "terms": "MIT - the checkpoint is a file inside the MIT repository",
    }
    (target / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return {
        "variant_dir": str(target),
        "source": UPSTREAM[0],
        "revision": UPSTREAM[1],
        "checkpoint_sha256": provenance["checkpoint_sha256"],
    }


def tempo_for(root: Path, variant: str, theme_midi: Path) -> int | None:
    """Upstream's tempo lookup, with its parsing rule made explicit.

    Returns `None` when the theme's name does not resolve to a POP909 id, so the caller
    can say so instead of raising a `KeyError` from inside a dictionary subscript.
    """
    table = variant_dir(root, variant) / TEMPO_TABLE
    if not table.is_file():
        return None
    key = Path(theme_midi).name.split(".")[0].split("_")[0]
    entry = json.loads(table.read_text(encoding="utf-8")).get(key)
    return int(round(float(entry))) if entry is not None else None
