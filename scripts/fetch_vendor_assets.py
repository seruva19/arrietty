#!/usr/bin/env python
"""Provision vendor source trees and heavy assets that are not committed.

Most ``vendor/`` source trees are committed as trimmed upstream snapshots. Source
trees listed by ``USER_PROVISIONED_VENDOR_DIRS`` are excluded from release artifacts
and are obtained with the installed ``arrietty vendors fetch`` command. This helper:

* provisions or restores a source tree by cloning it at the
  revision pinned in ``arrietty.vendor_assets.VENDOR_SOURCES``; and
* fetching model-sized assets that are deliberately git-ignored, such as the YuE
  ``xcodec_mini_infer`` codec from Hugging Face.

Restoring never overwrites: a target whose directory already holds its marker
file is reported as a skip. Note that a restored tree is the full upstream one,
not the trimmed snapshot this repository ships.

A few assets have no confirmed public URL (the DiffRhythm2 g2p ONNX model, the
SongGeneration auto-prompt table). Those are reported as required manual assets with
their expected location.

Usage
-----
    python scripts/fetch_vendor_assets.py               # everything automatable
    arrietty vendors fetch --backend tango --root ./vendor
    python scripts/fetch_vendor_assets.py --only xcodec
    python scripts/fetch_vendor_assets.py --list        # assets and their status
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = REPO_ROOT / "vendor"

# Run straight from a checkout, without installing the package first.
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from arrietty.assets.vendor import VENDOR_SOURCES  # noqa: E402

YUE_XCODEC_HF_REPO = "m-a-p/xcodec_mini_infer"
YUE_XCODEC_REVISION = "fe781a67815ab47b4a3a5fce1e8d0a692da7e4e5"
YUE_XCODEC_DEST = VENDOR_DIR / "YuE" / "inference" / "xcodec_mini_infer"


@dataclass(frozen=True)
class VendorCheckout:
    """One restorable upstream source tree.

    ``backend`` is the key into ``VENDOR_SOURCES``, which owns the repository URL
    and the pinned revision, so this table can never disagree with the pins. Paths
    resolve against the module-level ``VENDOR_DIR`` when they are read rather than
    when the table is built, so a test can redirect the whole tree at once.
    """

    backend: str
    directory: str
    label: str
    # Relative path that proves the tree is populated. Empty means "any non-empty
    # directory", which is the rule arrietty.vendor_assets.verify_vendor_source
    # applies at run time.
    marker: tuple[str, ...] = ()
    recursive: bool = False
    # Set only for a tree that has no VENDOR_SOURCES entry of its own.
    repository: str | None = None

    @property
    def target(self) -> str:
        return f"{self.backend}-source"

    @property
    def dest(self) -> Path:
        return VENDOR_DIR / self.directory

    @property
    def repo(self) -> str:
        if self.repository is not None:
            return self.repository
        return VENDOR_SOURCES[self.backend].repository

    @property
    def revision(self) -> str | None:
        if self.repository is not None:
            return None
        return VENDOR_SOURCES[self.backend].revision

    def is_present(self) -> bool:
        destination = self.dest
        if self.marker:
            return destination.joinpath(*self.marker).exists()
        return destination.is_dir() and any(destination.iterdir())


# Entries for bundled source trees support restoring a development checkout. Public
# user-provisioned trees use the installed staged provisioner instead. Backends that
# share a bundled upstream tree, such as the AudioCraft family, share one directory.
VENDOR_CHECKOUTS: tuple[VendorCheckout, ...] = (
    VendorCheckout("acestep", "ACE-Step-1.5", "ACE-Step", ("acestep", "__init__.py")),
    VendorCheckout("audiox", "AudioX", "AudioX", ("audiox", "__init__.py")),
    VendorCheckout("diffrhythm", "DiffRhythm", "DiffRhythm", ("model", "cfm.py")),
    VendorCheckout("diffrhythm2", "DiffRhythm2", "DiffRhythm2", ("diffrhythm2",)),
    VendorCheckout("fluxmusic", "FluxMusic", "FluxMusic", ("model.py",)),
    VendorCheckout("funmusic", "FunMusic", "FunMusic", ("inspiremusic", "__init__.py"), recursive=True),
    VendorCheckout("gansynth", "GANSynth", "GANSynth", ("lib", "model.py")),
    VendorCheckout("nsynth", "NSynth", "NSynth", ("magenta", "models", "nsynth", "baseline", "models", "ae.py")),
    VendorCheckout("jukebox", "Jukebox", "OpenAI Jukebox", ("jukebox", "make_models.py")),
    VendorCheckout("heartlib", "heartlib", "heartlib", ("src", "heartlib")),
    VendorCheckout("jasco", "AudioCraft", "AudioCraft", ("audiocraft", "__init__.py")),
    VendorCheckout("magnet", "AudioCraft", "AudioCraft", ("audiocraft", "__init__.py")),
    VendorCheckout("magenta_rnn", "MagentaRNN", "Magenta RNN", ("magenta", "models", "shared", "events_rnn_graph.py")),
    VendorCheckout("lumina_t2music", "LuminaT2X", "Lumina-T2Music", ("models", "__init__.py")),
    VendorCheckout("notochord", "Notochord", "Notochord", ("src", "notochord", "model.py")),
    VendorCheckout("aria", "Aria", "Aria", ("aria", "model.py")),
    VendorCheckout("music_transformer", "MusicTransformer", "Music Transformer", ("magenta", "models", "score2perf", "score2perf.py")),
    VendorCheckout("muse", "Muse", "Muse", ("train", "train.sh")),
    VendorCheckout("musecontrollite", "MuseControlLite", "MuseControlLite", ("MuseControlLite_setup.py",)),
    VendorCheckout("musegran", "MuseGran", "MuseGran", ("musegran", "__init__.py")),
    VendorCheckout("musicgen_style", "AudioCraft", "AudioCraft", ("audiocraft", "__init__.py")),
    VendorCheckout("musicon_gen", "MusiConGen", "MusiConGen", ("audiocraft", "audiocraft", "models", "musicgen.py")),
    VendorCheckout("audiogen", "AudioCraft", "AudioCraft", ("audiocraft", "__init__.py")),
    VendorCheckout("musicldm", "MusicLDM", "MusicLDM", ("interface", "musicldm.yaml")),
    VendorCheckout("mustango", "Mustango", "Mustango", ("models.py",)),
    VendorCheckout("musemorphose", "MuseMorphose", "MuseMorphose", ("model", "musemorphose.py")),
    VendorCheckout("notagen", "NotaGen", "NotaGen", ("finetune", "utils.py")),
    VendorCheckout("openmusic", "OpenMusic", "OpenMusic", ("audioldm_train", "__init__.py")),
    VendorCheckout(
        "rule_guided_music", "rule-guided-music", "Rule-Guided Music",
        ("guided_diffusion", "dit.py"),
    ),
    # Backward-compatible checkout helper; installed releases use `arrietty vendors fetch`.
    VendorCheckout("shao", "Shao", "Shao", ("models", "Decoder", "dac_rvq.py")),
    # SongBloom has no entry: its upstream ships no git URL that could be confirmed
    # (see vendor/SongBloom/UPSTREAM_NOTICE.md), so the tree can only come from a
    # checkout of this repository. verify_vendor_source says exactly that.
    VendorCheckout("songgen", "SongGen", "SongGen", ("songgen", "__init__.py")),
    VendorCheckout("songgeneration", "SongGeneration", "SongGeneration", ("codeclm", "models")),
    VendorCheckout("stable_audio3", "stable-audio-3", "Stable Audio 3", ("stable_audio_3",)),
    VendorCheckout("stable_audio_open", "stable-audio-tools", "stable-audio-tools", ("stable_audio_tools", "__init__.py")),
    VendorCheckout("versband", "VersBand", "VersBand", ("ldm", "models", "diffusion", "cfm1_audio.py")),
    VendorCheckout("vidmuse", "VidMuse", "VidMuse", ("audiocraft", "models", "lm.py")),
    VendorCheckout("yue", "YuE", "YuE", ("inference", "infer.py")),
    VendorCheckout("yue2", "YuE2", "YuE2", ("src", "yue2", "modeling_yue2.py")),
    # MuCodec is an auxiliary Muse decoder and is sourced explicitly here.
    VendorCheckout("mucodec", "MuCodec", "MuCodec", ("generate.py",),
                   repository="https://github.com/tencent-ailab/MuCodec.git"),
)

CHECKOUTS_BY_TARGET = {checkout.target: checkout for checkout in VENDOR_CHECKOUTS}

# Compatibility aliases for directory-named targets.
TARGET_ALIASES = {
    "audiocraft-source": "musicgen_style-source",
    "stable-audio-tools-source": "stable_audio_open-source",
}

# Assets we cannot fetch automatically: no confirmed public URL. Listed so users
# know exactly what is missing and where it belongs. Do NOT invent URLs here.
MANUAL_ASSETS = (
    {
        "name": "diffrhythm2-g2p-onnx",
        "path": VENDOR_DIR / "DiffRhythm2" / "g2p" / "sources" / "g2p_chinese_model" / "poly_bert_model.onnx",
        "hint": (
            "DiffRhythm2 Chinese g2p polyphone-BERT model (~73 MB). Obtain from the "
            "upstream DiffRhythm2 repo (https://github.com/xiaomi-research/diffrhythm2) "
            "or its referenced model source; no immutable public download URL is declared."
        ),
    },
    {
        "name": "songgeneration-auto-prompt",
        "path": VENDOR_DIR / "SongGeneration" / "tools" / "new_auto_prompt.pt",
        "hint": (
            "SongGeneration auto-prompt table (~14 MB). Ships as a Git-LFS object under "
            "tools/ in the upstream repo, which was taken down; fetch it from the pinned "
            "mirror instead - VENDOR_SOURCES['songgeneration'] "
            "(https://github.com/syang1993/SongGeneration.git @ b1b03ec) carries the same "
            "LFS pointer. Expected sha256 of the object: "
            "616dbe27c99ac8ce7447423b6baa102f8c19d35e35d9020f32ad27e9a52134e7."
        ),
    },
)


def _is_nonempty_dir(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def resolve_target(name: str) -> VendorCheckout:
    """Look up a `--only` value, accepting the legacy directory-named aliases."""
    target = TARGET_ALIASES.get(name, name)
    checkout = CHECKOUTS_BY_TARGET.get(target)
    if checkout is None:
        known = ", ".join(sorted(CHECKOUTS_BY_TARGET)) + ", xcodec"
        raise SystemExit(f"--only '{name}' is not a known dependency (try: {known})")
    return checkout


def fetch_source(name: str) -> str:
    """Clone one upstream tree at its pinned revision, unless it is already there."""
    checkout = resolve_target(name)
    if checkout.backend == "shao":
        print(
            "[notice] Shao publishes no source-code license. This command obtains the pinned "
            "source directly from its authors for local use; Arrietty does not redistribute it."
        )
    destination = checkout.dest
    if checkout.is_present():
        print(f"[skip]  {checkout.label} source: already present at {destination}")
        return "skip"

    revision = checkout.revision
    pinned = f" @ {revision}" if revision else " (unpinned)"
    print(f"[fetch] {checkout.label} source: {checkout.repo}{pinned} -> {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = ["git", "clone", checkout.repo, str(destination)]
    if revision is None:
        command.insert(2, "--depth")
        command.insert(3, "1")
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    if revision is not None:
        subprocess.run(["git", "checkout", "--detach", revision], cwd=destination, check=True)
    if checkout.recursive:
        subprocess.run(["git", "submodule", "update", "--init", "--recursive"], cwd=destination, check=True)
    print(f"[ok]    {checkout.label} source {'pinned at ' + revision if revision else 'cloned'}")
    return "ok"


def fetch_xcodec() -> str:
    if _is_nonempty_dir(YUE_XCODEC_DEST):
        print(f"[skip]  xcodec_mini_infer: already present at {YUE_XCODEC_DEST}")
        return "skip"
    if not (VENDOR_DIR / "YuE").is_dir():
        print("[warn]  xcodec_mini_infer: vendor/YuE missing - nothing to populate")
        return "skip"
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[fail]  xcodec_mini_infer: huggingface_hub not installed (pip install huggingface_hub)")
        return "fail"

    print(f"[fetch] xcodec_mini_infer: {YUE_XCODEC_HF_REPO} -> {YUE_XCODEC_DEST}")
    YUE_XCODEC_DEST.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=YUE_XCODEC_HF_REPO,
        revision=YUE_XCODEC_REVISION,
        local_dir=str(YUE_XCODEC_DEST),
        local_dir_use_symlinks=False,
    )
    print(f"[ok]    xcodec_mini_infer: downloaded into {YUE_XCODEC_DEST}")
    return "ok"


def report_status() -> None:
    """List every restorable tree once, even where several backends share one."""
    seen: set[str] = set()
    for checkout in VENDOR_CHECKOUTS:
        if checkout.directory in seen:
            continue
        seen.add(checkout.directory)
        state = "present" if checkout.is_present() else "MISSING"
        print(f"{checkout.label} source -> {checkout.dest} ({state})")
    state = "present" if _is_nonempty_dir(YUE_XCODEC_DEST) else "MISSING"
    print(f"xcodec_mini_infer -> {YUE_XCODEC_DEST} ({state})")


def report_manual() -> None:
    print("\nManual assets (no automated download configured):")
    for asset in MANUAL_ASSETS:
        present = asset["path"].exists()
        state = "present" if present else "MISSING"
        print(f"  [{state}] {asset['name']}")
        print(f"       -> {asset['path']}")
        if not present:
            print(f"       {asset['hint']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore vendor sources and git-ignored assets.")
    parser.add_argument("--only", metavar="NAME", help="Restore one source tree, or 'xcodec'.")
    parser.add_argument("--list", action="store_true", help="List assets and their status, then exit.")
    args = parser.parse_args(argv)

    if args.list:
        report_status()
        report_manual()
        return 0

    results: dict[str, str] = {}
    if args.only == "xcodec":
        results["xcodec_mini_infer"] = fetch_xcodec()
    elif args.only is not None:
        checkout = resolve_target(args.only)
        results[checkout.target] = fetch_source(checkout.target)
    else:
        for directory in dict.fromkeys(checkout.directory for checkout in VENDOR_CHECKOUTS):
            checkout = next(item for item in VENDOR_CHECKOUTS if item.directory == directory)
            results[checkout.target] = fetch_source(checkout.target)
        results["xcodec_mini_infer"] = fetch_xcodec()

    report_manual()

    print("\n=== Fetch summary ===")
    for name, status in results.items():
        print(f"  {status:<6} {name}")
    return 1 if any(status == "fail" for status in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
