"""Opt-in, hash-pinned local VidMuse example input; never ships the video."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "3bdfb7081636b9e62224039e37dadaa264dc781f"
SOURCE_BLOB = "700b9aa682dc317cbed4cbe1e44ea34d8351eeb3"
SOURCE_URL = (
    "https://raw.githubusercontent.com/ZeyueT/AudioX/"
    f"{SOURCE_COMMIT}/example/V2M_sample-1.mp4"
)
EXPECTED_BYTES = 7_634_025
EXPECTED_SHA256 = "489488199943d4154430e0adeeede9ae41e070a63d3a4bbb01de3247e8817a2e"
DEFAULT_VIDEO = ROOT / "datasets/vidmuse/V2M_sample-1.mp4"
DEFAULT_WORKFLOW = ROOT / "datasets/vidmuse/workflow-inference.local.json"


def _verified(path: Path) -> bool:
    if path.stat().st_size != EXPECTED_BYTES:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == EXPECTED_SHA256


def _copy_limited(source: object, target: object) -> None:
    copied = 0
    while chunk := source.read(1024 * 1024):
        copied += len(chunk)
        if copied > EXPECTED_BYTES:
            raise ValueError("Upstream video exceeds its pinned byte count")
        target.write(chunk)


def provision(video: Path, *, source_file: Path | None = None) -> Path:
    """Stage only the exact upstream bytes; never replace an unknown local clip."""
    video = video.resolve()
    if video.exists():
        if not video.is_file() or not _verified(video):
            raise ValueError(f"Refusing to overwrite an unverified existing file: {video}")
        return video
    video.parent.mkdir(parents=True, exist_ok=True)
    fd, scratch = tempfile.mkstemp(prefix="vidmuse-example-", suffix=".part", dir=video.parent)
    os.close(fd)
    staged = Path(scratch)
    try:
        if source_file is not None:
            with source_file.open("rb") as source, staged.open("wb") as target:
                _copy_limited(source, target)
        else:
            with urlopen(SOURCE_URL, timeout=30) as source, staged.open("wb") as target:
                _copy_limited(source, target)
        if not _verified(staged):
            raise ValueError("Upstream video size or SHA-256 mismatch; no example was installed")
        os.replace(staged, video)
    finally:
        staged.unlink(missing_ok=True)
    return video


def write_local_workflow(video: Path, destination: Path) -> Path:
    graph = json.loads((ROOT / "configs/vidmuse/workflow-inference.json").read_text(encoding="utf-8"))
    next(node for node in graph["nodes"] if node["type"] == "vidmuse_video")["params"]["video_path"] = str(video)
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(graph, indent=2) + "\n"
    if destination.exists():
        if destination.read_text(encoding="utf-8") != content:
            raise ValueError(f"Refusing to overwrite an edited local workflow: {destination}")
    else:
        destination.write_text(content, encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    parser.add_argument("--source-file", type=Path, help="Use an already acquired copy; still verify exact bytes")
    args = parser.parse_args()
    video = provision(args.video, source_file=args.source_file)
    workflow = write_local_workflow(video, args.workflow)
    manifest = {
        "source_url": SOURCE_URL,
        "source_commit": SOURCE_COMMIT,
        "source_git_blob": SOURCE_BLOB,
        "sha256": EXPECTED_SHA256,
        "bytes": EXPECTED_BYTES,
        "repository_license": "CC-BY-NC-4.0; clip-specific chain of title unverified",
        "video": str(video),
        "workflow": str(workflow),
    }
    provenance = video.parent / "V2M_sample-1.provenance.json"
    content = json.dumps(manifest, indent=2) + "\n"
    if provenance.exists():
        if provenance.read_text(encoding="utf-8") != content:
            raise ValueError(f"Refusing to overwrite edited provenance: {provenance}")
    else:
        provenance.write_text(content, encoding="utf-8")
    print(json.dumps({"video": str(video), "workflow": str(workflow)}))


if __name__ == "__main__":
    main()
