"""Provision one hash-pinned, noncommercial GTSinger example for YingMusic Singer.

This is deliberately opt-in.  It downloads (or copies from ``--source-directory``)
only 0001.wav/json/TextGrid and leaves the checked-in release workflows untouched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import wave
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "GTSinger/GTSinger"
REVISION = "4426c862beed558b7e1cb8a4dce7e8c0c83bb208"
SOURCE_RELATIVE = Path("English/EN-Alto-1/Mixed_Voice_and_Falsetto/all is found/Control_Group")
FILES = {
    "0001.wav": (1_552_940, "92388e4960bc7dbf2745fa307d9ca3923b926fed4f2cbb92fd8c6e82976da530"),
    "0001.json": (17_773, "1c64869a83038a9fec7c88e091b1450e3b59cc41b13fa46c1d3e0c89a93393a5"),
    "0001.TextGrid": (23_043, "4671d90e886ee30554fa113ead745e8d0e7a0428e444d4a3489b3f136b067464"),
}
REFERENCE_LYRICS = "there's a river|full of memory|sleep my darling safe and sound"
TARGET_LYRICS = "there's a book|full of mystery|stay my darling calm and found"
DEFAULT_OUTPUT = ROOT / "datasets/yingmusic_example"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verify_bytes(name: str, data: bytes) -> None:
    size, digest = FILES[name]
    if len(data) != size or _digest(data) != digest:
        raise ValueError(f"{name} does not match the pinned byte count and SHA-256")


def _source_url(name: str) -> str:
    path = quote((SOURCE_RELATIVE / name).as_posix(), safe="/")
    return f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{path}?download=true"


def _acquire(source_directory: Path | None) -> dict[str, bytes]:
    acquired: dict[str, bytes] = {}
    for name in FILES:
        if source_directory is None:
            with urlopen(_source_url(name), timeout=30) as response:
                data = response.read(FILES[name][0] + 1)
        else:
            direct = source_directory / name
            nested = source_directory / SOURCE_RELATIVE / name
            source = direct if direct.is_file() else nested
            if not source.is_file():
                raise ValueError(f"Pinned source file is missing: {name}")
            data = source.read_bytes()
        _verify_bytes(name, data)
        acquired[name] = data
    return acquired


def _inspect(acquired: dict[str, bytes]) -> tuple[str, list[float], dict[str, int | float]]:
    try:
        annotation = json.loads(acquired["0001.json"])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Pinned JSON annotation is invalid") from exc
    if not isinstance(annotation, list) or not annotation:
        raise ValueError("Pinned JSON annotation contains no words")
    lines: list[list[str]] = [[]]
    starts: list[float] = []
    after_pause = True
    previous_end = 0.0
    for item in annotation:
        word = item.get("word")
        start, end = float(item["start_time"]), float(item["end_time"])
        if start < previous_end - 1e-6 or end < start:
            raise ValueError("Pinned JSON word timing is not ordered")
        previous_end = end
        if word == "<SP>":
            if lines[-1]:
                lines.append([])
            after_pause = True
        else:
            if after_pause:
                starts.append(start)
                after_pause = False
            lines[-1].append(str(word))
    lines = [line for line in lines if line]
    lyrics = "|".join(" ".join(line) for line in lines)
    if lyrics != REFERENCE_LYRICS or starts != [0.0, 3.101, 6.252]:
        raise ValueError(f"Pinned JSON lyric/timing contract changed: {lyrics!r}, {starts!r}")

    try:
        with wave.open(io.BytesIO(acquired["0001.wav"]), "rb") as stream:
            shape = {"channels": stream.getnchannels(), "sample_rate": stream.getframerate(),
                     "sample_width_bytes": stream.getsampwidth(), "frames": stream.getnframes()}
    except wave.Error as exc:
        raise ValueError("Pinned WAV is invalid") from exc
    shape["duration_seconds"] = shape["frames"] / shape["sample_rate"]
    if shape != {"channels": 1, "sample_rate": 48_000, "sample_width_bytes": 3,
                 "frames": 517_632, "duration_seconds": 10.784}:
        raise ValueError(f"Pinned WAV media contract changed: {shape}")
    if previous_end != shape["duration_seconds"]:
        raise ValueError("Pinned JSON end time does not equal WAV duration")
    return lyrics, starts, shape


def _workflow(backend: str, audio: Path) -> str:
    graph = json.loads((ROOT / "configs" / backend / "workflow-inference.json").read_text(encoding="utf-8"))
    node_type = "yingmusic_singer_song" if backend == "yingmusic_singer" else "yingmusic_singer_v1_song"
    params = next(node for node in graph["nodes"] if node["type"] == node_type)["params"]
    params.update({"melody_path": str(audio.resolve()), "target_text": TARGET_LYRICS,
                   "reference_path": str(audio.resolve()), "reference_text": REFERENCE_LYRICS})
    return json.dumps(graph, indent=2) + "\n"


def _csv(fieldnames: list[str], row: dict[str, str]) -> str:
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader(); writer.writerow(row)
    return target.getvalue()


def provision(output_directory: Path = DEFAULT_OUTPUT, *, source_directory: Path | None = None) -> dict[str, Path]:
    """Validate all inputs and destinations, then install the task-scoped fixture."""
    acquired = _acquire(source_directory.resolve() if source_directory else None)
    lyrics, starts, shape = _inspect(acquired)
    output = output_directory.resolve()
    audio = output / "0001.wav"
    generated: dict[Path, bytes] = {output / name: data for name, data in acquired.items()}
    generated[output / "yingmusic_singer_plus.csv"] = _csv(
        ["audio_path", "lyrics", "line_starts"],
        {"audio_path": "0001.wav", "lyrics": lyrics, "line_starts": " ".join(map(str, starts))},
    ).encode()
    generated[output / "yingmusic_singer_v1.csv"] = _csv(
        ["audio_path", "lyrics"], {"audio_path": "0001.wav", "lyrics": lyrics}
    ).encode()
    generated[output / "workflow-inference-plus.local.json"] = _workflow("yingmusic_singer", audio).encode()
    generated[output / "workflow-inference-v1.local.json"] = _workflow("yingmusic_singer_v1", audio).encode()
    provenance = {
        "repository": REPOSITORY, "revision": REVISION, "source_path": SOURCE_RELATIVE.as_posix(),
        "files": {name: {"bytes": spec[0], "sha256": spec[1]} for name, spec in FILES.items()},
        "license": "CC BY-NC-SA 4.0", "use_restriction": "noncommercial research",
        "reference_lyrics": REFERENCE_LYRICS, "target_lyrics": TARGET_LYRICS,
        "line_starts_seconds": starts, "audio": shape,
    }
    generated[output / "PROVENANCE.json"] = (json.dumps(provenance, indent=2) + "\n").encode()

    for path, content in generated.items():
        if path.exists() and (not path.is_file() or path.read_bytes() != content):
            raise ValueError(f"Refusing to overwrite an unknown or edited file: {path}")
    output.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".yingmusic-stage-", dir=output.parent))
    try:
        for path, content in generated.items():
            if not path.exists():
                staged = staging / path.name
                staged.write_bytes(content)
                os.replace(staged, path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"audio": audio, "plus_manifest": output / "yingmusic_singer_plus.csv",
            "v1_manifest": output / "yingmusic_singer_v1.csv",
            "plus_workflow": output / "workflow-inference-plus.local.json",
            "v1_workflow": output / "workflow-inference-v1.local.json",
            "provenance": output / "PROVENANCE.json"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-directory", type=Path, help="Already acquired pinned files (flat or repository-relative)")
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps({key: str(value) for key, value in provision(args.output_directory, source_directory=args.source_directory).items()}))


if __name__ == "__main__":
    main()
