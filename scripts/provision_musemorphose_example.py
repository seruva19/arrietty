#!/usr/bin/env python
"""Create a rights-clear, exact-schema MuseMorphose mechanism example.

The published MIDI-to-REMI preprocessing/chord recognizer is unavailable. This
fixture is an original composition in the released REMI vocabulary, not a
surrogate for the REMI-pop training distribution.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import pickle
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arrietty.graph_compile import compile_graph_spec  # noqa: E402
from arrietty.training.musemorphose_data import load_vocabulary  # noqa: E402


def _event(name: str, value: object) -> dict[str, object]:
    return {"name": name, "value": value}


def _piece() -> tuple[list[int], list[dict[str, object]]]:
    """Four original bars, each with a C-major chord marker and four quarter notes."""
    positions: list[int] = []
    events: list[dict[str, object]] = []
    melodies = ((60, 64, 67, 72), (62, 65, 69, 74), (64, 67, 72, 76), (60, 67, 64, 60))
    for pitches in melodies:
        positions.append(len(events))
        events.extend((_event("Bar", None), _event("Chord", "C_M")))
        for beat, pitch in zip((0, 4, 8, 12), pitches):
            events.extend((_event("Beat", beat), _event("Note_Pitch", pitch),
                           _event("Note_Velocity", 80), _event("Note_Duration", 480)))
    return positions, events


def _store(path: Path, content: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace a different file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def provision(output: Path, *, root: Path = ROOT) -> dict[str, Path]:
    output = output.resolve()
    vocabulary, _ = load_vocabulary(root / "vendor/MuseMorphose/pickles/remi_vocab.pkl")
    positions, events = _piece()
    missing = [f"{event['name']}_{event['value']}" for event in events
               if f"{event['name']}_{event['value']}" not in vocabulary]
    if missing:
        raise ValueError(f"Released MuseMorphose vocabulary lacks: {sorted(set(missing))}")

    piece = output / "cc0-four-bars.pkl"
    manifest = output / "manifest.csv"
    workflow = output / "workflow-inference.local.json"
    config = output / "train.local.yaml"
    notice = output / "README.md"
    manifest_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(manifest_buffer, fieldnames=["remi_path"], lineterminator="\n")
    writer.writeheader()
    writer.writerow({"remi_path": piece.name})
    graph = json.loads((root / "configs/musemorphose/workflow-inference.json").read_text(encoding="utf-8"))
    source = next(node for node in graph["nodes"] if node["id"] == "dataset-source")
    source["params"]["manifest_csv"] = str(manifest)
    model = next(node for node in graph["nodes"] if node["id"] == "model")
    model["params"]["checkpoints_dir"] = str(output / "checkpoints")
    # Check the serialized visual workflow, not just the typed YAML path.
    compiled = compile_graph_spec(graph, project_root=root).config
    if compiled.trainer.backend != "musemorphose" or compiled.dataset.manifest_csv != manifest:
        raise ValueError("MuseMorphose bound inference workflow did not round-trip")
    training = yaml.safe_load((root / "configs/musemorphose/example.yaml").read_text(encoding="utf-8"))
    training["project_name"] = "musemorphose-cc0-mechanism"
    training["output_dir"] = str(output / "runs")
    training["dataset"]["manifest_csv"] = str(manifest)
    training["trainer"].update({
        "checkpoints_dir": str(output / "checkpoints"),
        "vendor_repo": str(root / "vendor/MuseMorphose"),
        "device": "cpu", "epochs": 1, "batch_size": 1, "gradient_accumulation": 1,
    })
    readme = (
        "# Original CC0 MuseMorphose REMI mechanism fixture\n\n"
        "The four-bar C-major note/chord sequence is newly authored and dedicated to CC0. "
        "It uses the published REMI vocabulary and exact `(bar_positions, events)` pickle "
        "schema. It is synthetic, not an example from REMI-pop-1.7K, and does not "
        "establish training-distribution fidelity or musical quality. The official "
        "MIDI-to-REMI chord recognizer was not released.\n\n"
        "`manifest.csv` and `train.local.yaml` feed the production CLI; "
        "`workflow-inference.local.json` binds the same manifest in the graph editor. "
        "Replace the fixture with rights-cleared exact-schema REMI for meaningful training.\n"
    )
    # Validate all expected targets before creating any new file.
    generated = {
        piece: pickle.dumps((positions, events), protocol=4),
        manifest: manifest_buffer.getvalue().encode("utf-8"),
        workflow: (json.dumps(graph, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        config: yaml.safe_dump(training, sort_keys=False).encode("utf-8"),
        notice: readme.encode("utf-8"),
    }
    for path, content in generated.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace a different file: {path}")
    for path, content in generated.items():
        _store(path, content)
    return {"piece": piece, "manifest": manifest, "workflow": workflow, "config": config, "notice": notice}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/musemorphose_example")
    args = parser.parse_args()
    for name, path in provision(args.output).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
