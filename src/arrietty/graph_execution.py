from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arrietty.artifact_contracts import AudioRef, VideoRef
from arrietty.configs.audio_midi import AUDIO_INPUT
from arrietty.config_base import ConfigError
from arrietty.configs.music_captioning import MODELS as CAPTION_MODELS

if TYPE_CHECKING:
    from arrietty.config import RunConfig


MAX_WORKFLOW_RUNS = 32
SWEEP_LIMITS = {"seed": (0, 2**32 - 1), "cfg_scale": (0, 30), "lora_strength": (0, 2)}
AUDIO_INPUT_BACKENDS = frozenset({"seedvc", "sonicmaster", "rvc"}) | AUDIO_INPUT | CAPTION_MODELS.keys()
MANAGED_WORKFLOW_MARKER = "managed_graph_execution"
CLASSIC_STEM_PORT_NAMES = ("vocals", "drums", "bass", "other", "instrumental")
DEFORMER_STEM_PORT_NAMES = (
    "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
    "wind", "pitched_perc", "keys", "sitar", "sfx", "strings",
)
STEM_PORT_NAMES = (
    "vocals", "drums", "bass", "other", "instrumental",
    "guitar", "piano", "ac_guitar", "e_guitar",
    "wind", "pitched_perc", "keys", "sitar", "sfx", "strings",
)
_DYNAMIC_AUX_BUS_RE = re.compile(r"^aux_[1-9]\d*$")
_DYNAMIC_STEM_BUS_RE = re.compile(r"^(?:aux_[1-9]\d*|audio_(?:[2-9]|[1-9]\d+))$")
AUDIO_FLOW_TARGET_PORTS = frozenset({"audio", "midi", "annotation", *STEM_PORT_NAMES})
AUDIO_UTILITY_TYPES = (
    "audio_source", "audio_analyzer", "audio_slicer", "lyrics_aligner",
    "audio_inspector", "audio_postprocess", "audio_stem_mixer", "audio_dataset_manifest",
    "audio_eq", "audio_dynamics", "audio_time_pitch",
    "audio_edit_stitch", "audio_mid_side", "audio_export_bundle", "daw_project_export",
    "audio_reward_judge", "best_of_n_select",
    "graph_batch_map", "graph_if_switch",
)
CONTROL_FLOW_TYPES = frozenset({"graph_batch_map", "graph_if_switch"})
MULTI_INPUT_AUDIO_UTILITY_TYPES = frozenset({
    "audio_stem_mixer",
    "audio_edit_stitch",
    "audio_export_bundle",
    "daw_project_export",
    "audio_reward_judge",
    "best_of_n_select",
})


def is_stem_mixer_bus_port(port: str | None) -> bool:
    if not port:
        return False
    return port in STEM_PORT_NAMES or port == "audio" or bool(_DYNAMIC_AUX_BUS_RE.match(port))


def is_audio_flow_target_port(port: str | None) -> bool:
    if not port:
        return False
    return port in AUDIO_FLOW_TARGET_PORTS or bool(_DYNAMIC_AUX_BUS_RE.match(port))


@dataclass(slots=True)
class ChildRunPlan:
    id: str
    config: RunConfig
    label: str | None = None
    values: dict[str, int | float] = field(default_factory=dict)


@dataclass(slots=True)
class AudioLink:
    source: str
    target: str
    output: AudioRef
    required: AudioRef
    source_port: str = "audio"
    target_port: str = "audio"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source, "source_port": self.source_port, "target": self.target, "target_port": self.target_port,
            "output": self.output.to_dict(), "required": self.required.to_dict(),
        }


@dataclass(slots=True)
class VideoLink:
    source: str
    target: str
    output: VideoRef


@dataclass(slots=True)
class MidiLink:
    source: str
    target: str
    source_port: str = "midi"
    target_port: str = "midi"

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "source_port": self.source_port, "target": self.target, "target_port": self.target_port}


@dataclass(slots=True)
class AnnotationLink:
    source: str
    target: str
    source_port: str = "annotation"
    target_port: str = "annotation"

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "source_port": self.source_port,
                "target": self.target, "target_port": self.target_port}


StageLink = AudioLink | MidiLink | AnnotationLink


@dataclass(slots=True)
class AudioUtilityPlan:
    node_type: str
    params: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.node_type, "params": self.params}


@dataclass(slots=True)
class AudioStagePlan:
    node_id: str
    children: list[ChildRunPlan]
    input_link: StageLink | None = None
    utility: AudioUtilityPlan | None = None
    input_links: list[StageLink] = field(default_factory=list)
    output_ports: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.input_links and self.input_link is not None:
            self.input_links = [self.input_link]
        elif self.input_links and self.input_link is None:
            self.input_link = self.input_links[0]

    @property
    def step_count(self) -> int:
        return 1 if self.utility else len(self.children)


def plan_audio_utility(
    node,
    definition,
    root: Path,
    input_link: StageLink | None = None,
    *,
    input_links: list[StageLink] | None = None,
) -> AudioUtilityPlan:
    links = list(input_links) if input_links is not None else ([input_link] if input_link is not None else [])
    first_link = links[0] if links else None
    node_type = node["type"]
    raw = node["params"]
    params = {}
    for spec in definition["fields"]:
        key, kind = spec["key"], spec["kind"]
        value = raw.get(key, spec["default"])
        if kind == "boolean":
            valid = type(value) is bool
        elif kind in {"number", "integer"}:
            types = (int,) if kind == "integer" else (int, float)
            valid = type(value) in types and spec["min"] <= value <= spec["max"]
        else:
            valid = isinstance(value, str) and (kind != "select" or value in spec["options"])
        if not valid:
            raise ConfigError(f"{node['id']}: invalid {key} value {value!r}.")
        if kind == "path" and value.strip() and not (
            (node_type == "graph_batch_map" and key == "input_dir")
            or (node_type in {"audio_reward_judge", "best_of_n_select"} and key == "reference_dir")
        ):
            path = (root / value.strip()).resolve()
            if not path.is_file():
                raise ConfigError(f"{node['id']}: {key} must name an existing local file.")
            value = str(path)
        params[key] = value.strip() if isinstance(value, str) else value
    if node_type == "audio_stem_mixer":
        if not links:
            raise ConfigError(f"{node['id']}: connect at least one audio or stem input to Stem Mixer.")
        dynamic_buses: set[str] = set()
        for link in links:
            target_port = getattr(link, "target_port", None)
            if isinstance(target_port, str) and _DYNAMIC_AUX_BUS_RE.match(target_port):
                dynamic_buses.add(target_port)
        for key in raw:
            for suffix in ("_gain_db", "_pan", "_mute", "_solo", "_invert_phase"):
                if key.endswith(suffix):
                    prefix = key[: -len(suffix)]
                    if _DYNAMIC_STEM_BUS_RE.match(prefix):
                        dynamic_buses.add(prefix)
                    break
        for bus in sorted(dynamic_buses):
            for suffix, kind, default, bounds in (
                ("_gain_db", "number", 0.0, (-48, 12)),
                ("_pan", "number", 0.0, (-1, 1)),
                ("_mute", "boolean", False, None),
                ("_solo", "boolean", False, None),
                ("_invert_phase", "boolean", False, None),
            ):
                key = f"{bus}{suffix}"
                value = raw.get(key, default)
                if kind == "boolean":
                    valid = type(value) is bool
                else:
                    lo, hi = bounds
                    valid = type(value) in (int, float) and lo <= value <= hi
                if not valid:
                    raise ConfigError(f"{node['id']}: invalid {key} value {value!r}.")
                params[key] = value
    elif node_type == "audio_dataset_manifest":
        paths = [(root / line.strip()).resolve() for line in params["manifest_paths"].splitlines() if line.strip()]
        if not (paths or first_link) or any(not path.is_file() for path in paths):
            raise ConfigError(f"{node['id']}: connect a manifest or provide existing CSV paths.")
        params["manifest_paths"] = [str(path) for path in paths]
    elif node_type == "graph_batch_map":
        has_dir = bool(params["input_dir"])
        has_manifest = bool(params["manifest_path"])
        has_link = bool(first_link)
        if sum((has_dir, has_manifest, has_link)) != 1:
            raise ConfigError(
                f"{node['id']}: provide exactly one batch source: input_dir, manifest_path, or a connected collection."
            )
        if has_dir:
            folder = (root / params["input_dir"]).resolve()
            if not folder.is_dir():
                raise ConfigError(f"{node['id']}: input_dir must name an existing local folder.")
            params["input_dir"] = str(folder)
    elif node_type in {"audio_edit_stitch", "audio_export_bundle", "daw_project_export"}:
        if bool(params["path"]) == bool(links):
            raise ConfigError(f"{node['id']}: use either a local audio file or one or more connected audio inputs.")
        if node_type == "daw_project_export":
            from arrietty.upstream_prepare import validate_project_contained_path

            midi_lines = [line.strip() for line in str(params.get("midi_paths") or "").splitlines() if line.strip()]
            resolved_midi = []
            for mline in midi_lines:
                mpath = validate_project_contained_path(mline, root, label=f"{node['id']}.midi_paths")
                if not mpath.is_file():
                    raise ConfigError(f"{node['id']}: MIDI file not found: {mline}")
                resolved_midi.append(str(mpath))
            params["midi_paths"] = "\n".join(resolved_midi)
            raw_markers = str(params.get("markers_json") or "").strip()
            if raw_markers:
                import json as _json
                try:
                    parsed = _json.loads(raw_markers)
                except Exception as exc:
                    raise ConfigError(f"{node['id']}: markers_json must be valid JSON: {exc}") from exc
                if not isinstance(parsed, list):
                    raise ConfigError(f"{node['id']}: markers_json must be a JSON list.")
    elif node_type in {"audio_reward_judge", "best_of_n_select"}:
        if params.get("reference_dir"):
            ref_dir = (root / str(params["reference_dir"])).resolve()
            if not ref_dir.is_dir():
                raise ConfigError(f"{node['id']}: reference_dir must name an existing local folder.")
            params["reference_dir"] = str(ref_dir)
        if not links and not params.get("path"):
            raise ConfigError(f"{node['id']}: connect audio candidates or provide a local path.")
    elif bool(params["path"]) == bool(first_link):
        raise ConfigError(f"{node['id']}: use either a local audio file or one connected audio input.")
    if node_type == "audio_edit_stitch" and params["trim_end_sec"] > 0 and params["trim_end_sec"] <= params["trim_start_sec"]:
        raise ConfigError(f"{node['id']}: trim_end_sec must be greater than trim_start_sec.")
    if node_type == "audio_slicer" and params["min_sec"] > params["max_sec"]:
        raise ConfigError(f"{node['id']}: minimum clip duration exceeds maximum.")
    if node_type == "lyrics_aligner":
        if params["lyrics"] and params["lyrics_path"]:
            raise ConfigError(f"{node['id']}: provide lyrics text or a lyrics file.")
        if params["mode"] == "whisper":
            if Path(params["whisper_checkpoint"]).suffix.lower() != ".pt":
                raise ConfigError(f"{node['id']}: Whisper mode requires a local .pt checkpoint.")
        elif not (params["lyrics"] or params["lyrics_path"] or any(isinstance(item, AnnotationLink) for item in links)):
            raise ConfigError(f"{node['id']}: provide lyrics, a transcript or a caption manifest.")
    return AudioUtilityPlan(node_type, params)


def sweep_grid(params: dict[str, Any]) -> tuple[int, list[dict[str, int | float]]]:
    budget = params.get("max_runs", 8)
    if type(budget) is not int or not 1 <= budget <= MAX_WORKFLOW_RUNS:
        raise ConfigError(f"Parameter Sweep max_runs must be an integer from 1 to {MAX_WORKFLOW_RUNS}.")
    axes: dict[str, list[int | float]] = {}
    for axis, (lower, upper) in SWEEP_LIMITS.items():
        raw = params.get(axis)
        if raw is None or raw == "":
            continue
        if isinstance(raw, str):
            try:
                raw = [int(value) if axis == "seed" else float(value) for value in raw.split(",")]
            except ValueError:
                raise ConfigError(f"Parameter Sweep {axis} requires comma-separated numbers.") from None
        if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_WORKFLOW_RUNS:
            raise ConfigError(f"Parameter Sweep {axis} requires 1–{MAX_WORKFLOW_RUNS} values.")
        values = []
        for value in raw:
            if (type(value) not in (int, float) or (axis == "seed" and type(value) is not int)
                    or not lower <= value <= upper):
                raise ConfigError(f"Parameter Sweep {axis} values must be between {lower} and {upper}.")
            values.append(value if axis == "seed" else float(value))
        if len(set(values)) != len(values):
            raise ConfigError(f"Parameter Sweep {axis} contains duplicate values.")
        axes[axis] = values
    if not axes:
        raise ConfigError("Parameter Sweep requires at least one axis.")
    count = math.prod(map(len, axes.values()))
    if count > budget:
        raise ConfigError(f"Parameter Sweep requires {count} child runs, exceeding max_runs {budget}.")
    return budget, [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]
