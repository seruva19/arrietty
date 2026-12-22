#!/usr/bin/env python
"""Emit a backend skeleton and list its required shared-table entries.

The generated files leave the upstream objective, dataset contract, and sampler as
explicit required inputs. They must be derived from the cited upstream source before
the backend can be used.

    python scripts/new_backend.py --backend musemorphose --name MuseMorphose \\
        --modality symbolic --repo https://github.com/YatingMusic/MuseMorphose \\
        --revision 0695702 --license "MIT code; CC-BY-4.0 weights"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Shared tables that require a manual entry for every new backend.
REMAINING_MANUAL_EDITS = (
    ("src/arrietty/manifests/<family>.py", "single-source BackendManifest declaration (card, weights, license, provenance, readiness, extras, production spec, vendor contract, optimization)"),
    ("src/arrietty/config.py", "re-export the config class"),
    ("src/arrietty/config_run.py", "import, dataclass field, and from_dict entry (the validator is declared in the backend module)"),
    ("src/arrietty/configs/serialization.py", "path-valued fields of the config section"),
    ("src/arrietty/checkpoints.py", "import plus the missing/download dispatch"),
    ("src/arrietty/checkpoint_paths.py", "variant directory layout"),
    ("src/arrietty/inference_capabilities.py", "capability chips and supported controls"),
    ("src/arrietty/data/dataset_validation.py", "display label and dataset rule"),
    ("src/arrietty/graph_catalog_data.py", "add to the dataset validator's target list"),
    ("src/arrietty/training/post_train_sample.py", "artefacts produced after training"),
    ("tests/test_graph_templates.py", "add the id to the explicit registration list"),
    ("pyproject.toml", "per-backend extra, and the same packages inside `all`"),
)

ALREADY_DERIVED = (
    "graph_layout.py - node positions follow the prefix rule",
    "graph_paths.py - checkpoint and vendor defaults follow the naming convention",
    "backend_readiness.py - declare READINESS in the backend module",
    "runtime_capabilities.py - declare RUNTIME_FLAGS in the backend module",
    "config_run.py validate dispatch - declare CONFIG_VALIDATOR in the backend module",
)

GAP = "# REQUIRED_UPSTREAM_CONTRACT: derive this from the cited upstream source."


def camel(backend: str) -> str:
    return "".join(part.capitalize() for part in re.split(r"[_-]", backend))


def write(path: Path, text: str, force: bool) -> bool:
    if path.exists() and not force:
        print(f"  skip (exists): {path.relative_to(ROOT)}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"  wrote: {path.relative_to(ROOT)}")
    return True


def config_module(args) -> str:
    cls = f"{camel(args.backend)}Config"
    return f'''from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("{args.backend}-base",)


@dataclass(slots=True)
class {cls}:
    {GAP}
    # One field per control the dataset, sampler and renderer nodes expose.
    context_length: int = 2048
    max_new_tokens: int = 1024
    top_p: float = 0.95
    temperature: float = 1.0
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "{cls}":
        data = payload or {{}}
        return cls(
            context_length=int(data.get("context_length", 2048)),
            max_new_tokens=int(data.get("max_new_tokens", 1024)),
            top_p=float(data.get("top_p", 0.95)),
            temperature=float(data.get("temperature", 1.0)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_{args.backend}_config(config: Any) -> None:
    if config.dataset.manifest_csv is None:
        raise ConfigError("{args.name} requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported {args.name} model variant; expected one of {{', '.join(VARIANTS)}}")
    section = getattr(config, "{args.backend}")
    if section.context_length < 64:
        raise ConfigError("{args.backend}.context_length is too small to hold an example")
    if section.max_new_tokens <= 0:
        raise ConfigError("{args.backend}.max_new_tokens must be positive")
    if not 0 < section.top_p <= 1 or section.temperature <= 0:
        raise ConfigError("{args.name} sampling controls are invalid")
'''


def assets_module(args) -> str:
    return f'''from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

{GAP}
# Pin a full 40-character revision: a moving `main` makes a run unreproducible and
# silently changes the declared runtime contract.
REPOS = {{
    "{args.backend}-base": ("{args.hub or 'org/repo'}", "{args.revision or '0' * 40}"),
}}

FILES = (
    "config.json",
    "model.safetensors",
)

VARIANT_DIRS = {{variant: variant for variant in REPOS}}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_{args.backend}_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_{args.backend}_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(target), allow_patterns=list(FILES))
    return {{"variant_dir": str(target), "repo_id": repo_id, "revision": revision}}
'''


def backend_module(args) -> str:
    return f'''from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.{args.backend} import validate_{args.backend}_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "{args.backend}", "{args.name}"
RUNTIME_CONTRACT = {{
    "train": ("native", "arrietty.training.{args.backend}", "train_{args.backend}_lora"),
    "generate": ("native", "arrietty.training.{args.backend}", "generate_{args.backend}"),
}}
MODEL_NODE_TYPE = "model_{args.backend}"
RUNTIME_NODE_TYPE = "runtime_{args.backend}"
TRAINER_NODE_TYPE = "trainer_{args.backend}"
OUTPUT_SUFFIX = "node-{args.backend.replace('_', '-')}"
{GAP}
# The probe tells you which modules PEFT can actually reach; do not copy this list
# from a sibling backend.
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,o_proj"
LORA_OVERRIDES = {{"rank": 16, "alpha": 32, "dropout": 0.05}}
CHECKPOINT_OVERRIDES = {{"save_every": 1}}
SAMPLE_OVERRIDES = {{"sample_every_n_epochs": 1, "sample_subdir": "samples"}}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "{args.backend}_data",
    "{args.backend}_sampling",
    "{args.backend}_renderer",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
# Generated backends begin with experimental operational support.
READINESS = {{
    "support": "experimental",
    "note": "{GAP.split('# ')[1]}",
    "terms": "{args.license}",
}}
RUNTIME_FLAGS = {{"gradient_checkpointing": True, "num_workers": False}}

_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"), ("renderer", "renderer"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {{
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="{args.name} Model",
            description="{GAP.split('# ')[1]}",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {{"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "{args.backend}-base", "options": ["{args.backend}-base"]}},
                {{"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["{args.backend}_checkpoints"]}},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="{args.name} Runtime",
            description="{GAP.split('# ')[1]}",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8, auto_download_default=True
            ),
        ),
        "{args.backend}_data": policy(
            node_type="{args.backend}_data", title="{args.name} Dataset",
            description="{GAP.split('# ')[1]}",
            role="symbolic_data_policy", canvas_key="{args.backend}_data",
            output_key="symbolic_data", output_label="symbolic data", output_kind="symbolic_data",
            summary_fields=["context_length"],
            fields=[
                {{"key": "context_length", "label": "Context Length", "kind": "integer",
                 "section": "Training", "default": 2048}},
            ],
        ),
        "{args.backend}_sampling": policy(
            node_type="{args.backend}_sampling", title="{args.name} Sampler",
            description="Generation length and nucleus sampling controls.",
            role="sampler_policy", canvas_key="{args.backend}_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["max_new_tokens", "top_p", "temperature"],
            fields=[
                {{"key": "max_new_tokens", "label": "Maximum New Tokens", "kind": "integer",
                 "section": "Sampling", "default": 1024}},
                {{"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.95}},
                {{"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 1.0}},
            ],
        ),
        "{args.backend}_renderer": policy(
            node_type="{args.backend}_renderer", title="{args.name} Renderer",
            description="Writes the artefact and renders playback; a SoundFont is optional.",
            role="renderer_policy", canvas_key="{args.backend}_renderer",
            output_key="renderer", output_label="renderer", output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[
                {{"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path",
                 "section": "Playback", "default": ""}},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="{args.name} LoRA Trainer",
            description="{GAP.split('# ')[1]}",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {{"key": "symbolic_data", "label": "symbolic data", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]}},
                {{"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]}},
                {{"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]}},
            ],
        ),
    }}


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("{args.backend}_"))
        for key in ("{args.backend}_data", "{args.backend}_sampling", "{args.backend}_renderer")
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {{"source": source, "source_port": port, "target": "trainer", "target_port": port}}
        for source, port in _PORTS
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {{"source": source, "source_port": port, "target": "inference", "target_port": port}}
        for source, port in _PORTS
    ]


def extend_compile_payload(
    payload: dict[str, Any], *, model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path,
) -> None:
    data = params(optional_inputs.get("symbolic_data"))
    sampler = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["{args.backend}"] = {{
        "context_length": int(data.get("context_length", 2048)),
        "max_new_tokens": int(sampler.get("max_new_tokens", 1024)),
        "top_p": float(sampler.get("top_p", 0.95)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }}
'''


def trainer_module(args) -> str:
    return f'''"""Trainer and generation entry points for {args.name}.

{GAP}
Fill in the objective from the upstream trainer, not from a sibling backend. Validate
that the objective uses the upstream representation and masks before enabling support.
"""

from __future__ import annotations

import functools
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.{args.backend} import variant_dir
from arrietty.runtime_capabilities import enable_gradient_checkpointing
from arrietty.training.{args.backend}_data import {camel(args.backend)}ManifestDataset, collate_{args.backend}

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "config.json").is_file():
        raise ConfigError(f"{args.name} checkpoint is missing: {{path}}")
    return path


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {{
                "backend": "{args.backend}",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "{args.modality}",
                "objective": "{GAP.split('# ')[1]}",
            }},
            indent=2,
        ),
        encoding="utf-8",
    )


def train_{args.backend}_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    raise NotImplementedError(
        "{args.name}: implement the training loop from the upstream trainer. "
        "The skeleton deliberately fails loudly rather than training on a guess."
    )


def generate_{args.backend}(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    raise NotImplementedError(
        "{args.name}: implement generation and independent adapter reload."
    )
'''


def data_module(args) -> str:
    cls = camel(args.backend)
    return f'''"""Dataset for {args.name}.

{GAP}
Derive the input representation from the pinned upstream tokenizer and data pipeline.
A shape-compatible alternative can silently train against the wrong contract.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


class {cls}ManifestDataset:
    def __init__(self, config: RunConfig, tokenizer: Any):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "{args.backend}")
        self.tokenizer = tokenizer
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("{args.name} manifest is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        raise NotImplementedError("{args.name}: build the example from the upstream data contract.")


def collate_{args.backend}(items: list[Any], *, pad_token_id: int):
    """Right-pad; padded positions leave both the loss and the attention mask."""
    import torch

    inputs, labels = zip(*items)
    width = max(int(item.shape[0]) for item in inputs)
    input_batch = torch.full((len(inputs), width), pad_token_id, dtype=torch.long)
    label_batch = torch.full((len(inputs), width), -100, dtype=torch.long)
    attention = torch.zeros((len(inputs), width), dtype=torch.long)
    for row, (sequence, target) in enumerate(zip(inputs, labels)):
        length = int(sequence.shape[0])
        input_batch[row, :length] = sequence
        label_batch[row, :length] = target
        attention[row, :length] = 1
    return input_batch, label_batch, attention
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", required=True, help="lowercase id, e.g. musemorphose")
    parser.add_argument("--name", required=True, help="display name, e.g. MuseMorphose")
    parser.add_argument("--modality", default="symbolic", choices=("symbolic", "audio", "singing"))
    parser.add_argument("--repo", default="", help="upstream repository URL")
    parser.add_argument("--revision", default="", help="pinned upstream revision")
    parser.add_argument("--hub", default="", help="Hugging Face repo id for the weights")
    parser.add_argument("--license", default="REQUIRED: declare upstream terms before use")
    parser.add_argument("--force", action="store_true", help="overwrite files that already exist")
    args = parser.parse_args()

    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.backend):
        print(f"invalid backend id: {args.backend!r}; use lowercase letters, digits and underscores")
        return 2

    print(f"Generating {args.name} ({args.backend})\n")
    written = 0
    for relative, text in (
        (f"src/arrietty/configs/{args.backend}.py", config_module(args)),
        (f"src/arrietty/assets/{args.backend}.py", assets_module(args)),
        (f"src/arrietty/model_backends/{args.backend}.py", backend_module(args)),
        (f"src/arrietty/training/{args.backend}.py", trainer_module(args)),
        (f"src/arrietty/training/{args.backend}_data.py", data_module(args)),
    ):
        written += write(ROOT / relative, text, args.force)

    print(f"\n{written} file(s) written.\n")
    print("Already derived - no edit needed:")
    for line in ALREADY_DERIVED:
        print(f"  - {line}")
    print("\nStill manual; complete these before enabling the backend:")
    for relative, what in REMAINING_MANUAL_EDITS:
        print(f"  [ ] {relative:45} {what}")
    print(
        "\nThe generated policy nodes (_data, _sampling, _renderer) are a PLACEHOLDER\n"
        "shape, not this model's controls. Replace them with what the model actually\n"
        "exposes - its conditioning, its objective schedule, its attribute knobs - or\n"
        "the workflow will compile while offering the user nothing the model can do.\n"
        "The graph editor template and the inference template are generated from those node\n"
        "definitions, so getting them right IS the example workflow."
    )
    print(
        "\nThen: write configs/%s/example.yaml, tests/test_%s.py and\n"
        "a validation command for %s. Keep READINESS experimental until its declared\n"
        "operations and required assets satisfy the release criteria."
        % (args.backend, args.backend, args.backend)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
