"""Built-in workspace control node definitions.

These nodes are intentionally standalone: they describe workspace-wide policy
and live services rather than data flowing through trainer or inference ports.
Runtime modules import heavy optional dependencies lazily so catalog generation
remains usable in the lightweight documentation environment.
"""

from __future__ import annotations

from typing import Any

from arrietty.graph_layout import DEFAULT_NODE_POSITIONS
from arrietty.graph_shared import ROLE_WORKSPACE_CONTROL

WORKSPACE_CONTROL_NODE_TYPES = (
    "custom_nodes",
    "hardware_guard",
    "python_environment",
    "weights_cache",
    "seed_recipe",
    "watch_folder",
    "monitor_loudness",
)


def _field(
    key: str,
    label: str,
    kind: str,
    default: Any,
    *,
    section: str,
    options: list[str] | None = None,
    minimum: int | float | None = None,
    maximum: int | float | None = None,
    step: int | float | None = None,
    help_text: str | None = None,
) -> dict[str, Any]:
    field: dict[str, Any] = {"key": key, "label": label, "kind": kind, "section": section, "default": default}
    if options is not None:
        field["options"] = options
    if minimum is not None:
        field["min"] = minimum
    if maximum is not None:
        field["max"] = maximum
    if step is not None:
        field["step"] = step
    if help_text:
        field["help"] = help_text
    return field


def _node(
    node_type: str,
    title: str,
    description: str,
    fields: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "type": node_type,
        "title": title,
        "category": "workspace",
        "description": description,
        "role": ROLE_WORKSPACE_CONTROL,
        "singleton": True,
        "canvas": DEFAULT_NODE_POSITIONS[node_type],
        "inputs": [],
        "outputs": [],
        "summary_fields": [field["key"] for field in fields[:3]],
        "fields": fields,
    }


def workspace_node_definitions() -> dict[str, dict[str, Any]]:
    """Return the seven standalone Workspace Control node definitions."""
    return {
        "custom_nodes": _node(
            "custom_nodes",
            "Custom Nodes",
            "Scan and hot-reload trusted Python node plugins from the fixed workspace custom_nodes directory without restarting Arrietty.",
            [
                _field("auto_scan_custom_nodes", "Auto-scan Custom Nodes", "boolean", True, section="Plugin Discovery"),
                _field("hot_reload_custom_nodes", "Hot Reload", "boolean", True, section="Plugin Discovery"),
                _field("poll_interval_seconds", "Poll Interval (s)", "number", 2, section="Plugin Discovery", minimum=1, maximum=60, step=1),
                _field("strict_validation", "Strict Validation", "boolean", True, section="Plugin Discovery"),
            ],
        ),
        "hardware_guard": _node(
            "hardware_guard",
            "Hardware & VRAM Guard",
            "Apply device placement, conservative VRAM budgeting, process priority, and cache cleanup policy across the workspace run.",
            [
                _field("preferred_device", "Preferred Device", "select", "auto", section="Device", options=["auto", "cuda:0", "cuda:1", "cpu"]),
                _field("vram_budget_gb", "VRAM Budget (GB)", "number", 0, section="Memory", minimum=0, maximum=192, step=1,
                       help_text="0 selects automatic memory behavior. Values up to 16 GB enable conservative memory defaults."),
                _field("idle_unload_seconds", "Idle Unload After (s)", "number", 0, section="Memory", minimum=0, maximum=3600, step=30),
                _field("process_priority", "Process Priority", "select", "normal", section="Process", options=["normal", "below_normal"]),
            ],
        ),
        "python_environment": _node(
            "python_environment",
            "Python Environment",
            "Select and verify the backend Python environment policy, including a strictly validated set of additional package requirements.",
            [
                _field("backend", "Backend", "string", "auto", section="Environment",
                       help_text="Use auto to resolve the backend from the active trainer or inference sink."),
                _field("python_version", "Python Version", "select", "auto", section="Environment", options=["auto", "3.10", "3.11", "3.12"]),
                _field("auto_prepare", "Auto Prepare", "boolean", False, section="Environment"),
                _field("extra_packages", "Extra Packages", "string", "", section="Dependencies",
                       help_text="Comma-separated PEP 508-style package specifiers. Shell text and arbitrary commands are rejected."),
            ],
        ),
        "weights_cache": _node(
            "weights_cache",
            "Weights & Cache Hub",
            "Control Hub offline behavior, transfer acceleration, local weight preference, and bounded workspace cache maintenance.",
            [
                _field("hf_hub_offline", "HF Hub Offline", "boolean", False, section="Weights"),
                _field("hf_transfer_enabled", "HF Transfer Enabled", "boolean", True, section="Weights"),
                _field("cache_limit_gb", "Cache Limit (GB)", "number", 0, section="Cache", minimum=0, maximum=2000, step=5,
                       help_text="0 means unlimited. Pruning remains scoped to temporary/cache subdirectories."),
                _field("prefer_local_mirror", "Prefer Local Mirror", "boolean", True, section="Weights"),
            ],
        ),
        "seed_recipe": _node(
            "seed_recipe",
            "Seed & Recipe Lock",
            "Resolve reproducible run seeds, deterministic execution flags, and recipe metadata embedded with each materialized run.",
            [
                _field("seed_mode", "Seed Mode", "select", "fixed", section="Seed", options=["fixed", "increment", "random"]),
                _field("master_seed", "Master Seed", "number", 42, section="Seed", minimum=0, maximum=2147483647, step=1),
                _field("deterministic_algorithms", "Deterministic Algorithms", "boolean", False, section="Determinism"),
                _field("embed_recipe_metadata", "Embed Recipe Metadata", "boolean", True, section="Recipe"),
                _field(
                    "workflow_embed_mode",
                    "Audio Workflow Embed",
                    "select",
                    "inherit",
                    section="Recipe",
                    options=["inherit", "full", "portable", "off"],
                    help_text=(
                        "Control workflow metadata embedded into generated audio/MIDI files "
                        "(inherit follows Embed Recipe Metadata and environment defaults)."
                    ),
                ),
            ],
        ),
        "watch_folder": _node(
            "watch_folder",
            "Watch Folder",
            "Scan the fixed workspace watch_inbox directory for settled audio or symbolic files and record them for compile-only or queued ingestion.",
            [
                _field("enabled", "Enabled", "boolean", False, section="Watcher"),
                _field("file_extensions", "File Extensions", "string", ".wav,.mid,.abc", section="Watcher"),
                _field("poll_interval_seconds", "Poll Interval (s)", "number", 5, section="Watcher", minimum=2, maximum=60, step=1),
                _field("debounce_seconds", "Debounce (s)", "number", 2, section="Watcher", minimum=1, maximum=30, step=1),
                _field("auto_launch_mode", "Auto Launch Mode", "select", "compile_only", section="Ingest", options=["compile_only", "enqueue_job"]),
            ],
        ),
        "monitor_loudness": _node(
            "monitor_loudness",
            "Monitor & Loudness",
            "Configure preview monitoring, loudness targets, export normalization, and level-matched A/B comparison policy.",
            [
                _field("auto_preview", "Auto Preview", "boolean", True, section="Monitoring"),
                _field("target_lufs", "Target Loudness (LUFS)", "number", -14.0, section="Loudness", minimum=-24.0, maximum=-1.0, step=0.5),
                _field("normalize_on_export", "Normalize On Export", "boolean", False, section="Export"),
                _field("export_format", "Export Format", "select", "wav24", section="Export", options=["wav24", "wav16", "flac"]),
                _field("ab_level_match", "A/B Level Match", "boolean", True, section="Monitoring"),
            ],
        ),
    }
