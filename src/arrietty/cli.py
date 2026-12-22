from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import uvicorn

from . import __version__
from .checkpoints import download_required_checkpoints, missing_checkpoints
from .config import load_run_config
from .config_base import ConfigError
from .contracts import discover_project_paths
from .training.runtime import get_trainer_manager, is_managed_graph_config
from .server_security import require_loopback_bind
from .assets.vendor import USER_PROVISIONED_VENDOR_DIRS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arrietty",
        description="Train and generate music and audio across multiple backends.",
    )
    parser.add_argument("--version", action="version", version=f"arrietty {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("show-plan", help="Show repository metadata.")
    doctor_parser = subparsers.add_parser("doctor", help="Show GPU, dependency, and checkpoint status.")
    doctor_parser.add_argument("--config", default=None)

    production_parser = subparsers.add_parser("production-check", help="Fail on production environment, asset, quality, or license issues.")
    production_parser.add_argument("--config", required=True)
    production_parser.add_argument("--commercial", action="store_true")
    production_parser.add_argument("--accept-conditional-terms", action="store_true")
    production_parser.add_argument("--require-full-quality", action="store_true")

    audio_parser = subparsers.add_parser("validate-audio", help="Validate a generated WAV for basic production integrity.")
    audio_parser.add_argument("path")
    audio_parser.add_argument("--minimum-seconds", type=float, default=0.25)

    adapter_parser = subparsers.add_parser("validate-adapter", help="Validate adapter tensors for presence, finiteness, and non-zero values.")
    adapter_parser.add_argument("path")

    validate_parser = subparsers.add_parser("validate-manifest", help="Validate a CSV manifest.")
    validate_parser.add_argument("--manifest", required=True)

    dataset_validate_parser = subparsers.add_parser(
        "validate-dataset", help="Check a training CSV against its backend's dataset contract."
    )
    dataset_validate_parser.add_argument("--config", required=True)

    manifest_builder = subparsers.add_parser("build-manifest", help="Build a CSV manifest from a music folder.")
    manifest_builder.add_argument("--source-dir", required=True)
    manifest_builder.add_argument("--output", required=True)
    manifest_builder.add_argument("--recursive", action="store_true", default=False)
    manifest_builder.add_argument("--instrumental", action="store_true", default=False)

    dataset_parser = subparsers.add_parser("build-dataset-json", help="Convert a CSV manifest into ACE-Step dataset JSON.")
    dataset_parser.add_argument("--config", required=True)
    dataset_parser.add_argument("--output", default=None)

    download_parser = subparsers.add_parser("download-checkpoints", help="Download missing checkpoints for a config.")
    download_parser.add_argument("--config", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Run LoRA training, adapter training, or a full fine-tune where supported."
    )
    train_parser.add_argument("--config", required=True)

    generate_parser = subparsers.add_parser(
        "generate", help="Generate audio, MIDI, text or structured annotations.",
        description="Generate audio, MIDI, text or structured annotations. For optional-base "
        "backends, omit --adapter and clear all configured adapter paths. "
        "--base-model is for YuE2 only.",
    )
    generate_parser.add_argument("--config", required=True, help="Compiled eval RunConfig YAML.")
    generate_source = generate_parser.add_mutually_exclusive_group()
    generate_source.add_argument("--adapter", default=None, help="Override eval.adapter_path.")
    generate_source.add_argument(
        "--base-model", action="store_true",
        help="Generate from the unadapted YuE2 base model (text-conditioned acoustic path).",
    )
    generate_parser.add_argument("--output", default=None, help="Override the configured output path.")

    serve_parser = subparsers.add_parser("serve", help="Serve the web UI and HTTP API.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument(
        "--token",
        default=None,
        help="Explicit access token (defaults to ARRIETTY_SERVER_TOKEN or a random per-session token).",
    )
    serve_parser.add_argument(
        "--no-token",
        action="store_true",
        help="Disable per-session token authentication on trusted single-user loopback only (disallowed in container bridge mode).",
    )
    serve_parser.add_argument(
        "--allow-external-output",
        action="store_true",
        help="Allow API-triggered outputs, caches, and downloads outside the project root (local server only).",
    )

    environments_parser = subparsers.add_parser(
        "environments", help="List or provision isolated backend environments."
    )
    environment_commands = environments_parser.add_subparsers(dest="environment_command", required=True)
    environment_list = environment_commands.add_parser("list", help="List provisioned backend environments.")
    environment_list.add_argument("--root", default=None, help="Override the backend environment root.")
    environment_install = environment_commands.add_parser(
        "install", help="Install this Arrietty wheel and one backend extra into an isolated environment."
    )
    environment_install.add_argument("--backend", required=True)
    environment_install.add_argument("--wheel", required=True, help="Path to the exact Arrietty wheel to install.")
    environment_install.add_argument("--python", default=None, help="Python interpreter used to create the environment.")
    environment_install.add_argument("--root", default=None, help="Override the backend environment root.")
    environment_install.add_argument("--installer", choices=("pip", "uv"), default="pip")
    environment_install.add_argument(
        "--config-file", default=None,
        help=("uv configuration path or built-in profile name "
              "(torch-cu128; legacy gansynth-cu128 and nsynth-cu128 aliases; uv installer only)."),
    )
    environment_prepare = environment_commands.add_parser(
        "prepare", help="Prepare backend dependencies from the installed Arrietty package."
    )
    environment_prepare.add_argument("--backend", required=True)
    environment_prepare.add_argument("--root", default=None)
    environment_prepare.add_argument("--installer", choices=("pip", "uv"), default=None)
    environment_prepare.add_argument("--config-file", default=None)
    environment_prepare.add_argument(
        "--retain-failed-install", action="store_true",
        help="Preserve a failed or interrupted fresh install and block automatic recovery pending inspection.",
    )
    codec_attach = environment_commands.add_parser(
        "attach-lada-codec", help="Attach a separately provisioned LaDA MuCodec environment."
    )
    codec_attach.add_argument("--root", required=True, help="Absolute component root with staged source and weights.")
    codec_attach.add_argument("--python", required=True, help="Python in the separate codec virtual environment.")
    codec_attach.add_argument("--predictor-python", required=True, help="Python used by the LaDA predictor.")
    codec_attach.add_argument("--wheel", required=True, help="Exact Arrietty wheel installed in the codec environment.")
    codec_attach.add_argument("--lock", default=None, help="Optional dependency lock to identify in the attachment.")
    codec_status = environment_commands.add_parser(
        "lada-codec-status", help="Check the LaDA codec component's metadata, without loading models."
    )
    codec_status.add_argument("--root", required=True)
    vendors_parser = subparsers.add_parser(
        "vendors", help="Provision explicitly user-owned backend source checkouts."
    )
    vendor_commands = vendors_parser.add_subparsers(dest="vendor_command", required=True)
    vendor_fetch = vendor_commands.add_parser("fetch", help="Fetch a backend source checkout at its pinned revision.")
    vendor_fetch.add_argument(
        "--backend", required=True, choices=tuple(sorted(USER_PROVISIONED_VENDOR_DIRS))
    )
    vendor_fetch.add_argument("--root", required=True, help="Parent directory for the user-owned checkout.")

    recipe_parser = subparsers.add_parser(
        "recipe", help="List, inspect, or run 1-click Golden Recipes."
    )
    recipe_commands = recipe_parser.add_subparsers(dest="recipe_command", required=True)
    recipe_list = recipe_commands.add_parser("list", help="List available Golden Recipes.")
    recipe_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    recipe_inspect = recipe_commands.add_parser("inspect", help="Inspect a resolved Golden Recipe.")
    recipe_inspect.add_argument("recipe_id", help="Golden Recipe ID (style_genre, artist_vocal, instrument_stem, rl_polish).")
    recipe_inspect.add_argument("--backend", required=True, help="Tier-1 backend ID (e.g. acestep, acemusic_flash, diffrhythm2, yue2, stable_audio3, open_qwen_music).")
    recipe_inspect.add_argument("--vram", type=float, default=24.0, help="Target GPU VRAM budget in GB.")
    recipe_inspect.add_argument("--target-component", default=None, help="Optional target component (e.g. dit or lm).")
    recipe_inspect.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    recipe_run = recipe_commands.add_parser("run", help="Materialize or run a Golden Recipe.")
    recipe_run.add_argument("recipe_id", help="Golden Recipe ID.")
    recipe_run.add_argument("--backend", required=True, help="Tier-1 backend ID.")
    recipe_run.add_argument("--vram", type=float, default=24.0, help="Target GPU VRAM budget in GB.")
    recipe_run.add_argument("--target-component", default=None, help="Optional target component (e.g. dit or lm).")
    recipe_run.add_argument("--dataset", default="", help="Dataset manifest or folder path.")
    recipe_run.add_argument("--checkpoint", default="", help="Optional base or LoRA checkpoint path.")
    recipe_run.add_argument("--output-dir", default="", help="Optional output directory.")
    recipe_run.add_argument("--dry-run", action="store_true", help="Resolve and validate without launching training.")

    inspect_wf = subparsers.add_parser(
        "inspect-workflow",
        help="Inspect, export, or strip an Arrietty workflow embedded in an audio or MIDI file.",
    )
    inspect_wf.add_argument("file", help="Path to a WAV, FLAC, MP3, OGG, OPUS, or MIDI file.")
    inspect_wf.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    inspect_wf.add_argument("--export-graph", default=None, help="Write extracted workflow graph JSON to this path.")
    inspect_wf.add_argument("--strip-to", default=None, help="Write rewritten audio/MIDI with sanitized or stripped metadata.")
    inspect_wf.add_argument("--mode", choices=("portable", "off"), default="portable", help="Rewrite mode for --strip-to (default: portable).")
    return parser


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2))


def show_plan() -> None:
    from arrietty.model_backends.registry import iter_backend_modules

    paths = discover_project_paths()
    print("Arrietty Music Model Trainer")
    print(f"root={paths.root}")
    print(f"configs={paths.configs}")
    print(f"web={paths.web}")
    print("backends=" + ",".join(str(module.BACKEND) for module in iter_backend_modules()))


def _dependency_status(module_name: str) -> dict[str, object]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        # Preserve details from multi-line dependency errors in a bounded,
        # single-line summary.
        message = " ".join(str(exc).split())
        if len(message) > 400:
            message = message[:397].rstrip() + "..."
        return {"ok": False, "error": f"{type(exc).__name__}: {message}"}
    return {"ok": True, "version": getattr(module, "__version__", None)}


def collect_doctor_report(config_path: str | None = None) -> dict[str, Any]:
    try:
        import torch
    except ModuleNotFoundError:
        torch = None
    payload: dict[str, Any] = {
        "python": str(Path(torch.__file__).resolve().parent.parent) if torch is not None else sys.prefix,
        "python_version": sys.version.split()[0],
        "executable": sys.executable,
        "torch_version": torch.__version__ if torch is not None else None,
        "cuda_version": torch.version.cuda if torch is not None else None,
        "cuda_available": bool(torch.cuda.is_available()) if torch is not None else False,
        "gpu_count": int(torch.cuda.device_count()) if torch is not None else 0,
        "gpu_name": torch.cuda.get_device_name(0) if torch is not None and torch.cuda.is_available() else None,
        "dependencies": {
            "torch": _dependency_status("torch"),
            "diffusers": _dependency_status("diffusers"),
            "accelerate": _dependency_status("accelerate"),
            "lightning": _dependency_status("lightning"),
            "loguru": _dependency_status("loguru"),
            "peft": _dependency_status("peft"),
            "soundfile": _dependency_status("soundfile"),
            "sentencepiece": _dependency_status("sentencepiece"),
            "tensorboard": _dependency_status("tensorboard"),
            "torchcodec": _dependency_status("torchcodec"),
            "transformers": _dependency_status("transformers"),
            "vector_quantize_pytorch": _dependency_status("vector_quantize_pytorch"),
        },
    }
    if config_path:
        config = load_run_config(config_path)
        if config.trainer.backend == "minimax_music3":
            from arrietty.assets.minimax_music3 import missing_minimax_music3_assets

            config_missing = missing_minimax_music3_assets(config)
        else:
            config_missing = missing_checkpoints(
                config.trainer.checkpoints_dir,
                config.trainer.model_variant,
                backend=config.trainer.backend,
                config=config,
            )
        payload["config"] = {
            "path": str(config.source_path or Path(config_path).resolve()),
            "backend": config.trainer.backend,
            "vendor_repo": str(config.trainer.vendor_repo) if config.trainer.vendor_repo else None,
            "vendor_train_py_exists": (config.trainer.vendor_repo / "train.py").is_file() if config.trainer.vendor_repo else None,
            "checkpoints_dir": str(config.trainer.checkpoints_dir),
            "missing_checkpoints": config_missing,
            "model_variant": config.trainer.model_variant,
        }
    return payload


def doctor(config_path: str | None = None) -> None:
    _print_json(collect_doctor_report(config_path))


def production_check_command(
    config_path: str, *, commercial: bool, require_full_quality: bool,
    accept_conditional_terms: bool,
) -> None:
    from arrietty.production_preflight import production_report

    report = production_report(
        load_run_config(config_path), commercial=commercial,
        require_full_quality=require_full_quality,
        accept_conditional_terms=accept_conditional_terms,
    )
    _print_json(report)
    if not report["ok"]:
        raise SystemExit(2)


def validate_audio_command(path: str, minimum_seconds: float) -> None:
    from arrietty.audio_quality import inspect_wav

    report = inspect_wav(path, minimum_seconds=minimum_seconds)
    _print_json(report)
    if not report["ok"]:
        raise SystemExit(2)


def validate_adapter_command(path: str) -> None:
    from arrietty.adapter_quality import inspect_adapter, inspect_adapter_tree

    source = Path(path)
    report = inspect_adapter(source) if source.is_file() else inspect_adapter_tree(source)
    _print_json(report)
    if not report["ok"]:
        raise SystemExit(2)


def validate_manifest_command(manifest: str) -> None:
    from .data.manifest import validate_manifest

    _print_json(validate_manifest(manifest).to_dict())


def validate_dataset_command(config_path: str) -> int:
    from arrietty.data.dataset_validation import REQUIREMENTS, validate_canonical_dataset

    config = load_run_config(config_path)
    if config.run_mode != "train":
        raise ConfigError("validate-dataset requires a training config (run_mode=train)")
    backend = config.trainer.backend
    if backend in {"deepafx_st", "diffsinger", "folkrnn", "rule_guided_music"}:
        from arrietty.data.noncanonical_validation import validate_noncanonical_dataset

        report = validate_noncanonical_dataset(config)
        _print_json(report)
        return 0 if report["compatible"] else 2
    if backend not in REQUIREMENTS:
        raise ConfigError(
            f"{backend} has no canonical CSV validation contract; use its backend-specific training data checks."
        )
    manifest = config.dataset.manifest_csv
    if manifest is None:
        raise ConfigError(f"{backend} has no dataset.manifest_csv to validate")
    report = validate_canonical_dataset(
        manifest,
        target_backend=backend,
        check_files=True,
        special_source=(config.muse.train_jsonl or config.dataset.dataset_json) if backend == "muse" else None,
        config=config,
    )
    _print_json(report)
    return 0 if report["compatible"] else 2


def build_manifest_command(source_dir: str, output: str, recursive: bool, instrumental: bool) -> None:
    from .data.folder_manifest import build_manifest_from_folder

    _print_json(
        build_manifest_from_folder(
            source_dir,
            output,
            recursive=recursive,
            instrumental=instrumental,
        )
    )


def build_dataset_json_command(config_path: str, output: str | None) -> None:
    from .data.acestep_dataset import build_acestep_dataset_json

    config = load_run_config(config_path)
    if config.dataset.manifest_csv is None:
        raise SystemExit("dataset.manifest_csv is required in the config.")
    output_json = Path(output).resolve() if output else (config.dataset.dataset_json or (config.output_dir / "dataset.json"))
    payload = build_acestep_dataset_json(
        config.dataset.manifest_csv,
        output_json,
        dataset_name=config.project_name,
        custom_tag=config.dataset.custom_tag,
        tag_position=config.dataset.tag_position,
        genre_ratio=config.dataset.genre_ratio,
        all_instrumental=config.dataset.all_instrumental,
    )
    _print_json({"output": str(output_json), "samples": len(payload["samples"])})


def download_checkpoints_command(config_path: str) -> None:
    from arrietty.assets.runtime import download_runtime_assets

    config = load_run_config(config_path)
    before = missing_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend=config.trainer.backend,
        config=config,
    )
    downloaded = download_required_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend=config.trainer.backend,
        config=config,
    )
    after = missing_checkpoints(
        config.trainer.checkpoints_dir,
        config.trainer.model_variant,
        backend=config.trainer.backend,
        config=config,
    )
    assets = download_runtime_assets(config)
    _print_json({"missing_before": before, "downloaded": downloaded, "runtime_assets": assets, "missing_after": after})


def _run_exit_code(final_state: dict) -> int:
    return 0 if final_state.get("status") == "completed" else 1


def train_command(config_path: str) -> int:
    config = load_run_config(config_path)
    manager = get_trainer_manager()
    record = manager.start_run(config.source_path or Path(config_path).resolve())
    print(f"run_id={record.run_id}")
    print(f"output_dir={record.output_dir}")
    for event in manager.iter_events(record.run_id):
        suffix = f" payload={json.dumps(event['payload'])}" if event["payload"] else ""
        print(f"[{event['timestamp']}] {event['level']} {event['kind']}: {event['message']}{suffix}")
    final_state = manager.wait_for_run(record.run_id)
    print(f"status={final_state['status']}")
    if final_state["error"]:
        print(f"error={final_state['error']}")
    return _run_exit_code(final_state)


def _apply_generate_overrides(
    config,
    *,
    adapter: str | None,
    output: str | None,
    base_model: bool = False,
):
    object.__setattr__(config, "run_mode", "generate")
    if base_model:
        if config.trainer.backend != "yue2":
            raise ConfigError("--base-model is currently supported only for YuE2")
        object.__setattr__(config, "yue2", replace(config.yue2, generation_mode="base", nar_companion="none"))
        object.__setattr__(config, "eval", replace(config.eval, adapter_path=None))
    if adapter:
        object.__setattr__(config, "eval", replace(config.eval, adapter_path=Path(adapter).resolve()))
        if config.trainer.backend == "yue2":
            object.__setattr__(config, "yue2", replace(config.yue2, generation_mode="adapter"))
    if output:
        object.__setattr__(config, "eval", replace(config.eval, audio_output=Path(output).resolve()))
        if config.trainer.backend == "folkrnn":
            object.__setattr__(config, "folkrnn", replace(config.folkrnn, output_path=Path(output).resolve()))
    return config


def generate_command(
    config_path: str,
    adapter: str | None = None,
    output: str | None = None,
    *,
    base_model: bool = False,
) -> int:
    if is_managed_graph_config(config_path):
        if adapter or output or base_model:
            raise ConfigError("Edit and compile the managed workflow graph to change generation settings.")
        snapshot = Path(config_path).resolve()
        parents = snapshot.parents
        root = (parents[4] if len(parents) > 4 and snapshot.name == "config.yaml"
                and parents[0].name.startswith("run-") and parents[2].name == "graph-configs"
                and parents[3].name == "output" else None)
        manager = get_trainer_manager(root) if root is not None else get_trainer_manager()
        record = manager.start_run(snapshot, graph_path=snapshot.with_name("workflow.graph.json"))
    else:
        config = _apply_generate_overrides(
            load_run_config(config_path, run_mode="generate", validate=False),
            adapter=adapter, output=output, base_model=base_model,
        )
        config.validate()
        manager = get_trainer_manager()
        record = manager.start_run(config)
    print(f"run_id={record.run_id}")
    print(f"output_dir={record.output_dir}")
    for event in manager.iter_events(record.run_id):
        suffix = f" payload={json.dumps(event['payload'])}" if event["payload"] else ""
        print(f"[{event['timestamp']}] {event['level']} {event['kind']}: {event['message']}{suffix}")
    final_state = manager.wait_for_run(record.run_id)
    print(f"status={final_state['status']}")
    if final_state["error"]:
        print(f"error={final_state['error']}")
    return _run_exit_code(final_state)


def serve_command(
    host: str,
    port: int,
    *,
    allow_external_output: bool = False,
    token: str | None = None,
    no_token: bool = False,
) -> None:
    from .api import create_app
    from .server_security import _container_bridge_enabled, generate_server_token

    try:
        require_loopback_bind(host)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    bridge_enabled = _container_bridge_enabled()
    if no_token:
        if bridge_enabled:
            raise SystemExit(
                "Refusing --no-token while ARRIETTY_ALLOW_CONTAINER_BRIDGE=1 is enabled. "
                "Use the default per-session token or set --token / ARRIETTY_SERVER_TOKEN."
            )
        effective_token: str | None = None
    else:
        effective_token = (token or os.environ.get("ARRIETTY_SERVER_TOKEN") or "").strip() or generate_server_token()

    display_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    if bridge_enabled:
        print(
            f"WARNING: Container bridge mode is enabled; publish ports on host loopback only "
            f"(-p 127.0.0.1:{port}:{port}) and keep the access token private.",
            flush=True,
        )
    if effective_token:
        print(
            f"Arrietty Studio URL: http://{display_host}:{port}/?token={effective_token}",
            flush=True,
        )
        print(
            "API clients may also send 'Authorization: Bearer <token>' or 'X-Arrietty-Token: <token>'.",
            flush=True,
        )
    else:
        print(
            f"WARNING: Running without token authentication on http://{display_host}:{port}/ "
            "(single-user trusted loopback only).",
            flush=True,
        )

    uvicorn.run(
        create_app(allow_external_output=allow_external_output, auth_token=effective_token),
        host=host,
        port=port,
        log_level="info",
    )


def environments_command(
    action: str,
    *,
    backend: str | None = None,
    wheel: str | None = None,
    python: str | None = None,
    root: str | None = None,
    installer: str | None = None,
    config_file: str | None = None,
    predictor_python: str | None = None,
    lock: str | None = None,
    retain_failed_install: bool = False,
) -> None:
    from arrietty.backend_environments import (
        environment_rows,
        install_backend_environment,
        list_backend_environments,
    )

    if action in ("attach-lada-codec", "lada-codec-status"):
        from arrietty.lada_band_codec_component import attach_codec_component, codec_component_status

        try:
            if action == "lada-codec-status" and root:
                _print_json(codec_component_status(root))
                return
            if root and python and predictor_python and wheel:
                result = attach_codec_component(root, python=python, predictor_python=predictor_python,
                                                wheel=wheel, lock=lock)
                _print_json({"component": root, "identity_sha256": result["identity_sha256"],
                             "runtime_compatible": None})
                return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            raise ConfigError(f"Could not attach LaDA codec component: {exc}") from exc
        raise ConfigError("LaDA codec component command is missing required paths")
    if action == "list":
        _print_json({"environments": environment_rows(list_backend_environments(root=root))})
        return
    if action == "prepare" and backend:
        from arrietty.backend_preparation import ensure_backend_environment

        try:
            environment = ensure_backend_environment(
                backend, root=root, installer=installer, config_file=config_file,
                **({"retain_failed_install": True} if retain_failed_install else {}),
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            raise ConfigError(f"Could not prepare backend dependencies: {exc}") from exc
        _print_json(environment.to_dict())
        return
    if action == "install" and backend and wheel:
        from arrietty.model_backends.registry import all_backend_ids

        if backend not in all_backend_ids():
            raise ConfigError(f"Unknown backend {backend!r}")
        try:
            environment = install_backend_environment(
                backend, wheel=wheel, python=python, root=root, installer=installer or "pip",
                config_file=config_file,
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            raise ConfigError(f"Could not install backend environment: {exc}") from exc
        _print_json(environment.to_dict())
        return
    raise ConfigError("environments install requires --backend and --wheel")


def vendors_command(action: str, *, backend: str, root: str) -> None:
    if action != "fetch":
        raise ConfigError(f"Unknown vendors action {action!r}")
    from arrietty.assets.vendor import VENDOR_SOURCES, provision_vendor_source

    destination = provision_vendor_source(backend, root=root)
    source = VENDOR_SOURCES[backend]
    _print_json({
        "backend": backend,
        "path": str(destination),
        "repository": source.repository,
        "revision": source.revision,
    })


def recipe_command(
    action: str,
    *,
    recipe_id: str | None = None,
    backend: str | None = None,
    vram: float = 24.0,
    target_component: str | None = None,
    dataset: str = "",
    checkpoint: str = "",
    output_dir: str = "",
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    from arrietty.graph import compile_graph_spec
    from arrietty.training.golden_recipes import (
        instantiate_golden_recipe_graph,
        list_golden_recipes,
        resolve_golden_recipe,
        resolved_recipe_to_dict,
    )

    if action == "list":
        items = list_golden_recipes()
        if as_json:
            _print_json({"recipes": items})
        else:
            for item in items:
                print(f"{item['id']:16s}  {item['title']:20s}  ({item['recommended_clips']})")
        return 0

    if not recipe_id or not backend:
        raise ConfigError("recipe_id and --backend are required.")

    resolved = resolve_golden_recipe(
        recipe_id,
        backend,
        vram_gb=vram,
        target_component=target_component,
    )
    if action == "inspect":
        payload = resolved_recipe_to_dict(resolved)
        if as_json:
            _print_json(payload)
        else:
            print(f"Recipe: {resolved.recipe.id} ({resolved.recipe.title})")
            print(f"Backend: {resolved.canonical_backend_id} (vram={resolved.vram_gb:.0f} GB, component={resolved.target_component})")
            print(f"Quantization: {resolved.training_config.get('quantization_mode')} | Optimizer: {resolved.training_config.get('optimizer_type')}")
            for note in resolved.compatibility_notes:
                print(f"Note: {note}")
        return 0

    if action == "run":
        paths = discover_project_paths()
        graph = instantiate_golden_recipe_graph(
            recipe_id,
            backend,
            vram_gb=vram,
            target_component=target_component,
            dataset_path=dataset,
            checkpoint_path=checkpoint,
            project_root=paths.root,
        )
        compiled = compile_graph_spec(graph)
        if dry_run:
            _print_json(
                {
                    "dry_run": True,
                    "recipe_id": resolved.recipe.id,
                    "backend": compiled.backend,
                    "vram_gb": resolved.vram_gb,
                    "compatibility_notes": list(resolved.compatibility_notes),
                    "node_count": len(graph.get("nodes", [])),
                }
            )
            return 0
        out_root = Path(output_dir).resolve() if output_dir else (paths.root / "output" / f"recipe_{resolved.recipe.id}_{compiled.backend}")
        out_root.mkdir(parents=True, exist_ok=True)
        cfg_file = out_root / "recipe_config.yaml"
        cfg_file.write_text(compiled.yaml_text, encoding="utf-8")
        return train_command(str(cfg_file))

    raise ConfigError(f"Unknown recipe action {action!r}")


def _assert_not_input_alias(source: Path, destination: Path, label: str) -> None:
    src_resolved = source.resolve()
    dst_resolved = destination.resolve()
    if dst_resolved == src_resolved:
        raise ConfigError(f"{label} path must not alias input file: {destination}")
    if destination.exists():
        try:
            if os.path.samefile(src_resolved, destination):
                raise ConfigError(f"{label} path must not alias input file: {destination}")
        except OSError:
            pass


def _atomic_write_bytes(destination: Path, data: bytes) -> None:
    import tempfile

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent, prefix=f".{destination.stem}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, destination)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def inspect_workflow_command(
    file_path: str,
    *,
    as_json: bool = False,
    export_graph: str | None = None,
    strip_to: str | None = None,
    mode: str = "portable",
) -> int:
    from .audio_workflow_codecs import WorkflowMetadataError
    from .workflow_audio_metadata import extract_workflow_from_file, rewrite_audio_workflow_bytes

    source = Path(file_path)
    if not source.exists():
        raise FileNotFoundError(f"Media file not found: {source}")
    paths = discover_project_paths()
    if export_graph:
        _assert_not_input_alias(source, Path(export_graph), "--export-graph")
    if strip_to:
        _assert_not_input_alias(source, Path(strip_to), "--strip-to")

    if strip_to and mode == "off" and not export_graph:
        rewritten = rewrite_audio_workflow_bytes(source, mode="off", project_root=paths.root)
        try:
            envelope = extract_workflow_from_file(source)
        except WorkflowMetadataError:
            envelope = None
        _atomic_write_bytes(Path(strip_to), rewritten)
    else:
        envelope = extract_workflow_from_file(source)
        if strip_to:
            rewritten = rewrite_audio_workflow_bytes(source, mode=mode, project_root=paths.root)  # type: ignore[arg-type]
            _atomic_write_bytes(Path(strip_to), rewritten)

    if export_graph:
        if envelope is None:
            raise ConfigError(f"No embedded Arrietty workflow found in: {source}")
        _atomic_write_bytes(Path(export_graph), json.dumps(envelope["graph"], indent=2).encode("utf-8"))

    if as_json:
        _print_json({
            "file": str(source.resolve()),
            "has_workflow": envelope is not None,
            "envelope": envelope,
            "exported_graph": str(Path(export_graph).resolve()) if export_graph else None,
            "stripped_to": str(Path(strip_to).resolve()) if strip_to else None,
            "strip_mode": mode if strip_to else None,
        })
        return 0 if (envelope is not None or strip_to) else 1
    elif envelope is not None:
        graph = envelope["graph"]
        print(f"workflow={graph.get('name', 'Workflow')} version={graph.get('version')} nodes={len(graph.get('nodes', []))}")
        print(f"backend={envelope.get('backend', '')} variant={envelope.get('model_variant', '')} seed={envelope.get('effective_seed')} mode={envelope.get('embed_mode')}")
    elif strip_to:
        print(f"No embedded workflow found; wrote clean copy to {strip_to} (mode={mode}).")
    else:
        print(f"No embedded Arrietty workflow found in: {source}", file=sys.stderr)
        return 1
    return 0


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "show-plan":
        show_plan()
    elif args.command == "doctor":
        doctor(args.config)
    elif args.command == "production-check":
        production_check_command(
            args.config, commercial=args.commercial,
            require_full_quality=args.require_full_quality,
            accept_conditional_terms=args.accept_conditional_terms,
        )
    elif args.command == "validate-audio":
        validate_audio_command(args.path, args.minimum_seconds)
    elif args.command == "validate-adapter":
        validate_adapter_command(args.path)
    elif args.command == "validate-manifest":
        validate_manifest_command(args.manifest)
    elif args.command == "validate-dataset":
        return validate_dataset_command(args.config)
    elif args.command == "build-manifest":
        build_manifest_command(args.source_dir, args.output, args.recursive, args.instrumental)
    elif args.command == "build-dataset-json":
        build_dataset_json_command(args.config, args.output)
    elif args.command == "download-checkpoints":
        download_checkpoints_command(args.config)
    elif args.command == "train":
        return train_command(args.config)
    elif args.command == "generate":
        return generate_command(
            args.config, adapter=args.adapter, output=args.output, base_model=args.base_model,
        )
    elif args.command == "serve":
        serve_command(
            args.host,
            args.port,
            allow_external_output=args.allow_external_output,
            token=args.token,
            no_token=args.no_token,
        )
    elif args.command == "environments":
        environments_command(
            args.environment_command,
            backend=getattr(args, "backend", None),
            wheel=getattr(args, "wheel", None),
            python=getattr(args, "python", None),
            root=args.root,
            installer=getattr(args, "installer", None),
            config_file=getattr(args, "config_file", None),
            predictor_python=getattr(args, "predictor_python", None),
            lock=getattr(args, "lock", None),
            retain_failed_install=getattr(args, "retain_failed_install", False),
        )
    elif args.command == "vendors":
        vendors_command(args.vendor_command, backend=args.backend, root=args.root)
    elif args.command == "recipe":
        return recipe_command(
            args.recipe_command,
            recipe_id=getattr(args, "recipe_id", None),
            backend=getattr(args, "backend", None),
            vram=float(getattr(args, "vram", 24.0)),
            target_component=getattr(args, "target_component", None),
            dataset=str(getattr(args, "dataset", "")),
            checkpoint=str(getattr(args, "checkpoint", "")),
            output_dir=str(getattr(args, "output_dir", "")),
            dry_run=bool(getattr(args, "dry_run", False)),
            as_json=bool(getattr(args, "as_json", False)),
        )
    elif args.command == "inspect-workflow":
        return inspect_workflow_command(
            args.file,
            as_json=bool(getattr(args, "as_json", False)),
            export_graph=getattr(args, "export_graph", None),
            strip_to=getattr(args, "strip_to", None),
            mode=str(getattr(args, "mode", "portable")),
        )
    return 0


def _windows_terminate(exit_code: int) -> None:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(ctypes.c_void_p(-1), exit_code)


def main() -> None:
    args = build_parser().parse_args()
    from .audio_workflow_codecs import WorkflowMetadataError
    from .data.manifest import ManifestError

    try:
        exit_code = _dispatch(args)
    except (ConfigError, ManifestError, WorkflowMetadataError, FileNotFoundError, OSError) as exc:
        # Expected operator mistakes (bad config, malformed manifest, missing file)
        # are not bugs: report one clean line instead of a traceback.
        print(f"error: {exc}", file=sys.stderr)
        exit_code = 1

    # Skip unstable native DLL detach handlers while preserving the command's exit code.
    if sys.platform == "win32":
        sys.stdout.flush()
        sys.stderr.flush()
        _windows_terminate(exit_code)
        return
    if exit_code:
        raise SystemExit(exit_code)
