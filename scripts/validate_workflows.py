"""Headless training and inference workflow preflight for every registered backend.

This validates training, simple inference, and inference + Review graph
contracts and generated RunConfig objects without loading model weights or
starting a training process. Blank inference manifest inputs are bound to a
path-only fixture for compilation; task-specific empty inputs are reported as
requiring input, not passed as runnable workflows. Optional vendor checks
verify that each backend's required source files are available.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import re
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arrietty.config import ConfigError, load_run_config
from arrietty.configs.music_captioning import MODELS as MUSIC_CAPTIONERS
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import (
    INFERENCE_MANIFEST_BACKENDS,
    _inference_review_node_types,
    _inference_template_graph,
    _symbolic_inference_output,
    _template_graph,
)
from arrietty.inference_draft_contracts import PARAMETERIZED_INFERENCE_CONTRACTS
from arrietty.model_backends.registry import iter_backend_modules
from arrietty.training.runtime_prepare import validate_vendor_repo


def _validate_blank_ezaudio_inpainting(graph: dict, *, project_root: Path) -> bool:
    """Run the other graph and config guards with a real input on a copy."""
    nodes = {node.get("id"): node for node in graph.get("nodes", [])}
    sinks = [node for node in nodes.values() if node.get("type") == "inference_ezaudio"]
    if len(sinks) != 1:
        return False
    links = [
        edge for edge in graph.get("edges", [])
        if edge.get("target") == sinks[0].get("id")
        and edge.get("target_port") == "prompt"
        and edge.get("source_port") == "prompt"
    ]
    if len(links) != 1:
        return False
    prompt = nodes.get(links[0].get("source"))
    if not prompt or prompt.get("type") != "ezaudio_prompt":
        return False
    params = prompt.get("params")
    if (
        not isinstance(params, dict)
        or str(params.get("init_audio") or "").strip()
        or params.get("edit_start") is None
        or params.get("edit_end") is None
    ):
        return False

    # The original compile failed with the exact missing-input error. A real
    # WAV on a copy exposes invalid bounds and any later compiler defects;
    # it does not turn the original draft into a runnable workflow.
    probe = deepcopy(graph)
    probe_prompt = next(node for node in probe["nodes"] if node["id"] == prompt["id"])
    duration = float(params.get("seconds", 10.0))
    frames = max(1, int(duration * 24_000))
    with tempfile.TemporaryDirectory(prefix="ezaudio-input-probe-") as scratch:
        audio_path = Path(scratch) / "init.wav"
        with wave.open(str(audio_path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(24_000)
            audio.writeframes(bytes(2 * frames))
        probe_prompt["params"]["init_audio"] = str(audio_path)
        compile_graph_spec(probe, project_root=project_root)
    return True


def validate_inference_draft(
    graph: dict, *, backend: str, project_root: Path,
) -> tuple[str, object | None, str | None]:
    """Compile an inference graph or report a verified missing task input."""
    try:
        compiled = compile_graph_spec(graph, project_root=project_root)
    except Exception as exc:
        contract = PARAMETERIZED_INFERENCE_CONTRACTS.get(backend)
        if contract is None or re.search(contract, str(exc)) is None:
            raise
        if backend == "ezaudio" and (
            not isinstance(exc, ConfigError)
            or not _validate_blank_ezaudio_inpainting(graph, project_root=project_root)
        ):
            raise
        return "requires_input", None, str(exc)
    return "bound_compile", compiled, None


def _validate_shipped_cache(project_root: Path, backend: str) -> None:
    from arrietty.training.optimization_capabilities import optimization_capabilities

    path = project_root / "configs" / backend / "workflow-training.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    nodes = [node for node in graph["nodes"] if node["type"] == "precompute_cache"]
    if len(nodes) != 1:
        raise ValueError(f"{backend}: expected one shipped precompute_cache node")
    cache = nodes[0]
    caps = optimization_capabilities(backend)
    for key in ("vae_latents", "conditioning_embeddings"):
        if cache["params"].get(key) is not False:
            raise ValueError(f"{backend}: shipped {key} must default to false")
        if getattr(caps, f"precompute_{key}") and key in cache.get("hidden_fields", []):
            raise ValueError(f"{backend}: shipped precompute_cache hides supported {key}")


def validate_backend(project_root: Path, backend: str, *, check_vendor: bool) -> dict[str, object]:
    from arrietty.model_backends.registry import get_backend_module

    backend_module = get_backend_module(backend)
    if backend in {"riffusion", "ming_omni_tts", "m2ugen", "lada_band", "jukebox"}:
        _validate_shipped_cache(project_root, backend)
    training_supported = bool(getattr(backend_module, "TRAINING_SUPPORTED", True))
    symbolic_output = bool(getattr(backend_module, "SYMBOLIC_DATA_ONLY", False))
    direct_audio = bool(getattr(backend_module, "DIRECT_DATA_ONLY", False))
    definitions = _node_type_map(project_root)
    graph = _template_graph(project_root, backend, definitions) if training_supported else None
    nodes = {str(node["id"]): node for node in graph.get("nodes", [])} if graph else {}
    cadence = 0
    compiled = None
    training_required_input = None
    if training_supported:
        if "sample-output" not in nodes:
            raise ValueError(f"{backend}: template has no sample-output node")
        if not any(
        edge.get("source") == "trainer"
        and edge.get("source_port") == "samples"
        and edge.get("target") == "sample-output"
        for edge in graph.get("edges", [])
        ):
            raise ValueError(f"{backend}: trainer samples are not connected to sample-output")
        cadence = int(nodes["sample-output"].get("params", {}).get("sample_every_n_epochs", 0))
        if cadence <= 0:
            raise ValueError(f"{backend}: sampling cadence must be positive")
        required_nodes = ("model-optimization", "precompute-cache", "checkpoint-stack", "sample-stack")
        if not symbolic_output and not direct_audio:
            required_nodes += ("checkpoint-audio-evaluator", "audio-quality")
        for required in required_nodes:
            if required not in nodes:
                raise ValueError(f"{backend}: template has no {required} node")
        if symbolic_output or direct_audio:
            if not _has_edge(graph, "sample-output", "sample-stack"):
                raise ValueError(f"{backend}: symbolic samples are not connected to sample review")
            forbidden = {"audio-quality"}
            if not getattr(backend_module, "DATASET_MANIFEST_INPUT", False):
                forbidden |= {"dataset-source", "dataset-validator", "caption-policy", "clip-window"}
            if forbidden & nodes.keys():
                raise ValueError(f"{backend}: symbolic template contains audio-only or datasetless-input nodes")
        else:
            if not _has_edge(graph, "checkpoint-stack", "checkpoint-audio-evaluator"):
                raise ValueError(f"{backend}: checkpoint stack is not connected to audio evaluation")
            if not _has_edge(graph, "audio-quality", "sample-stack"):
                raise ValueError(f"{backend}: validated audio is not connected to sample review")

        try:
            compiled = compile_graph_spec(graph, project_root=project_root)
        except ConfigError as exc:
            missing_codec = "Raw LaDA-Band audio or WAV output requires lada_band.codec_component_root"
            if backend != "lada_band" or str(exc) != missing_codec:
                raise
            # A fresh draft lacks a managed codec. Validate the remaining graph
            # with token output and report that the original audio draft needs input.
            training_required_input = str(exc)
            fixture_graph = deepcopy(graph)
            sampler = next(node for node in fixture_graph["nodes"] if node["id"] == "sampling")
            sampler["params"]["output_mode"] = "tokens"
            compiled = compile_graph_spec(fixture_graph, project_root=project_root)
        if compiled.config.trainer.backend != backend:
            raise ValueError(f"{backend}: compiled backend mismatch")
        if check_vendor:
            validate_vendor_repo(compiled.config)

    inference_results = []
    for review in (False, True):
        inference = _inference_template_graph(project_root, backend, definitions, review=review)
        inference_nodes = {str(node["id"]): node for node in inference.get("nodes", [])}
        _validate_inference_topology(inference, backend_module, review=review)
        if backend in INFERENCE_MANIFEST_BACKENDS:
            # Bind a path for compilation without claiming to inspect its rows.
            inference_nodes["dataset-source"].setdefault("params", {})["manifest_csv"] = str(
                project_root / "datasets" / "inference.csv"
            )
        checkpoint_stack = inference_nodes["checkpoint-stack"]
        checkpoint_stack.setdefault("params", {})["selected_checkpoint_path"] = str(
            project_root / "output" / ".workflow-validation-adapter"
        )
        checkpoint_stack["params"]["selected_checkpoint_step"] = 1
        if direct_audio and "audio-pair" in inference_nodes:
            audio_pair = inference_nodes["audio-pair"]
            audio_pair.setdefault("params", {}).update(source_wav_path=str(project_root / "dry.wav"),
                                                        reference_wav_path=str(project_root / "style.wav"))
        # Inline score controls may materialize a MIDI file during compilation.
        with tempfile.TemporaryDirectory(prefix="workflow-preflight-") as scratch:
            model_node = inference_nodes["model"]
            model_node.setdefault("params", {})["checkpoints_dir"] = str(Path(scratch) / "checkpoints" / backend)
            status, inference_compiled, required_input = validate_inference_draft(
                inference, backend=backend, project_root=project_root
            )
        if inference_compiled is not None and inference_compiled.config.run_mode != "generate":
            raise ValueError(f"{backend}: inference workflow did not compile in generate mode")
        inference_results.append((status, inference_compiled, required_input))

    (inference_status, inference_compiled, required_input), (review_status, _, review_required_input) = inference_results
    if backend in MUSIC_CAPTIONERS:
        _validate_captioner_variants(project_root, backend_module)
    return {
        "backend": backend,
        "training_supported": training_supported,
        "training_status": "requires_input" if training_required_input else ("bound_compile" if training_supported else "not_supported"),
        "training_required_input": training_required_input,
        "training_fixture": "tokens_only" if training_required_input else None,
        "model_variant": (compiled or inference_compiled).config.trainer.model_variant,
        "sampling_every_n_epochs": cadence if training_supported else None,
        "inference_model_variant": inference_compiled.config.trainer.model_variant if inference_compiled else None,
        "inference_status": inference_status,
        "inference_review_status": review_status,
        "manifest_fixture_bound": backend in INFERENCE_MANIFEST_BACKENDS,
        "required_input": required_input,
        "inference_review_required_input": review_required_input,
        "vendor_checked": check_vendor,
    }


def _validate_captioner_variants(project_root: Path, module: object) -> None:
    backend = str(module.BACKEND)
    directory = project_root / "configs" / backend
    for index, variant in enumerate(MUSIC_CAPTIONERS[backend]):
        slug = variant.replace("_", "-")
        yaml = directory / f"variant-{slug}.yaml"
        config = load_run_config(yaml)
        if (config.trainer.backend, config.trainer.model_variant, config.run_mode) != (backend, variant, "train"):
            raise ValueError(f"{yaml.name}: expected training config for {backend} / {variant}")
        suffix = f"-{slug}" if index else ""
        for form in ("training", "inference", "inference-review"):
            path = directory / f"workflow-{form}{suffix}.json"
            graph = json.loads(path.read_text(encoding="utf-8"))
            review = form == "inference-review"
            mode = "train" if form == "training" else "generate"
            if mode == "generate":
                _validate_inference_topology(graph, module, review=review)
                nodes = {node["id"]: node for node in graph["nodes"]}
                nodes["dataset-source"]["params"]["manifest_csv"] = "datasets/inference.csv"
                if review:
                    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = "output/preflight-adapter"
            config = compile_graph_spec(graph, project_root=project_root).config
            if (config.trainer.backend, config.trainer.model_variant, config.run_mode,
                    config.eval.compare_base) != (backend, variant, mode, review):
                raise ValueError(f"{path.name}: workflow does not match {backend} / {variant} / {form}")


def _validate_inference_topology(graph: dict, module: object, *, review: bool) -> None:
    backend = str(module.BACKEND)
    nodes = {str(node["id"]): node for node in graph.get("nodes", [])}
    if nodes.get("inference", {}).get("type") != f"inference_{backend}":
        raise ValueError(f"{backend}: inference template has no inference node")
    if nodes["inference"].get("params", {}).get("compare_base") is not review:
        raise ValueError(f"{backend}: inference comparison does not match the template form")
    if not review:
        if any(node.get("type") in _inference_review_node_types(module) for node in nodes.values()):
            raise ValueError(f"{backend}: simple inference contains review nodes")
        if not _has_edge(graph, "checkpoint-stack", "inference", "checkpoints", "checkpoints"):
            raise ValueError(f"{backend}: simple inference is not connected to the checkpoint stack")
        return

    if nodes.get("adapter-quality", {}).get("type") != "adapter_quality_gate" or not (
        _has_edge(graph, "checkpoint-stack", "adapter-quality", "checkpoints", "checkpoints")
        and _has_edge(graph, "adapter-quality", "inference", "checkpoints", "checkpoints")
    ):
        raise ValueError(f"{backend}: inference review is not connected to adapter quality validation")
    if nodes.get("inference-monitor", {}).get("type") != "training_monitor" or not _has_edge(
        graph, "inference", "inference-monitor", "metrics", "metrics"
    ):
        raise ValueError(f"{backend}: inference review is not connected to its monitor")
    if nodes.get("sample-stack", {}).get("type") != getattr(module, "SAMPLE_REVIEW_NODE_TYPE", "epoch_sample_stack"):
        raise ValueError(f"{backend}: inference review has no sample review node")
    if _symbolic_inference_output(module):
        if any(node.get("type") == "audio_quality_gate" for node in nodes.values()) or not _has_edge(
            graph, "inference", "sample-stack", "samples", "samples"
        ):
            raise ValueError(f"{backend}: symbolic output is not connected directly to sample review")
    else:
        if nodes.get("audio-quality", {}).get("type") != "audio_quality_gate" or not _has_edge(
            graph, "inference", "audio-quality", "samples", "samples"
        ):
            raise ValueError(f"{backend}: inference audio is not connected to quality validation")
        if not _has_edge(graph, "audio-quality", "sample-stack", "samples", "samples"):
            raise ValueError(f"{backend}: inference audio is not connected to sample review")


def _has_edge(
    graph: dict[str, object], source: str, target: str,
    source_port: str | None = None, target_port: str | None = None,
) -> bool:
    return any(
        edge.get("source") == source and edge.get("target") == target
        and (source_port is None or edge.get("source_port") == source_port)
        and (target_port is None or edge.get("target_port") == target_port)
        for edge in graph.get("edges", [])  # type: ignore[union-attr]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--backend", action="append", dest="backends")
    parser.add_argument("--check-vendor", action="store_true")
    args = parser.parse_args()

    available = [str(module.BACKEND) for module in iter_backend_modules()]
    selected = args.backends or available
    unknown = sorted(set(selected) - set(available))
    if unknown:
        parser.error("unknown backend(s): " + ", ".join(unknown))

    results = [validate_backend(args.project_root.resolve(), backend, check_vendor=args.check_vendor) for backend in selected]
    print(json.dumps({
        "workflows": results,
        "bound_compile_count": sum(row["inference_status"] == "bound_compile" for row in results),
        "requires_input_count": sum(row["inference_status"] == "requires_input" for row in results),
        "review_bound_compile_count": sum(row["inference_review_status"] == "bound_compile" for row in results),
        "review_requires_input_count": sum(row["inference_review_status"] == "requires_input" for row in results),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
