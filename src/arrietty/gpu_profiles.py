"""1-Click GPU profiles, hardware VRAM detection, and backend fit metadata."""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import re
import subprocess
from functools import lru_cache
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.backend_model_cards import backend_model_card, backend_model_card_ids
from arrietty.training.optimization_capabilities import (
    optimization_capabilities,
    optimization_exclusion_reason,
)

GPU_PROFILES: dict[str, dict[str, Any]] = {
    "cpu": {
        "id": "cpu",
        "label": "CPU Only",
        "short_label": "CPU",
        "vram_gb": 0,
        "description": "CPU-safe defaults for lightweight local audio/MIDI and analysis workflows.",
        "defaults": {
            "device": "cpu",
            "precision": "fp32",
            "quantization_mode": "int8",
            "gradient_checkpointing": False,
            "block_swap_resident_fraction": 1.0,
            "batch_size": 1,
        },
    },
    "8gb": {
        "id": "8gb",
        "label": "8 GB VRAM",
        "short_label": "8 GB",
        "vram_gb": 8,
        "description": "NF4 frozen weights, gradient checkpointing, and 50% block swap for 8 GB GPUs.",
        "defaults": {
            "device": "cuda",
            "precision": "bf16",
            "quantization_mode": "nf4",
            "gradient_checkpointing": True,
            "block_swap_resident_fraction": 0.5,
            "batch_size": 1,
        },
    },
    "12gb": {
        "id": "12gb",
        "label": "12 GB VRAM",
        "short_label": "12 GB",
        "vram_gb": 12,
        "description": "NF4 frozen weights, gradient checkpointing, and 75% resident blocks for 12 GB GPUs.",
        "defaults": {
            "device": "cuda",
            "precision": "bf16",
            "quantization_mode": "nf4",
            "gradient_checkpointing": True,
            "block_swap_resident_fraction": 0.75,
            "batch_size": 1,
        },
    },
    "16gb": {
        "id": "16gb",
        "label": "16 GB VRAM",
        "short_label": "16 GB",
        "vram_gb": 16,
        "description": "INT8 frozen weights and gradient checkpointing with full GPU residency for 16 GB GPUs.",
        "defaults": {
            "device": "cuda",
            "precision": "bf16",
            "quantization_mode": "int8",
            "gradient_checkpointing": True,
            "block_swap_resident_fraction": 1.0,
            "batch_size": 2,
        },
    },
    "24gb": {
        "id": "24gb",
        "label": "24 GB+ VRAM",
        "short_label": "24 GB+",
        "vram_gb": 24,
        "description": "Full-speed BF16 defaults without quantization or offloading for 24 GB+ GPUs.",
        "defaults": {
            "device": "cuda",
            "precision": "bf16",
            "quantization_mode": "none",
            "gradient_checkpointing": False,
            "block_swap_resident_fraction": 1.0,
            "batch_size": 4,
        },
    },
}


def recommended_profile_for_vram(vram_gb: float) -> str:
    """Map detected GPU VRAM in GiB to the nearest built-in profile tier."""
    if vram_gb < 1.0:
        return "cpu"
    if vram_gb < 10.0:
        return "8gb"
    if vram_gb < 14.0:
        return "12gb"
    if vram_gb < 20.0:
        return "16gb"
    return "24gb"


def _first_visible_cuda_selector() -> str | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens or tokens[0] in {"-1", "NoDevFiles", "none", "None"}:
        return "__disabled__"
    return tokens[0]


def _detect_via_nvidia_smi() -> tuple[str, float] | None:
    selector = _first_visible_cuda_selector()
    if selector == "__disabled__":
        return None
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": 2.0,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    rows: list[tuple[str, str, str, float]] = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            mib = float(parts[3])
        except ValueError:
            continue
        rows.append((parts[0], parts[1], parts[2], round(mib / 1024.0, 2)))
    if not rows:
        return None
    if selector is not None:
        for idx_str, uuid_str, name, gb in rows:
            if idx_str == selector or uuid_str == selector:
                return (name, gb)
        return None
    _, _, name, gb = rows[0]
    return (name, gb)


def _detect_via_torch() -> tuple[str, float] | None:
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return None
        idx = int(torch.cuda.current_device())
        props = torch.cuda.get_device_properties(idx)
        gb = round(float(props.total_memory) / (1024.0 ** 3), 2)
        return (str(props.name), gb)
    except Exception:
        return None


def detect_gpu_hardware() -> dict[str, Any]:
    """Detect the default CUDA execution GPU and total VRAM with a safe CPU fallback."""
    smi = _detect_via_nvidia_smi()
    if smi is not None:
        name, vram_gb = smi
        return {
            "detected": True,
            "device_name": name,
            "vram_gb": vram_gb,
            "source": "nvidia-smi",
            "cuda_device": "cuda:0",
            "recommended_profile": recommended_profile_for_vram(vram_gb),
        }
    cuda = _detect_via_torch()
    if cuda is not None:
        name, vram_gb = cuda
        return {
            "detected": True,
            "device_name": name,
            "vram_gb": vram_gb,
            "source": "torch.cuda",
            "cuda_device": "cuda:0",
            "recommended_profile": recommended_profile_for_vram(vram_gb),
        }
    return {
        "detected": False,
        "device_name": None,
        "vram_gb": 0.0,
        "source": "cpu_fallback",
        "cuda_device": None,
        "recommended_profile": "cpu",
    }


_KNOWN_MODEL_PARAMS_B: dict[str, float] = {
    "qwen3_omni_30b": 30.0,
    "acestep_captioner": 11.0,
    "audio_flamingo_3": 8.27,
    "tempo_rl_music": 8.27,
    "music_flamingo": 8.0,
    "moss_music": 8.0,
    "kimi_audio": 7.0,
    "open_qwen_music": 3.0,
    "openbeats1": 3.0,
    "groovamusic": 3.0,
    "audio_omni": 2.0,
    "qwen3_tts": 1.7,
    "voxcpm2": 1.5,
    "musicgen_stem": 1.5,
    "stage": 1.5,
    "musilingo": 7.0,
    "sonicverse": 7.0,
}
_PARAMS_B_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")


def _inferred_params_b(backend: str, card: dict[str, Any]) -> float | None:
    if backend in _KNOWN_MODEL_PARAMS_B:
        return _KNOWN_MODEL_PARAMS_B[backend]
    text_parts = [
        str(card.get("display_name", "")),
        str(card.get("task", {}).get("label", "")),
    ]
    for variant in card.get("variants") or ():
        if isinstance(variant, dict):
            text_parts.append(str(variant.get("id", "")).replace("_", " "))
            text_parts.append(str(variant.get("meaning", "")))
    matches = [float(m) for m in _PARAMS_B_RE.findall(" ".join(text_parts))]
    return max(matches) if matches else None


@lru_cache(maxsize=1)
def _cached_backend_gpu_fit() -> dict[str, dict[str, Any]]:
    fit: dict[str, dict[str, Any]] = {}
    for backend in backend_model_card_ids():
        card = backend_model_card(backend)
        caps = optimization_capabilities(backend)
        exclusion = optimization_exclusion_reason(backend)
        cpu_only = exclusion == "cpu_only"
        low_vram_capable = bool(
            caps.frozen_nf4
            or caps.frozen_int8
            or caps.gradient_checkpointing
            or caps.transformer_block_swap_modes
        )
        observations = card.get("vram", {}).get("observations") or []
        peaks = [
            float(obs["peak_allocated_mib"]) / 1024.0
            for obs in observations
            if isinstance(obs, dict) and isinstance(obs.get("peak_allocated_mib"), (int, float))
        ]
        measured_peak_gb = round(min(peaks), 2) if peaks else None
        params_b = _inferred_params_b(backend, card)
        if cpu_only:
            min_vram_gb = 0
            fit_source = "cpu_only"
        elif measured_peak_gb is not None:
            min_vram_gb = int(math.ceil(measured_peak_gb))
            fit_source = "measured"
        elif params_b is not None and params_b >= 20.0:
            min_vram_gb = max(48, int(math.ceil(params_b * 1.5)))
            fit_source = "unknown"
        elif params_b is not None and params_b >= 7.0:
            if caps.frozen_nf4 and caps.transformer_block_swap_modes:
                min_vram_gb = max(12, int(math.ceil(params_b * 1.1)))
            elif low_vram_capable:
                min_vram_gb = max(16, int(math.ceil(params_b * 1.5)))
            else:
                min_vram_gb = max(24, int(math.ceil(params_b * 2.2)))
            fit_source = "estimated"
        elif caps.frozen_nf4 and caps.transformer_block_swap_modes:
            min_vram_gb = 8
            fit_source = "estimated"
        elif low_vram_capable:
            min_vram_gb = 12
            fit_source = "estimated"
        else:
            min_vram_gb = 16
            fit_source = "estimated"
        fit[backend] = {
            "min_vram_gb": min_vram_gb,
            "fit_source": fit_source,
            "verified_on_gpu": measured_peak_gb is not None,
            "cpu_only": cpu_only,
            "low_vram_capable": low_vram_capable,
            "measured_peak_gb": measured_peak_gb,
            "quant_modes": list(caps.frozen_quantization_modes),
            "swap_modes": list(caps.transformer_block_swap_modes),
            "supports_nf4": bool(caps.frozen_nf4),
            "supports_int8": bool(caps.frozen_int8),
            "supports_gc": bool(caps.gradient_checkpointing),
        }
    return fit


def backend_gpu_fit_map() -> dict[str, dict[str, Any]]:
    return copy.deepcopy(_cached_backend_gpu_fit())


def gpu_profile_payload() -> dict[str, Any]:
    hardware = detect_gpu_hardware()
    return {
        **hardware,
        "profiles": copy.deepcopy(GPU_PROFILES),
        "backend_fit": backend_gpu_fit_map(),
    }


def _node_stage_target(node: dict[str, Any]) -> tuple[str, str] | None:
    ntype = str(node.get("type") or "")
    if ntype.startswith("trainer_"):
        return ntype.removeprefix("trainer_"), "train"
    if ntype.startswith("inference_"):
        return ntype.removeprefix("inference_"), "generate"
    return None


def _is_non_native_engine_param(params: dict[str, Any] | None) -> bool:
    if not isinstance(params, dict):
        return False
    engine = params.get("engine")
    if isinstance(engine, str) and engine.strip():
        return engine.strip().lower() != "native"
    return False


def _resolve_node_stages(graph: dict[str, Any]) -> dict[str, tuple[str | None, str, bool]]:
    """Map each node id to ``(backend, mode, non_native_engine)`` for its connected stage."""
    nodes = [n for n in graph.get("nodes", []) if isinstance(n, dict) and isinstance(n.get("id"), str)]
    node_by_id = {n["id"]: n for n in nodes}
    exec_targets: dict[str, tuple[str, str]] = {}
    for node in nodes:
        info = _node_stage_target(node)
        if info is not None:
            exec_targets[node["id"]] = info

    outgoing_targets: dict[str, list[str]] = {}
    incoming_nodes: dict[str, list[dict[str, Any]]] = {tid: [] for tid in exec_targets}
    for edge in graph.get("edges", []):
        if not isinstance(edge, dict):
            continue
        src = edge.get("source")
        dst = edge.get("target")
        if isinstance(src, str) and isinstance(dst, str) and dst in exec_targets:
            outgoing_targets.setdefault(src, []).append(dst)
            src_node = node_by_id.get(src)
            if src_node is not None:
                incoming_nodes[dst].append(src_node)

    target_non_native: dict[str, bool] = {}
    for tid, target_node in ((t, node_by_id[t]) for t in exec_targets):
        non_native = _is_non_native_engine_param(target_node.get("params")) or any(
            _is_non_native_engine_param(upstream.get("params")) for upstream in incoming_nodes.get(tid, [])
        )
        target_non_native[tid] = non_native

    unique_backends = {backend for backend, _ in exec_targets.values()}
    all_target_ids = list(exec_targets.keys())

    def _summarize(target_ids: list[str]) -> tuple[str | None, str, bool]:
        if not target_ids:
            return None, "generate", False
        train_ids = [tid for tid in target_ids if exec_targets[tid][1] == "train"]
        chosen = train_ids if train_ids else target_ids
        backend, mode = exec_targets[chosen[0]]
        non_native = any(target_non_native.get(tid, False) for tid in chosen)
        return backend, mode, non_native

    resolved: dict[str, tuple[str | None, str, bool]] = {}
    for node in nodes:
        nid = node["id"]
        if nid in exec_targets:
            resolved[nid] = _summarize([nid])
            continue
        direct = outgoing_targets.get(nid, [])
        if direct:
            resolved[nid] = _summarize(direct)
            continue
        ntype = str(node.get("type") or "")
        if ntype.startswith("runtime_"):
            rt_backend = ntype.removeprefix("runtime_")
            matched = [tid for tid, (b, _) in exec_targets.items() if b == rt_backend]
            if matched:
                resolved[nid] = _summarize(matched)
                continue
            resolved[nid] = (rt_backend, "generate", _is_non_native_engine_param(node.get("params")))
            continue
        if len(unique_backends) == 1 and all_target_ids:
            resolved[nid] = _summarize(all_target_ids)
        else:
            resolved[nid] = (None, "generate", False)
    return resolved


def apply_gpu_profile_to_graph(
    graph: dict[str, Any],
    profile_id: str,
    node_definitions: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``graph`` adjusted per stage for the chosen GPU profile tier."""
    if profile_id == "auto":
        profile_id = detect_gpu_hardware()["recommended_profile"]
    profile = GPU_PROFILES.get(profile_id)
    if profile is None:
        raise ValueError(f"Unknown GPU profile: {profile_id}")
    defaults = profile["defaults"]
    updated = copy.deepcopy(graph)
    definitions = node_definitions or {}
    node_stages = _resolve_node_stages(updated)

    for node in updated.get("nodes", []):
        if not isinstance(node, dict):
            continue
        params = node.get("params")
        if not isinstance(params, dict):
            continue
        node_id = str(node.get("id") or "")
        node_type = str(node.get("type") or "")
        backend, mode, non_native_engine = node_stages.get(node_id, (None, "generate", False))
        caps = optimization_capabilities(backend) if backend else None
        cpu_only = bool(backend and optimization_exclusion_reason(backend) == "cpu_only")
        preserve_cpu = cpu_only or non_native_engine

        allow_quant = bool(caps and not preserve_cpu and mode in caps.frozen_quantization_modes)
        allow_swap = bool(caps and not preserve_cpu and mode in caps.transformer_block_swap_modes)
        allow_gc = bool(caps and not preserve_cpu and caps.gradient_checkpointing and mode == "train")

        definition = definitions.get(node_type, {})
        field_map = {
            str(field["key"]): field
            for field in definition.get("fields", [])
            if isinstance(field, dict) and "key" in field
        }

        def _can_set(key: str, value: Any) -> bool:
            if key not in params and key not in field_map:
                return False
            spec = field_map.get(key)
            if spec and isinstance(spec.get("options"), list) and value not in spec["options"]:
                return False
            return True

        if allow_quant and ("quantization_mode" in params or "quantization_mode" in field_map):
            target_q = defaults["quantization_mode"]
            if target_q == "nf4" and caps and not caps.frozen_nf4:
                target_q = "int8" if caps.frozen_int8 else "none"
            elif target_q == "int8" and caps and not caps.frozen_int8:
                target_q = "none"
            if _can_set("quantization_mode", target_q):
                params["quantization_mode"] = target_q

        if allow_gc and ("gradient_checkpointing" in params or "gradient_checkpointing" in field_map):
            params["gradient_checkpointing"] = bool(defaults["gradient_checkpointing"])

        if allow_swap and ("block_swap_resident_fraction" in params or "block_swap_resident_fraction" in field_map):
            params["block_swap_resident_fraction"] = float(defaults["block_swap_resident_fraction"])

        if "batch_size" in params and isinstance(params["batch_size"], int):
            target_bs = int(defaults["batch_size"])
            params["batch_size"] = min(params["batch_size"], target_bs) if target_bs <= 2 else max(1, min(params["batch_size"], target_bs))

        if "device" in params and _can_set("device", defaults["device"]):
            if not (preserve_cpu and defaults["device"] != "cpu"):
                params["device"] = defaults["device"]

        if "precision" in params and _can_set("precision", defaults["precision"]):
            if not (preserve_cpu and params.get("device") == "cpu" and defaults["precision"] != "fp32"):
                params["precision"] = defaults["precision"]
    return updated


def build_system_routes() -> list[Route]:
    def get_gpu_profile(_: Request) -> JSONResponse:
        return JSONResponse(gpu_profile_payload())

    def get_doctor(_: Request) -> JSONResponse:
        from arrietty.cli import collect_doctor_report

        return JSONResponse(collect_doctor_report())

    return [
        Route("/api/system/gpu-profile", get_gpu_profile, methods=["GET"]),
        Route("/api/system/doctor", get_doctor, methods=["GET"]),
    ]
