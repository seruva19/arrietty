"""HTTP routes for workspace hardware, cache, watch-folder and audio controls."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.api_errors import error_response
from arrietty.api_payload import json_payload
from arrietty.config import ConfigError
from arrietty.contracts import ProjectPaths
from arrietty.workspace_audio import measure_loudness_lufs
from arrietty.workspace_controls import cache_status, flush_vram, hardware_status, prune_cache
from arrietty.workspace_watch import configure_watch_folder, scan_watch_folder, watch_status


def _json_error(status: int, exc: Exception) -> JSONResponse:
    return error_response(status, "invalid_request", str(exc))


def _cache_limit_gb(raw: object) -> float:
    message = "limit_gb must be a non-negative finite number."
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ConfigError(message)
    try:
        limit = float(raw)
    except (ValueError, OverflowError) as exc:
        raise ConfigError(message) from exc
    if not math.isfinite(limit) or limit < 0:
        raise ConfigError(message)
    return limit


def _workspace_file(root: Path, raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw or len(raw) > 4096:
        raise ConfigError("A workspace-local file path is required.")
    workspace = root.expanduser().resolve()
    supplied = Path(raw.strip())
    candidate = supplied if supplied.is_absolute() else workspace / supplied
    resolved = candidate.resolve()
    try:
        resolved.relative_to(workspace)
    except ValueError as exc:
        raise ConfigError("Audio preview path must stay inside the workspace.") from exc
    if not resolved.is_file():
        raise ConfigError(f"Audio file not found: {raw}")
    return resolved


def build_workspace_routes(paths: ProjectPaths) -> list[Route]:
    root = paths.root.expanduser().resolve()

    async def hardware_endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(hardware_status))

    async def flush_vram_endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(flush_vram))

    async def cache_status_endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(cache_status, root))

    async def cache_prune_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        try:
            limit_gb = _cache_limit_gb(payload.get("limit_gb", 0))
            dry_run = payload.get("dry_run", True)
            if type(dry_run) is not bool:
                raise ConfigError("dry_run must be a boolean.")
            result = await run_in_threadpool(prune_cache, root, limit_gb=limit_gb, dry_run=dry_run)
        except (ConfigError, TypeError, ValueError) as exc:
            return _json_error(400, exc)
        return JSONResponse(result)

    async def watch_status_endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(watch_status, root))

    async def watch_config_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        try:
            result = await run_in_threadpool(configure_watch_folder, root, payload)
        except (ConfigError, TypeError, ValueError) as exc:
            return _json_error(400, exc)
        return JSONResponse(result)

    async def watch_scan_endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(scan_watch_folder, root))

    async def loudness_preview_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error

        raw = payload.get("target_lufs", -14.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or (
            isinstance(raw, float) and not math.isfinite(raw)
        ):
            return _json_error(400, ValueError("target_lufs must be a finite number."))
        target = float(max(-24.0, min(0.0, raw)))

        def _run() -> dict[str, Any]:
            try:
                import soundfile as sf  # noqa: PLC0415 - optional audio runtime dependency
            except OSError as exc:
                raise ImportError("Could not load libsndfile.") from exc

            path = _workspace_file(root, payload.get("path"))
            audio, sample_rate = sf.read(path, always_2d=True, dtype="float64")
            measured = measure_loudness_lufs(audio, sample_rate)
            return {
                **measured,
                "path": str(path),
                "target_lufs": target,
                "gain_db": round(target - float(measured["integrated_lufs"]), 3),
            }

        try:
            result = await run_in_threadpool(_run)
        except ImportError:
            return error_response(
                503, "missing_dependency", "Loudness preview requires soundfile, libsndfile and NumPy.",
                hint="Run python -m pip install soundfile numpy and ensure libsndfile is available.",
            )
        except (ConfigError, OSError, TypeError, ValueError) as exc:
            return _json_error(400, exc)
        return JSONResponse(result)

    async def vram_autofit_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        from arrietty.training.optimization_capabilities import auto_fit_vram_profile

        backend = str(payload.get("backend") or "acemusic_flash").strip()
        if not backend:
            return _json_error(400, ConfigError("backend is required for VRAM Auto-Fit."))
        run_mode = str(payload.get("run_mode") or "train").strip()
        raw_target = payload.get("target_component")
        target_component = str(raw_target).strip() if raw_target is not None and str(raw_target).strip() else None
        raw_vram = payload.get("vram_gb")
        detected_gpu: str | None = None
        source = "manual"
        if raw_vram is None or raw_vram == "":
            hw = await run_in_threadpool(hardware_status)
            devices = (hw.get("cuda") or {}).get("devices") or []
            if devices and devices[0].get("total_memory_bytes"):
                raw_vram = float(devices[0]["total_memory_bytes"]) / float(1024 ** 3)
                detected_gpu = str(devices[0].get("name") or "CUDA GPU")
                source = "detected"
            else:
                raw_vram = 12.0
                detected_gpu = "No CUDA GPU detected (12 GB fallback)"
                source = "fallback"
        elif isinstance(raw_vram, bool) or not isinstance(raw_vram, (int, float)):
            return _json_error(400, ConfigError("vram_gb must be a finite positive number."))
        try:
            profile = auto_fit_vram_profile(
                backend,
                float(raw_vram),
                run_mode=run_mode,
                target_component=target_component,
            )
        except (ConfigError, TypeError, ValueError) as exc:
            return _json_error(400, exc)
        return JSONResponse({
            **profile,
            "detected_gpu": detected_gpu,
            "vram_source": source,
        })

    return [
        Route("/api/workspace/hardware", endpoint=hardware_endpoint, methods=["GET"]),
        Route("/api/workspace/hardware/flush-vram", endpoint=flush_vram_endpoint, methods=["POST"]),
        Route("/api/workspace/hardware/vram-autofit", endpoint=vram_autofit_endpoint, methods=["POST"]),
        Route("/api/studio/vram-autofit", endpoint=vram_autofit_endpoint, methods=["POST"]),
        Route("/api/workspace/cache/status", endpoint=cache_status_endpoint, methods=["GET"]),
        Route("/api/workspace/cache/prune", endpoint=cache_prune_endpoint, methods=["POST"]),
        Route("/api/workspace/watch/status", endpoint=watch_status_endpoint, methods=["GET"]),
        Route("/api/workspace/watch/config", endpoint=watch_config_endpoint, methods=["POST"]),
        Route("/api/workspace/watch/scan", endpoint=watch_scan_endpoint, methods=["POST"]),
        Route("/api/workspace/audio/loudness-preview", endpoint=loudness_preview_endpoint, methods=["POST"]),
    ]
