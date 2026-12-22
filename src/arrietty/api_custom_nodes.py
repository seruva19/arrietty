"""HTTP routes for the workspace Environment node and custom_nodes hot-reload."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.custom_nodes import (
    apply_environment_params,
    custom_nodes_status,
    reload_custom_nodes,
)


def _builtin_node_types(root: Path) -> set[str]:
    from arrietty.graph_catalog import _builtin_node_type_map

    return set(_builtin_node_type_map(root).keys())


def build_custom_nodes_routes(project_root: Path) -> list[Route]:
    root = Path(project_root).expanduser().resolve()

    async def status_endpoint(_request: Request) -> JSONResponse:
        def _run() -> dict[str, Any]:
            return custom_nodes_status(root, builtin_types=_builtin_node_types(root))

        return JSONResponse(await run_in_threadpool(_run))

    async def config_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"error": "Expected a JSON object."}, status_code=400)

        def _run() -> dict[str, Any]:
            return apply_environment_params(root, payload, builtin_types=_builtin_node_types(root))

        return JSONResponse(await run_in_threadpool(_run))

    async def reload_endpoint(_request: Request) -> JSONResponse:
        def _run() -> dict[str, Any]:
            return reload_custom_nodes(root, builtin_types=_builtin_node_types(root))

        return JSONResponse(await run_in_threadpool(_run))

    return [
        Route("/api/custom-nodes/status", endpoint=status_endpoint, methods=["GET"]),
        Route("/api/custom-nodes/config", endpoint=config_endpoint, methods=["POST"]),
        Route("/api/custom-nodes/reload", endpoint=reload_endpoint, methods=["POST"]),
    ]
