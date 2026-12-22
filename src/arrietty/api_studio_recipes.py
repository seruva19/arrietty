"""Studio HTTP endpoints for 1-click Golden Recipes."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.config_base import ConfigError
from arrietty.server_security import cross_origin_rejection
from arrietty.training.golden_recipes import (
    TIER1_RECIPE_ALIASES,
    TIER1_RECIPE_BACKENDS,
    VRAM_TIERS_GB,
    instantiate_golden_recipe_graph,
    list_golden_recipes,
    resolve_golden_recipe,
    resolved_recipe_to_dict,
)
from arrietty.upstream_prepare import validate_project_contained_path


def build_studio_recipes_routes(project_root: Path) -> list[Route]:
    root = project_root.resolve()

    async def get_recipes(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "recipes": list_golden_recipes(),
                "backends": list(TIER1_RECIPE_BACKENDS),
                "aliases": dict(TIER1_RECIPE_ALIASES),
                "vram_tiers_gb": list(VRAM_TIERS_GB),
            }
        )

    async def post_instantiate_recipe(request: Request) -> JSONResponse:
        reason = cross_origin_rejection(
            request.headers,
            scheme=request.url.scheme,
            authority=request.headers.get("host", request.url.netloc),
        )
        if reason is not None:
            return JSONResponse({"error": reason}, status_code=403)
        try:
            payload: Any = await request.json()
        except Exception as exc:
            return JSONResponse({"error": f"Invalid JSON payload: {exc}"}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"error": "Expected JSON object payload."}, status_code=400)

        recipe_id = str(payload.get("recipe_id", "")).strip()
        backend_id = str(payload.get("backend_id", "")).strip()
        raw_vram_gb = payload.get("vram_gb", 24.0)
        if isinstance(raw_vram_gb, bool):
            return JSONResponse({"error": "vram_gb must be a finite number."}, status_code=400)
        try:
            vram_gb = float(raw_vram_gb)
        except (TypeError, ValueError, OverflowError):
            return JSONResponse({"error": "vram_gb must be a finite number."}, status_code=400)
        if not math.isfinite(vram_gb):
            return JSONResponse({"error": "vram_gb must be a finite number."}, status_code=400)
        target_component = payload.get("target_component")
        if target_component is not None and not isinstance(target_component, str):
            return JSONResponse({"error": "target_component must be a string or null."}, status_code=400)
        dataset_path_raw = str(payload.get("dataset_path") or "").strip()
        checkpoint_path_raw = str(payload.get("checkpoint_path") or "").strip()

        try:
            dataset_resolved = (
                str(validate_project_contained_path(dataset_path_raw, root, label="dataset_path"))
                if dataset_path_raw
                else ""
            )
            checkpoint_resolved = (
                str(validate_project_contained_path(checkpoint_path_raw, root, label="checkpoint_path"))
                if checkpoint_path_raw
                else ""
            )
            resolved = resolve_golden_recipe(
                recipe_id,
                backend_id,
                vram_gb=vram_gb,
                target_component=target_component,
            )
            graph = instantiate_golden_recipe_graph(
                recipe_id,
                backend_id,
                vram_gb=vram_gb,
                target_component=target_component,
                dataset_path=dataset_resolved,
                checkpoint_path=checkpoint_resolved,
                project_root=root,
            )
        except (ConfigError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        data = resolved_recipe_to_dict(resolved)
        data["graph"] = graph
        return JSONResponse(data)

    return [
        Route("/api/studio/recipes", endpoint=get_recipes, methods=["GET"]),
        Route("/api/studio/recipes/instantiate", endpoint=post_instantiate_recipe, methods=["POST"]),
    ]
