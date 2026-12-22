from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.api_errors import error_response
from arrietty.training.run_logs import read_run_logs


def build_run_log_routes(manager, checked_output) -> list[Route]:
    async def run_logs(request: Request) -> JSONResponse:
        state = manager.get_run(request.path_params["run_id"])
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        try:
            logs = read_run_logs(checked_output(state["output_dir"]))
        except (OSError, ValueError):
            return error_response(503, "storage_unavailable", "Run logs are unavailable.")
        return JSONResponse(logs, headers={"Cache-Control": "no-store"})

    return [Route("/api/runs/{run_id:str}/logs", endpoint=run_logs, methods=["GET"])]
