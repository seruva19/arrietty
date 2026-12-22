'''Same-origin metrics-lineage routes for mounting under LocalOnlyMiddleware.'''
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Callable

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.api_errors import error_response
from arrietty.server_security import cross_origin_rejection
from arrietty.training.metrics_lineage_store import (
    CATEGORIES, EvidenceChanged, MetricsLineageStore, StaleMetricsRevision,
    UnsafeMetricsStore, UnsupportedMetricsSchema, checked_run_dir,
)


def _json(value: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(value, status_code=status, headers={'Cache-Control': 'no-store'})


def _integer(request: Request, name: str, default: int | None, minimum: int, maximum: int) -> int | None:
    raw = request.query_params.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f'Query parameter {name} must be an integer.') from None
    if not minimum <= value <= maximum:
        raise ValueError(f'Query parameter {name} is out of range.')
    return value


def build_metrics_lineage_routes(project_root: Path, manager: Any,
                                 checked_output: Callable[[object], Path]) -> list[Route]:
    project = Path(project_root).resolve()

    async def metrics_lineage(request: Request) -> JSONResponse:
        detail = cross_origin_rejection(request.headers, scheme=request.url.scheme,
                                        authority=request.headers.get('host', '').strip())
        if detail is not None:
            return error_response(403, 'forbidden', detail)
        try:
            limit = _integer(request, 'limit', 200, 1, 500)
            revision = _integer(request, 'revision', None, 1, (1 << 63) - 1)
            cursors = {name: _integer(request, name + '_cursor', 0, 0, (1 << 63) - 1)
                       for name in CATEGORIES}
            if any(cursors.values()) and revision is None:
                raise ValueError('A revision is required when using a cursor.')
        except ValueError as exc:
            return error_response(400, 'invalid_request', str(exc))

        def work() -> dict[str, Any]:
            run_id = request.path_params['run_id']
            try:
                state = manager.get_run(run_id)
            except KeyError:
                state = None
            if not isinstance(state, dict) or state.get('run_id') != run_id:
                raise _NotFound('Run not found.')
            raw = state.get('output_dir')
            if not isinstance(raw, (str, Path)) or not str(raw).strip():
                raise _NotFound('Run output not found.')
            try:
                permitted = Path(checked_output(raw))
            except (ValueError, OSError, RuntimeError):
                raise UnsafeMetricsStore('Run output is outside the permitted scope.') from None
            root = checked_run_dir(raw)
            if not permitted.is_absolute() or permitted != root or root == project:
                raise UnsafeMetricsStore('Run output is outside the permitted scope.')
            return MetricsLineageStore(root, run_id).read_page(limit=limit, cursors=cursors, revision=revision)

        try:
            return _json(await run_in_threadpool(work))
        except _NotFound as exc:
            return error_response(404, 'not_found', str(exc))
        except FileNotFoundError:
            return error_response(404, 'not_found', 'Run output not found.')
        except UnsafeMetricsStore as exc:
            return error_response(403, 'unsafe_run', str(exc))
        except StaleMetricsRevision as exc:
            return error_response(409, 'stale_revision', str(exc), 'Reload the metrics and retry.',
                                  extra={'current_revision': exc.current_revision})
        except UnsupportedMetricsSchema:
            return error_response(503, 'unsupported_store_schema', 'Unsupported metrics-lineage database schema.')
        except EvidenceChanged:
            return error_response(503, 'evidence_changed', 'Run evidence changed during refresh; retry.')
        except (OSError, sqlite3.Error, RuntimeError, ValueError):
            return error_response(503, 'storage_unavailable', 'Metrics-lineage storage is unavailable.')

    return [Route('/api/runs/{run_id:str}/metrics-lineage', metrics_lineage, methods=['GET'])]


class _NotFound(Exception):
    pass
