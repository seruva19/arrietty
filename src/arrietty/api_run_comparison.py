'''Same-origin comparison routes for mounting under LocalOnlyMiddleware.'''
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Callable

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from arrietty.api_errors import error_response
from arrietty.server_security import cross_origin_rejection
from arrietty.training import metrics_lineage_store as ml
from arrietty.training.run_comparison import ComparisonError, create_comparison, download_report, prepare_evidence


def _json(value: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(value, status_code=status, headers={'Cache-Control': 'no-store'})


def _origin(request: Request) -> JSONResponse | None:
    detail = cross_origin_rejection(request.headers, scheme=request.url.scheme,
                                    authority=request.headers.get('host', '').strip())
    return error_response(403, 'forbidden', detail) if detail is not None else None


def _error(exc: Exception) -> JSONResponse:
    if isinstance(exc, ComparisonError):
        return error_response(exc.status, exc.code, str(exc))
    if isinstance(exc, ml.UnsafeMetricsStore):
        return error_response(403, 'unsafe_run', 'Run evidence is outside the permitted scope.')
    if isinstance(exc, FileNotFoundError):
        return error_response(404, 'not_found', 'Run evidence or report was not found.')
    if isinstance(exc, (ml.EvidenceChanged, ml.StaleMetricsRevision)):
        return error_response(409, 'evidence_changed', 'Run evidence changed; retry.')
    if isinstance(exc, ml.UnsupportedMetricsSchema):
        return error_response(503, 'unsupported_store_schema', 'Unsupported metrics-lineage schema.')
    return error_response(503, 'storage_unavailable', 'Comparison storage is unavailable.')


async def _body(request: Request) -> dict[str, Any]:
    content_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
    if content_type != 'application/json' and not (content_type.startswith('application/') and content_type.endswith('+json')):
        raise ComparisonError('Content-Type must be application/json.', 415, 'invalid_content_type')
    parts: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > 16384:
            raise ComparisonError('Comparison request is too large.', 413, 'request_too_large')
        parts.append(chunk)
    try:
        payload = ml._loads(b''.join(parts))
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
        raise ComparisonError('Request body must be valid JSON.', 400, 'invalid_json') from None
    if not isinstance(payload, dict) or set(payload) != {'run_ids', 'revisions'}:
        raise ComparisonError('Only run_ids and revisions are accepted.', 400, 'invalid_request')
    return payload


def build_run_comparison_routes(project_root: Path, manager: Any,
                                checked_output: Callable[[object], Path]) -> list[Route]:
    project = Path(project_root).resolve()

    async def evidence(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        try:
            result = await run_in_threadpool(prepare_evidence, project, manager, checked_output,
                                             request.path_params['run_id'])
            return _json(result)
        except (ComparisonError, ml.UnsafeMetricsStore, ml.EvidenceChanged, ml.StaleMetricsRevision,
                ml.UnsupportedMetricsSchema, FileNotFoundError, sqlite3.Error, OSError, RuntimeError,
                ValueError, TypeError, KeyError, RecursionError) as exc:
            return _error(exc)

    async def generate(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        try:
            payload = await _body(request)
            result = await run_in_threadpool(create_comparison, project, manager, checked_output,
                                             payload['run_ids'], payload['revisions'])
            return _json(result, 201)
        except (ComparisonError, ml.UnsafeMetricsStore, ml.EvidenceChanged, ml.StaleMetricsRevision,
                ml.UnsupportedMetricsSchema, FileNotFoundError, sqlite3.Error, OSError, RuntimeError,
                ValueError, TypeError, KeyError, RecursionError) as exc:
            return _error(exc)

    async def download(request: Request) -> Response:
        denied = _origin(request)
        if denied is not None:
            return denied
        try:
            report_id = request.path_params['report_id']
            data = await run_in_threadpool(download_report, project, report_id)
            return Response(data, media_type='application/json', headers={
                'Cache-Control': 'no-store',
                'Content-Disposition': 'attachment; filename=cross-run-comparison-' + report_id + '.json',
                'X-Content-Type-Options': 'nosniff',
            })
        except (ComparisonError, ml.UnsafeMetricsStore, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            return _error(exc)

    return [
        Route('/api/run-comparisons/evidence/{run_id:str}', evidence, methods=['GET']),
        Route('/api/run-comparisons', generate, methods=['POST']),
        Route('/api/run-comparisons/{report_id:str}/download', download, methods=['GET']),
    ]
