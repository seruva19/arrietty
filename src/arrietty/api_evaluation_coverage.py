'''Same-origin managed evaluation coverage routes; no client-supplied paths.'''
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
from arrietty.training.evaluation_coverage import CoverageError, _load, create_report, download_report, list_evidence
from arrietty.training.run_comparison import ComparisonError


def _json(value: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(value, status_code=status, headers={'Cache-Control': 'no-store'})


def _origin(request: Request) -> JSONResponse | None:
    detail = cross_origin_rejection(request.headers, scheme=request.url.scheme, authority=request.headers.get('host', '').strip())
    return error_response(403, 'forbidden', detail) if detail is not None else None


def _error(exc: Exception) -> JSONResponse:
    if isinstance(exc, (CoverageError, ComparisonError)):
        return error_response(exc.status, exc.code, str(exc))
    if isinstance(exc, ml.UnsafeMetricsStore):
        return error_response(403, 'unsafe_run', 'Evidence is outside the permitted scope.')
    return error_response(503, 'storage_unavailable', 'Coverage evidence or storage is unavailable.')


async def _body(request: Request) -> dict[str, Any]:
    content_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
    if content_type != 'application/json' and not (content_type.startswith('application/') and content_type.endswith('+json')):
        raise CoverageError('Content-Type must be application/json.', 415, 'invalid_content_type')
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > 16384:
            raise CoverageError('Coverage request is too large.', 413, 'request_too_large')
        chunks.append(chunk)
    try:
        value = _load(b''.join(chunks))
    except CoverageError:
        raise CoverageError('Request body must be valid JSON.', 400, 'invalid_json') from None
    if not isinstance(value, dict) or set(value) != {'run_id', 'execution_id', 'manifest_sha256', 'params'}:
        raise CoverageError('Only run_id, execution_id, manifest_sha256 and params are accepted.', 400, 'invalid_request')
    return value


def build_evaluation_coverage_routes(project_root: Path, manager: Any, checked_output: Callable[[object], Path]) -> list[Route]:
    project = Path(project_root).resolve()
    errors = (CoverageError, ComparisonError, ml.UnsafeMetricsStore, sqlite3.Error, OSError,
              RuntimeError, ValueError, TypeError, KeyError, RecursionError)

    async def evidence(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        try:
            result = await run_in_threadpool(list_evidence, project, manager, checked_output, request.path_params['run_id'])
            return _json(result)
        except errors as exc:
            return _error(exc)

    async def generate(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        try:
            payload = await _body(request)
            result = await run_in_threadpool(create_report, project, manager, checked_output,
                                             payload['run_id'], payload['execution_id'], payload['manifest_sha256'], payload['params'])
            return _json(result, 201)
        except errors as exc:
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
                'Content-Disposition': 'attachment; filename=evaluation-coverage-' + report_id + '.json',
                'X-Content-Type-Options': 'nosniff',
            })
        except errors as exc:
            return _error(exc)

    return [
        Route('/api/evaluation-coverage/evidence/{run_id:str}', evidence, methods=['GET']),
        Route('/api/evaluation-coverage', generate, methods=['POST']),
        Route('/api/evaluation-coverage/{report_id:str}/download', download, methods=['GET']),
    ]
