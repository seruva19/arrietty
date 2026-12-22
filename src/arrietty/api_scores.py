"""HTTP endpoints of the score editor: validate a score for a backend, and export it to a file format.

Mounted by `arrietty.api.create_app` inside the same loopback-only middleware as every other route.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.api_errors import error_response
from arrietty.score_backends import EXPORT_FORMATS, TARGETS, export_score, validate_score
from arrietty.score_import import import_score
from arrietty.score_model import ScoreError, parse_score, serialize_score

MAX_BODY_BYTES = 4 * 1024 * 1024


async def _payload(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        return None, error_response(415, "invalid_content_type", "Content-Type must be application/json.", "Send a JSON object.")
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        return None, error_response(413, "request_too_large", "The score is too large.", "Send a smaller score.")
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, error_response(400, "invalid_json", "Request body must be valid JSON.", "Check the request JSON syntax.")
    if not isinstance(payload, dict):
        return None, error_response(400, "invalid_request", "Request body must be a JSON object.", "Send a JSON object.")
    return payload, None


def build_score_routes(project_root: Path) -> list[Route]:
    async def validate(request: Request) -> JSONResponse:
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        target = str(payload.get("target", "midi"))
        if target not in TARGETS:
            return error_response(400, "invalid_request", f"Unknown score target {target!r}.")
        context = payload.get("context") if isinstance(payload.get("context"), dict) else None
        report = await run_in_threadpool(validate_score, payload.get("score"), target, project_root=project_root, context=context)
        return JSONResponse(report)

    async def export(request: Request) -> JSONResponse:
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        fmt = str(payload.get("format", "midi"))
        if fmt not in EXPORT_FORMATS:
            return error_response(400, "invalid_request", f"Unknown export format {fmt!r}.")
        try:
            score = parse_score(payload.get("score"))
            data, media, suffix = export_score(score, fmt)
        except ScoreError as exc:
            return error_response(400, "invalid_request", str(exc))
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", score.title).strip("-")[:60] or "score"
        binary = fmt == "midi"
        return JSONResponse({
            "filename": f"{stem}{'-yue2' if fmt == 'yue2_abc' else ''}{suffix}",
            "media_type": media,
            "encoding": "base64" if binary else "utf-8",
            "content": base64.b64encode(data).decode("ascii") if binary else data.decode("utf-8"),
        })

    async def import_file(request: Request) -> JSONResponse:
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        filename = str(payload.get("filename", ""))
        try:
            data = base64.b64decode(str(payload.get("content", "")), validate=True)
        except (ValueError, binascii.Error):
            return error_response(400, "invalid_request", "content must be the file's bytes in base64.")
        try:
            score, warnings, fmt = await run_in_threadpool(import_score, filename, data)
        except ScoreError as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse({"score": serialize_score(score), "warnings": warnings, "format": fmt})

    return [
        Route("/api/scores/validate", endpoint=validate, methods=["POST"]),
        Route("/api/scores/export", endpoint=export, methods=["POST"]),
        Route("/api/scores/import", endpoint=import_file, methods=["POST"]),
    ]
