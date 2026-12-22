"""HTTP error responses for the local API, without model dependencies."""
from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import (
    FileResponse, JSONResponse, MalformedRangeHeader, PlainTextResponse,
    RangeNotSatisfiable, Response,
)

_RESERVED = frozenset({"code", "message", "hint", "detail"})
_HTTP_CODES = {
    400: "invalid_request", 401: "unauthorized", 403: "forbidden",
    404: "not_found", 405: "method_not_allowed", 409: "conflict",
    413: "request_too_large", 415: "invalid_content_type",
    416: "range_not_satisfiable", 422: "invalid_request",
    429: "rate_limited", 500: "internal_error", 503: "service_unavailable",
}


def http_error_code(status_code: int) -> str:
    return _HTTP_CODES.get(status_code, f"http_{status_code}")


def is_api_scope(scope: Mapping[str, Any]) -> bool:
    if scope.get("type") != "http":
        return False
    path = scope.get("path", "")
    root_path = scope.get("root_path", "").rstrip("/")
    if root_path and (path == root_path or path.startswith(root_path + "/")):
        path = path[len(root_path):] or "/"
    return path == "/api" or path.startswith("/api/")


def error_response(
    status_code: int,
    code: str,
    message: str,
    hint: str | None = None,
    *,
    extra: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    if not isinstance(code, str) or not isinstance(message, str) or (hint is not None and not isinstance(hint, str)):
        raise TypeError("API error code and message must be strings; hint must be a string or None.")
    fields = dict(extra or {})
    reserved = _RESERVED.intersection(fields)
    if reserved:
        raise ValueError(f"Reserved API error fields: {', '.join(sorted(reserved))}")
    # Representation headers must describe the new JSON body. Preserve other
    # HTTP headers, including Allow, WWW-Authenticate and Content-Range.
    response_headers = {key: value for key, value in (headers or {}).items()
                        if key.lower() not in {"content-type", "content-length"}}
    if not any(key.lower() == "cache-control" for key in response_headers):
        response_headers["Cache-Control"] = "no-store"
    return JSONResponse({"code": code, "message": message, "hint": hint, **fields},
                        status_code=status_code, headers=response_headers)


class APIFileResponse(FileResponse):
    """Convert Starlette's range errors before it starts a file response."""

    @classmethod
    def _parse_range_header(cls, http_range: str, file_size: int) -> list[tuple[int, int]]:
        try:
            return super()._parse_range_header(http_range, file_size)
        except MalformedRangeHeader as exc:
            raise HTTPException(400, detail=exc.content) from None
        except RangeNotSatisfiable as exc:
            raise HTTPException(416, detail="Requested range not satisfiable.",
                                headers={"Content-Range": f"*/{exc.max_size}"}) from None


def _phrase(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "HTTP error."


async def api_http_exception_handler(request: Request, exc: HTTPException) -> Response:
    if not is_api_scope(request.scope) or exc.status_code < 400:
        # Match Starlette's default HTTP-exception behavior outside API errors.
        if exc.status_code in {204, 304}:
            return Response(status_code=exc.status_code, headers=exc.headers)
        return PlainTextResponse(exc.detail, status_code=exc.status_code, headers=exc.headers)
    if exc.status_code == 500:
        return error_response(500, "internal_error", "Internal server error.", headers=exc.headers)

    code = http_error_code(exc.status_code)
    message = _phrase(exc.status_code)
    hint = None
    extra: dict[str, Any] = {}
    if isinstance(exc.detail, str):
        message = exc.detail
    elif isinstance(exc.detail, Mapping):
        supplied = exc.detail
        if isinstance(supplied.get("code"), str):
            code = supplied["code"]
        if isinstance(supplied.get("message"), str):
            message = supplied["message"]
        if isinstance(supplied.get("hint"), str):
            hint = supplied["hint"]
        extra = {key: value for key, value in supplied.items() if key not in _RESERVED}
    return error_response(exc.status_code, code, message, hint, extra=extra, headers=exc.headers)


async def api_server_error_handler(request: Request, exc: Exception) -> Response:
    if is_api_scope(request.scope):
        return error_response(500, "internal_error", "Internal server error.")
    return PlainTextResponse("Internal Server Error", status_code=500)
