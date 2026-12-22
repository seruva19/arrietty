"""JSON object requests shared by the local API routes."""
from __future__ import annotations

import json
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse

from arrietty.api_errors import error_response


async def json_payload(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json" and not (content_type.startswith("application/") and content_type.endswith("+json")):
        return None, error_response(415, "invalid_content_type", "Content-Type must be application/json.", "Send a JSON object.")
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None, error_response(400, "invalid_json", "Request body must be valid JSON.", "Check the request JSON syntax.")
    if not isinstance(payload, dict):
        return None, error_response(400, "invalid_request", "Request body must be a JSON object.", "Send a JSON object.")
    return payload, None
