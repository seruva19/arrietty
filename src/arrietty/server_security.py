from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

from arrietty.api_errors import error_response, is_api_scope
from arrietty.config_base import ConfigError
from arrietty.configs.eval import run_relative_output

logger = logging.getLogger(__name__)

AUTH_COOKIE_NAME = "arrietty_token"
AUTH_LOGIN_PATH = "/_arrietty_auth"
_MAX_LOGIN_BODY_BYTES = 4096


def generate_server_token() -> str:
    """Return a high-entropy per-session access token (Jupyter-style)."""
    return secrets.token_urlsafe(32)


def _parse_cookies(cookie_header: str) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for chunk in cookie_header.split(";"):
        name, sep, value = chunk.partition("=")
        if sep:
            key = name.strip()
            if key:
                cookies[key] = value.strip()
    return cookies


def _extract_request_token(
    headers: Mapping[str, str], query_string: bytes
) -> tuple[str | None, str | None]:
    auth_header = headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        candidate = auth_header[7:].strip()
        if candidate:
            return candidate, "bearer"
    header_token = headers.get("x-arrietty-token", "").strip()
    if header_token:
        return header_token, "header"
    cookie_token = _parse_cookies(headers.get("cookie", "")).get(AUTH_COOKIE_NAME, "").strip()
    if cookie_token:
        return cookie_token, "cookie"
    if query_string:
        try:
            for key, value in parse_qsl(query_string.decode("latin-1"), keep_blank_values=False):
                if key == "token" and value.strip():
                    return value.strip(), "query"
        except ValueError:
            pass
    return None, None


def _strip_query_token(path: str, query_string: bytes) -> str:
    clean_path = path if path.startswith("/") and not path.startswith("//") else "/"
    if not query_string:
        return clean_path
    kept = [
        (key, value)
        for key, value in parse_qsl(query_string.decode("latin-1"), keep_blank_values=True)
        if key != "token"
    ]
    return f"{clean_path}?{urlencode(kept)}" if kept else clean_path


def _token_login_html(error_message: str | None = None) -> str:
    err_block = (
        f'<p class="err">{error_message}</p>'
        if error_message
        else '<p class="hint">Paste the access token printed by <code>arrietty serve</code>, or open the tokenized URL from your terminal.</p>'
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Arrietty — Access Token Required</title>"
        "<style>"
        "body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0f1512;color:#e7efe9;"
        "font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}"
        "main{width:min(420px,90vw);padding:28px;border-radius:14px;background:#18201c;"
        "border:1px solid rgba(143,211,168,.24);box-shadow:0 16px 40px rgba(0,0,0,.45);}"
        "h1{margin:0 0 8px;font-size:1.25rem;color:#8fd3a8;}p{margin:0 0 16px;font-size:.92rem;line-height:1.45;}"
        ".hint{color:#b7c7be;}.err{color:#f29c9c;}code{background:#0f1512;padding:2px 6px;border-radius:4px;}"
        "input{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;border:1px solid #35473d;"
        "background:#0f1512;color:#e7efe9;font-family:ui-monospace,Consolas,monospace;font-size:.92rem;}"
        "button{margin-top:12px;width:100%;padding:10px 14px;border:0;border-radius:8px;background:#8fd3a8;"
        "color:#0f1512;font-weight:600;cursor:pointer;font-size:.95rem;}"
        "</style></head><body><main><h1>Arrietty Studio</h1>"
        f"{err_block}"
        f"<form method='post' action='{AUTH_LOGIN_PATH}' autocomplete='off'>"
        "<input type='password' name='token' placeholder='Access token' required autofocus>"
        "<button type='submit'>Unlock Studio</button></form></main></body></html>"
    )


async def _read_bounded_body(receive: Any, limit: int = _MAX_LOGIN_BODY_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message.get("type") != "http.request":
            break
        part = bytes(message.get("body", b""))
        total += len(part)
        if total > limit:
            raise ValueError("Request body too large.")
        chunks.append(part)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _extract_submitted_token(headers: Mapping[str, str], body: bytes) -> str:
    content_type = headers.get("content-type", "").lower()
    text = body.decode("utf-8", errors="replace")
    if "application/json" in content_type:
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and isinstance(payload.get("token"), str):
                return payload["token"].strip()
        except json.JSONDecodeError:
            return ""
        return ""
    for key, value in parse_qsl(text, keep_blank_values=False):
        if key == "token":
            return value.strip()
    return ""


def _peer_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    address = ipaddress.ip_address(host)
    if isinstance(address, ipaddress.IPv6Address):
        return address.ipv4_mapped or address
    return address


def is_loopback_host(host: str) -> bool:
    value = host.strip().lower().strip("[]")
    if value == "localhost":
        return True
    try:
        return _peer_address(value).is_loopback
    except ValueError:
        return False


_DOCKER_MARKER = Path("/.dockerenv")
_PROC_NET_ROUTE = Path("/proc/net/route")


def _default_gateways() -> set[ipaddress.IPv4Address]:
    try:
        routes = _PROC_NET_ROUTE.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError):
        return set()
    gateways = set()
    for row in routes:
        fields = row.split()
        if len(fields) < 4 or fields[1] != "00000000":
            continue
        try:
            if int(fields[3], 16) & 0x2:
                gateways.add(ipaddress.IPv4Address(bytes.fromhex(fields[2])[::-1]))
        except ValueError:
            continue
    return gateways


def _container_bridge_enabled() -> bool:
    # Require both the image opt-in and Docker's runtime marker so inheriting
    # the variable on a host cannot enable wildcard binds. Publish on loopback only.
    return os.environ.get("ARRIETTY_ALLOW_CONTAINER_BRIDGE") == "1" and _DOCKER_MARKER.is_file()


def _is_bridge_client(host: str) -> bool:
    try:
        address = _peer_address(host)
    except ValueError:
        return False
    peers = os.environ.get("ARRIETTY_BRIDGE_PEERS", "")
    if not peers:
        return address in _default_gateways()
    for peer in peers.split(","):
        try:
            if address == _peer_address(peer.strip()):
                return True
        except ValueError:
            continue
    return False


def require_loopback_bind(host: str) -> None:
    if host in {"0.0.0.0", "::"} and _container_bridge_enabled():
        return
    if not is_loopback_host(host):
        raise ValueError(
            "Arrietty's API is local-only and may only bind to a loopback address "
            "(127.0.0.1, ::1, or localhost)."
        )


def project_scoped_path(path: str | Path, project_root: Path, *, label: str) -> Path:
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(project_root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside the project root: {project_root.resolve()}") from exc
    return resolved


def validate_config_output_scope(
    config: Any,
    project_root: Path,
    *,
    allow_external: bool,
    include_checkpoint_download: bool = False,
) -> None:
    eval_config = getattr(config, "eval", None)
    audio_output = getattr(eval_config, "audio_output", None)
    unbound_run_relative = (
        getattr(eval_config, "output_policy", "legacy_explicit") == "run_relative"
        and not getattr(eval_config, "_output_bound", False)
    )
    # allow_external continues to exempt legacy and bound paths. A declared
    # run-relative path is still confined to the chosen samples directory.
    if allow_external and not unbound_run_relative:
        return

    trainer = getattr(config, "trainer", None)
    sample_value = getattr(trainer, "sample_subdir", "samples")
    sample_subdir = Path(str(sample_value))
    if unbound_run_relative:
        # Native Path objects on Windows use backslashes even when the
        # declaration used forward slashes. Only normalize typed Paths.
        sample_text = (
            sample_value.as_posix() if isinstance(sample_value, Path) else str(sample_value)
        )
        try:
            run_relative_output(sample_text)
        except ConfigError as exc:
            raise ValueError(
                "trainer.sample_subdir must be a portable relative path inside output_dir"
            ) from exc
    if sample_subdir.is_absolute():
        raise ValueError("trainer.sample_subdir must be relative to output_dir")
    sample_path = (Path(config.output_dir) / sample_subdir).resolve()
    try:
        sample_path.relative_to(Path(config.output_dir).resolve())
    except ValueError as exc:
        raise ValueError("trainer.sample_subdir must stay inside output_dir") from exc

    resolved_audio: Path | None = None
    if unbound_run_relative and audio_output is not None:
        audio_text = (
            audio_output.as_posix() if isinstance(audio_output, Path) else audio_output
        )
        requested = run_relative_output(audio_text)
        if requested is not None:
            resolved_audio = (sample_path / requested).resolve()
            try:
                resolved_audio.relative_to(sample_path)
            except ValueError as exc:
                raise ValueError(
                    "eval.audio_output must stay inside trainer.sample_subdir"
                ) from exc
    if allow_external:
        return

    candidates: list[tuple[str, Path]] = [("output_dir", Path(config.output_dir))]
    if unbound_run_relative:
        if resolved_audio is not None:
            candidates.append(("eval.audio_output", resolved_audio))
    elif audio_output is not None:
        candidates.append(("eval.audio_output", Path(audio_output)))
    dataset = getattr(config, "dataset", None)
    for field_name in ("dataset_json", "yue_jsonl", "tensor_dir"):
        value = getattr(dataset, field_name, None)
        if value is not None:
            candidates.append((f"dataset.{field_name}", Path(value)))
    precompute_cache = getattr(trainer, "precompute_cache_dir", None)
    if precompute_cache is not None:
        candidates.append(("trainer.precompute_cache_dir", Path(precompute_cache)))
    candidates.append(("trainer.sample_subdir", sample_path))
    if include_checkpoint_download:
        checkpoints = getattr(trainer, "checkpoints_dir", None)
        if checkpoints is not None:
            candidates.append(("trainer.checkpoints_dir", Path(checkpoints)))
    vendor_repo = getattr(trainer, "vendor_repo", None)
    if vendor_repo is not None:
        candidates.append(("trainer.vendor_repo", Path(vendor_repo)))
    mucodec_repo = getattr(getattr(config, "muse", None), "mucodec_repo", None)
    if mucodec_repo is not None:
        candidates.append(("muse.mucodec_repo", Path(mucodec_repo)))
    yue = getattr(config, "yue", None)
    for field_name in ("mmap_dir", "data_cache_dir", "model_cache_dir"):
        value = getattr(yue, field_name, None)
        if value is not None:
            candidates.append((f"yue.{field_name}", Path(value)))
    if getattr(trainer, "backend", None) == "yue" and getattr(yue, "model_cache_dir", None) is None:
        candidates.append(("yue.model_cache_dir", Path(trainer.checkpoints_dir) / ".hf-cache"))
    for section_name in (
        "songbloom", "yue", "funmusic", "muse", "songgeneration",
        "diffrhythm2", "heartlib", "shao", "stable_audio3",
    ):
        sample_dir = getattr(getattr(config, section_name, None), "sample_dir", None)
        if sample_dir is not None:
            candidates.append((f"{section_name}.sample_dir", Path(sample_dir)))
    for label, candidate in candidates:
        project_scoped_path(candidate, project_root, label=label)


def _authority_is_loopback(authority: str) -> bool:
    if not authority or any(char in authority for char in "\\/\t\r\n"):
        return False
    try:
        parsed = urlsplit(f"//{authority}")
        if parsed.username is not None or parsed.password is not None or parsed.hostname is None:
            return False
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            return False
    except ValueError:
        return False
    return is_loopback_host(parsed.hostname)


def _origin_matches(origin: str, *, scheme: str, authority: str) -> bool:
    try:
        expected = urlsplit(f"{scheme}://{authority}")
        supplied = urlsplit(origin)
        if supplied.username is not None or supplied.password is not None:
            return False
        expected_port = expected.port or (443 if expected.scheme == "https" else 80)
        supplied_port = supplied.port or (443 if supplied.scheme == "https" else 80)
    except ValueError:
        return False
    expected_host = expected.hostname or ""
    supplied_host = supplied.hostname or ""
    same_host = supplied_host == expected_host or (
        is_loopback_host(supplied_host) and is_loopback_host(expected_host)
    )
    return (
        supplied.scheme == expected.scheme
        and same_host
        and supplied_port == expected_port
        and not supplied.path.rstrip("/")
        and not supplied.query
        and not supplied.fragment
    )


def cross_origin_rejection(
    headers: Mapping[str, str], *, scheme: str, authority: str
) -> str | None:
    """Return a rejection reason when a browser sent this request cross-origin.

    Shared by the middleware (which applies it to every mutating request) and by
    the few read endpoints that also change server state on demand.
    """
    fetch_site = headers.get("sec-fetch-site", "").strip().lower()
    if fetch_site and fetch_site not in {"same-origin", "none"}:
        return "Cross-origin browser requests are disabled."
    origin = headers.get("origin", "").strip()
    normalized_scheme = {"ws": "http", "wss": "https"}.get(scheme, scheme)
    if origin and not _origin_matches(origin, scheme=normalized_scheme, authority=authority):
        # A local same-origin reverse proxy may expose a browser-facing port
        # different from the upstream API Host. Sec-Fetch-Site is a forbidden
        # request header in browsers, so scripts cannot forge this exception.
        # LocalOnlyMiddleware has already checked the peer and required a loopback Host.
        if fetch_site == "same-origin":
            return None
        return "Origin must match this local server."
    return None


class LocalOnlyMiddleware:
    """Reject remote clients, DNS rebinding, cross-origin mutations, and unauthenticated requests."""

    def __init__(
        self,
        app: Any,
        trusted_test_client: bool = False,
        auth_token: str | None = None,
    ) -> None:
        self.app = app
        self.allow_bridge = _container_bridge_enabled()
        # Only an explicit opt-in (used by the test-suite) may accept Starlette's
        # synthetic "testclient"/"testserver" identities; production exempts nothing.
        self.trusted_test_client = trusted_test_client
        self.auth_token = (auth_token or "").strip() or None
        if self.allow_bridge:
            logger.warning(
                "Container bridge mode is enabled; publish ports on host loopback only "
                "(-p 127.0.0.1:8765:8765) and keep the server access token private."
            )

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        async def _send_with_security_headers(message: dict[str, Any]) -> None:
            if scope_type == "http" and message.get("type") == "http.response.start":
                raw_headers = list(message.get("headers", []))
                present = {key.lower() for key, _ in raw_headers}
                if b"x-frame-options" not in present:
                    raw_headers.append((b"x-frame-options", b"DENY"))
                if b"content-security-policy" not in present:
                    raw_headers.append((b"content-security-policy", b"frame-ancestors 'none'"))
                if b"x-content-type-options" not in present:
                    raw_headers.append((b"x-content-type-options", b"nosniff"))
                if b"referrer-policy" not in present:
                    raw_headers.append((b"referrer-policy", b"no-referrer"))
                message = {**message, "headers": raw_headers}
            await send(message)

        effective_send = _send_with_security_headers if scope_type == "http" else send
        client = scope.get("client")
        client_host = str(client[0]) if client else ""
        test_client = self.trusted_test_client and client_host == "testclient"
        if not (
            test_client or is_loopback_host(client_host)
            or (self.allow_bridge and _is_bridge_client(client_host))
        ):
            await self._reject(scope, receive, effective_send, "Remote clients are disabled for this local API.")
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        authority = headers.get("host", "").strip()
        if not _authority_is_loopback(authority) and not (test_client and authority == "testserver"):
            await self._reject(scope, receive, effective_send, "Host must name a loopback interface.")
            return
        method = str(scope.get("method", "GET")).upper()
        if scope_type == "websocket" or method not in {"GET", "HEAD", "OPTIONS"}:
            detail = cross_origin_rejection(
                headers, scheme=str(scope.get("scheme", "http")), authority=authority
            )
            if detail is not None:
                await self._reject(scope, receive, effective_send, detail)
                return
        elif is_api_scope(scope):
            fetch_site = headers.get("sec-fetch-site", "").strip().lower()
            if fetch_site and fetch_site not in {"same-origin", "none"}:
                await self._reject(scope, receive, effective_send, "Cross-origin browser requests are disabled.")
                return

        if self.auth_token is not None:
            path = str(scope.get("path", "/"))
            if scope_type == "http" and path == AUTH_LOGIN_PATH and method == "POST":
                try:
                    body = await _read_bounded_body(receive)
                except ValueError:
                    response = HTMLResponse(
                        _token_login_html("Token payload too large."),
                        status_code=400,
                        headers={"Cache-Control": "no-store"},
                    )
                    await response(scope, receive, effective_send)
                    return
                submitted = _extract_submitted_token(headers, body)
                if submitted and hmac.compare_digest(submitted, self.auth_token):
                    response = RedirectResponse(
                        url="/",
                        status_code=303,
                        headers={"Cache-Control": "no-store"},
                    )
                    response.set_cookie(
                        AUTH_COOKIE_NAME,
                        self.auth_token,
                        httponly=True,
                        samesite="lax",
                        path="/",
                    )
                    await response(scope, receive, effective_send)
                    return
                response = HTMLResponse(
                    _token_login_html("Invalid access token. Copy the token printed by arrietty serve."),
                    status_code=401,
                    headers={"Cache-Control": "no-store"},
                )
                await response(scope, receive, effective_send)
                return

            query_string = bytes(scope.get("query_string", b""))
            supplied, source = _extract_request_token(headers, query_string)
            valid = supplied is not None and hmac.compare_digest(supplied, self.auth_token)
            if not valid:
                await self._reject_unauthorized(scope, receive, effective_send, method=method)
                return
            if scope_type == "http" and method == "GET" and source == "query" and not is_api_scope(scope):
                response = RedirectResponse(
                    url=_strip_query_token(path, query_string),
                    status_code=302,
                    headers={"Cache-Control": "no-store"},
                )
                response.set_cookie(
                    AUTH_COOKIE_NAME,
                    self.auth_token,
                    httponly=True,
                    samesite="lax",
                    path="/",
                )
                await response(scope, receive, effective_send)
                return

        await self.app(scope, receive, effective_send)

    @staticmethod
    async def _reject_unauthorized(
        scope: dict[str, Any], receive: Any, send: Any, *, method: str
    ) -> None:
        detail = (
            "Access token required. Open the tokenized URL printed by 'arrietty serve' "
            "or send 'Authorization: Bearer <token>'."
        )
        if scope.get("type") == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": "Access token required."})
            return
        if is_api_scope(scope):
            response = error_response(401, "unauthorized", detail)
            response.headers["WWW-Authenticate"] = "Bearer"
            response.headers["Cache-Control"] = "no-store"
            await response(scope, receive, send)
            return
        if method in {"GET", "HEAD"}:
            response = HTMLResponse(
                _token_login_html(),
                status_code=401,
                headers={"Cache-Control": "no-store"},
            )
            await response(scope, receive, send)
            return
        response = JSONResponse({"detail": detail}, status_code=401, headers={"Cache-Control": "no-store"})
        await response(scope, receive, send)

    @staticmethod
    async def _reject(scope: dict[str, Any], receive: Any, send: Any, detail: str) -> None:
        if scope.get("type") == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": detail})
            return
        response = (error_response(403, "forbidden", detail) if is_api_scope(scope)
                    else JSONResponse({"detail": detail}, status_code=403))
        await response(scope, receive, send)
