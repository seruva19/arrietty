"""Use Starlette gzip without transforming range bodies or live event streams."""
from __future__ import annotations

import anyio
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def _accepts_gzip(scope: Scope) -> bool:
    explicit: list[float] = []
    wildcard: list[float] = []
    for key, value in scope.get('headers', []):
        if key.lower() != b'accept-encoding':
            continue
        for item in value.decode('latin-1').split(','):
            parts = item.split(';')
            coding = parts[0].strip().lower()
            if coding not in {'gzip', '*'}:
                continue
            quality = 1.0
            for parameter in parts[1:]:
                name, separator, parameter_value = parameter.partition('=')
                if name.strip().lower() != 'q':
                    continue
                try:
                    quality = float(parameter_value.strip()) if separator else 0.0
                except ValueError:
                    quality = 0.0
                if not 0.0 <= quality <= 1.0:
                    quality = 0.0
            (explicit if coding == 'gzip' else wildcard).append(quality)
    return max(explicit if explicit else wildcard, default=0.0) > 0.0


def _excluded_response(message: Message) -> bool:
    headers = Headers(raw=message.get('headers', []))
    content_type = headers.get('content-type', '').split(';', 1)[0].strip().lower()
    return (
        message.get('status') in {206, 416}
        or 'content-range' in headers
        or 'content-encoding' in headers
        or headers.get('accept-ranges', '').strip().lower() == 'bytes'
        or content_type == 'text/event-stream'
        or content_type.startswith(('audio/', 'video/'))
    )


def _ensure_vary(message: Message) -> None:
    headers = MutableHeaders(scope=message)
    tokens = {
        token.strip().lower()
        for value in headers.getlist('vary')
        for token in value.split(',')
    }
    if '*' not in tokens and 'accept-encoding' not in tokens:
        headers.append('Vary', 'Accept-Encoding')


class SafeGZipMiddleware:
    """Dispatch response messages to Starlette gzip only when safe.

    SSE starts and bodies are forwarded directly. Requests with Range bypass the
    middleware completely, as do partial/content-range responses even if no
    Range header was sent. The compressor receives messages over a rendezvous
    channel with acknowledgements, so ordinary ASGI send backpressure is kept.
    """

    def __init__(self, app: ASGIApp, minimum_size: int = 1024, compresslevel: int = 6) -> None:
        self.app = app
        self.minimum_size = minimum_size
        self.compresslevel = compresslevel

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http' or any(key.lower() == b'range' for key, _ in scope.get('headers', [])):
            await self.app(scope, receive, send)
            return

        async def vary_send(message: Message) -> None:
            if message['type'] == 'http.response.start':
                _ensure_vary(message)
            await send(message)

        if not _accepts_gzip(scope):
            async def identity_send(message: Message) -> None:
                if message['type'] == 'http.response.start' and not _excluded_response(message):
                    _ensure_vary(message)
                await send(message)

            await self.app(scope, receive, identity_send)
            return

        outgoing, incoming = anyio.create_memory_object_stream(0)
        mode = 'waiting'
        pending: Message | None = None

        async with anyio.create_task_group() as tasks:
            async def run_compressor() -> None:
                async def replay(_scope: Scope, _receive: Receive, emit: Send) -> None:
                    async with incoming:
                        async for message, acknowledged in incoming:
                            try:
                                await emit(message)
                            finally:
                                acknowledged.set()

                # Starlette 0.40's negotiation does not handle every q-value.
                # Only the compressor sees this normalized header; the real app
                # receives the original scope and headers.
                gzip_scope = dict(scope)
                gzip_scope['headers'] = [
                    (key, value) for key, value in scope.get('headers', [])
                    if key.lower() != b'accept-encoding'
                ] + [(b'accept-encoding', b'gzip')]
                compressor = GZipMiddleware(
                    replay, minimum_size=self.minimum_size, compresslevel=self.compresslevel,
                )
                await compressor(gzip_scope, receive, vary_send)

            async def forward(message: Message) -> None:
                acknowledged = anyio.Event()
                await outgoing.send((message, acknowledged))
                await acknowledged.wait()

            async def dispatch(message: Message) -> None:
                nonlocal mode, pending
                if message['type'] == 'http.response.start':
                    if mode != 'waiting':
                        raise RuntimeError('Response was started more than once.')
                    if _excluded_response(message):
                        mode = 'direct'
                        await send(message)
                    else:
                        # Wait for the first body message before choosing gzip.
                        # This also leaves ASGI pathsend extensions untouched.
                        mode = 'pending'
                        pending = dict(message)
                        pending['headers'] = list(message.get('headers', []))
                    return

                if mode == 'pending':
                    assert pending is not None
                    is_small_final_body = (
                        message['type'] == 'http.response.body'
                        and not message.get('more_body', False)
                        and len(message.get('body', b'')) < self.minimum_size
                    )
                    if message['type'] != 'http.response.body' or is_small_final_body:
                        mode = 'vary'
                        await vary_send(pending)
                        pending = None
                        await vary_send(message)
                    else:
                        mode = 'gzip'
                        tasks.start_soon(run_compressor)
                        await forward(pending)
                        pending = None
                        await forward(message)
                    return
                if mode == 'gzip':
                    await forward(message)
                elif mode == 'vary':
                    await vary_send(message)
                else:
                    await send(message)

            try:
                await self.app(scope, receive, dispatch)
                if mode == 'pending' and pending is not None:
                    await vary_send(pending)
            finally:
                await outgoing.aclose()
                if mode != 'gzip':
                    await incoming.aclose()
