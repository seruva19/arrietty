from __future__ import annotations

import asyncio
import gzip
from pathlib import Path
from types import SimpleNamespace

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from arrietty.api_compression import SafeGZipMiddleware
from arrietty.api_errors import APIFileResponse, api_http_exception_handler


def _vary_tokens(response) -> set[str]:
    return {token.strip().lower() for token in response.headers.get('vary', '').split(',') if token.strip()}


def test_real_catalog_gzip_is_byte_equivalent_to_identity(tmp_path: Path, monkeypatch) -> None:
    import arrietty.api as api
    import arrietty.contracts as contracts

    (tmp_path / 'web').mkdir()
    (tmp_path / 'web' / 'index.html').write_text('<div>index</div>', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))
    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: SimpleNamespace())
    app = api.create_app(tmp_path, trusted_test_client=True)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        identity = client.get('/api/graphs/catalog', headers={'Accept-Encoding': 'identity'})
        assert identity.status_code == 200
        assert 'content-encoding' not in identity.headers
        assert 'accept-encoding' in _vary_tokens(identity)
        with client.stream('GET', '/api/graphs/catalog', headers={'Accept-Encoding': 'gzip'}) as response:
            assert response.status_code == 200
            assert response.headers['content-encoding'] == 'gzip'
            assert 'accept-encoding' in _vary_tokens(response)
            wire = b''.join(response.iter_raw())
    assert gzip.decompress(wire) == identity.content
    assert len(wire) < len(identity.content)


def test_negotiation_respects_quality_and_preserves_vary() -> None:
    async def catalog(_request):
        return JSONResponse({'items': ['node'] * 1000}, headers={'Vary': 'Origin'})

    app = SafeGZipMiddleware(Starlette(routes=[Route('/api/catalog', catalog)]), minimum_size=1024)
    with TestClient(app) as client:
        for value in ('identity', 'gzip;q=0', 'gzip;q=0, *;q=1'):
            response = client.get('/api/catalog', headers={'Accept-Encoding': value})
            assert 'content-encoding' not in response.headers
            assert _vary_tokens(response) == {'origin', 'accept-encoding'}
        for value in ('gzip', 'GZip; q=1', 'br, *;q=0.8'):
            response = client.get('/api/catalog', headers={'Accept-Encoding': value})
            assert response.headers['content-encoding'] == 'gzip'
            assert _vary_tokens(response) == {'origin', 'accept-encoding'}
            assert response.json()['items'] == ['node'] * 1000


def test_range_and_content_range_responses_are_not_transformed(tmp_path: Path) -> None:
    payload = b'0123456789' * 1000
    path = tmp_path / 'audio.wav'
    path.write_bytes(payload)

    async def audio(_request):
        return APIFileResponse(path, media_type='audio/wav')

    async def partial(_request):
        return Response(payload[:4096], status_code=206, headers={'Content-Range': 'bytes 0-4095/10000'})

    async def unsatisfied(_request):
        return Response(payload[:4096], status_code=416, headers={'Content-Range': '*/10000'})

    async def ignored_range(_request):
        return JSONResponse({'items': ['node'] * 1000})

    inner = Starlette(
        routes=[
            Route('/api/audio', audio), Route('/api/partial', partial),
            Route('/api/unsatisfied', unsatisfied), Route('/api/ignored', ignored_range),
        ],
        exception_handlers={HTTPException: api_http_exception_handler},
    )
    with TestClient(SafeGZipMiddleware(inner, minimum_size=1024)) as client:
        headers = {'Range': 'bytes=10-99', 'Accept-Encoding': 'gzip'}
        response = client.get('/api/audio', headers=headers)
        assert response.status_code == 206
        assert response.content == payload[10:100]
        assert response.headers['content-range'] == 'bytes 10-99/10000'
        assert 'content-encoding' not in response.headers

        for encoding in ('identity', 'gzip'):
            response = client.get('/api/audio', headers={'Range': 'bytes=10000-', 'Accept-Encoding': encoding})
            assert response.status_code == 416
            assert response.headers['content-range'] == '*/10000'
            assert response.json()['code'] == 'range_not_satisfiable'
            assert 'content-encoding' not in response.headers

        for route, status in (('/api/partial', 206), ('/api/unsatisfied', 416)):
            response = client.get(route, headers={'Accept-Encoding': 'gzip'})
            assert response.status_code == status
            assert response.content == payload[:4096]
            assert 'content-encoding' not in response.headers
        ignored = client.get('/api/ignored', headers={'Range': 'bytes=0-9', 'Accept-Encoding': 'gzip'})
        assert ignored.status_code == 200
        assert ignored.json()['items'] == ['node'] * 1000
        assert 'content-encoding' not in ignored.headers


def _scope(path: str) -> dict:
    return {
        'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
        'http_version': '1.1', 'method': 'GET', 'scheme': 'http',
        'path': path, 'raw_path': path.encode(), 'root_path': '', 'query_string': b'',
        'headers': [(b'host', b'localhost'), (b'accept-encoding', b'gzip')],
        'client': ('127.0.0.1', 1234), 'server': ('127.0.0.1', 80),
        'extensions': {'http.response.pathsend': {}},
    }


def test_event_stream_first_chunk_is_sent_before_producer_continues() -> None:
    async def probe() -> None:
        release = asyncio.Event()
        first_sent = asyncio.Event()
        never = asyncio.Event()
        messages: list[dict] = []
        received = False

        async def events():
            yield b'data: first\n\n'
            await release.wait()
            yield b'data: second\n\n'

        async def endpoint(_request):
            return StreamingResponse(events(), media_type='text/event-stream')

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {'type': 'http.request', 'body': b'', 'more_body': False}
            await never.wait()
            return {'type': 'http.disconnect'}

        async def send(message):
            messages.append(dict(message))
            if message['type'] == 'http.response.body' and message.get('body') == b'data: first\n\n':
                first_sent.set()

        # The path and Accept header do not identify SSE; the response type does.
        app = SafeGZipMiddleware(Starlette(routes=[Route('/unannounced', endpoint)]), minimum_size=1)
        task = asyncio.create_task(app(_scope('/unannounced'), receive, send))
        try:
            await asyncio.wait_for(first_sent.wait(), timeout=1)
            assert not release.is_set()
            start = next(message for message in messages if message['type'] == 'http.response.start')
            assert b'content-encoding' not in dict(start['headers'])
        finally:
            release.set()
            await asyncio.wait_for(task, timeout=2)
        assert b''.join(message.get('body', b'') for message in messages if message['type'] == 'http.response.body') == (
            b'data: first\n\ndata: second\n\n'
        )

    asyncio.run(probe())


def test_pathsend_extension_is_forwarded_without_gzip() -> None:
    async def probe() -> None:
        messages: list[dict] = []

        async def app(_scope, _receive, send):
            await send({'type': 'http.response.start', 'status': 200, 'headers': [(b'content-type', b'text/plain')]})
            await send({'type': 'http.response.pathsend', 'path': '/not-read-by-the-test'})

        async def receive():
            return {'type': 'http.request', 'body': b'', 'more_body': False}

        async def send(message):
            messages.append(dict(message))

        await SafeGZipMiddleware(app, minimum_size=1)(_scope('/file'), receive, send)
        assert messages[-1] == {'type': 'http.response.pathsend', 'path': '/not-read-by-the-test'}
        assert b'content-encoding' not in dict(messages[0]['headers'])

    asyncio.run(probe())


def test_real_events_route_streams_before_the_producer_continues(tmp_path: Path, monkeypatch) -> None:
    import threading
    import arrietty.api as api
    import arrietty.contracts as contracts

    (tmp_path / 'web').mkdir()
    (tmp_path / 'web' / 'index.html').write_text('<div>index</div>', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))
    release = threading.Event()

    def iter_events(run_id, *, after):
        assert (run_id, after) == ('r1', -1)
        yield {'index': 0, 'message': 'first'}
        release.wait(4)
        yield {'index': 1, 'message': 'second'}

    def get_events(run_id, *, after, limit):
        assert (run_id, after, limit) == ('r1', -1, 400)
        return [{'index': 0, 'message': 'x' * 4096}]

    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: SimpleNamespace(
        iter_events=iter_events, get_events=get_events,
    ))
    app = api.create_app(tmp_path, trusted_test_client=True)

    async def probe() -> None:
        first_sent = asyncio.Event()
        never = asyncio.Event()
        messages: list[dict] = []
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {'type': 'http.request', 'body': b'', 'more_body': False}
            await never.wait()
            return {'type': 'http.disconnect'}

        async def send(message):
            messages.append(dict(message))
            if message['type'] == 'http.response.body' and b'"first"' in message.get('body', b''):
                first_sent.set()

        task = asyncio.create_task(app(_scope('/api/runs/r1/events'), receive, send))
        try:
            await asyncio.wait_for(first_sent.wait(), timeout=1)
            assert not release.is_set()
            start = next(item for item in messages if item['type'] == 'http.response.start')
            headers = dict(start['headers'])
            assert headers[b'content-type'].startswith(b'text/event-stream')
            assert b'content-encoding' not in headers
        finally:
            release.set()
            await asyncio.wait_for(task, timeout=3)
        body = b''.join(item.get('body', b'') for item in messages if item['type'] == 'http.response.body')
        assert b'"first"' in body and b'"second"' in body

    asyncio.run(probe())
    with TestClient(app, base_url='http://127.0.0.1') as client:
        snapshot = client.get('/api/runs/r1/events.json', headers={'Accept-Encoding': 'gzip'})
        assert snapshot.status_code == 200
        assert snapshot.headers['content-encoding'] == 'gzip'
        assert snapshot.json()[0]['message'] == 'x' * 4096
        identity = client.get('/api/runs/r1/events.json', headers={'Accept-Encoding': 'gzip;q=0'})
        assert 'content-encoding' not in identity.headers
        assert identity.json() == snapshot.json()


def test_real_file_response_preserves_pathsend_or_file_bytes(tmp_path: Path) -> None:
    from starlette.responses import FileResponse

    path = tmp_path / 'payload.bin'
    payload = b'file-data' * 1024
    path.write_bytes(payload)

    async def endpoint(_request):
        return FileResponse(path, media_type='application/octet-stream')

    async def probe() -> None:
        messages: list[dict] = []

        async def receive():
            return {'type': 'http.request', 'body': b'', 'more_body': False}

        async def send(message):
            messages.append(dict(message))

        app = SafeGZipMiddleware(Starlette(routes=[Route('/file', endpoint)]), minimum_size=1)
        await app(_scope('/file'), receive, send)
        start = next(item for item in messages if item['type'] == 'http.response.start')
        assert b'content-encoding' not in dict(start['headers'])
        extension = next((item for item in messages if item['type'] == 'http.response.pathsend'), None)
        if extension is not None:
            assert extension['path'] == str(path)
        else:
            assert b''.join(item.get('body', b'') for item in messages if item['type'] == 'http.response.body') == payload

    asyncio.run(probe())


def test_compressed_stream_preserves_send_backpressure() -> None:
    async def probe() -> None:
        send_entered = asyncio.Event()
        allow_send = asyncio.Event()
        producer_advanced = asyncio.Event()
        messages: list[dict] = []

        async def producer(_scope, _receive, send):
            await send({'type': 'http.response.start', 'status': 200, 'headers': [(b'content-type', b'application/json')]})
            await send({'type': 'http.response.body', 'body': b'a' * 4096, 'more_body': True})
            producer_advanced.set()
            await send({'type': 'http.response.body', 'body': b'end', 'more_body': False})

        async def receive():
            return {'type': 'http.request', 'body': b'', 'more_body': False}

        async def send(message):
            if message['type'] == 'http.response.body' and message.get('more_body'):
                send_entered.set()
                await allow_send.wait()
            messages.append(dict(message))

        task = asyncio.create_task(SafeGZipMiddleware(producer, minimum_size=1)(_scope('/stream'), receive, send))
        try:
            await asyncio.wait_for(send_entered.wait(), timeout=1)
            assert not producer_advanced.is_set()
        finally:
            allow_send.set()
            await asyncio.wait_for(task, timeout=3)
        assert producer_advanced.is_set()
        wire = b''.join(item.get('body', b'') for item in messages if item['type'] == 'http.response.body')
        assert gzip.decompress(wire) == b'a' * 4096 + b'end'

    asyncio.run(probe())
