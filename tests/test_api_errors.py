from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from arrietty.api_errors import error_response


@pytest.fixture
def app(tmp_path: Path, monkeypatch):
    import arrietty.api as api
    import arrietty.contracts as contracts

    web = tmp_path / 'web'
    web.mkdir()
    (web / 'index.html').write_text('<div>index</div>', encoding='utf-8')
    (web / '404.html').write_text('STATIC 404', encoding='utf-8')
    (web / 'api').mkdir()
    (web / 'api' / 'orphan.txt').write_text('static API file', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))

    def iter_events(run_id, *, after):
        if run_id == 'gone':
            raise KeyError(run_id)
        return iter([{'kind': 'log', 'payload': {'detail': 'domain value'}}])

    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: SimpleNamespace(iter_events=iter_events))
    return api.create_app(tmp_path, trusted_test_client=True)


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    assert response.headers['content-type'].startswith('application/json')
    body = response.json()
    assert {'code', 'message', 'hint'} <= set(body)
    assert 'detail' not in body
    assert body['code'] == code
    assert isinstance(body['message'], str) and body['message']
    assert body['hint'] is None or isinstance(body['hint'], str)
    return body


def test_helper_keeps_structured_extras_and_rejects_reserved_fields():
    response = error_response(
        409, 'conflict', 'Changed.', 'Reload.',
        extra={'current_version': 3, 'issues': [{'detail': 'domain value'}], 'diagnostics': ['changed']},
        headers={'Retry-After': '4', 'Cache-Control': 'private'},
    )
    assert json.loads(response.body) == {
        'code': 'conflict', 'message': 'Changed.', 'hint': 'Reload.',
        'current_version': 3, 'issues': [{'detail': 'domain value'}], 'diagnostics': ['changed'],
    }
    assert response.headers['retry-after'] == '4'
    assert response.headers['cache-control'] == 'private'
    with pytest.raises(ValueError):
        error_response(400, 'invalid_request', 'Bad request.', extra={'detail': 'old alias'})
    with pytest.raises(ValueError):
        error_response(400, 'invalid_request', 'Bad request.', extra={'message': 'override'})


@pytest.mark.parametrize('path', [
    '/api/graphs/compile', '/api/scores/validate', '/api/reviews/query',
    '/api/run-comparisons', '/api/evaluation-coverage',
])
def test_json_guards_across_core_and_child_routes(app, path):
    with TestClient(app, base_url='http://127.0.0.1') as client:
        wrong_type = client.post(path, content='{}', headers={'Content-Type': 'text/plain'})
        assert assert_error(wrong_type, 415, 'invalid_content_type')['message'] == 'Content-Type must be application/json.'
        malformed = client.post(path, content='{', headers={'Content-Type': 'application/json'})
        assert assert_error(malformed, 400, 'invalid_json')['message'] == 'Request body must be valid JSON.'


def test_security_and_song_region_statuses(app):
    with TestClient(app, base_url='http://127.0.0.1') as client:
        host = client.get('/api/health', headers={'Host': 'evil.example'})
        assert assert_error(host, 403, 'forbidden')['message'] == 'Host must name a loopback interface.'
        cross = client.post('/api/graphs/compile', json={}, headers={
            'Origin': 'https://evil.example', 'Sec-Fetch-Site': 'cross-site',
        })
        assert assert_error(cross, 403, 'forbidden')['message'] == 'Cross-origin browser requests are disabled.'
        child = client.get('/api/song-regions/source-info', headers={'Origin': 'https://evil.example'})
        assert assert_error(child, 403, 'forbidden')['message'] == 'Origin must match this local server.'
        # Song regions historically uses 400, not 415, for this validation.
        wrong_type = client.post('/api/song-regions/import', content='{}', headers={'Content-Type': 'text/plain'})
        assert assert_error(wrong_type, 400, 'invalid_request')['message'] == 'Content-Type must be application/json.'
        static_denial = client.get('/', headers={'Host': 'evil.example'})
        assert static_denial.status_code == 403
        assert static_denial.json() == {'detail': 'Host must name a loopback interface.'}


def test_framework_404_405_and_static_responses(app):
    with TestClient(app, base_url='http://127.0.0.1') as client:
        assert client.get('/api/health').json() == {'status': 'ok'}
        for path in ('/api', '/api/missing', '/api/orphan.txt'):
            assert assert_error(client.get(path), 404, 'not_found')['message'] == 'Not Found'
        method = client.get('/api/graphs/compile')
        assert assert_error(method, 405, 'method_not_allowed')['message'] == 'Method Not Allowed'
        assert method.headers['allow'] == 'POST'
        method = client.post('/api/health')
        assert_error(method, 405, 'method_not_allowed')
        assert {'GET', 'HEAD'} <= {item.strip() for item in method.headers['allow'].split(',')}
        index = client.get('/')
        assert index.status_code == 200 and index.text == '<div>index</div>'
        missing = client.get('/missing-static')
        assert missing.status_code == 404 and missing.text == 'STATIC 404'
        assert 'no-cache' in missing.headers['cache-control']
        static_method = client.post('/missing-static')
        assert static_method.status_code == 405 and static_method.text == 'Method Not Allowed'
        assert static_method.headers['content-type'].startswith('text/plain')


def test_mounted_app_uses_child_api_path_for_errors(app):
    parent = Starlette(routes=[Mount('/mounted', app=app)])
    with TestClient(parent, base_url='http://127.0.0.1') as client:
        assert_error(client.get('/mounted/api/missing'), 404, 'not_found')
        method = client.get('/mounted/api/graphs/compile')
        assert_error(method, 405, 'method_not_allowed')
        assert method.headers['allow'] == 'POST'
        assert client.get('/mounted/missing-static').text == 'STATIC 404'


def test_http_exception_headers_extras_and_sanitized_500(app):
    async def unauthorized(_request):
        raise HTTPException(401, 'Credentials required.', headers={
            'WWW-Authenticate': 'Bearer', 'Content-Type': 'text/plain',
            'Content-Length': '999', 'Cache-Control': 'private',
        })

    async def conflict(_request):
        raise HTTPException(409, detail={
            'code': 'version_conflict', 'message': 'Changed.', 'hint': 'Reload.',
            'current_version': 7, 'diagnostics': ['changed'],
            'issues': [{'detail': 'domain value'}], 'detail': 'old alias',
        }, headers={'Retry-After': '2'})

    async def crash(_request):
        raise RuntimeError('secret internal path')

    async def http_500(_request):
        raise HTTPException(500, 'secret HTTP exception', headers={'Retry-After': '3'})

    for path, endpoint in (
        ('/api/test-auth', unauthorized), ('/api/test-conflict', conflict),
        ('/api/test-crash', crash), ('/api/test-http-500', http_500),
        ('/not-api-crash', crash),
    ):
        app.router.routes.insert(-1, Route(path, endpoint, methods=['GET']))

    with TestClient(app, base_url='http://127.0.0.1', raise_server_exceptions=False) as client:
        auth = client.get('/api/test-auth')
        assert assert_error(auth, 401, 'unauthorized')['message'] == 'Credentials required.'
        assert auth.headers['www-authenticate'] == 'Bearer'
        assert auth.headers['cache-control'] == 'private'
        assert int(auth.headers['content-length']) == len(auth.content)
        changed = client.get('/api/test-conflict')
        body = assert_error(changed, 409, 'version_conflict')
        assert body == {
            'code': 'version_conflict', 'message': 'Changed.', 'hint': 'Reload.',
            'current_version': 7, 'diagnostics': ['changed'], 'issues': [{'detail': 'domain value'}],
        }
        assert changed.headers['retry-after'] == '2'
        for path in ('/api/test-crash', '/api/test-http-500'):
            response = client.get(path)
            assert assert_error(response, 500, 'internal_error') == {
                'code': 'internal_error', 'message': 'Internal server error.', 'hint': None,
            }
            assert 'secret' not in response.text
        assert client.get('/api/test-http-500').headers['retry-after'] == '3'
        static_error = client.get('/not-api-crash')
        assert static_error.status_code == 500 and static_error.text == 'Internal Server Error'
        assert static_error.headers['content-type'].startswith('text/plain')


def test_success_and_sse_events_are_unchanged(app):
    with TestClient(app, base_url='http://127.0.0.1') as client:
        response = client.get('/api/runs/r1/events')
        assert response.status_code == 200
        assert response.headers['content-type'].startswith('text/event-stream')
        event = {'kind': 'log', 'payload': {'detail': 'domain value'}}
        assert response.text == f'data: {json.dumps(event)}\n\n'
        missing = client.get('/api/runs/gone/events')
        assert missing.status_code == 200
        assert missing.text == 'event: error\ndata: {"message": "Run not found."}\n\n'


def test_error_helper_import_is_ml_light():
    script = '''import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'torchaudio', 'transformers', 'accelerate'}:
        raise AssertionError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from arrietty.api_errors import error_response
assert error_response(400, 'invalid_request', 'Bad request.').status_code == 400
'''
    source = str(Path(__file__).resolve().parents[1] / 'src')
    env = dict(os.environ, PYTHONPATH=source + os.pathsep + os.environ.get('PYTHONPATH', ''))
    result = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
