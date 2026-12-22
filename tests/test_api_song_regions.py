from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path
from types import SimpleNamespace

from starlette.testclient import TestClient


def make_app(root: Path, monkeypatch):
    import arrietty.api as api
    import arrietty.contracts as contracts
    (root / 'web').mkdir(parents=True, exist_ok=True)
    (root / 'web' / 'index.html').write_text('<div></div>', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(root / 'missing-prefix'))
    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: SimpleNamespace())
    return api.create_app(root, allow_external_output=True, trusted_test_client=True)


def make_wav(path: Path) -> None:
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(bytes(16000))


def ref(path: str, **extra) -> str:
    return json.dumps({'kind': 'audio', 'version': 1, 'path': path, **extra})


def test_source_info_range_and_security_are_read_only(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'project'
    root.mkdir()
    audio = root / 'source.wav'
    make_wav(audio)
    outside = tmp_path / 'outside.wav'
    make_wav(outside)
    link = root / 'escape.wav'
    link.symlink_to(outside)
    (root / 'not-audio').write_text('not audio', encoding='utf-8')
    original = audio.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    with TestClient(make_app(root, monkeypatch), base_url='http://127.0.0.1') as client:
        info = client.get('/api/song-regions/source-info', params={'audio_ref': ref('source.wav')})
        assert info.status_code == 200, info.text
        assert info.json()['duration_ns'] == 1_000_000_000
        assert info.json()['audio_ref']['channels'] == 1
        audio_response = client.get('/api/song-regions/source-audio', params={'audio_ref': ref('source.wav')}, headers={'Range': 'bytes=0-15'})
        assert audio_response.status_code == 206
        assert audio_response.content == original[:16]
        malformed = client.get('/api/song-regions/source-audio', params={'audio_ref': ref('source.wav')}, headers={'Range': 'items=0-1'})
        assert malformed.status_code == 400
        assert malformed.headers['content-type'].split(';', 1)[0].strip().lower() == 'application/json'
        malformed_body = malformed.json()
        assert set(malformed_body) == {'code', 'message', 'hint'}
        assert malformed_body['code'] == 'invalid_request'
        assert isinstance(malformed_body['message'], str)
        assert malformed_body['message'].strip()
        assert malformed_body['hint'] is None
        unsatisfied = client.get('/api/song-regions/source-audio', params={'audio_ref': ref('source.wav')}, headers={'Range': f'bytes={len(original)}-'})
        assert unsatisfied.status_code == 416
        assert unsatisfied.headers['content-range'] == f'*/{len(original)}'
        assert unsatisfied.json() == {'code': 'range_not_satisfiable', 'message': 'Requested range not satisfiable.', 'hint': None}
        for path in (str(outside), 'escape.wav', 'https://example.test/a.wav', 'missing.wav', 'not-audio', '.'):
            for route in ('source-info', 'source-audio'):
                response = client.get(f'/api/song-regions/{route}', params={'audio_ref': ref(path)})
                assert response.status_code == 400, (path, route, response.text)
        assert client.get('/api/song-regions/source-info', params={'audio_ref': ref('source.wav', channels=2)}).status_code == 400
        assert client.get('/api/song-regions/source-info', params={'audio_ref': ref('source.wav', unknown=True)}).status_code == 400
        assert client.get('/api/song-regions/source-audio', params={'audio_ref': ref('source.wav')}, headers={'Sec-Fetch-Site': 'cross-site'}).status_code == 403
        assert client.get('/api/song-regions/source-info', params={'audio_ref': ref('source.wav')}, headers={'Origin': 'https://evil.example'}).status_code == 403
        assert client.get('/api/song-regions/source-info', params={'audio_ref': ref('source.wav')}, headers={'Host': 'evil.example'}).status_code == 403
    assert hashlib.sha256(audio.read_bytes()).hexdigest() == digest
    assert outside.read_bytes() == original


def test_import_rejects_duplicate_and_unknown_fields_without_writing_audio(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / 'source.wav'
    make_wav(audio)
    before = audio.read_bytes()
    with TestClient(make_app(tmp_path, monkeypatch), base_url='http://127.0.0.1') as client:
        text = json.dumps({'audio_ref': json.loads(ref('source.wav')), 'regions': [{'start_sec': '0.1', 'end_sec': '0.5'}]})
        response = client.post('/api/song-regions/import', json={'text': text})
        assert response.status_code == 200, response.text
        saved = response.json()
        assert saved['regions'][0]['start_ns'] == 100_000_000
        assert client.post('/api/song-regions/validate', json={'manifest': saved}).json() == saved
        assert client.post('/api/song-regions/import', json={'text': '{"version":1,"version":1}'}).status_code == 400
        saved['regions'][0]['unknown'] = 1
        bad = client.post('/api/song-regions/validate', json={'manifest': saved})
        assert bad.status_code == 400
        error = bad.json()
        assert set(error) == {'code', 'message', 'hint'}
        assert error['code'] == 'invalid_request' and error['hint'] is None
        assert 'unsupported' in error['message']
    assert audio.read_bytes() == before
