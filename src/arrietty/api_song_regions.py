'''Project-scoped, read-only source audio and manual manifest endpoints.'''
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

import soundfile as sf
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from arrietty.api_errors import APIFileResponse, error_response
from arrietty.config_base import ConfigError
from arrietty.data.song_regions import RegionManifest, SongRegionsError, import_manifest, probe_source, strict_json
from arrietty.server_security import cross_origin_rejection
from arrietty.song_region_edit import resolve_region_edit_backend, snap_region_bounds_ns
from arrietty.upstream_prepare import validate_project_contained_path


_FORMAT_MIME = {
    'WAV': 'audio/wav', 'WAVEX': 'audio/wav', 'RF64': 'audio/wav',
    'FLAC': 'audio/flac', 'OGG': 'audio/ogg', 'MP3': 'audio/mpeg',
    'AIFF': 'audio/aiff', 'CAF': 'audio/x-caf',
}


def build_song_regions_routes(project_root: Path) -> list[Route]:
    def reject_origin(request: Request) -> JSONResponse | None:
        detail = cross_origin_rejection(request.headers, scheme=request.url.scheme, authority=request.headers.get('host', '').strip())
        return error_response(403, 'forbidden', detail) if detail else None

    def query_ref(request: Request) -> Any:
        items = list(request.query_params.multi_items())
        if len(items) != 1 or items[0][0] != 'audio_ref':
            raise SongRegionsError('Supply exactly one audio_ref query parameter.')
        return strict_json(items[0][1])

    async def payload(request: Request) -> dict[str, Any]:
        content_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
        if content_type != 'application/json' and not (content_type.startswith('application/') and content_type.endswith('+json')):
            raise SongRegionsError('Content-Type must be application/json.')
        try:
            value = strict_json((await request.body()).decode('utf-8'))
        except UnicodeError as exc:
            raise SongRegionsError('Request body must be UTF-8 JSON.') from exc
        if not isinstance(value, dict):
            raise SongRegionsError('Request body must be an object.')
        return value

    async def source_info(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        try:
            ref = query_ref(request)
            info = await run_in_threadpool(probe_source, ref, project_root)
        except SongRegionsError as exc:
            return error_response(400, 'invalid_request', str(exc))
        return JSONResponse(info.to_dict(), headers={'Cache-Control': 'no-store'})

    async def source_audio(request: Request) -> FileResponse | JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        try:
            ref = query_ref(request)
            info = await run_in_threadpool(probe_source, ref, project_root)
        except SongRegionsError as exc:
            return error_response(400, 'invalid_request', str(exc))
        media_type = _FORMAT_MIME.get(info.format) or mimetypes.guess_type(info.path.name)[0] or 'application/octet-stream'
        return APIFileResponse(info.path, stat_result=info.file_stat, media_type=media_type,
                            filename=info.path.name, content_disposition_type='inline',
                            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})

    async def validate_manifest(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        try:
            body = await payload(request)
            if set(body) != {'manifest'}:
                raise SongRegionsError('Supply only manifest.')
            manifest = await run_in_threadpool(RegionManifest.from_dict, body['manifest'], project_root)
        except SongRegionsError as exc:
            return error_response(400, 'invalid_request', str(exc))
        return JSONResponse(manifest.to_dict(), headers={'Cache-Control': 'no-store'})

    async def import_regions(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        try:
            body = await payload(request)
            if 'text' not in body or set(body) - {'text', 'base'}:
                raise SongRegionsError('Supply import text and optional base only.')
            manifest = await run_in_threadpool(import_manifest, body['text'], body.get('base'), project_root)
        except SongRegionsError as exc:
            return error_response(400, 'invalid_request', str(exc))
        return JSONResponse(manifest.to_dict(), headers={'Cache-Control': 'no-store'})

    async def edit_region(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        try:
            body = await payload(request)
        except SongRegionsError as exc:
            return error_response(400, 'invalid_request', str(exc))

        raw_source = str(body.get('source_path') or '').strip()
        if not raw_source:
            return error_response(400, 'invalid_request', 'Missing required field: source_path')
        mode = str(body.get('mode') or '').strip()
        raw_backend = str(body.get('backend_id') or '').strip()
        try:
            source_path = validate_project_contained_path(raw_source, project_root, label='source_path')
        except ConfigError as exc:
            return error_response(403, 'forbidden', str(exc))

        if not source_path.is_file():
            return error_response(404, 'not_found', f'Source audio file not found: {raw_source}')

        try:
            backend_id = resolve_region_edit_backend(mode, raw_backend)
            start_ns = int(body.get('start_ns', 0))
            end_ns = int(body.get('end_ns', 0))
            bpm = float(body.get('bpm', 120.0))
            beats_per_bar = int(body.get('beats_per_bar', 4))
            snap_bars = int(body.get('snap_bars', 1))
            crossfade_ms = float(body.get('crossfade_ms', 40.0))
            prompt = str(body.get('prompt') or '')
            target_stem = str(body.get('target_stem') or '')
            dry_run = bool(body.get('dry_run', False))

            def _plan() -> dict[str, Any]:
                info = sf.info(str(source_path))
                duration_ns = int(round((float(info.frames) / float(info.samplerate)) * 1_000_000_000.0))
                snapped_start, snapped_end = snap_region_bounds_ns(
                    start_ns,
                    end_ns,
                    bpm=bpm,
                    beats_per_bar=beats_per_bar,
                    snap_bars=snap_bars,
                    duration_ns=duration_ns,
                )
                return {
                    'ok': True,
                    'dry_run': dry_run,
                    'backend_id': backend_id,
                    'mode': mode,
                    'source_path': str(source_path.relative_to(project_root.resolve())).replace('\\', '/'),
                    'sample_rate': int(info.samplerate),
                    'channels': int(info.channels),
                    'duration_ns': duration_ns,
                    'start_ns': snapped_start,
                    'end_ns': snapped_end,
                    'bpm': bpm,
                    'snap_bars': snap_bars,
                    'crossfade_ms': crossfade_ms,
                    'prompt': prompt,
                    'target_stem': target_stem,
                }

            result = await run_in_threadpool(_plan)
        except (ConfigError, ValueError, TypeError, RuntimeError) as exc:
            return error_response(400, 'invalid_request', str(exc))
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    return [
        Route('/api/song-regions/source-info', source_info, methods=['GET']),
        Route('/api/song-regions/source-audio', source_audio, methods=['GET']),
        Route('/api/song-regions/validate', validate_manifest, methods=['POST']),
        Route('/api/song-regions/import', import_regions, methods=['POST']),
        Route('/api/song-regions/edit', edit_region, methods=['POST']),
    ]
