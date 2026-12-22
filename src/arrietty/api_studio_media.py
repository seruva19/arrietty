import asyncio
from collections import OrderedDict
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from arrietty.api_errors import APIFileResponse, error_response
from arrietty.config_base import ConfigError
from arrietty.quickstart_assets import QUICKSTART_URI_PREFIX, quickstart_asset_path


MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mid": "audio/midi",
    ".midi": "audio/midi",
}
AUDIO_MEDIA_TYPES = {"audio/wav", "audio/mpeg", "audio/flac", "audio/ogg", "audio/opus"}
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
_VISUAL_CACHE_MAX = 64


def build_studio_media_routes(root: Path) -> list[Route]:
    root = root.resolve()
    uploads = root / "studio_uploads"

    async def upload(request: Request):
        name = request.query_params.get("name", "")
        extension = Path(name).suffix.lower()
        if extension not in MEDIA_TYPES or name != PureWindowsPath(name).name or any(
            character in name for character in "/\\:"
        ):
            return error_response(400, "invalid_media", "Choose a WAV, MP3, FLAC, OGG or MIDI filename.")
        if uploads.resolve() != uploads:
            return error_response(403, "forbidden", "The upload directory must be inside the project.")
        length = request.headers.get("content-length")
        if length is not None and (not length.isdecimal() or int(length) > MAX_UPLOAD_BYTES):
            return error_response(413, "upload_too_large", "Uploads are limited to 64 MiB.")
        uploads.mkdir(exist_ok=True)
        destination = uploads / f"{uuid4().hex}{extension}"
        file = destination.open("xb")
        complete = False
        size = 0
        try:
            with file:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        return error_response(413, "upload_too_large", "Uploads are limited to 64 MiB.")
                    file.write(chunk)
            if not size:
                return error_response(400, "invalid_media", "The uploaded file is empty.")
            complete = True
        finally:
            if not complete:
                destination.unlink(missing_ok=True)
        return JSONResponse({"path": str(destination)}, status_code=201)

    visual_cache: OrderedDict[tuple[str, int, int], dict] = OrderedDict()

    def _resolve_audio_media(raw_path: str, forbidden_message: str):
        cleaned = raw_path.strip()
        if cleaned.startswith(QUICKSTART_URI_PREFIX):
            asset_name = cleaned[len(QUICKSTART_URI_PREFIX):].strip()
            try:
                resolved = quickstart_asset_path(asset_name).resolve()
            except ValueError:
                return None, None, error_response(404, "media_not_found", "Choose a project WAV, FLAC, MP3 or OGG file.")
            media_type = MEDIA_TYPES.get(resolved.suffix.lower())
            if media_type not in AUDIO_MEDIA_TYPES or not resolved.is_file():
                return None, None, error_response(404, "media_not_found", "Choose a project WAV, FLAC, MP3 or OGG file.")
            return resolved, media_type, None
        candidate = root / raw_path
        try:
            resolved = candidate.resolve()
        except (OSError, ValueError, RuntimeError):
            return None, None, error_response(400, "invalid_media", "Invalid media path.")
        if not resolved.is_relative_to(root):
            return None, None, error_response(403, "forbidden", forbidden_message)
        media_type = MEDIA_TYPES.get(resolved.suffix.lower())
        if media_type not in AUDIO_MEDIA_TYPES or not resolved.is_file():
            return None, None, error_response(404, "media_not_found", "Choose a project WAV, FLAC, MP3 or OGG file.")
        return resolved, media_type, None

    async def audition(request: Request):
        raw_path = request.query_params.get("path", "")
        resolved, media_type, err = _resolve_audio_media(raw_path, "Audition is limited to project files.")
        if err is not None:
            return err
        return APIFileResponse(resolved, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})

    async def audio_visual(request: Request):
        raw_path = request.query_params.get("path", "").strip()
        if not raw_path:
            return error_response(400, "invalid_media", "Provide an audio path.")
        resolved, _media_type, err = _resolve_audio_media(raw_path, "Visual inspection is limited to project files.")
        if err is not None:
            return err
        stat = resolved.stat()
        etag = f'"{stat.st_mtime_ns}-{stat.st_size}"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        cached = visual_cache.get(cache_key)
        if cached is not None:
            visual_cache.move_to_end(cache_key)
            return JSONResponse(cached, headers=headers)
        def _compute_visual() -> dict:
            from arrietty import audio_dsp

            samples, rate = audio_dsp.read_audio(resolved)
            return audio_dsp.inspect_audio_visual(samples, rate)

        try:
            payload = await asyncio.to_thread(_compute_visual)
        except ConfigError as exc:
            return error_response(400, "invalid_media", str(exc))
        visual_cache[cache_key] = payload
        if len(visual_cache) > _VISUAL_CACHE_MAX:
            visual_cache.popitem(last=False)
        return JSONResponse(payload, headers=headers)

    return [
        Route("/api/files/upload", upload, methods=["POST"]),
        Route("/api/files/audition", audition),
        Route("/api/files/audio-visual", audio_visual),
    ]
