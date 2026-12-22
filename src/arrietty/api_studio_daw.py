"""Studio HTTP routes for DAW Export (.dawproject / .rpp), local OSC bridge, and AI-DAW Studio API."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import io
import math
from pathlib import Path
import re
from typing import Any
import uuid

import numpy as np
from scipy import signal
import soundfile as sf
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from arrietty.api_errors import error_response
from arrietty.config_base import ConfigError
from arrietty.daw_jobs import DawJobManager
from arrietty.daw_export import (
    DawMarker,
    DawMidiTrack,
    DawProjectSpec,
    DawStemTrack,
    daw_document_to_export_spec,
    export_dawproject,
    export_reaper_rpp,
    validate_dawproject,
    validate_rpp,
)
from arrietty.daw_project import (
    DawProjectDocument,
    DawRevisionConflictError,
    DawTake,
    import_media_into_project,
    list_daw_projects,
    load_daw_project,
    resolve_project_read_path,
    resolve_project_write_path,
    save_daw_project,
    validate_daw_slug,
)
from arrietty.daw_render import generate_reverb_ir, render_daw_project
from arrietty.daw_sync_osc import LocalOscBridge
from arrietty.server_security import cross_origin_rejection
from arrietty.upstream_prepare import validate_project_contained_path

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024  # 64 MiB
_MULTIPART_OVERHEAD_BYTES = 256 * 1024  # Allow multipart framing headroom above 64 MiB WAV payload


class _DawProjectNotFoundError(Exception):
    """Sentinel raised strictly when the DAW project manifest itself does not exist."""


def _validate_rpp_bundle_zip(zip_path: Path) -> dict[str, Any]:
    import tempfile
    import zipfile

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        rpp_names = [n for n in names if n.lower().endswith(".rpp")]
        if not rpp_names:
            raise ConfigError("Exported REAPER bundle zip contains no .rpp file.")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir).resolve()
            for member in names:
                if member.endswith("/"):
                    continue
                norm = member.replace("\\", "/")
                if norm.startswith("/") or ".." in norm.split("/"):
                    raise ConfigError(f"Unsafe zip member in REAPER bundle: {member!r}")
                target = (tmp_root / norm).resolve()
                if not target.is_relative_to(tmp_root):
                    raise ConfigError(f"Unsafe zip member in REAPER bundle: {member!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))
            return validate_rpp(tmp_root / rpp_names[0])
_TARGET_UPLOAD_SR = 48000
_BS_ROFORMER_SW_STEMS = ("bass", "drums", "other", "vocals", "guitar", "piano")
_DEFORMER_12_STEMS = (
    "vocals",
    "backing_vocals",
    "drums",
    "percussion",
    "bass",
    "guitar",
    "piano",
    "keys",
    "strings",
    "brass",
    "woodwinds",
    "other",
)


@dataclass(frozen=True, slots=True)
class PlannedDawJobSpec:
    status: str
    reason: str
    backend: str
    variant: str | None = None
    expected_stems: tuple[str, ...] = ()
    action: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "reason": self.reason,
            "backend": self.backend,
            "variant": self.variant,
            "expected_stems": list(self.expected_stems),
        }
        if self.action is not None:
            out["action"] = self.action
        return out


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", (text or "arrietty-export").strip().lower()).strip("-")
    return slug or "arrietty-export"


def _content_type_base(request: Request) -> str:
    raw = request.headers.get("content-type", "")
    return raw.split(";", 1)[0].strip().lower()


def _require_json_content_type(request: Request) -> JSONResponse | None:
    ct = _content_type_base(request)
    if ct != "application/json":
        return error_response(415, "unsupported_media_type", "Content-Type must be application/json.")
    return None


def build_studio_daw_routes(project_root: Path, *, manager: Any | None = None) -> list[Route]:
    bridge = LocalOscBridge()
    job_manager = DawJobManager(project_root, manager) if manager is not None else None

    def reject_origin(request: Request) -> JSONResponse | None:
        detail = cross_origin_rejection(
            request.headers,
            scheme=request.url.scheme,
            authority=request.headers.get("host", "").strip(),
        )
        return error_response(403, "forbidden", detail) if detail else None

    # ------------------------------------------------------------------
    # Existing /api/studio/export-daw and /api/studio/daw-sync/* routes
    # ------------------------------------------------------------------

    async def export_daw_endpoint(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")

        fmt = str(payload.get("format") or "dawproject").strip().lower()
        if fmt not in ("dawproject", "rpp"):
            return error_response(400, "invalid_request", "format must be 'dawproject' or 'rpp'.")

        title = str(payload.get("title") or "Arrietty Export").strip()
        artist = str(payload.get("artist") or "").strip()
        try:
            bpm = float(payload.get("bpm", 120.0))
            time_sig_num = int(payload.get("time_sig_num", 4))
            time_sig_den = int(payload.get("time_sig_den", 4))
        except (TypeError, ValueError):
            return error_response(400, "invalid_request", "bpm and time signature fields must be numeric.")

        raw_audio = payload.get("audio_tracks") or []
        raw_midi = payload.get("midi_tracks") or []
        raw_markers = payload.get("markers") or []
        if not isinstance(raw_audio, list) or not isinstance(raw_midi, list) or not isinstance(raw_markers, list):
            return error_response(400, "invalid_request", "audio_tracks, midi_tracks, and markers must be lists.")

        try:
            audio_tracks = tuple(
                DawStemTrack(
                    name=str(item.get("name") or f"Stem {idx}"),
                    audio_path=validate_project_contained_path(
                        str(item.get("audio_path") or ""), project_root, label=f"audio_tracks[{idx}]"
                    ),
                    gain_db=float(item.get("gain_db", 0.0)),
                    pan=float(item.get("pan", 0.0)),
                    mute=bool(item.get("mute", False)),
                    start_sec=float(item.get("start_sec", 0.0)),
                )
                for idx, item in enumerate(raw_audio)
                if isinstance(item, dict)
            )
            midi_tracks = tuple(
                DawMidiTrack(
                    name=str(item.get("name") or f"MIDI {idx}"),
                    midi_path=validate_project_contained_path(
                        str(item.get("midi_path") or ""), project_root, label=f"midi_tracks[{idx}]"
                    ),
                    start_sec=float(item.get("start_sec", 0.0)),
                )
                for idx, item in enumerate(raw_midi)
                if isinstance(item, dict)
            )
            markers = tuple(
                DawMarker(
                    name=str(item.get("name") or f"Marker {idx}"),
                    time_sec=float(item.get("time_sec", 0.0)),
                    color=str(item.get("color") or "#38bdf8"),
                )
                for idx, item in enumerate(raw_markers)
                if isinstance(item, dict)
            )
        except (ConfigError, ValueError, TypeError, OverflowError) as exc:
            return error_response(400, "invalid_request", str(exc))

        spec = DawProjectSpec(
            title=title,
            artist=artist,
            bpm=bpm,
            time_sig_num=time_sig_num,
            time_sig_den=time_sig_den,
            audio_tracks=audio_tracks,
            midi_tracks=midi_tracks,
            markers=markers,
        )

        raw_out = payload.get("output_path")
        slug = _slugify(title)
        if raw_out:
            out_rel = str(raw_out)
        elif fmt == "dawproject":
            out_rel = f"exports/{slug}.dawproject"
        else:
            out_rel = f"exports/{slug}/{slug}.rpp"

        bundle_zip = bool(payload.get("bundle_zip", False))

        def _do_export() -> dict[str, Any]:
            if fmt == "dawproject":
                out_path = export_dawproject(spec, Path(out_rel), project_root=project_root)
                validation = validate_dawproject(out_path)
            else:
                out_path = export_reaper_rpp(
                    spec, Path(out_rel), bundle_zip=bundle_zip, project_root=project_root
                )
                if not bundle_zip:
                    validation = validate_rpp(out_path)
                else:
                    validation = _validate_rpp_bundle_zip(out_path)
            return {
                "ok": True,
                "format": fmt,
                "output_path": str(out_path),
                "validation": validation,
            }

        try:
            result = await run_in_threadpool(_do_export)
        except (ConfigError, ValueError, OSError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(result)

    async def daw_sync_status(_: Request) -> JSONResponse:
        return JSONResponse(bridge.status())

    async def daw_sync_enable(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        raw_body = await request.body()
        if not raw_body.strip():
            payload: Any = {}
        else:
            try:
                payload = await request.json()
            except Exception:
                return error_response(400, "invalid_request", "Expected valid JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")
        if "host" in payload and payload["host"] != "127.0.0.1":
            return error_response(400, "invalid_request", "OSC host must be strictly 127.0.0.1.")
        if "target_host" in payload and payload["target_host"] != "127.0.0.1":
            return error_response(400, "invalid_request", "OSC target_host must be strictly 127.0.0.1.")
        try:
            listen_port = int(payload["listen_port"]) if "listen_port" in payload and payload["listen_port"] is not None else None
            target_port = int(payload["target_port"]) if "target_port" in payload and payload["target_port"] is not None else None
            state = await run_in_threadpool(bridge.enable, listen_port=listen_port, target_port=target_port)
        except (ValueError, TypeError, OSError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(state)

    async def daw_sync_disable(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        state = await run_in_threadpool(bridge.disable)
        return JSONResponse(state)

    async def daw_sync_send(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")
        address = str(payload.get("address") or "")
        args = payload.get("args") or []
        if not isinstance(args, list):
            return error_response(400, "invalid_request", "args must be a JSON list.")
        target_port = payload.get("target_port")
        try:
            await run_in_threadpool(
                bridge.send,
                address,
                *args,
                target_port=int(target_port) if target_port is not None else None,
            )
        except RuntimeError as exc:
            return error_response(409, "osc_disabled", str(exc))
        except (ValueError, TypeError, OSError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse({"ok": True, "status": bridge.status()})

    # ------------------------------------------------------------------
    # New v0.6.0 /api/daw/* Interactive AI-DAW Studio routes
    # ------------------------------------------------------------------

    async def daw_list_projects(_: Request) -> JSONResponse:
        items = await run_in_threadpool(list_daw_projects, project_root)
        return JSONResponse({"projects": items})

    async def daw_create_project(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")

        raw_overwrite = payload.get("overwrite", False)
        if not isinstance(raw_overwrite, bool):
            return error_response(400, "invalid_request", "overwrite must be a JSON boolean.")
        overwrite = raw_overwrite
        doc_payload = {k: v for k, v in payload.items() if k != "overwrite"}
        if "slug" not in doc_payload and "title" in doc_payload:
            doc_payload["slug"] = _slugify(str(doc_payload["title"]))
        try:
            doc = DawProjectDocument.from_dict(doc_payload)
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))

        try:
            saved = await run_in_threadpool(save_daw_project, project_root, doc, create_only=not overwrite)
        except DawRevisionConflictError as exc:
            return JSONResponse(
                {
                    "error": {"code": "project_exists", "message": f"DAW project {exc.slug!r} already exists."},
                    "current_revision": exc.current_revision,
                },
                status_code=409,
            )
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(saved.to_dict())

    async def daw_get_project(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            doc = await run_in_threadpool(load_daw_project, project_root, slug)
        except FileNotFoundError:
            return error_response(404, "not_found", f"DAW project {slug!r} not found.")
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(doc.to_dict())

    async def daw_put_project(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))

        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")

        header_rev: int | None = None
        if_match = request.headers.get("if-match", "").strip().strip('"')
        if if_match:
            try:
                header_rev = int(if_match)
            except ValueError:
                return error_response(400, "invalid_request", "If-Match header must be an integer revision.")

        body_rev: int | None = None
        if "document" in payload and isinstance(payload["document"], dict):
            doc_dict = payload["document"]
            raw_rev = payload.get("expected_revision")
            if raw_rev is not None:
                if isinstance(raw_rev, bool) or not isinstance(raw_rev, int):
                    return error_response(400, "invalid_request", "expected_revision must be an integer.")
                body_rev = raw_rev
        else:
            doc_dict = payload
            raw_rev = payload.get("revision")
            if raw_rev is not None and not isinstance(raw_rev, bool) and isinstance(raw_rev, int):
                body_rev = raw_rev

        if header_rev is not None and body_rev is not None and header_rev != body_rev:
            return error_response(
                400,
                "invalid_request",
                f"Conflicting revision preconditions: If-Match={header_rev} vs body={body_rev}.",
            )
        expected_rev = header_rev if header_rev is not None else body_rev
        if expected_rev is None:
            return error_response(
                400,
                "missing_revision",
                "PUT /api/daw/projects/{slug} requires expected_revision or If-Match header.",
            )

        try:
            doc = DawProjectDocument.from_dict(doc_dict)
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))

        if doc.slug != slug:
            return error_response(400, "slug_mismatch", f"URL slug {slug!r} does not match document slug {doc.slug!r}.")

        try:
            saved = await run_in_threadpool(save_daw_project, project_root, doc, expected_revision=expected_rev)
        except DawRevisionConflictError as exc:
            return JSONResponse(
                {
                    "error": {"code": "revision_conflict", "message": str(exc)},
                    "current_revision": exc.current_revision,
                    "expected_revision": exc.expected_revision,
                },
                status_code=409,
            )
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(saved.to_dict())

    async def daw_import_media(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            payload = await request.json()
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict) or not payload.get("source_path"):
            return error_response(400, "invalid_request", "Expected JSON object with source_path.")

        try:
            dest = await run_in_threadpool(
                import_media_into_project, project_root, slug, str(payload["source_path"])
            )
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        rel = f"takes/{dest.name}"
        return JSONResponse(
            {
                "ok": True,
                "audio_path": rel,
                "filename": dest.name,
                "preview_url": f"/api/daw/projects/{slug}/media/takes/{dest.name}",
            }
        )

    async def daw_upload_take(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))

        ct = _content_type_base(request)
        if ct not in ("audio/wav", "audio/x-wav", "audio/wave", "multipart/form-data"):
            return error_response(
                415,
                "unsupported_media_type",
                "Take upload Content-Type must be audio/wav or multipart/form-data.",
            )

        # Parse latency_ms query param
        try:
            latency_ms = float(request.query_params.get("latency_ms", "0"))
            if not math.isfinite(latency_ms) or latency_ms < 0.0:
                raise ValueError("negative")
        except ValueError:
            return error_response(400, "invalid_request", "latency_ms must be a finite number >= 0.")

        label = str(request.query_params.get("label") or "Recorded Take").strip()[:128] or "Recorded Take"

        content_len_hdr = request.headers.get("content-length")
        outer_limit = _MAX_UPLOAD_BYTES + (_MULTIPART_OVERHEAD_BYTES if ct == "multipart/form-data" else 0)
        if content_len_hdr is not None:
            try:
                if int(content_len_hdr) > outer_limit:
                    return error_response(413, "payload_too_large", "Uploaded WAV exceeds 64 MiB limit.")
            except ValueError:
                pass

        if ct == "multipart/form-data":
            try:
                form = await request.form()
                upload = form.get("file")
                if upload is None or not hasattr(upload, "read"):
                    return error_response(400, "invalid_request", "multipart form must include 'file' field.")
                raw_bytes = await upload.read(_MAX_UPLOAD_BYTES + 1)
                if len(raw_bytes) > _MAX_UPLOAD_BYTES:
                    return error_response(413, "payload_too_large", "Uploaded WAV exceeds 64 MiB limit.")
                if "latency_ms" in form:
                    try:
                        latency_ms = float(form["latency_ms"])
                    except (TypeError, ValueError):
                        return error_response(400, "invalid_request", "latency_ms must be a finite number >= 0.")
                if "label" in form and str(form["label"]).strip():
                    label = str(form["label"]).strip()[:128]
            except Exception as exc:
                return error_response(400, "invalid_request", f"Invalid multipart upload: {exc}")
        else:
            chunks: list[bytes] = []
            total_read = 0
            async for chunk in request.stream():
                total_read += len(chunk)
                if total_read > _MAX_UPLOAD_BYTES:
                    return error_response(413, "payload_too_large", "Uploaded WAV exceeds 64 MiB limit.")
                chunks.append(chunk)
            raw_bytes = b"".join(chunks)

        if not math.isfinite(latency_ms) or latency_ms < 0.0:
            return error_response(400, "invalid_request", "latency_ms must be a finite number >= 0.")

        if len(raw_bytes) > _MAX_UPLOAD_BYTES:
            return error_response(413, "payload_too_large", "Uploaded WAV exceeds 64 MiB limit.")
        if len(raw_bytes) < 12 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
            return error_response(415, "unsupported_media_type", "Uploaded payload is not a valid RIFF/WAVE file.")

        def _process_upload() -> DawTake:
            try:
                audio, src_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            except Exception as exc:
                raise ValueError(f"Unreadable WAV payload: {exc}") from exc

            if audio.shape[0] == 0 or int(src_sr) <= 0:
                raise ValueError("Uploaded WAV contains zero audio frames.")

            if int(src_sr) != _TARGET_UPLOAD_SR:
                g = math.gcd(_TARGET_UPLOAD_SR, int(src_sr))
                audio = signal.resample_poly(
                    audio.astype(np.float64), _TARGET_UPLOAD_SR // g, int(src_sr) // g, axis=0
                ).astype(np.float32)

            trim_samples = int(round(latency_ms * _TARGET_UPLOAD_SR / 1000.0))
            if trim_samples >= audio.shape[0]:
                raise ConfigError(
                    f"latency_ms trim ({trim_samples} samples) >= audio length ({audio.shape[0]} samples)."
                )
            if trim_samples > 0:
                audio = audio[trim_samples:]

            take_id = f"take_{uuid.uuid4().hex[:10]}"
            fname = f"{take_id}.wav"
            out_path = resolve_project_write_path(project_root, slug, "takes", fname, overwrite=False)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, _TARGET_UPLOAD_SR, subtype="PCM_24")

            return DawTake(
                id=take_id,
                label=label,
                kind="audio",
                audio_path=f"takes/{fname}",
                created_at=datetime.now(timezone.utc).isoformat(),
                metadata={
                    "source_sr": int(src_sr),
                    "sample_rate_hz": _TARGET_UPLOAD_SR,
                    "latency_ms": latency_ms,
                    "trimmed_samples": trim_samples,
                    "frames": int(audio.shape[0]),
                    "channels": int(audio.shape[1]),
                },
            )

        try:
            take = await run_in_threadpool(_process_upload)
        except ValueError as exc:
            return error_response(415, "unsupported_media_type", str(exc))
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(take.to_dict())

    async def daw_serve_media(request: Request) -> Response:
        slug = request.path_params["slug"]
        subdir = request.path_params["subdir"]
        filename = request.path_params["filename"]
        if subdir not in ("takes", "bounces"):
            return error_response(400, "invalid_request", "Media preview subdir must be 'takes' or 'bounces'.")
        try:
            target = resolve_project_read_path(
                project_root, slug, f"{subdir}/{filename}", allowed_subdirs=("takes", "bounces")
            )
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        if not target.is_file():
            return error_response(404, "not_found", "Media file not found.")
        ext = target.suffix.lower()
        media_type = {
            ".wav": "audio/wav",
            ".flac": "audio/flac",
            ".mid": "audio/midi",
        }.get(ext, "application/octet-stream")
        return FileResponse(str(target), media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})

    async def daw_reverb_ir(request: Request) -> Response:
        try:
            decay_sec = float(request.query_params.get("decay_sec", "1.6"))
            sr = int(request.query_params.get("sr", "48000"))
            if not (8000 <= sr <= 192000) or not math.isfinite(decay_sec):
                raise ValueError("out of range")
        except ValueError:
            return error_response(400, "invalid_request", "Invalid decay_sec or sr query parameter.")

        def _build_ir_bytes() -> bytes:
            ir = generate_reverb_ir(sr, decay_sec)
            buf = io.BytesIO()
            sf.write(buf, ir, sr, format="WAV", subtype="PCM_24")
            return buf.getvalue()

        wav_bytes = await run_in_threadpool(_build_ir_bytes)
        return Response(content=wav_bytes, media_type="audio/wav", headers={"X-Content-Type-Options": "nosniff"})

    async def daw_bounce_project(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            payload = await request.json()
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")

        fmt = str(payload.get("format", "wav")).strip().lower()
        if fmt not in ("wav", "flac"):
            return error_response(400, "invalid_request", "format must be 'wav' or 'flac'.")
        sr_override_raw = payload.get("sample_rate_hz")
        if sr_override_raw is None:
            sr_override: int | None = None
        elif isinstance(sr_override_raw, bool) or not isinstance(sr_override_raw, int):
            return error_response(400, "invalid_request", "sample_rate_hz must be an integer.")
        else:
            sr_override = sr_override_raw

        render_midi_raw = payload.get("render_midi", True)
        if not isinstance(render_midi_raw, bool):
            return error_response(400, "invalid_request", "render_midi must be a boolean.")
        render_midi = render_midi_raw

        def _do_bounce() -> dict[str, Any]:
            try:
                doc = load_daw_project(project_root, slug)
            except FileNotFoundError as exc:
                raise _DawProjectNotFoundError(slug) from exc
            fname = f"bounce_{uuid.uuid4().hex[:10]}.{fmt}"
            out_path = resolve_project_write_path(project_root, slug, "bounces", fname, overwrite=False)
            report = render_daw_project(
                doc,
                project_root=project_root,
                output_path=out_path,
                fmt=fmt,
                sample_rate_hz=sr_override,
                render_midi=render_midi,
            )
            data = report.to_dict()
            data["preview_url"] = f"/api/daw/projects/{slug}/media/bounces/{fname}"
            return data

        try:
            result = await run_in_threadpool(_do_bounce)
        except _DawProjectNotFoundError:
            return error_response(404, "not_found", f"DAW project {slug!r} not found.")
        except (ConfigError, FileNotFoundError, ValueError, TypeError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(result)

    async def daw_export_project(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            payload = await request.json()
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")

        fmt = str(payload.get("format", "dawproject")).strip().lower()
        if fmt not in ("dawproject", "rpp"):
            return error_response(400, "invalid_request", "format must be 'dawproject' or 'rpp'.")
        bundle_zip_raw = payload.get("bundle_zip", False)
        if not isinstance(bundle_zip_raw, bool):
            return error_response(400, "invalid_request", "bundle_zip must be a boolean.")
        bundle_zip = bundle_zip_raw

        def _do_project_export() -> dict[str, Any]:
            try:
                doc = load_daw_project(project_root, slug)
            except FileNotFoundError as exc:
                raise _DawProjectNotFoundError(slug) from exc
            spec, conversion_notes = daw_document_to_export_spec(doc, project_root)
            stamp = uuid.uuid4().hex[:8]
            if fmt == "dawproject":
                fname = f"{slug}_{stamp}.dawproject"
                out_path = resolve_project_write_path(project_root, slug, "exports", fname, overwrite=False)
                exported = export_dawproject(spec, out_path, project_root=project_root)
                validation = validate_dawproject(exported)
            else:
                fname = f"{slug}_{stamp}.rpp"
                out_path = resolve_project_write_path(project_root, slug, "exports", fname, overwrite=False)
                exported = export_reaper_rpp(spec, out_path, bundle_zip=bundle_zip, project_root=project_root)
                validation = _validate_rpp_bundle_zip(exported) if bundle_zip else validate_rpp(exported)
            return {
                "ok": True,
                "format": fmt,
                "output_path": str(exported),
                "validation": validation,
                "conversion_notes": list(conversion_notes),
            }

        try:
            result = await run_in_threadpool(_do_project_export)
        except _DawProjectNotFoundError:
            return error_response(404, "not_found", f"DAW project {slug!r} not found.")
        except (ConfigError, FileNotFoundError, ValueError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(result)

    def _reject_untrusted_path_overrides(payload: dict[str, Any]) -> JSONResponse | None:
        for forbidden in ("upstream_source", "checkpoint_path", "native_checkpoint", "vendor_repo"):
            if forbidden in payload and payload[forbidden] not in (None, ""):
                return error_response(
                    400,
                    "invalid_request",
                    f"Field {forbidden!r} is not accepted over HTTP; backend weights are resolved server-side.",
                )
        return None

    async def daw_explode_stems(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            payload = await request.json()
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")
        if (bad_override := _reject_untrusted_path_overrides(payload)) is not None:
            return bad_override
        if job_manager is None:
            return error_response(503, "runtime_unavailable", "DAW AI job runner is unavailable on this server.")

        backend = str(payload.get("backend", "bs_roformer")).strip().lower()
        variant = str(payload["variant"]).strip() if payload.get("variant") else None
        track_id = str(payload["track_id"]).strip() if payload.get("track_id") else None
        clip_id = str(payload["clip_id"]).strip() if payload.get("clip_id") else None
        source_mode = str(payload.get("source_mode", "auto")).strip().lower()

        try:
            record = await run_in_threadpool(
                job_manager.submit_explode_stems,
                slug,
                backend=backend,
                variant=variant,
                track_id=track_id,
                clip_id=clip_id,
                source_mode=source_mode,
            )
        except FileNotFoundError:
            return error_response(404, "not_found", f"DAW project {slug!r} not found.")
        except (ConfigError, ValueError, TypeError, OverflowError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(record.to_dict(), status_code=202)

    async def daw_extract_midi(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            payload = await request.json()
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")
        if (bad_override := _reject_untrusted_path_overrides(payload)) is not None:
            return bad_override
        if job_manager is None:
            return error_response(503, "runtime_unavailable", "DAW AI job runner is unavailable on this server.")

        backend = str(payload.get("backend", "basic_pitch")).strip().lower()
        track_id = str(payload["track_id"]).strip() if payload.get("track_id") else None
        clip_id = str(payload["clip_id"]).strip() if payload.get("clip_id") else None
        source_mode = str(payload.get("source_mode", "auto")).strip().lower()

        try:
            record = await run_in_threadpool(
                job_manager.submit_extract_midi,
                slug,
                backend=backend,
                track_id=track_id,
                clip_id=clip_id,
                source_mode=source_mode,
            )
        except FileNotFoundError:
            return error_response(404, "not_found", f"DAW project {slug!r} not found.")
        except (ConfigError, ValueError, TypeError, OverflowError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(record.to_dict(), status_code=202)

    async def daw_ai_action_endpoint(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        ct_err = _require_json_content_type(request)
        if ct_err is not None:
            return ct_err
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            payload = await request.json()
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")
        if (bad_override := _reject_untrusted_path_overrides(payload)) is not None:
            return bad_override
        if job_manager is None:
            return error_response(503, "runtime_unavailable", "DAW AI job runner is unavailable on this server.")

        try:
            record = await run_in_threadpool(
                job_manager.submit_ai_action,
                slug,
                track_id=str(payload["track_id"]).strip() if payload.get("track_id") else None,
                clip_id=str(payload["clip_id"]).strip() if payload.get("clip_id") else None,
                source_mode=str(payload.get("source_mode", "clip")).strip().lower(),
                action=str(payload.get("action", "repaint")).strip().lower(),
                start_sec=float(payload.get("start_sec", 0.0)),
                end_sec=float(payload.get("end_sec", 0.0)),
                backend_id=str(payload.get("backend_id", "acestep")).strip().lower(),
                prompt=str(payload.get("prompt", "")),
                lyrics=str(payload.get("lyrics", "")),
                lora=str(payload["lora"]).strip() if payload.get("lora") else None,
                instruction=str(payload.get("instruction", "")),
                repaint_mode=str(payload.get("repaint_mode", "balanced")).strip().lower(),
                repaint_strength=float(payload.get("repaint_strength", 0.5)),
                model_variant=str(payload["model_variant"]).strip() if payload.get("model_variant") else None,
            )
        except FileNotFoundError:
            return error_response(404, "not_found", f"DAW project {slug!r} not found.")
        except (ConfigError, ValueError, TypeError, OverflowError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(record.to_dict(), status_code=202)

    async def daw_list_jobs(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        try:
            validate_daw_slug(slug)
            await run_in_threadpool(load_daw_project, project_root, slug)
        except FileNotFoundError:
            return error_response(404, "not_found", f"DAW project {slug!r} not found.")
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        jobs = job_manager.list_jobs(slug) if job_manager is not None else []
        return JSONResponse({"jobs": jobs})

    async def daw_get_job(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        job_id = request.path_params["job_id"]
        try:
            validate_daw_slug(slug)
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        if job_manager is None:
            return error_response(404, "not_found", f"DAW job {job_id!r} not found.")
        data = await run_in_threadpool(job_manager.get_job, slug, job_id)
        if data is None:
            return error_response(404, "not_found", f"DAW job {job_id!r} not found.")
        return JSONResponse(data)

    async def daw_cancel_job(request: Request) -> JSONResponse:
        rejection = reject_origin(request)
        if rejection is not None:
            return rejection
        slug = request.path_params["slug"]
        job_id = request.path_params["job_id"]
        try:
            validate_daw_slug(slug)
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        if job_manager is None:
            return error_response(503, "runtime_unavailable", "DAW AI job runner is unavailable on this server.")
        data = await run_in_threadpool(job_manager.cancel_job, slug, job_id)
        if data is None:
            return error_response(404, "not_found", f"DAW job {job_id!r} not found.")
        return JSONResponse(data)

    return [
        Route("/api/studio/export-daw", export_daw_endpoint, methods=["POST"]),
        Route("/api/studio/daw-sync/status", daw_sync_status, methods=["GET"]),
        Route("/api/studio/daw-sync/osc/enable", daw_sync_enable, methods=["POST"]),
        Route("/api/studio/daw-sync/osc/disable", daw_sync_disable, methods=["POST"]),
        Route("/api/studio/daw-sync/osc/send", daw_sync_send, methods=["POST"]),
        Route("/api/daw/projects", daw_list_projects, methods=["GET"]),
        Route("/api/daw/projects", daw_create_project, methods=["POST"]),
        Route("/api/daw/projects/{slug}", daw_get_project, methods=["GET"]),
        Route("/api/daw/projects/{slug}", daw_put_project, methods=["PUT"]),
        Route("/api/daw/projects/{slug}/import-media", daw_import_media, methods=["POST"]),
        Route("/api/daw/projects/{slug}/takes/upload", daw_upload_take, methods=["POST"]),
        Route("/api/daw/projects/{slug}/media/{subdir}/{filename}", daw_serve_media, methods=["GET"]),
        Route("/api/daw/reverb-ir", daw_reverb_ir, methods=["GET"]),
        Route("/api/daw/projects/{slug}/bounce", daw_bounce_project, methods=["POST"]),
        Route("/api/daw/projects/{slug}/export", daw_export_project, methods=["POST"]),
        Route("/api/daw/projects/{slug}/explode-stems", daw_explode_stems, methods=["POST"]),
        Route("/api/daw/projects/{slug}/extract-midi", daw_extract_midi, methods=["POST"]),
        Route("/api/daw/projects/{slug}/ai-action", daw_ai_action_endpoint, methods=["POST"]),
        Route("/api/daw/projects/{slug}/jobs", daw_list_jobs, methods=["GET"]),
        Route("/api/daw/projects/{slug}/jobs/{job_id}", daw_get_job, methods=["GET"]),
        Route("/api/daw/projects/{slug}/jobs/{job_id}/cancel", daw_cancel_job, methods=["POST"]),
    ]
