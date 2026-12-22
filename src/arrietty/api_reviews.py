"""Project-local review and blind-assignment routes, mounted under LocalOnlyMiddleware."""
from __future__ import annotations

import io
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from arrietty.api_errors import APIFileResponse, error_response, http_error_code
from arrietty.server_security import cross_origin_rejection
from arrietty.training.review_pairs import public_decision
from arrietty.training.review_resolver import _Problem, _Resolver
from arrietty.training.review_store import (
    AssignmentMismatch, ReviewConflict, ReviewNotFound, ReviewStore, UnsupportedReviewSchema,
    validate_assignment_id, validate_expected_version, validate_ref,
)

MAX_BODY_BYTES = 256 * 1024
_AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _json(value: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(value, status_code=status, headers={"Cache-Control": "no-store"})


def _origin(request: Request) -> JSONResponse | None:
    detail = cross_origin_rejection(request.headers, scheme=request.url.scheme, authority=request.headers.get("host", "").strip())
    return error_response(403, "forbidden", detail) if detail is not None else None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def _bad_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number.")


async def _payload(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json" and not (content_type.startswith("application/") and content_type.endswith("+json")):
        return None, error_response(415, "invalid_content_type", "Content-Type must be application/json.", "Send a JSON object.")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            return None, error_response(413, "request_too_large", "Review request is too large.")
    try:
        value = json.loads(bytes(body), object_pairs_hook=_unique_object, parse_constant=_bad_constant)
    except (ValueError, UnicodeDecodeError):
        return None, error_response(400, "invalid_json", "Request body must be valid JSON.", "Check the request JSON syntax.")
    if not isinstance(value, dict):
        return None, error_response(400, "invalid_request", "Request body must be a JSON object.", "Send a JSON object.")
    return value, None


def _fields(value: dict[str, Any], required: set[str], optional: set[str] | None = None) -> None:
    if not required <= value.keys() or set(value) - required - (optional or set()):
        raise ValueError("Missing or unexpected request fields.")


def _ref(value: object) -> tuple[str, str]:
    if not isinstance(value, dict) or set(value) != {"run_id", "artifact_id"}:
        raise ValueError("A media reference must contain only run_id and artifact_id.")
    return validate_ref(value["run_id"], value["artifact_id"])


def _public_assignment(value: dict[str, Any]) -> dict[str, Any]:
    identifier = value['assignment_id']
    result: dict[str, Any] = {
        'scope': 'project-local', 'assignment_id': identifier, 'mapping_version': value['mapping_version'],
        'version': value['version'], 'revealed': value['revealed'],
        'choice_label': value['choice_label'], 'choice_version': value['choice_version'],
        'labels': [{'label': item['label'], 'content_url': f"/api/reviews/blind/{identifier}/content/{item['label']}"} for item in value['items']],
    }
    paired = value.get('paired_snapshot')
    if paired is not None:
        result['mode'] = 'paired'
        result['common_axes'] = paired['common_axes']
        result['decision_record'] = public_decision(value['decision_record'], value['revealed'])
    if value['revealed']:
        result['mapping'] = value['items']
        if paired is not None:
            result['candidate_provenance'] = paired['candidates']
    return result


def _public_history(value: dict[str, Any]) -> dict[str, Any]:
    if '_paired_revealed' not in value:
        return value
    revealed = value['_paired_revealed']
    events = []
    for item in value['events']:
        event = dict(item)
        if 'decision_record' in event:
            event['decision_record'] = public_decision(event['decision_record'], revealed)
        events.append(event)
    return {'assignment_id': value['assignment_id'], 'mapping_version': value['mapping_version'], 'mode': 'paired', 'events': events}


class _BlindFileResponse(APIFileResponse):
    def set_stat_headers(self, stat_result: Any) -> None:
        super().set_stat_headers(stat_result)
        for name in ('etag', 'last-modified'):
            if name in self.headers:
                del self.headers[name]


def build_review_routes(project_root: Path, manager: Any, checked_output: Callable[[object], Path]) -> list[Route]:
    # Do not create runtime state merely by constructing an app or browsing files.
    store: ReviewStore | None = None
    lock = threading.Lock()

    def get_store() -> ReviewStore:
        nonlocal store
        with lock:
            if store is None:
                store = ReviewStore(project_root)
            return store

    async def execute(work: Callable[[], Any]) -> tuple[Any, JSONResponse | None]:
        try:
            return await run_in_threadpool(work), None
        except _Problem as exc:
            return None, error_response(exc.status, http_error_code(exc.status), str(exc))
        except ReviewConflict as exc:
            return None, error_response(409, "review_conflict", str(exc), "Reload the review and retry.",
                                        extra={"current_version": exc.current_version})
        except AssignmentMismatch as exc:
            return None, error_response(409, "assignment_mismatch", str(exc))
        except ReviewNotFound as exc:
            return None, error_response(404, "not_found", str(exc))
        except UnsupportedReviewSchema:
            return None, error_response(503, "unsupported_store_schema", "Unsupported review database schema.")
        except ValueError as exc:
            return None, error_response(400, "invalid_request", str(exc))
        except (OSError, sqlite3.Error, RuntimeError):
            return None, error_response(503, "storage_unavailable", "Review storage or artifact index is unavailable.")

    async def query(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {"refs"})
            refs = payload["refs"]
            if not isinstance(refs, list) or not 1 <= len(refs) <= 512:
                raise ValueError("refs must contain 1 to 512 media references.")
            resolver = _Resolver(manager, checked_output)
            seen: set[tuple[str, str]] = set()
            checked: list[tuple[str, str, str]] = []
            for raw in refs:
                ref = _ref(raw)
                if ref in seen:
                    continue
                seen.add(ref)
                workflow, _ = resolver.resolve(ref)
                checked.append((ref[0], ref[1], workflow))
            return get_store().query(checked)
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def rating(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {"run_id", "artifact_id", "value", "expected_version"}, {"source"})
            ref = _ref({"run_id": payload["run_id"], "artifact_id": payload["artifact_id"]})
            workflow, _ = _Resolver(manager, checked_output).resolve(ref)
            return get_store().rate(*ref, workflow, payload["value"], payload["expected_version"], payload.get("source", "user"))
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def best(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {"run_id", "artifact_id", "selected", "expected_version"}, {"source"})
            ref = _ref({"run_id": payload["run_id"], "artifact_id": payload["artifact_id"]})
            workflow, _ = _Resolver(manager, checked_output).resolve(ref)
            return get_store().mark_best(workflow, *ref, payload["selected"], payload["expected_version"], payload.get("source", "user"))
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def create_blind(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {"candidates"}, {"assignment_id"})
            identifier = validate_assignment_id(payload["assignment_id"]) if "assignment_id" in payload else None
            candidates = payload["candidates"]
            if not isinstance(candidates, list) or not 2 <= len(candidates) <= 64:
                raise ValueError("Blind assignments require 2 to 64 candidates.")
            refs = [_ref(item) for item in candidates]
            resolver = _Resolver(manager, checked_output)
            for ref in refs:
                resolver.resolve(ref)
            return _public_assignment(get_store().create_assignment(identifier, refs))
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def create_paired(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {'candidates'}, {'assignment_id'})
            identifier = validate_assignment_id(payload['assignment_id']) if 'assignment_id' in payload else None
            raw = payload['candidates']
            if not isinstance(raw, list) or len(raw) != 2:
                raise ValueError('Paired assignments require exactly two candidates.')
            refs = [_ref(item) for item in raw]
            if refs[0] == refs[1]:
                raise ValueError('Paired candidates must be distinct.')
            resolver = _Resolver(manager, checked_output)
            candidates = [resolver.resolve_paired(ref) for ref in refs]
            return _public_assignment(get_store().create_paired_assignment(identifier, candidates))
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def latest_paired(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {'workflow'})
            found = get_store().latest_paired(payload['workflow'])
            return {
                'scope': found['scope'], 'workflow': found['workflow'],
                'latest_assignment': _public_assignment(found['latest_assignment']) if found['latest_assignment'] is not None else None,
                'latest_decision': public_decision(found['latest_decision'], found['_decision_revealed']),
            }
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def get_blind(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        result, error = await execute(lambda: _public_assignment(get_store().get_assignment(request.path_params["assignment_id"])))
        return error if error is not None else _json(result)

    async def reveal(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {"expected_version"})
            return _public_assignment(get_store().reveal(request.path_params["assignment_id"], payload["expected_version"]))
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def decision(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None
        def work() -> dict[str, Any]:
            _fields(payload, {"label", "expected_version"})
            return _public_assignment(get_store().decide(request.path_params["assignment_id"], payload["label"], payload["expected_version"]))
        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def export_preference(request: Request) -> Response:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error

        def work() -> str:
            from arrietty.training.preference_io import (
                export_review_decisions_to_preference_jsonl, review_media,
            )

            _fields(payload, {"assignment_id", "expected_version"})
            expected = validate_expected_version(payload["expected_version"])
            current = get_store().get_assignment(payload["assignment_id"])
            if current["version"] != expected:
                raise ReviewConflict(current["version"])
            if not current["revealed"] or not current.get("decision_record"):
                raise ValueError("Reveal a selected paired review before exporting.")
            resolver = _Resolver(manager, checked_output)
            return export_review_decisions_to_preference_jsonl(
                [public_decision(current["decision_record"], True)], resolve=lambda ref: review_media(resolver, ref)
            )

        result, error = await execute(work)
        if error is not None:
            return error
        return Response(result, media_type="application/x-ndjson", headers={
            "Content-Disposition": 'attachment; filename="preferences.jsonl"', "Cache-Control": "no-store",
        })

    async def history(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        result, error = await execute(lambda: _public_history(get_store().blind_history(request.path_params['assignment_id'])))
        return error if error is not None else _json(result)

    async def content(request: Request) -> Response:
        denied = _origin(request)
        if denied is not None:
            return denied
        lufs_flag = request.query_params.get("lufs", "").strip().lower() in ("1", "true", "yes")

        def work() -> tuple[Path, bool]:
            ref, paired = get_store().alias_access(request.path_params['assignment_id'], request.path_params['label'])
            return _Resolver(manager, checked_output).resolve(ref)[1], paired

        result, error = await execute(work)
        if error is not None:
            return error
        path, paired = result
        suffix = path.suffix.lower()
        if lufs_flag and suffix in _AUDIO:
            def render_lufs() -> bytes:
                import numpy as np
                import soundfile as sf
                from arrietty.training.audio_metrics import lufs_match_audio

                audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
                matched = lufs_match_audio(audio.T, sample_rate=int(sr), target_lufs=-18.0)
                buf = io.BytesIO()
                sf.write(buf, np.asarray(matched, dtype=np.float32).T, int(sr), format="WAV", subtype="PCM_16")
                return buf.getvalue()

            wav_bytes, render_error = await execute(render_lufs)
            if render_error is not None:
                return render_error
            return Response(
                wav_bytes,
                media_type="audio/wav",
                headers={
                    "Content-Disposition": 'inline; filename="blind-lufs.wav"',
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                    "X-Arrietty-LUFS-Matched": "-18.0",
                },
            )
        response_type = _BlindFileResponse if paired else APIFileResponse
        return response_type(path, filename='blind' + suffix,
                             content_disposition_type='inline' if suffix in _AUDIO else 'attachment',
                             headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})

    async def audible_delta(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied

        def work() -> dict[str, Any]:
            import numpy as np
            import soundfile as sf
            from arrietty.training.audio_metrics import audible_delta_report

            assignment_id = request.path_params["assignment_id"]
            current = get_store().get_assignment(assignment_id)
            items = current.get("items") or []
            if len(items) != 2:
                raise ValueError("Audible delta requires a two-candidate blind assignment.")
            resolver = _Resolver(manager, checked_output)
            paths: list[Path] = []
            labels: list[str] = []
            for item in items:
                label = item["label"]
                ref, _ = get_store().alias_access(assignment_id, label)
                paths.append(resolver.resolve(ref)[1])
                labels.append(label)
            audio_a, sr_a = sf.read(str(paths[0]), always_2d=True, dtype="float32")
            audio_b, sr_b = sf.read(str(paths[1]), always_2d=True, dtype="float32")
            arr_a = np.asarray(audio_a.T, dtype=np.float32)
            arr_b = np.asarray(audio_b.T, dtype=np.float32)
            if int(sr_a) != int(sr_b) and arr_b.shape[-1] > 1:
                target_len = max(1, int(round(arr_b.shape[-1] * (float(sr_a) / float(sr_b)))))
                src_x = np.linspace(0.0, 1.0, arr_b.shape[-1], dtype=np.float64)
                dst_x = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
                arr_b = np.stack([np.interp(dst_x, src_x, ch) for ch in arr_b], axis=0).astype(np.float32)
            report = audible_delta_report(arr_a, arr_b, int(sr_a))
            return {
                "assignment_id": assignment_id,
                "labels": labels,
                **report,
            }

        result, error = await execute(work)
        return error if error is not None else _json(result)

    async def tinder_feedback(request: Request) -> JSONResponse:
        denied = _origin(request)
        if denied is not None:
            return denied
        payload, error = await _payload(request)
        if error is not None:
            return error
        assert payload is not None

        def work() -> dict[str, Any]:
            from arrietty.config_base import ConfigError
            from arrietty.training.preference_io import (
                append_tinder_feedback_record,
                build_online_feedback_plan,
                review_media,
                validate_tinder_defect_tags,
            )

            _fields(
                payload,
                {"assignment_id", "choice_label"},
                {"defect_tags", "action", "steps", "weight"},
            )
            assignment_id = validate_assignment_id(payload["assignment_id"])
            choice_label = payload["choice_label"]
            if not isinstance(choice_label, str) or not choice_label.strip():
                raise ValueError("choice_label must be a non-empty blind label.")
            action = payload.get("action", "save")
            if action not in ("save", "online_flow_dpo", "anti_artifact_slider"):
                raise ValueError("action must be 'save', 'online_flow_dpo', or 'anti_artifact_slider'.")
            steps = payload.get("steps", 15)
            if type(steps) is not int or not 5 <= steps <= 200:
                raise ValueError("steps must be an integer in [5, 200].")
            weight = payload.get("weight", 1.0)
            if type(weight) not in (int, float) or float(weight) <= 0:
                raise ValueError("weight must be a positive number.")

            current = get_store().get_assignment(assignment_id)
            items = current.get("items") or []
            if current.get("paired_snapshot") is None or len(items) != 2:
                raise ValueError("Tinder feedback requires a paired two-candidate audio assignment.")
            labels = [item["label"] for item in items]
            if choice_label not in labels:
                raise ValueError("choice_label does not belong to this assignment.")
            rejected_label = next((lbl for lbl in labels if lbl != choice_label), None)
            if rejected_label is None:
                raise ValueError("Paired assignment must contain a distinct rejected candidate.")
            try:
                clean_tags = validate_tinder_defect_tags(payload.get("defect_tags"))
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc

            resolver = _Resolver(manager, checked_output)
            chosen_ref, chosen_paired = get_store().alias_access(assignment_id, choice_label)
            rej_ref, rej_paired = get_store().alias_access(assignment_id, rejected_label)
            if not (chosen_paired and rej_paired):
                raise ValueError("Tinder feedback requires a paired two-candidate audio assignment.")
            try:
                chosen_path, chosen_cond = review_media(
                    resolver, {"run_id": chosen_ref[0], "artifact_id": chosen_ref[1]}
                )
                rejected_path, _rej_cond = review_media(
                    resolver, {"run_id": rej_ref[0], "artifact_id": rej_ref[1]}
                )
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc
            if chosen_path.suffix.lower() not in _AUDIO or rejected_path.suffix.lower() not in _AUDIO:
                raise ValueError("Tinder feedback requires audio artifacts for both paired candidates.")

            axes = (current.get("paired_snapshot") or {}).get("common_axes") or {}
            prompt = str(
                chosen_cond.get("style_prompt")
                or chosen_cond.get("prompt")
                or chosen_cond.get("caption")
                or axes.get("prompt_id")
                or ""
            )
            lyrics = str(chosen_cond.get("lyrics") or "")
            store_path = project_root / ".arrietty" / "tinder_preferences.jsonl"
            try:
                saved = append_tinder_feedback_record(
                    store_path,
                    assignment_id=assignment_id,
                    choice_label=choice_label,
                    rejected_label=rejected_label,
                    defect_tags=clean_tags,
                    chosen_audio=chosen_path,
                    rejected_audio=rejected_path,
                    prompt=prompt,
                    lyrics=lyrics,
                    weight=float(weight),
                    metadata={"action": action},
                    project_root=project_root,
                )
                plan = (
                    build_online_feedback_plan(store_path, action=action, defect_tags=clean_tags, steps=steps)
                    if action != "save"
                    else None
                )
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc
            # Never leak resolved filesystem paths back to blind clients when unrevealed.
            response: dict[str, Any] = {
                "saved": True,
                "assignment_id": assignment_id,
                "choice_label": choice_label,
                "defect_tags": clean_tags,
                "action": action,
                "record_source": saved["source"],
            }
            if plan is not None:
                response["online_training_plan"] = {
                    k: v for k, v in plan.items() if k != "preferences_path" or current["revealed"]
                }
            return response

        result, error = await execute(work)
        return error if error is not None else _json(result)

    return [
        Route("/api/reviews/export-preference", export_preference, methods=["POST"]),
        Route("/api/reviews/tinder-feedback", tinder_feedback, methods=["POST"]),
        Route("/api/reviews/query", query, methods=["POST"]),
        Route("/api/reviews/rating", rating, methods=["PUT"]),
        Route("/api/reviews/best", best, methods=["PUT"]),
        Route('/api/reviews/paired', create_paired, methods=['POST']),
        Route('/api/reviews/paired/latest', latest_paired, methods=['POST']),
        Route("/api/reviews/blind", create_blind, methods=["POST"]),
        Route("/api/reviews/blind/{assignment_id:str}", get_blind, methods=["GET"]),
        Route("/api/reviews/blind/{assignment_id:str}/reveal", reveal, methods=["POST"]),
        Route("/api/reviews/blind/{assignment_id:str}/decision", decision, methods=["POST"]),
        Route("/api/reviews/blind/{assignment_id:str}/history", history, methods=["GET"]),
        Route("/api/reviews/blind/{assignment_id:str}/audible-delta", audible_delta, methods=["GET"]),
        Route("/api/reviews/blind/{assignment_id:str}/content/{label:str}", content, methods=["GET"]),
    ]
