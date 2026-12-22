from __future__ import annotations

import json
import mimetypes
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Match, Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.middleware import Middleware

from arrietty.api_compression import SafeGZipMiddleware
from arrietty.api_config_files import list_config_payloads, load_project_config, trusted_config_path
from arrietty.api_studio_daw import build_studio_daw_routes
from arrietty.api_studio_environments import build_studio_environment_routes
from arrietty.gpu_profiles import build_system_routes
from arrietty.api_studio_media import MAX_UPLOAD_BYTES, MEDIA_TYPES, build_studio_media_routes
from arrietty.api_custom_nodes import build_custom_nodes_routes
from arrietty.api_payload import json_payload
from arrietty.api_workspace import build_workspace_routes
from arrietty.api_errors import (
    APIFileResponse, api_http_exception_handler, api_server_error_handler,
    error_response, is_api_scope,
)
from arrietty.data.folder_manifest import (
    FolderManifestConflict,
    FolderManifestError,
    create_manifest_from_folder,
    preview_manifest_from_folder,
)
from arrietty.config import ConfigError
from arrietty.contracts import discover_project_paths
from arrietty.graph import (
    compile_graph_spec,
    graph_catalog_metadata,
    graph_template_by_id,
    list_saved_graph_workflows,
    load_graph_workflow,
    materialize_graph_run,
    save_graph_workflow,
)
from arrietty.graph_sink_select import select_graph_sink
from arrietty.graph_shared import CompiledGraph, SINK_NODE_TYPES
from arrietty.graph_templates import MalformedTemplateId
from arrietty.graph_validate import MissingGraphInput
from arrietty.api_scores import build_score_routes
from arrietty.api_reviews import build_review_routes
from arrietty.api_metrics_lineage import build_metrics_lineage_routes
from arrietty.api_run_comparison import build_run_comparison_routes
from arrietty.api_evaluation_coverage import build_evaluation_coverage_routes
from arrietty.api_song_regions import build_song_regions_routes
from arrietty.api_studio_recipes import build_studio_recipes_routes
from arrietty.api_run_logs import build_run_log_routes
from arrietty.api_job_queue import build_job_queue_routes
from arrietty.graph_runtime_bindings import bind_runtime_artifacts
from arrietty.training.artifact_index import artifact_path, load_artifact_index, metric_history
from arrietty.training.runtime import get_trainer_manager
from arrietty.server_security import (
    LocalOnlyMiddleware,
    cross_origin_rejection,
    project_scoped_path,
    validate_config_output_scope,
)


mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")


class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: dict[str, Any]) -> JSONResponse | StreamingResponse:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response


class WebOnlyMount(Mount):
    """Leave API misses and method mismatches to the router."""

    def matches(self, scope: dict[str, Any]) -> tuple[Match, dict[str, Any]]:
        if is_api_scope(scope):
            return Match.NONE, {}
        return super().matches(scope)


def create_app(
    project_root: Path | None = None,
    *,
    allow_external_output: bool = False,
    trusted_test_client: bool = False,
    auth_token: str | None = None,
) -> Starlette:
    paths = discover_project_paths(project_root)
    folder_manifest_root = paths.root.resolve()
    manager = get_trainer_manager(paths.root)

    def project_file(raw_path: object) -> Path:
        return trusted_config_path(raw_path, paths)

    def checked_output(raw_path: object, *, label: str = "Run output") -> Path:
        candidate = Path(str(raw_path))
        if not candidate.is_absolute():
            candidate = paths.root / candidate
        candidate = candidate.resolve()
        if allow_external_output:
            return candidate
        return project_scoped_path(candidate, paths.root, label=label)

    def query_int(request: Request, name: str, default: int, *, minimum: int | None = None, maximum: int | None = None) -> int:
        raw = request.query_params.get(name, str(default))
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Query parameter '{name}' must be an integer.") from exc
        if minimum is not None and value < minimum:
            raise ValueError(f"Query parameter '{name}' must be at least {minimum}.")
        if maximum is not None and value > maximum:
            raise ValueError(f"Query parameter '{name}' must be at most {maximum}.")
        return value

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def configs(_: Request) -> JSONResponse:
        return JSONResponse(list_config_payloads(paths))

    async def browse_files(request: Request) -> JSONResponse:
        try:
            return await run_in_threadpool(browse_directory, request)
        except PermissionError:
            return error_response(403, "forbidden", "Permission denied while browsing this directory.")

    def browse_directory(request: Request) -> JSONResponse:
        raw_path = str(request.query_params.get("path", "")).strip()
        candidate = Path(raw_path) if raw_path else paths.root
        if not candidate.is_absolute():
            candidate = paths.root / candidate
        candidate = candidate.resolve()
        project_root = paths.root.resolve()
        try:
            candidate.relative_to(project_root)
        except ValueError:
            return error_response(403, "forbidden", "File browsing is limited to the project root.", "Choose a path inside the project root.")

        # Path fields commonly point at an output or checkpoint directory that
        # will be created later. Browse from the nearest existing parent rather
        # than turning that normal state into an unhandled FileNotFoundError.
        if not candidate.is_dir():
            candidate = candidate.parent
        while not candidate.exists() and candidate != project_root:
            candidate = candidate.parent
        search = request.query_params.get("q", "").strip().casefold()
        try:
            offset = int(request.query_params.get("offset", "0"))
        except ValueError:
            return error_response(400, "invalid_request", "File list offset must be an integer.")
        if offset < 0:
            return error_response(400, "invalid_request", "File list offset must be non-negative.")
        matches = sorted(
            ((entry, entry.is_dir()) for entry in candidate.iterdir() if search in entry.name.casefold()),
            key=lambda item: (not item[1], item[0].name.casefold(), item[0].name),
        )
        page_size = 200
        entries = [{"name": entry.name, "path": str(entry), "is_dir": is_dir}
                   for entry, is_dir in matches[offset:offset + page_size]]
        return JSONResponse({
            "root": str(paths.root), "directory": str(candidate), "entries": entries, "offset": offset,
            "total": len(matches), "next_offset": offset + page_size if offset + page_size < len(matches) else None,
        })

    def folder_request(payload: dict[str, Any], *, create: bool) -> tuple[str, bool, bool, str | None]:
        allowed = {"source_dir", "recursive", "instrumental"}
        required = {"source_dir"}
        if create:
            allowed.add("source_digest")
            required.add("source_digest")
        if set(payload) - allowed or not required <= set(payload):
            raise FolderManifestError("Folder request has missing or unsupported fields.")
        source = payload.get("source_dir")
        if not isinstance(source, str) or not source.strip() or len(source) > 4096:
            raise FolderManifestError("Choose a valid project source folder.")
        recursive = payload.get("recursive", False)
        instrumental = payload.get("instrumental", False)
        if type(recursive) is not bool or type(instrumental) is not bool:
            raise FolderManifestError("Folder options must be boolean values.")
        digest = payload.get("source_digest") if create else None
        if create and not isinstance(digest, str):
            raise FolderManifestError("A preview digest is required.")
        return source.strip(), recursive, instrumental, digest

    async def preview_dataset_folder(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        assert payload is not None
        try:
            source, recursive, instrumental, _ = folder_request(payload, create=False)
            result = await run_in_threadpool(
                preview_manifest_from_folder, source, folder_manifest_root,
                recursive=recursive, instrumental=instrumental, allow_external=allow_external_output,
            )
        except (FolderManifestError, OSError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(result)

    async def create_dataset_folder_manifest(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        assert payload is not None
        try:
            source, recursive, instrumental, digest = folder_request(payload, create=True)
            assert digest is not None
            result = await run_in_threadpool(
                create_manifest_from_folder, source, folder_manifest_root, source_digest=digest,
                recursive=recursive, instrumental=instrumental, allow_external=allow_external_output,
            )
        except FolderManifestConflict as exc:
            return error_response(409, "folder_conflict", str(exc), "Rescan the folder and try again.")
        except (FolderManifestError, OSError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(result, status_code=201)

    async def graph_catalog_endpoint(_: Request) -> JSONResponse:
        # Building the catalogue is CPU work; off the event loop, other requests keep being served.
        return JSONResponse(await run_in_threadpool(graph_catalog_metadata, paths.root))

    async def graph_template_endpoint(request: Request) -> JSONResponse:
        try:
            template = await run_in_threadpool(
                graph_template_by_id, request.path_params["template_id"], paths.root,
            )
        except MalformedTemplateId:
            return error_response(400, "invalid_request", "Malformed template ID.")
        if template is None:
            return error_response(404, "not_found", "Template not found.", "Refresh the workflow library and try again.")
        return JSONResponse(template)

    async def list_workflows_endpoint(_: Request) -> JSONResponse:
        payload = [workflow.to_dict() for workflow in list_saved_graph_workflows(paths.root)]
        return JSONResponse(payload)

    async def save_workflow_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        assert payload is not None
        graph = payload.get("graph")
        name = str(payload.get("name", "")).strip()
        if not graph:
            return error_response(400, "invalid_request", "Missing field: graph")
        if not name:
            return error_response(400, "invalid_request", "Missing field: name")
        try:
            workflow_id = payload.get("workflow_id")
            if workflow_id is not None and not isinstance(workflow_id, str):
                raise ValueError("Invalid saved workflow ID.")
            workflow = save_graph_workflow(graph, name=name, project_root=paths.root, workflow_id=workflow_id)
        except Exception as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(workflow.to_dict())

    async def load_workflow_endpoint(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        try:
            workflow = load_graph_workflow(slug, paths.root)
        except Exception as exc:
            return error_response(404, "not_found", str(exc))
        return JSONResponse(workflow.to_dict())

    async def runs(_: Request) -> JSONResponse:
        return JSONResponse(manager.list_runs())

    async def run(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        return JSONResponse(state)

    async def start_run(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        assert payload is not None
        config_path = payload.get("config_path")
        if not config_path:
            return error_response(400, "invalid_request", "Missing field: config_path")
        try:
            config = load_project_config(project_file(config_path), paths)
            validate_config_output_scope(
                config,
                paths.root,
                allow_external=allow_external_output,
                include_checkpoint_download=config.trainer.auto_download_checkpoints,
            )
            record = manager.start_run(config)
        except (OSError, ValueError) as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(record.to_dict())

    async def check_training_inputs(compiled: CompiledGraph) -> JSONResponse | None:
        config = compiled.config
        if config.run_mode == "train" and config.trainer.backend == "acestep" and config.dataset.manifest_csv:
            from arrietty.data.manifest_paths import materialize_manifest_paths

            try:
                if not config.dataset.manifest_csv.is_file():
                    raise ConfigError(f"Dataset manifest_csv not found: {config.dataset.manifest_csv}")
                await run_in_threadpool(materialize_manifest_paths, config, None)
            except (ConfigError, OSError) as exc:
                sources = [
                    node for node in compiled.graph["nodes"]
                    if node["type"] == "dataset_source" and node["params"].get("manifest_csv")
                ]
                target = {"node_id": sources[0]["id"], "field_key": "manifest_csv"} if len(sources) == 1 else {}
                return error_response(
                    400, "dataset_manifest_invalid", str(exc),
                    "Choose a server CSV manifest whose audio paths exist, then validate again.",
                    extra=target,
                )
        return None

    def missing_input_response(exc: MissingGraphInput, sink_id: Any) -> JSONResponse:
        target = {"node_id": exc.node_id, "port_key": exc.port_key}
        if isinstance(sink_id, str) and sink_id:
            target["sink_node_id"] = sink_id
        return error_response(400, "graph_input_required", str(exc), "Connect the required input and validate again.", extra=target)

    async def compile_graph_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        assert payload is not None
        graph = payload.get("graph")
        if not graph:
            return error_response(400, "invalid_request", "Missing field: graph")
        try:
            bound_graph = bind_runtime_artifacts(graph, manager.list_runs())
            bound_graph = select_graph_sink(bound_graph, payload.get("sink_node_id"))
            compiled = compile_graph_spec(bound_graph, paths.root)
            for config in compiled.configs_for_execution():
                validate_config_output_scope(config, paths.root, allow_external=allow_external_output)
            if payload.get("check_training_inputs") is True:
                input_error = await check_training_inputs(compiled)
                if input_error is not None:
                    return input_error
        except MissingGraphInput as exc:
            return missing_input_response(exc, payload.get("sink_node_id"))
        except Exception as exc:
            return error_response(400, "invalid_request", str(exc))
        return JSONResponse(compiled.to_dict())

    async def launch_graph_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        assert payload is not None
        graph = payload.get("graph")
        if not graph:
            return error_response(400, "invalid_request", "Missing field: graph")
        workflow_id = payload.get("workflow_id")
        if workflow_id is not None and (
            not isinstance(workflow_id, str) or not workflow_id.strip() or len(workflow_id) > 512
            or workflow_id != workflow_id.strip()
        ):
            return error_response(400, "invalid_request", "Invalid workflow_id.")
        try:
            bound_graph = bind_runtime_artifacts(graph, manager.list_runs())
            bound_graph = select_graph_sink(bound_graph, payload.get("sink_node_id"))
            compiled = compile_graph_spec(bound_graph, paths.root)
            for config in compiled.configs_for_execution():
                validate_config_output_scope(
                    config, paths.root, allow_external=allow_external_output,
                    include_checkpoint_download=config.trainer.auto_download_checkpoints,
                )
            input_error = await check_training_inputs(compiled)
            if input_error is not None:
                return input_error
            config_path, graph_path = materialize_graph_run(compiled, paths.root)
            sink_node_id = (compiled.execution[-1].node_id if compiled.execution else
                            next(node["id"] for node in compiled.graph["nodes"] if node["type"] in SINK_NODE_TYPES))
            record = manager.start_run(
                config_path,
                workflow_name=str(compiled.graph.get("name") or compiled.config.project_name),
                graph_path=graph_path,
                sink_node_id=sink_node_id,
                workflow_id=workflow_id,
            )
        except MissingGraphInput as exc:
            return missing_input_response(exc, payload.get("sink_node_id"))
        except Exception as exc:
            return error_response(400, "invalid_request", str(exc))
        response = record.to_dict()
        response["generated_config_path"] = str(config_path)
        response["graph_path"] = str(graph_path)
        response["diagnostics"] = compiled.diagnostics
        return JSONResponse(response)

    async def stop_run(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        stopped = manager.stop_run(run_id)
        if not stopped:
            return error_response(404, "not_found", "Run not found.")
        return JSONResponse({"stopped": True})

    async def stream_events(request: Request) -> StreamingResponse | JSONResponse:
        run_id = request.path_params["run_id"]
        try:
            after = query_int(request, "after", -1, minimum=-1)
        except ValueError as exc:
            return error_response(400, "invalid_request", str(exc))

        def event_stream() -> Any:
            try:
                for event in manager.iter_events(run_id, after=after):
                    yield f"data: {json.dumps(event)}\n\n"
            except KeyError:
                yield "event: error\ndata: {\"message\": \"Run not found.\"}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    async def events_snapshot(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        try:
            after = query_int(request, "after", -1, minimum=-1)
            limit = query_int(request, "limit", 400, minimum=1, maximum=2000)
        except ValueError as exc:
            return error_response(400, "invalid_request", str(exc))
        try:
            events = manager.get_events(run_id, after=after, limit=limit)
        except KeyError:
            return error_response(404, "not_found", "Run not found.")
        return JSONResponse(events)

    async def run_graph_snapshot(request: Request) -> Response:
        state = manager.get_run(request.path_params["run_id"])
        snapshot = state.get("graph_path") if state else None
        if isinstance(snapshot, str) and snapshot:
            root = paths.root.resolve() / "output" / "graph-configs"
            try:
                path = Path(snapshot).resolve(strict=True)
                if path.is_relative_to(root) and path.name.endswith(".graph.json") and path.is_file():
                    return APIFileResponse(path, filename=path.name, media_type="application/json")
            except (OSError, RuntimeError, ValueError):
                pass
        return error_response(404, "not_found", "Run graph snapshot not found.")

    async def run_artifacts(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        refresh = request.query_params.get("refresh", "false").lower() in {"1", "true", "yes"}
        if refresh:
            # Rescanning rewrites artifacts.json, so this read endpoint only honours
            # ?refresh= for same-origin callers, exactly like a mutating request.
            detail = cross_origin_rejection(
                request.headers, scheme=request.url.scheme, authority=request.headers.get("host", "").strip()
            )
            if detail is not None:
                return error_response(403, "forbidden", detail)
        return JSONResponse(load_artifact_index(checked_output(state["output_dir"]), refresh=refresh))

    async def refresh_run_artifacts(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        return JSONResponse(load_artifact_index(checked_output(state["output_dir"]), refresh=True))

    async def run_metrics(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        return JSONResponse(metric_history(checked_output(state["output_dir"])))

    async def create_run_package(request: Request) -> JSONResponse:
        from urllib.parse import quote

        from arrietty.config import ConfigError
        from arrietty.training.package_export import create_adapter_package, refresh_package_index
        from arrietty.training.package_metadata import portable_text, validate_component_terms, validate_sample_refs
        from arrietty.training.review_store import ReviewStore, UnsupportedReviewSchema, validate_ref, validate_workflow

        run_id = request.path_params['run_id']
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, 'not_found', 'Run not found.')
        payload, error = await json_payload(request)
        if error is not None:
            return error
        assert payload is not None
        try:
            allowed = {'artifact_id', 'package_name', 'workflow', 'sample_refs', 'license_note', 'component_terms'}
            required = {'artifact_id', 'package_name', 'workflow', 'sample_refs'}
            if set(payload) - allowed or not required <= set(payload):
                raise ConfigError('Package request has missing or unsupported fields.')
            run_id, artifact_id = validate_ref(run_id, payload['artifact_id'])
            workflow = portable_text(validate_workflow(payload['workflow']), 'workflow', limit=512)
            package_name = portable_text(payload['package_name'], 'package name', limit=128)
            note = portable_text(payload.get('license_note', ''), 'license note', limit=2048,
                                 allow_empty=True, multiline=True)
            refs = validate_sample_refs(payload['sample_refs'])
            terms = validate_component_terms(payload.get('component_terms'))

            def resolved_run(record: dict[str, Any], expected: str) -> Path:
                raw = record.get('output_dir')
                if record.get('run_id') != expected or not isinstance(raw, (str, Path)) or not str(raw).strip():
                    raise ConfigError('Run registry identity or output is invalid.')
                return checked_output(raw)

            source_root = resolved_run(state, run_id)
            sample_roots: dict[str, Path] = {}
            for ref in refs:
                sample_run_id = ref['run_id']
                if sample_run_id not in sample_roots:
                    sample_state = manager.get_run(sample_run_id)
                    if sample_state is None:
                        raise ConfigError('Selected sample run was not found.')
                    sample_roots[sample_run_id] = resolved_run(sample_state, sample_run_id)
            store = ReviewStore(paths.root)
            result = await run_in_threadpool(
                create_adapter_package, source_root, source_run_id=run_id, artifact_id=artifact_id,
                package_name=package_name, workflow=workflow, sample_refs=refs,
                sample_run_roots=sample_roots, license_note=note, component_terms=terms,
                review_store=store,
            )
            index = await run_in_threadpool(refresh_package_index, source_root)
            matches = [item for item in index['artifacts'] if item.get('kind') == 'package'
                       and item.get('path') == result['package_path']]
            if len(matches) != 1:
                raise OSError('Published package could not be uniquely indexed.')
            package = matches[0]
            content_url = (f"/api/runs/{quote(run_id, safe='')}/artifacts/"
                           f"{quote(package['artifact_id'], safe='')}/content")
            return JSONResponse({
                'package': {
                    'artifact_id': package['artifact_id'], 'name': package['name'],
                    'content_url': content_url, 'size_bytes': result['size_bytes'], 'sha256': result['sha256'],
                },
                'source': result['source'], 'sample_refs': result['sample_refs'], 'workflow': workflow,
            }, status_code=201)
        except UnsupportedReviewSchema as exc:
            return error_response(503, 'unsupported_store_schema', str(exc))
        except (ConfigError, OSError, ValueError) as exc:
            return error_response(400, 'invalid_request', str(exc))

    artifact_visual_cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    async def artifact_content(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        resolved = artifact_path(checked_output(state["output_dir"]), request.path_params["artifact_id"])
        if resolved is None:
            return error_response(404, "not_found", "Artifact not found.")
        metadata_mode = request.query_params.get("metadata")
        if metadata_mode is not None:
            mode = metadata_mode.strip().lower()
            if mode not in {"portable", "off"}:
                return error_response(400, "invalid_request", "metadata query parameter must be 'portable' or 'off'.")
            from arrietty.audio_workflow_codecs import SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS, WorkflowMetadataError
            from arrietty.workflow_audio_metadata import rewrite_audio_workflow_bytes

            suffix = resolved.suffix.lower()
            if suffix not in SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS:
                return error_response(400, "invalid_media", "Metadata rewrite requires a WAV, FLAC, MP3, OGG, OPUS or MIDI artifact.")
            try:
                rewritten = await run_in_threadpool(
                    rewrite_audio_workflow_bytes, resolved, mode=mode, project_root=paths.root,
                )
            except (WorkflowMetadataError, OSError) as exc:
                return error_response(400, "invalid_media", str(exc))
            raw_name = f"{resolved.stem}.{mode}{resolved.suffix}"
            ascii_safe = "".join(
                ch if 32 <= ord(ch) < 127 and ch not in {'"', "\\", ";"} else "_"
                for ch in raw_name
            ) or f"audio.{mode}{resolved.suffix}"
            disposition_header = f'attachment; filename="{ascii_safe}"; filename*=UTF-8\'\'{quote(raw_name, safe="")}'
            media_type = MEDIA_TYPES.get(suffix, "application/octet-stream")
            return Response(
                content=rewritten,
                media_type=media_type,
                headers={"Content-Disposition": disposition_header, "X-Content-Type-Options": "nosniff"},
            )
        audio_suffixes = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}
        disposition = "inline" if resolved.suffix.lower() in audio_suffixes else "attachment"
        return APIFileResponse(resolved, filename=resolved.name, content_disposition_type=disposition)

    async def inspect_media_workflow_endpoint(request: Request) -> JSONResponse:
        from arrietty.audio_workflow_codecs import SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS, WorkflowMetadataError
        from arrietty.graph_normalize import normalize_graph_spec
        from arrietty.workflow_audio_metadata import extract_workflow_from_bytes

        name = request.query_params.get("name", "")
        extension = Path(name).suffix.lower()
        if (
            extension not in SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS
            or name != PureWindowsPath(name).name
            or any(ch in name for ch in "/\\:")
        ):
            return error_response(400, "invalid_media", "Choose a WAV, FLAC, MP3, OGG, OPUS or MIDI filename.")
        length = request.headers.get("content-length")
        if length is not None and (not length.isdecimal() or int(length) > MAX_UPLOAD_BYTES):
            return error_response(413, "upload_too_large", "Media inspection uploads are limited to 64 MiB.")
        buf = bytearray()
        async for chunk in request.stream():
            if len(buf) + len(chunk) > MAX_UPLOAD_BYTES:
                return error_response(413, "upload_too_large", "Media inspection uploads are limited to 64 MiB.")
            buf.extend(chunk)
        if not buf:
            return error_response(400, "invalid_media", "The uploaded file is empty.")
        try:
            envelope = await run_in_threadpool(extract_workflow_from_bytes, bytes(buf), extension)
        except WorkflowMetadataError as exc:
            return error_response(400, "invalid_workflow_metadata", str(exc))
        if envelope is None:
            return JSONResponse({"has_workflow": False, "envelope": None, "graph": None})
        try:
            normalized = await run_in_threadpool(normalize_graph_spec, envelope["graph"], paths.root)
        except ConfigError as exc:
            return error_response(400, "invalid_workflow_metadata", str(exc))
        return JSONResponse({"has_workflow": True, "envelope": envelope, "graph": normalized})

    async def artifact_visual(request: Request) -> Response:
        from arrietty import audio_dsp

        run_id = request.path_params["run_id"]
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        resolved = artifact_path(checked_output(state["output_dir"]), request.path_params["artifact_id"])
        if resolved is None or not resolved.is_file():
            return error_response(404, "not_found", "Artifact not found.")
        if resolved.suffix.lower() not in {".wav", ".flac", ".mp3", ".ogg"}:
            return error_response(400, "invalid_media", "Visual monitor requires a WAV, FLAC, MP3 or OGG artifact.")
        stat = resolved.stat()
        etag = f'"{stat.st_mtime_ns}-{stat.st_size}"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        cached = artifact_visual_cache.get(cache_key)
        if cached is not None:
            return JSONResponse(cached, headers=headers)
        try:
            def _compute() -> dict[str, Any]:
                samples, rate = audio_dsp.read_audio(resolved)
                return audio_dsp.inspect_audio_visual(samples, rate)

            payload = await run_in_threadpool(_compute)
        except ConfigError as exc:
            return error_response(400, "invalid_media", str(exc))
        if len(artifact_visual_cache) >= 64:
            artifact_visual_cache.pop(next(iter(artifact_visual_cache)))
        artifact_visual_cache[cache_key] = payload
        return JSONResponse(payload, headers=headers)

    async def run_stem_mixer(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        state = manager.get_run(run_id)
        if state is None:
            return error_response(404, "not_found", "Run not found.")
        output_root = checked_output(state["output_dir"])
        output_root_resolved = output_root.resolve()
        requested_node_id = (request.query_params.get("node_id") or "").strip() or None
        candidates: list[Path] = []
        if requested_node_id:
            lineage_path = output_root / "workflow.lineage.json"
            if lineage_path.is_file():
                try:
                    lineage_doc = json.loads(lineage_path.read_text(encoding="utf-8"))
                    if isinstance(lineage_doc, dict):
                        for st in reversed(lineage_doc.get("stages") or []):
                            if isinstance(st, dict) and st.get("node_id") == requested_node_id:
                                for art_rel in st.get("artifacts") or []:
                                    if isinstance(art_rel, str) and art_rel.endswith("mix.report.json"):
                                        cand = (output_root / art_rel).resolve()
                                        if cand.is_file() and cand.is_relative_to(output_root_resolved):
                                            candidates.append(cand)
                                            break
                            if candidates:
                                break
                except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, RuntimeError):
                    pass
        if not candidates and not requested_node_id:
            for candidate in output_root.rglob("mix.report.json"):
                try:
                    resolved_cand = candidate.resolve()
                except (OSError, ValueError, RuntimeError):
                    continue
                if resolved_cand.is_file() and resolved_cand.is_relative_to(output_root_resolved):
                    candidates.append(resolved_cand)
            candidates.sort(key=lambda p: p.as_posix(), reverse=True)
        if not candidates:
            detail = (
                f"No Stem Mixer report found for node '{requested_node_id}' in this run."
                if requested_node_id
                else "No Stem Mixer report found for this run."
            )
            return error_response(404, "stem_mixer_not_found", detail)
        report_path = candidates[0]
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return error_response(500, "invalid_report", f"Unable to read Stem Mixer report: {exc}")
        if not isinstance(report, dict) or (
            report.get("stems") is not None and not isinstance(report.get("stems"), list)
        ):
            return error_response(500, "invalid_report", "Stem Mixer report has an invalid JSON structure.")

        index = await run_in_threadpool(load_artifact_index, output_root, refresh=False)
        artifacts = index.get("artifacts", []) if isinstance(index, dict) else []
        artifact_by_path: dict[Path, str] = {}
        artifact_by_id: dict[str, str] = {}
        for item in artifacts:
            if not isinstance(item, dict):
                continue
            aid = item.get("artifact_id")
            if not isinstance(aid, str) or not aid:
                continue
            url = f"/api/runs/{quote(run_id, safe='')}/artifacts/{quote(aid, safe='')}/content"
            artifact_by_id[aid] = url
            raw_art_path = item.get("path")
            if isinstance(raw_art_path, str) and raw_art_path:
                try:
                    resolved_art = Path(raw_art_path).resolve()
                    if resolved_art.is_relative_to(output_root_resolved) and resolved_art.is_file():
                        artifact_by_path[resolved_art] = url
                except (OSError, ValueError, RuntimeError):
                    pass

        project_root = paths.root.resolve()

        def _safe_audio_url(raw_path: str | None, aid: str | None = None) -> str | None:
            if aid and aid in artifact_by_id:
                return artifact_by_id[aid]
            if not raw_path:
                return None
            try:
                resolved = Path(raw_path).resolve()
            except (OSError, ValueError, RuntimeError):
                return None
            if resolved in artifact_by_path:
                return artifact_by_path[resolved]
            if resolved.is_file() and resolved.is_relative_to(project_root):
                rel = resolved.relative_to(project_root).as_posix()
                return f"/api/files/audition?path={quote(rel, safe='')}"
            return None

        mix_file = report.get("mix_file")
        mix_candidate = (report_path.parent / mix_file) if isinstance(mix_file, str) and mix_file else None
        mix_url = _safe_audio_url(str(mix_candidate) if mix_candidate else None)
        stems_out: list[dict[str, Any]] = []
        for stem in report.get("stems") or []:
            if not isinstance(stem, dict):
                continue
            raw_name = stem.get("name")
            raw_bus = stem.get("bus")
            stem_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
            stem_bus = raw_bus.strip() if isinstance(raw_bus, str) and raw_bus.strip() else stem_name
            if not stem_name and not stem_bus:
                continue
            stem_name = stem_name or stem_bus
            preview_url = _safe_audio_url(
                stem.get("source_path") if isinstance(stem.get("source_path"), str) else None,
                stem.get("artifact_id") if isinstance(stem.get("artifact_id"), str) else None,
            )
            stems_out.append({
                "name": stem_name,
                "bus": stem_bus,
                "source_port": stem.get("source_port") if isinstance(stem.get("source_port"), str) else None,
                "source_node": stem.get("source_node") if isinstance(stem.get("source_node"), str) else None,
                "preview_url": preview_url,
                "source_sample_rate_hz": stem.get("source_sample_rate_hz"),
                "source_channels": stem.get("source_channels"),
                "duration_sec": stem.get("duration_sec"),
                "gain_db": stem.get("gain_db", 0.0),
                "pan": stem.get("pan", 0.0),
                "mute": bool(stem.get("mute", False)),
                "solo": bool(stem.get("solo", False)),
                "invert_phase": bool(stem.get("invert_phase", False)),
                "active": bool(stem.get("active", True)),
                "rms": stem.get("rms"),
                "rms_dbfs": stem.get("rms_dbfs"),
                "peak_dbfs": stem.get("peak_dbfs"),
                "integrated_lufs": stem.get("integrated_lufs"),
            })

        return JSONResponse({
            "run_id": run_id,
            "report_path": report_path.relative_to(output_root).as_posix(),
            "mix_url": mix_url,
            "sample_rate_hz": report.get("sample_rate_hz"),
            "channels": report.get("channels"),
            "duration_sec": report.get("duration_sec"),
            "align_mode": report.get("align_mode"),
            "peak_limit_dbtp": report.get("peak_limit_dbtp"),
            "normalize_lufs": report.get("normalize_lufs"),
            "integrated_lufs": report.get("integrated_lufs"),
            "true_peak_dbtp": report.get("true_peak_dbtp"),
            "limiter_engaged": bool(report.get("limiter_engaged", False)),
            "null_test_residual_db": report.get("null_test_residual_db"),
            "bus_count": len(stems_out),
            "active_stems": report.get("active_stems") or [],
            "stems": stems_out,
        })

    from arrietty.api_magenta_rt import magenta_rt_mock_stream

    routes = [
        WebSocketRoute("/api/magenta-rt/mock/stream", magenta_rt_mock_stream),
        Route("/api/health", endpoint=health),
        Route("/api/configs", endpoint=configs),
        Route("/api/files", endpoint=browse_files, methods=["GET"]),
        *build_studio_media_routes(paths.root),
        *build_studio_recipes_routes(paths.root),
        *build_studio_daw_routes(paths.root, manager=manager),
        *build_studio_environment_routes(paths, allow_external_output=allow_external_output),
        *build_system_routes(),
        *build_custom_nodes_routes(paths.root),
        *build_workspace_routes(paths),
        Route("/api/dataset-folder/preview", endpoint=preview_dataset_folder, methods=["POST"]),
        Route("/api/dataset-folder/create", endpoint=create_dataset_folder_manifest, methods=["POST"]),
        Route("/api/graphs/catalog", endpoint=graph_catalog_endpoint, methods=["GET"]),
        Route("/api/graphs/templates/{template_id:str}", endpoint=graph_template_endpoint, methods=["GET"]),
        Route("/api/graphs/workflows", endpoint=list_workflows_endpoint, methods=["GET"]),
        Route("/api/graphs/workflows", endpoint=save_workflow_endpoint, methods=["POST"]),
        Route("/api/graphs/workflows/{slug:str}", endpoint=load_workflow_endpoint, methods=["GET"]),
        Route("/api/graphs/compile", endpoint=compile_graph_endpoint, methods=["POST"]),
        Route("/api/graphs/launch", endpoint=launch_graph_endpoint, methods=["POST"]),
        Route("/api/graphs/inspect-media", endpoint=inspect_media_workflow_endpoint, methods=["POST"]),
        Route("/api/runs", endpoint=runs, methods=["GET"]),
        Route("/api/runs", endpoint=start_run, methods=["POST"]),
        Route("/api/runs/{run_id:str}", endpoint=run, methods=["GET"]),
        Route("/api/runs/{run_id:str}/graph", endpoint=run_graph_snapshot, methods=["GET"]),
        Route("/api/runs/{run_id:str}/stop", endpoint=stop_run, methods=["POST"]),
        Route("/api/runs/{run_id:str}/events.json", endpoint=events_snapshot, methods=["GET"]),
        Route("/api/runs/{run_id:str}/events", endpoint=stream_events, methods=["GET"]),
        *build_run_log_routes(manager, checked_output),
        Route("/api/runs/{run_id:str}/artifacts", endpoint=run_artifacts, methods=["GET"]),
        Route("/api/runs/{run_id:str}/artifacts/refresh", endpoint=refresh_run_artifacts, methods=["POST"]),
        Route("/api/runs/{run_id:str}/metrics", endpoint=run_metrics, methods=["GET"]),
        Route("/api/runs/{run_id:str}/packages", endpoint=create_run_package, methods=["POST"]),
        Route("/api/runs/{run_id:str}/artifacts/{artifact_id:str}/content", endpoint=artifact_content, methods=["GET"]),
        Route("/api/runs/{run_id:str}/artifacts/{artifact_id:str}/visual", endpoint=artifact_visual, methods=["GET"]),
        Route("/api/runs/{run_id:str}/stem-mixer", endpoint=run_stem_mixer, methods=["GET"]),
        *build_score_routes(paths.root),
        *build_review_routes(paths.root, manager, checked_output),
        *build_metrics_lineage_routes(paths.root, manager, checked_output),
        *build_run_comparison_routes(paths.root, manager, checked_output),
        *build_evaluation_coverage_routes(paths.root, manager, checked_output),
        *build_song_regions_routes(paths.root),
        *build_job_queue_routes(paths.root, manager, json_payload, check_training_inputs,
                                missing_input_response, allow_external_output=allow_external_output),
        WebOnlyMount("/", app=NoCacheStaticFiles(directory=paths.web, html=True, check_dir=False), name="web"),
    ]
    return Starlette(
        debug=False,
        routes=routes,
        middleware=[
            Middleware(LocalOnlyMiddleware, trusted_test_client=trusted_test_client, auth_token=auth_token),
            Middleware(SafeGZipMiddleware, minimum_size=1024),
        ],
        exception_handlers={HTTPException: api_http_exception_handler, Exception: api_server_error_handler},
    )
