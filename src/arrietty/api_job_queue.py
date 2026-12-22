from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.api_errors import error_response
from arrietty.graph import compile_graph_spec, materialize_graph_run
from arrietty.graph_runtime_bindings import bind_runtime_artifacts
from arrietty.graph_shared import SINK_NODE_TYPES
from arrietty.graph_sink_select import select_graph_sink
from arrietty.graph_validate import MissingGraphInput
from arrietty.server_security import validate_config_output_scope
from arrietty.training.job_queue import JobQueue, snapshot_command


def build_job_queue_routes(root: Path, manager: Any, json_payload: Any,
                           check_training_inputs: Any, missing_input_response: Any,
                           *, allow_external_output: bool) -> list[Route]:
    queue = JobQueue(root, manager)

    async def prepare(request: Request, *, enqueue: bool) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        graph = payload.get('graph')
        if not graph:
            return error_response(400, 'invalid_request', 'Missing field: graph')
        workflow_id = payload.get('workflow_id')
        if workflow_id is not None and (
            not isinstance(workflow_id, str) or not workflow_id.strip()
            or workflow_id != workflow_id.strip() or len(workflow_id) > 512
        ):
            return error_response(400, 'invalid_request', 'Invalid workflow_id.')
        sink_id = payload.get('sink_node_id')
        try:
            bound = bind_runtime_artifacts(graph, manager.list_runs())
            selected = select_graph_sink(bound, sink_id)
            compiled = compile_graph_spec(selected, root)
            selected_sink = (compiled.execution[-1].node_id if compiled.execution else
                             next(node['id'] for node in compiled.graph['nodes'] if node['type'] in SINK_NODE_TYPES))
            if sink_id is not None and sink_id != selected_sink:
                raise ValueError(f'Runnable node not found: {sink_id}')
            for config in compiled.configs_for_execution():
                validate_config_output_scope(
                    config, root, allow_external=allow_external_output,
                    include_checkpoint_download=config.trainer.auto_download_checkpoints,
                )
            if enqueue:
                input_error = await check_training_inputs(compiled)
                if input_error is not None:
                    return input_error
            config_path, graph_path = materialize_graph_run(compiled, root)
            if enqueue:
                job = queue.enqueue(
                    config_path=config_path, graph_path=graph_path,
                    name=str(compiled.graph.get('name') or compiled.config.project_name),
                    sink_node_id=selected_sink, workflow_id=workflow_id, run_mode=compiled.config.run_mode,
                )
                return JSONResponse(job, status_code=201)
            return JSONResponse({
                'yaml': compiled.yaml_text, 'command': snapshot_command(config_path, compiled.config.run_mode),
                'config_path': str(config_path), 'sink_node_id': selected_sink, 'diagnostics': compiled.diagnostics,
            })
        except MissingGraphInput as exc:
            return missing_input_response(exc, sink_id)
        except Exception as exc:
            return error_response(400, 'invalid_request', str(exc))

    async def enqueue_endpoint(request: Request) -> JSONResponse:
        return await prepare(request, enqueue=True)

    async def preview_endpoint(request: Request) -> JSONResponse:
        return await prepare(request, enqueue=False)

    async def list_endpoint(_request: Request) -> JSONResponse:
        jobs = queue.list()
        payload: dict[str, Any] = {'jobs': jobs}
        if queue.last_recovery_warning:
            payload['warning'] = queue.last_recovery_warning
        return JSONResponse(payload)

    async def snapshot_endpoint(request: Request) -> JSONResponse:
        try:
            return JSONResponse(queue.snapshot(request.path_params['job_id']))
        except KeyError:
            return error_response(404, 'not_found', 'Job not found.')
        except (OSError, ValueError) as exc:
            return error_response(409, 'snapshot_unavailable', str(exc))

    async def cancel_endpoint(request: Request) -> JSONResponse:
        try:
            return JSONResponse(queue.cancel(request.path_params['job_id']))
        except KeyError:
            return error_response(404, 'not_found', 'Job not found.')
        except ValueError as exc:
            return error_response(409, 'invalid_state', str(exc))

    async def move_endpoint(request: Request) -> JSONResponse:
        payload, error = await json_payload(request)
        if error is not None:
            return error
        try:
            return JSONResponse(queue.move(request.path_params['job_id'], payload.get('direction')))
        except KeyError:
            return error_response(404, 'not_found', 'Job not found.')
        except ValueError as exc:
            return error_response(409, 'invalid_state', str(exc))

    return [
        Route('/api/graphs/snapshot', endpoint=preview_endpoint, methods=['POST']),
        Route('/api/job-queue', endpoint=list_endpoint, methods=['GET']),
        Route('/api/job-queue', endpoint=enqueue_endpoint, methods=['POST']),
        Route('/api/job-queue/{job_id:str}/snapshot', endpoint=snapshot_endpoint, methods=['GET']),
        Route('/api/job-queue/{job_id:str}/cancel', endpoint=cancel_endpoint, methods=['POST']),
        Route('/api/job-queue/{job_id:str}/move', endpoint=move_endpoint, methods=['POST']),
    ]
