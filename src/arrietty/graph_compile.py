from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig, dump_run_config
from arrietty.configs.music_captioning import MODELS as CAPTION_MODELS
from arrietty.contracts import discover_project_paths
from arrietty.graph_compile_eval import _compile_eval_graph
from arrietty.graph_compile_trainers import _compile_trainer_graph
from arrietty.graph_controls import project_graph_control_states, validate_graph_control_states
from arrietty.graph_nodes import AUDIO_UTILITY_TYPES, _node_type_map
from arrietty.graph_normalize import normalize_graph_spec
from arrietty.graph_execution import AudioStagePlan, ChildRunPlan, MANAGED_WORKFLOW_MARKER, MAX_WORKFLOW_RUNS
from arrietty.graph_control_flow import conditional_branch_endpoints
from arrietty.graph_execution import (
    AnnotationLink,
    MULTI_INPUT_AUDIO_UTILITY_TYPES,
    MidiLink,
    plan_audio_utility,
)
from arrietty.graph_sink_select import audio_edges, select_graph_sink
from arrietty.graph_shared import CompiledGraph, EVAL_SINK_NODE_TYPES, TRAINER_NODE_TYPES
from arrietty.graph_validate import (
    _build_node_index,
    _normalize_edges,
    _only_sink_node,
    _validate_edge_contracts,
    _validate_graph_path,
    _validate_required_nodes,
    audio_link,
)


def _resolve_quickstart_params(graph: dict[str, Any]) -> None:
    from arrietty.quickstart_assets import QUICKSTART_URI_PREFIX, resolve_quickstart_uri

    for node in graph.get('nodes', []):
        if not isinstance(node, dict):
            continue
        params = node.get('params')
        if not isinstance(params, dict):
            continue
        for key, value in list(params.items()):
            if isinstance(value, str) and value.startswith(QUICKSTART_URI_PREFIX):
                try:
                    params[key] = resolve_quickstart_uri(value)
                except ValueError as exc:
                    raise ConfigError(str(exc)) from exc


def compile_graph_spec(graph: dict[str, Any], project_root: Path | None = None) -> CompiledGraph:
    paths = discover_project_paths(project_root)
    definitions = _node_type_map(paths.root)
    compiled = _compile_graph(graph, paths.root, definitions=definitions)
    from arrietty.workspace_controls import apply_workspace_compilation

    apply_workspace_compilation(compiled, paths.root, definitions)
    if compiled.execution:
        plan = json.dumps(compiled.to_dict()["execution"], sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(plan.encode()).hexdigest()
        compiled.yaml_text += f"{MANAGED_WORKFLOW_MARKER}: {digest}\n"
    return compiled


def _compile_graph(
    graph: dict[str, Any], project_root: Path | None, *, deferred_audio_input: bool = False,
    definitions: dict[str, dict[str, Any]] | None = None,
) -> CompiledGraph:
    paths = discover_project_paths(project_root)
    normalized = normalize_graph_spec(graph, paths.root)
    _resolve_quickstart_params(normalized)
    definitions = _node_type_map(paths.root) if definitions is None else definitions
    nodes = normalized["nodes"]
    if not nodes:
        raise ConfigError("Graph must contain at least one node.")
    # Reject unknown nodes, malformed connections and unsupported node controls
    # before sink selection can discard an inactive branch. Selection still
    # determines the active sink.
    whole_index = _build_node_index(nodes, definitions, check_singletons=not audio_edges(normalized))
    normalized["edges"] = _normalize_edges(normalized["edges"], node_index=whole_index, definitions=definitions)
    validate_graph_control_states(nodes, definitions)

    selected = normalize_graph_spec(select_graph_sink(normalized), paths.root)
    if audio_edges(selected):
        return _compile_audio_chain(selected, paths.root, whole_index, definitions)
    selected_nodes = selected.get("nodes") or []
    if not selected_nodes:
        raise ConfigError("Graph must contain at least one node.")
    selected_index = _build_node_index(selected_nodes, definitions)
    canonical_edges = _normalize_edges(
        selected.get("edges") or [],
        node_index=selected_index,
        definitions=definitions,
    )

    projection_seed = {**selected, "edges": canonical_edges}
    projected = normalize_graph_spec(
        project_graph_control_states(projection_seed, definitions),
        paths.root,
    )
    nodes = projected.get("nodes") or []
    edges = projected.get("edges") or []
    if not nodes:
        raise ConfigError("Graph must contain at least one node.")

    node_index = _build_node_index(nodes, definitions)
    normalized_edges = _normalize_edges(edges, node_index=node_index, definitions=definitions)
    _validate_required_nodes(node_index, definitions)
    _validate_edge_contracts(node_index, normalized_edges, definitions)
    _validate_graph_path(node_index, normalized_edges, definitions)

    sink_node = _only_sink_node(node_index)
    compiled: CompiledGraph
    if sink_node["type"] in TRAINER_NODE_TYPES:
        compiled = _compile_trainer_graph(
            project_root=paths.root,
            normalized=projected,
            node_index=node_index,
            normalized_edges=normalized_edges,
            definitions=definitions,
            sink_node=sink_node,
        )
    elif sink_node["type"] in AUDIO_UTILITY_TYPES:
        compiled = _compile_utility(projected, sink_node, definitions, paths.root)
    elif sink_node["type"] in EVAL_SINK_NODE_TYPES:
        compiled = _compile_eval_graph(
            project_root=paths.root,
            normalized=projected,
            node_index=node_index,
            normalized_edges=normalized_edges,
            definitions=definitions,
            sink_node=sink_node,
            deferred_audio_input=deferred_audio_input,
        )
    else:
        raise ConfigError(f"Unsupported graph sink type: {sink_node['type']}")

    # The compiled YAML follows the projected executable topology, while the
    # graph snapshot remains the canonical editor graph (including bypassed or
    # muted nodes and their original links) after ordinary sink selection.
    compiled.graph = {**selected, "edges": canonical_edges}
    return compiled


def _compile_utility(graph, node, definitions, root, input_link=None, *, input_links=None, output_ports=None):
    links = list(input_links) if input_links is not None else ([input_link] if input_link is not None else [])
    first_link = links[0] if links else None
    utility = plan_audio_utility(node, definitions[node["type"]], root, first_link, input_links=links)
    # Managed utility stages have no trainer child. The parent still uses
    # RunConfig for its run envelope, directory and saved graph snapshot.
    config = RunConfig(project_name=graph["name"], output_dir=root / "output" / "runs", run_mode="generate")
    return CompiledGraph(graph, config, config.to_dict(), dump_run_config(config),
                         execution=[AudioStagePlan(
                             node["id"], [], first_link, utility,
                             input_links=links, output_ports=list(output_ports or ()),
                         )])


def _compile_audio_chain(
    graph: dict[str, Any], root: Path, nodes: dict[str, dict[str, Any]],
    definitions: dict[str, dict[str, Any]] | None = None,
) -> CompiledGraph:
    links = audio_edges(graph)
    definitions = _node_type_map(root) if definitions is None else definitions
    sources = {edge["source"] for edge in links}
    targets = {edge["target"] for edge in links}
    dag_nodes = sources | targets
    endpoints = targets - sources
    conditional_endpoints = conditional_branch_endpoints(nodes, links)
    valid_endpoints = len(endpoints) == 1 or (conditional_endpoints is not None and endpoints == conditional_endpoints)
    if not valid_endpoints or len(dag_nodes) > MAX_WORKFLOW_RUNS:
        raise ConfigError("Audio workflow requires a single terminal sink and an acyclic graph within the workflow run budget.")

    # Validate per-port fan-in multiplicity against the target node catalog.
    incoming_by_port: dict[tuple[str, str], list[dict[str, Any]]] = {}
    incoming_by_node: dict[str, list[dict[str, Any]]] = {nid: [] for nid in dag_nodes}
    outgoing_by_node: dict[str, list[dict[str, Any]]] = {nid: [] for nid in dag_nodes}
    in_degree: dict[str, int] = {nid: 0 for nid in dag_nodes}
    for edge in links:
        target_id, target_port = edge["target"], edge["target_port"]
        target_def = definitions[nodes[target_id]["type"]]
        target_meta = next((p for p in target_def.get("inputs", []) if p["key"] == target_port), None)
        bucket = incoming_by_port.setdefault((target_id, target_port), [])
        if bucket and not bool(target_meta and target_meta.get("multi", False)):
            other = bucket[0]
            raise ConfigError(
                f"Input port already connected: {target_def['title']} ({target_id}):{target_port} "
                f"(from {other['source']} and {edge['source']})"
            )
        bucket.append(edge)
        incoming_by_node[target_id].append(edge)
        outgoing_by_node[edge["source"]].append(edge)
        in_degree[target_id] += 1

    # Enforce Batch/Map scheduling invariants before topological sort:
    # 1. Reject nested Batch/Map nodes and ambiguous joins between two independent Batch/Map streams.
    # 2. Add virtual precedence edges so every external upstream ancestor of a Batch/Map subgraph
    #    executes BEFORE the Batch/Map node expands, regardless of node declaration order.
    batch_ids = [nid for nid in dag_nodes if nodes[nid]["type"] == "graph_batch_map"]
    virtual_outgoing: dict[str, list[str]] = {nid: [] for nid in dag_nodes}
    if batch_ids:
        downstream_owner: dict[str, str] = {}
        for bid in batch_ids:
            seeds = [
                edge["target"]
                for edge in outgoing_by_node[bid]
                if edge.get("source_port", "audio") == "audio"
            ]
            sub_nodes: set[str] = set(seeds)
            stack = list(seeds)
            while stack:
                cur = stack.pop()
                if nodes[cur]["type"] == "graph_batch_map":
                    raise ConfigError(
                        f"Nested Batch/Map node '{cur}' inside '{bid}' is not supported."
                    )
                for edge in outgoing_by_node[cur]:
                    nxt = edge["target"]
                    if nxt not in sub_nodes:
                        sub_nodes.add(nxt)
                        stack.append(nxt)
            for sn in sub_nodes:
                prev_owner = downstream_owner.get(sn)
                if prev_owner is not None and prev_owner != bid:
                    raise ConfigError(
                        f"Node '{sn}' joins two independent Batch/Map streams ('{prev_owner}' and '{bid}'), "
                        "which is not supported."
                    )
                downstream_owner[sn] = bid
            # Collect all external ancestors (outside sub_nodes and excluding bid itself)
            ext_ancestors: set[str] = set()
            anc_stack = [
                edge["source"]
                for sn in sub_nodes
                for edge in incoming_by_node[sn]
                if edge["source"] != bid and edge["source"] not in sub_nodes
            ]
            while anc_stack:
                anc = anc_stack.pop()
                if anc == bid or anc in sub_nodes or anc in ext_ancestors:
                    continue
                ext_ancestors.add(anc)
                for edge in incoming_by_node[anc]:
                    anc_stack.append(edge["source"])
            for anc in ext_ancestors:
                if bid not in virtual_outgoing[anc]:
                    virtual_outgoing[anc].append(bid)
                    in_degree[bid] += 1

    # Deterministic Kahn's topological sort using graph node declaration order as tie-breaker.
    node_order = {node["id"]: idx for idx, node in enumerate(graph.get("nodes") or [])}
    ready = sorted((nid for nid, deg in in_degree.items() if deg == 0), key=lambda nid: node_order.get(nid, 0))
    ordered: list[str] = []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for edge in outgoing_by_node[current]:
            nxt = edge["target"]
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda nid: node_order.get(nid, 0))
        for nxt in virtual_outgoing[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda nid: node_order.get(nid, 0))
    if len(ordered) != len(dag_nodes):
        raise ConfigError("Audio chaining contains a disconnected link or cycle.")

    unlinked = {**graph, "edges": [edge for edge in graph["edges"] if edge not in links]}
    execution: list[AudioStagePlan] = []
    diagnostics = []
    for node_id in ordered:
        node_links = incoming_by_node[node_id]
        out_ports = list(dict.fromkeys(edge["source_port"] for edge in outgoing_by_node[node_id]))
        node = nodes[node_id]
        if node["type"] in AUDIO_UTILITY_TYPES:
            if node["type"] not in MULTI_INPUT_AUDIO_UTILITY_TYPES and len(node_links) > 1:
                raise ConfigError(
                    f"{node_id}: {definitions[node['type']]['title']} accepts only a single connected audio input."
                )
            stage_input_links = [
                AnnotationLink(link["source"], node_id) if link["target_port"] == "annotation"
                else audio_link(
                    nodes[link["source"]],
                    node,
                    link["source_port"],
                    link["target_port"],
                    node_index=nodes,
                    edges=graph["edges"],
                )
                for link in node_links
            ]
            stage_graph = select_graph_sink(unlinked, node_id)
            _validate_graph_path({item["id"]: item for item in stage_graph["nodes"]}, stage_graph["edges"], definitions)
            stage = _compile_utility(
                stage_graph, node, definitions, root,
                input_links=stage_input_links, output_ports=out_ports,
            )
            execution.extend(stage.execution)
            continue
        stage_graph = select_graph_sink(unlinked, node_id, include_outputs=True)
        caption_input = node["type"].removeprefix("inference_") in CAPTION_MODELS
        deferred_input = any(link["target_port"] != "annotation" or caption_input for link in node_links)
        stage = _compile_graph(stage_graph, root, deferred_audio_input=deferred_input, definitions=definitions)
        config = stage.config
        if config.eval.output_policy != "run_relative":
            raise ConfigError(f"{node_id}: audio chaining requires run-relative output and an Output Target.")
        if node_id in sources and (
            stage.execution or config.eval.prompt_suite is not None
            or config.eval.candidate_count != 1 or config.eval.compare_base
        ):
            raise ConfigError(f"{node_id}: audio chaining requires a single upstream output. Disable comparisons and grids.")
        children = stage.execution[0].children if stage.execution else [ChildRunPlan("render", config)]
        stage_input_links = []
        for link in node_links:
            if link["target_port"] == "annotation":
                if config.dataset.manifest_csv is not None:
                    raise ConfigError(f"{node_id}: clear the explicit dataset manifest to use the connected caption input.")
                stage_input_links.append(AnnotationLink(link["source"], node_id))
            elif link["target_port"] == "midi":
                if config.audio_midi.midi_path:
                    raise ConfigError(f"{node_id}: clear the explicit MIDI path to use the connected input.")
                stage_input_links.append(MidiLink(link["source"], node_id))
            else:
                stage_input_links.append(
                    audio_link(
                        nodes[link["source"]],
                        nodes[node_id],
                        link["source_port"],
                        link["target_port"],
                        node_index=nodes,
                        edges=graph["edges"],
                    )
                )
        execution.append(AudioStagePlan(
            node_id, children,
            stage_input_links[0] if stage_input_links else None,
            input_links=stage_input_links,
            output_ports=out_ports,
        ))
        diagnostics.extend(stage.diagnostics)
    total = sum(stage.step_count for stage in execution)
    if total > MAX_WORKFLOW_RUNS:
        raise ConfigError(f"Audio workflow requires {total} child runs, exceeding the limit of {MAX_WORKFLOW_RUNS}.")
    all_links = [link.to_dict() for stage in execution for link in stage.input_links]
    diagnostics.append({
        "kind": "audio_chain_preview", "severity": "info",
        "message": f"Audio workflow will launch {total} child runs across {len(execution)} stages.",
        "links": all_links,
    })
    stage.graph = graph
    stage.execution = execution
    stage.diagnostics = diagnostics
    return stage
