import type { CompiledGraph, GraphLaunchResponse, GraphSpec, GraphTemplate, SavedWorkflow } from "./studio-types";
import { requireCurrentGraph } from "./studio-graph-format";
import { fetchJson } from "./studio-utils";

export async function saveWorkflowRequest(graph: GraphSpec, refreshCatalog: () => Promise<unknown>, workflowId?: string) {
  const currentGraph = requireCurrentGraph(graph);
  const name = currentGraph.name.trim() || "workflow";
  const saved = await fetchJson<SavedWorkflow>("/api/graphs/workflows", {
    method: "POST",
    body: JSON.stringify({ name, graph: currentGraph, workflow_id: workflowId }),
  });
  await refreshCatalog();
  return saved;
}

export function loadWorkflowRequest(slug: string, signal?: AbortSignal) {
  const path = `/api/graphs/workflows/${encodeURIComponent(slug)}`;
  return signal ? fetchJson<SavedWorkflow>(path, { signal }) : fetchJson<SavedWorkflow>(path);
}

export async function loadTemplateRequest(id: string, signal?: AbortSignal): Promise<GraphTemplate> {
  const path = `/api/graphs/templates/${encodeURIComponent(id)}`;
  const template = signal
    ? await fetchJson<GraphTemplate>(path, { signal })
    : await fetchJson<GraphTemplate>(path);
  if (!template || template.id !== id) {
    throw new Error("Template response did not match the requested ID.");
  }
  return template;
}

export async function validateGraphRequest(graph: GraphSpec, sinkNodeId?: string, signal?: AbortSignal, checkTrainingInputs?: boolean) {
  const currentGraph = requireCurrentGraph(graph);
  return fetchJson<CompiledGraph>("/api/graphs/compile", {
    method: "POST",
    body: JSON.stringify({ graph: currentGraph, sink_node_id: sinkNodeId, check_training_inputs: checkTrainingInputs }),
    ...(signal ? { signal } : {}),
  });
}

export async function launchGraphRequest(graph: GraphSpec, sinkNodeId?: string, workflowId?: string) {
  const currentGraph = requireCurrentGraph(graph);
  return fetchJson<GraphLaunchResponse>("/api/graphs/launch", {
    method: "POST",
    body: JSON.stringify({ graph: currentGraph, sink_node_id: sinkNodeId, workflow_id: workflowId }),
  });
}

export function stopRunRequest(runId: string) {
  return fetchJson(`/api/runs/${runId}/stop`, { method: "POST" });
}
