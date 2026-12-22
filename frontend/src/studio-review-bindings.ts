import type { FieldSpec, GraphNode, GraphSpec, RunRecord } from "./studio-types";

export const REVIEW_NODE_TYPES = new Set([
  "checkpoint_index",
  "epoch_sample_stack",
  "training_monitor",
  "metrics_timeline",
  "adapter_package",
  "folkrnn_abc_review",
]);

export function isReviewNodeType(nodeType: string) {
  return REVIEW_NODE_TYPES.has(nodeType) || nodeType.startsWith("inference_");
}

export function workflowBinding(graph: GraphSpec, node: GraphNode | null) {
  return String(node?.params.workflow_name || graph.name || "Workflow").trim();
}

export function runScope(node: GraphNode | null): "all" | "latest" {
  return node?.params.run_scope === "latest" ? "latest" : "all";
}

export function connectedSourceNode(
  graph: GraphSpec,
  targetId: string,
  targetPort: string,
) {
  const edge = graph.edges.find((candidate) => (
    candidate.target === targetId && candidate.target_port === targetPort
  ));
  return edge ? graph.nodes.find((node) => node.id === edge.source) || null : null;
}

export function upstreamSourceNodes(
  graph: GraphSpec,
  targetId: string,
  targetPort: string,
  nodeType: string,
) {
  const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
  const reverse = new Map<string, string[]>();
  graph.edges.forEach((edge) => reverse.set(edge.target, [...(reverse.get(edge.target) || []), edge.source]));
  const pending = graph.edges
    .filter((edge) => edge.target === targetId && edge.target_port === targetPort)
    .map((edge) => edge.source);
  const visited = new Set<string>();
  const matches = new Map<string, GraphNode>();
  while (pending.length) {
    const nodeId = pending.pop()!;
    if (visited.has(nodeId)) continue;
    visited.add(nodeId);
    const node = nodes.get(nodeId);
    if (!node) continue;
    if (node.type === nodeType) {
      matches.set(node.id, node);
      continue;
    }
    pending.push(...(reverse.get(nodeId) || []));
  }
  return [...matches.values()];
}

export function workflowOptions(runs: RunRecord[], current: string) {
  const names = new Set([current]);
  runs.forEach((run) => names.add(String(run.workflow_name || run.project_name).trim()));
  return [...names].filter(Boolean).sort((left, right) => left.localeCompare(right));
}

export function transientField(key: string): FieldSpec {
  return { key, label: key, kind: "string", default: "" };
}
