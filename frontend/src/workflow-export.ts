import type { GraphCatalog, GraphSpec } from "./studio-types";
import { requireCurrentGraph } from "./studio-graph-format";

export function readWorkflowBundle(text: string, catalog: GraphCatalog): GraphSpec {
  const bundle = JSON.parse(text);
  if (!bundle || bundle.format !== "arrietty-workflow-bundle" || bundle.version !== 1) {
    throw new Error("Unsupported workflow bundle. Choose a version 1 Arrietty workflow export.");
  }
  const graph = requireCurrentGraph(bundle.graph);
  const knownTypes = new Set(catalog.node_types.map((node) => node.type));
  const unknown = [...new Set(graph.nodes.map((node) => node.type).filter((type) => !knownTypes.has(type)))];
  if (unknown.length) throw new Error(`Unavailable node types: ${unknown.join(", ")}`);
  if (new Set(graph.nodes.map((node) => node.id)).size !== graph.nodes.length) {
    throw new Error("The workflow contains duplicate node IDs.");
  }
  return graph;
}

export function exportWorkflowBundle(graph: GraphSpec, catalog: GraphCatalog) {
  const usedTypes = new Set(graph.nodes.map((node) => node.type));
  const contracts = catalog.node_types.filter((nodeType) => usedTypes.has(nodeType.type));
  const backends = [...new Set(contracts.map((nodeType) => nodeType.backend).filter(Boolean))];
  const payload = {
    format: "arrietty-workflow-bundle",
    version: 1,
    exported_at: new Date().toISOString(),
    graph,
    dependencies: { backends, node_contracts: contracts },
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `${graph.name.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "workflow"}.workflow.json`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 0);
}

export function exportSessionRecovery(entries: unknown[]) {
  const blob = new Blob([JSON.stringify({ version: 1, entries }, null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "arrietty-session-recovery.json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 0);
}
