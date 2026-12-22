import type { Connection } from "@xyflow/react";
import { analyzeConnection } from "./studio-connection-logic";
import { applyConnectionToGraph } from "./studio-flow-connections";
import { nodeInstanceTitle } from "./studio-node-title";
import type { CatalogNodeType, GraphEdge, GraphNode, GraphSpec } from "./studio-types";

export type CompleteConnection = {
  source: string;
  sourceHandle: string;
  target: string;
  targetHandle: string;
};

export type ConnectionReplacementAction =
  | { kind: "connect"; connection: Connection }
  | { kind: "add-node"; node: GraphNode; connection: Connection };

export type ConnectionReplacementEndpoint = {
  nodeId: string;
  nodeTitle: string;
  portKey: string;
  portLabel: string;
  portKind: string;
};

export type ConnectionReplacementConfirmationData = {
  action: ConnectionReplacementAction;
  connection: CompleteConnection;
  existingEdge: GraphEdge;
  existingSource: ConnectionReplacementEndpoint;
  replacementSource: ConnectionReplacementEndpoint;
  target: ConnectionReplacementEndpoint;
};

export type ConnectionReplacementBuild =
  | { ok: true; confirmation: ConnectionReplacementConfirmationData }
  | { ok: false; reason: string };

type PreparedReplacement =
  | { ok: true; actionGraph: GraphSpec; confirmation: ConnectionReplacementConfirmationData }
  | { ok: false; reason: string };

function completeConnection(connection: Connection): CompleteConnection | null {
  const sourceHandle = connection.sourceHandle ?? null;
  const targetHandle = connection.targetHandle ?? null;
  if (!connection.source || !connection.target || !sourceHandle || !targetHandle) return null;
  return {
    source: connection.source,
    sourceHandle,
    target: connection.target,
    targetHandle,
  };
}

function graphWithReplacementNode(graph: GraphSpec, action: ConnectionReplacementAction): GraphSpec | null {
  if (action.kind === "connect") return graph;
  if (graph.nodes.some((node) => node.id === action.node.id)) return null;
  return { ...graph, nodes: [...graph.nodes, action.node] };
}

function endpointFor(
  graphNodeMap: Map<string, GraphNode>,
  nodeTypeMap: Map<string, CatalogNodeType>,
  nodeId: string,
  portKey: string,
  direction: "source" | "target",
): ConnectionReplacementEndpoint {
  const node = graphNodeMap.get(nodeId) || null;
  const nodeType = node ? nodeTypeMap.get(node.type) || null : null;
  const ports = direction === "source" ? nodeType?.outputs : nodeType?.inputs;
  const port = ports?.find((candidate) => candidate.key === portKey) || null;
  return {
    nodeId,
    nodeTitle: node ? nodeInstanceTitle(node, nodeType) : nodeId,
    portKey,
    portLabel: port?.label || portKey,
    portKind: port?.kind || "unknown",
  };
}

function prepareConnectionReplacement(
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  action: ConnectionReplacementAction,
): PreparedReplacement {
  const connection = completeConnection(action.connection);
  if (!connection) {
    return { ok: false, reason: "Both sides of the replacement link must resolve to concrete ports." };
  }
  const actionGraph = graphWithReplacementNode(graph, action);
  if (!actionGraph) {
    return { ok: false, reason: "The new node is already present in the workflow." };
  }
  const graphNodeMap = new Map(actionGraph.nodes.map((node) => [node.id, node]));
  const analysis = analyzeConnection({ connection, graph: actionGraph, graphNodeMap, nodeTypeMap });
  if (analysis.exactEdgeExists) {
    return { ok: false, reason: "This connection already exists." };
  }
  if (!analysis.semanticCompatible) {
    return { ok: false, reason: analysis.reason || "Invalid connection." };
  }
  if (!analysis.targetOccupied) {
    return { ok: false, reason: "The target input does not have a link to replace." };
  }
  const existingEdge = actionGraph.edges.find(
    (edge) => edge.target === connection.target && edge.target_port === connection.targetHandle,
  );
  if (!existingEdge) {
    return { ok: false, reason: "The existing link could not be identified." };
  }
  return {
    ok: true,
    actionGraph,
    confirmation: {
      action,
      connection,
      existingEdge,
      existingSource: endpointFor(graphNodeMap, nodeTypeMap, existingEdge.source, existingEdge.source_port, "source"),
      replacementSource: endpointFor(graphNodeMap, nodeTypeMap, connection.source, connection.sourceHandle, "source"),
      target: endpointFor(graphNodeMap, nodeTypeMap, connection.target, connection.targetHandle, "target"),
    },
  };
}

export function buildConnectionReplacement(
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  action: ConnectionReplacementAction,
): ConnectionReplacementBuild {
  const prepared = prepareConnectionReplacement(graph, nodeTypeMap, action);
  return prepared.ok ? { ok: true, confirmation: prepared.confirmation } : prepared;
}

export function applyConnectionReplacement(
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  action: ConnectionReplacementAction,
): GraphSpec {
  const prepared = prepareConnectionReplacement(graph, nodeTypeMap, action);
  if (!prepared.ok) return graph;
  return applyConnectionToGraph(prepared.actionGraph, nodeTypeMap, prepared.confirmation.connection);
}

export function formatConnectionEndpoint(endpoint: ConnectionReplacementEndpoint): string {
  return `${endpoint.nodeTitle} · ${endpoint.portLabel} (${endpoint.nodeId})`;
}
