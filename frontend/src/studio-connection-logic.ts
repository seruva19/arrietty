import type { Connection, Edge } from "@xyflow/react";
import { describeContract } from "./studio-contracts";
import type { CatalogNodeType, GraphNode, GraphSpec } from "./studio-types";

type AnalyzeConnectionArgs = {
  connection: Connection | Edge;
  graph: GraphSpec;
  graphNodeMap: Map<string, GraphNode>;
  nodeTypeMap: Map<string, CatalogNodeType>;
};

export type ConnectionAnalysis = {
  ok: boolean;
  semanticCompatible: boolean;
  exactEdgeExists: boolean;
  targetOccupied: boolean;
  reason?: string;
};

export function hasGraphEdge(
  graph: GraphSpec,
  source: string,
  sourceHandle: string,
  target: string,
  targetHandle: string,
): boolean {
  return graph.edges.some(
    (edge) =>
      edge.source === source &&
      edge.source_port === sourceHandle &&
      edge.target === target &&
      edge.target_port === targetHandle,
  );
}

function wouldCreateCycle(graph: GraphSpec, source: string, target: string): boolean {
  const adjacency = new Map<string, string[]>();
  for (const edge of graph.edges) {
    adjacency.set(edge.source, [...(adjacency.get(edge.source) || []), edge.target]);
  }
  const pending = [target];
  const seen = new Set<string>();
  while (pending.length) {
    const current = pending.pop()!;
    if (current === source) return true;
    if (seen.has(current)) continue;
    seen.add(current);
    pending.push(...(adjacency.get(current) || []));
  }
  return false;
}

export function analyzeConnection({
  connection,
  graph,
  graphNodeMap,
  nodeTypeMap,
}: AnalyzeConnectionArgs): ConnectionAnalysis {
  const sourceHandle = connection.sourceHandle ?? null;
  const targetHandle = connection.targetHandle ?? null;
  if (!connection.source || !connection.target || !sourceHandle || !targetHandle) {
    return {
      ok: false,
      semanticCompatible: false,
      exactEdgeExists: false,
      targetOccupied: false,
      reason: "Both sides of the edge must resolve to concrete ports.",
    };
  }
  if (connection.source === connection.target) {
    return {
      ok: false,
      semanticCompatible: false,
      exactEdgeExists: false,
      targetOccupied: false,
      reason: "A node cannot connect to itself.",
    };
  }
  if (wouldCreateCycle(graph, connection.source, connection.target)) {
    return {
      ok: false,
      semanticCompatible: false,
      exactEdgeExists: false,
      targetOccupied: false,
      reason: "This connection would create a cycle in the workflow.",
    };
  }

  const sourceNode = graphNodeMap.get(connection.source);
  const targetNode = graphNodeMap.get(connection.target);
  const sourceType = sourceNode ? nodeTypeMap.get(sourceNode.type) : null;
  const targetType = targetNode ? nodeTypeMap.get(targetNode.type) : null;
  if (!sourceNode || !targetNode || !sourceType || !targetType) {
    return {
      ok: false,
      semanticCompatible: false,
      exactEdgeExists: false,
      targetOccupied: false,
      reason: "Connection references an unknown node type.",
    };
  }

  const sourcePort = (sourceType.outputs || []).find((port) => port.key === sourceHandle);
  const targetPort = (targetType.inputs || []).find((port) => port.key === targetHandle);
  if (!sourcePort || !targetPort) {
    return {
      ok: false,
      semanticCompatible: false,
      exactEdgeExists: false,
      targetOccupied: false,
      reason: "Connection references an unknown port.",
    };
  }
  if (sourcePort.kind !== targetPort.kind) {
    return {
      ok: false,
      semanticCompatible: false,
      exactEdgeExists: false,
      targetOccupied: false,
      reason: `${sourceType.title}:${sourcePort.label} produces ${sourcePort.kind}, but ${targetType.title}:${targetPort.label} expects ${targetPort.kind}.`,
    };
  }
  if (targetPort.allowed_source_types?.length && !targetPort.allowed_source_types.includes(sourceNode.type)) {
    return {
      ok: false,
      semanticCompatible: false,
      exactEdgeExists: false,
      targetOccupied: false,
      reason: `${targetType.title}:${targetPort.label} does not accept ${sourceType.title}.`,
    };
  }
  if (targetPort.allowed_source_roles?.length) {
    const sourceRole = sourceType.role ?? "";
    if (!sourceRole || !targetPort.allowed_source_roles.includes(sourceRole)) {
      return {
        ok: false,
        semanticCompatible: false,
        exactEdgeExists: false,
        targetOccupied: false,
        reason: `${targetType.title}:${targetPort.label} accepts ${describeContract(targetPort.allowed_source_roles)}, not ${sourceType.title}.`,
      };
    }
  }
  if (targetPort.allowed_source_backends?.length) {
    const sourceBackend = sourceType.backend ?? null;
    if (!sourceBackend || !targetPort.allowed_source_backends.includes(sourceBackend)) {
      return {
        ok: false,
        semanticCompatible: false,
        exactEdgeExists: false,
        targetOccupied: false,
        reason: `${targetType.title}:${targetPort.label} expects ${describeContract(targetPort.allowed_source_backends)} backend sources, not ${sourceType.title}.`,
      };
    }
  }

  const exactEdgeExists = hasGraphEdge(graph, connection.source, sourceHandle, connection.target, targetHandle);
  const incomingCount = graph.edges.filter(
    (edge) => edge.target === connection.target && edge.target_port === targetHandle,
  ).length;
  const targetOccupied = !targetPort.multi && incomingCount > 0;
  if (exactEdgeExists) {
    return {
      ok: false,
      semanticCompatible: true,
      exactEdgeExists,
      targetOccupied,
      reason: "This connection already exists.",
    };
  }
  if (targetOccupied) {
    return {
      ok: false,
      semanticCompatible: true,
      exactEdgeExists,
      targetOccupied,
      reason: `${targetType.title}:${targetPort.label} already has an incoming connection.`,
    };
  }
  return {
    ok: true,
    semanticCompatible: true,
    exactEdgeExists,
    targetOccupied,
  };
}
