import type { Connection, HandleType } from "@xyflow/react";
import type { CatalogNodeType, GraphSpec } from "./studio-types";
import type { ActiveConnection } from "./studio-ui";

export function isCompatiblePort(
  activeConnection: ActiveConnection,
  handleType: HandleType,
): activeConnection is Exclude<ActiveConnection, null> {
  return Boolean(activeConnection && activeConnection.handleType === handleType);
}

export function applyConnectionToGraph(
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  connection: Connection,
): GraphSpec {
  const sourceHandle = connection.sourceHandle ?? null;
  const targetHandle = connection.targetHandle ?? null;
  if (!connection.source || !connection.target || !sourceHandle || !targetHandle) return graph;
  const targetNode = graph.nodes.find((node) => node.id === connection.target) || null;
  const targetType = targetNode ? nodeTypeMap.get(targetNode.type) || null : null;
  const targetPort = targetType?.inputs?.find((port) => port.key === targetHandle) || null;
  return {
    ...graph,
    edges: [
      ...graph.edges.filter((edge) =>
        targetPort?.multi ? true : !(edge.target === connection.target && edge.target_port === targetHandle),
      ),
      { source: connection.source, source_port: sourceHandle, target: connection.target, target_port: targetHandle },
    ],
  };
}
