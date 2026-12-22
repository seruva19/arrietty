import type { Connection } from "@xyflow/react";
import { analyzeConnection } from "./studio-connection-logic";
import { createNodeDraft, summarizeNode } from "./studio-flow";
import type { CatalogNodeType, GraphNode, GraphSpec } from "./studio-types";
import type { ActiveConnection } from "./studio-ui";

export type ConnectionPickerState = {
  x: number;
  y: number;
  canvasX: number;
  canvasY: number;
  returnFocus?: HTMLElement;
  connection: Exclude<ActiveConnection, null>;
};

export type ConnectionPickerOption =
  | {
      id: string;
      kind: "existing";
      label: string;
      note: string;
      category: string;
      connection: Connection;
    }
  | {
      id: string;
      kind: "new";
      label: string;
      note: string;
      category: string;
      nodeType: CatalogNodeType;
      portKey: string;
      connectionSide: "source" | "target";
    };

type BuildConnectionPickerArgs = {
  graph: GraphSpec;
  nodeTypeMap: Map<string, CatalogNodeType>;
  visibleNodeTypes: CatalogNodeType[];
  picker: ConnectionPickerState | null;
};

export function buildConnectionPickerOptions({
  graph,
  nodeTypeMap,
  visibleNodeTypes,
  picker,
}: BuildConnectionPickerArgs): ConnectionPickerOption[] {
  if (!picker) {
    return [];
  }
  const graphNodeMap = new Map(graph.nodes.map((node) => [node.id, node]));
  const baseConnection = picker.connection;
  const options: ConnectionPickerOption[] = [];

  for (const node of graph.nodes) {
    if (node.id === baseConnection.nodeId) {
      continue;
    }
    const nodeType = nodeTypeMap.get(node.type);
    if (!nodeType) {
      continue;
    }
    if (baseConnection.handleType === "source") {
      for (const port of nodeType.inputs || []) {
        const connection: Connection = {
          source: baseConnection.nodeId,
          sourceHandle: baseConnection.handleId,
          target: node.id,
          targetHandle: port.key,
        };
        const analysis = analyzeConnection({ connection, graph, graphNodeMap, nodeTypeMap });
        if (analysis.semanticCompatible) {
          const summary = summarizeNode(node.id, graphNodeMap, nodeTypeMap);
          const note = analysis.exactEdgeExists
            ? `Already connected · ${port.label}`
            : analysis.targetOccupied
              ? `Replace existing · ${port.label}`
              : summary
                ? `${port.label} · ${summary}`
                : `Use existing · ${port.label}`;
          options.push({
            id: `existing:${node.id}:${port.key}`,
            kind: "existing",
            label: nodeType.title,
            note,
            category: nodeType.category,
            connection,
          });
        }
      }
    } else {
      for (const port of nodeType.outputs || []) {
        const connection: Connection = {
          source: node.id,
          sourceHandle: port.key,
          target: baseConnection.nodeId,
          targetHandle: baseConnection.handleId,
        };
        const analysis = analyzeConnection({ connection, graph, graphNodeMap, nodeTypeMap });
        if (analysis.semanticCompatible) {
          const summary = summarizeNode(node.id, graphNodeMap, nodeTypeMap);
          const note = analysis.exactEdgeExists
            ? `Already connected · ${port.label}`
            : analysis.targetOccupied
              ? `Replace existing · ${port.label}`
              : summary
                ? `${port.label} · ${summary}`
                : `Use existing · ${port.label}`;
          options.push({
            id: `existing:${node.id}:${port.key}`,
            kind: "existing",
            label: nodeType.title,
            note,
            category: nodeType.category,
            connection,
          });
        }
      }
    }
  }

  for (const nodeType of visibleNodeTypes) {
    const draft = createNodeDraft(graph, nodeType);
    const tempGraph: GraphSpec = {
      ...graph,
      nodes: [...graph.nodes, draft],
    };
    const tempNodeMap = new Map(graphNodeMap);
    tempNodeMap.set(draft.id, draft as GraphNode);
    if (baseConnection.handleType === "source") {
      for (const port of nodeType.inputs || []) {
        if (analyzeConnection({
          connection: {
            source: baseConnection.nodeId,
            sourceHandle: baseConnection.handleId,
            target: draft.id,
            targetHandle: port.key,
          },
          graph: tempGraph,
          graphNodeMap: tempNodeMap,
          nodeTypeMap,
        }).semanticCompatible) {
          options.push({
            id: `new:${nodeType.type}:${port.key}:target`,
            kind: "new",
            label: nodeType.title,
            note: `Add node · ${port.label}`,
            category: nodeType.category,
            nodeType,
            portKey: port.key,
            connectionSide: "target",
          });
        }
      }
    } else {
      for (const port of nodeType.outputs || []) {
        if (analyzeConnection({
          connection: {
            source: draft.id,
            sourceHandle: port.key,
            target: baseConnection.nodeId,
            targetHandle: baseConnection.handleId,
          },
          graph: tempGraph,
          graphNodeMap: tempNodeMap,
          nodeTypeMap,
        }).semanticCompatible) {
          options.push({
            id: `new:${nodeType.type}:${port.key}:source`,
            kind: "new",
            label: nodeType.title,
            note: `Add node · ${port.label}`,
            category: nodeType.category,
            nodeType,
            portKey: port.key,
            connectionSide: "source",
          });
        }
      }
    }
  }

  return options.sort((left, right) => {
    if (left.kind !== right.kind) return left.kind === "existing" ? -1 : 1;
    return left.label.localeCompare(right.label) || left.note.localeCompare(right.note);
  });
}

export function filterConnectionPickerOptions(options: ConnectionPickerOption[], query: string) {
  const normalizedQuery = query.trim().toLowerCase();
  return normalizedQuery
    ? options.filter((option) =>
        [option.label, option.note, option.kind === "new" ? option.nodeType.type : "", option.category]
          .join(" ")
          .toLowerCase()
          .includes(normalizedQuery),
      )
    : options;
}
