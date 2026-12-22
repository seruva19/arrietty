import { useCallback, type Dispatch, type SetStateAction } from "react";
import type { Connection } from "@xyflow/react";
import {
  type ConnectionPickerOption,
  type ConnectionPickerState,
} from "./studio-connection-picker";
import { analyzeConnection } from "./studio-connection-logic";
import type { ConnectionReplacementAction } from "./studio-connection-replacement";
import { placeAddedNode } from "./studio-layout";
import { createNodeDraft } from "./studio-flow";
import { applyConnectionToGraph } from "./studio-flow-connections";
import type { CatalogNodeType, GraphSpec, PushStatus } from "./studio-types";

type PickerArgs = {
  picker: ConnectionPickerState | null;
  results: ConnectionPickerOption[];
  index: number;
  graph: GraphSpec;
  nodeTypeMap: Map<string, CatalogNodeType>;
  onConnect: (connection: Connection) => void;
  requestConnectionReplacement: (
    action: ConnectionReplacementAction,
    options?: { returnFocus?: HTMLElement },
  ) => boolean;
  updateGraph: (updater: (graph: GraphSpec) => GraphSpec) => void;
  setSelectedNodeId: (nodeId: string | null) => void;
  setPicker: Dispatch<SetStateAction<ConnectionPickerState | null>>;
  setQuery: Dispatch<SetStateAction<string>>;
  setIndex: Dispatch<SetStateAction<number>>;
  pushStatus: PushStatus;
};

export function useConnectionPickerActions(args: PickerArgs) {
  const pick = useCallback((option: ConnectionPickerOption, picker: ConnectionPickerState) => {
    if (option.kind === "existing") {
      const analysis = analyzeConnection({
        connection: option.connection,
        graph: args.graph,
        graphNodeMap: new Map(args.graph.nodes.map((node) => [node.id, node])),
        nodeTypeMap: args.nodeTypeMap,
      });
      if (analysis.targetOccupied && !analysis.exactEdgeExists) {
        if (args.requestConnectionReplacement(
          { kind: "connect", connection: option.connection },
          { returnFocus: picker.returnFocus },
        )) {
          args.setPicker(null);
          args.setQuery("");
        }
        return;
      }
      args.onConnect(option.connection);
      args.setPicker(null);
      args.setQuery("");
      if (analysis.ok) {
        args.pushStatus(`Connected to ${option.label}`, "success", { source: "graph" });
      }
      return;
    }

    const draftAtPicker = (graph: GraphSpec) => placeAddedNode(
      createNodeDraft(graph, option.nodeType, { x: picker.canvasX, y: picker.canvasY }),
      graph.nodes, args.nodeTypeMap,
    );
    const previewNode = draftAtPicker(args.graph);
    const previewGraph = { ...args.graph, nodes: [...args.graph.nodes, previewNode] };
    const previewConnection = option.connectionSide === "target"
      ? {
          source: picker.connection.nodeId,
          sourceHandle: picker.connection.handleId,
          target: previewNode.id,
          targetHandle: option.portKey,
        }
      : {
          source: previewNode.id,
          sourceHandle: option.portKey,
          target: picker.connection.nodeId,
          targetHandle: picker.connection.handleId,
        };
    const previewAnalysis = analyzeConnection({
      connection: previewConnection,
      graph: previewGraph,
      graphNodeMap: new Map(previewGraph.nodes.map((node) => [node.id, node])),
      nodeTypeMap: args.nodeTypeMap,
    });
    if (!previewAnalysis.semanticCompatible) {
      args.pushStatus(previewAnalysis.reason || "Invalid connection.", "warning", { source: "graph" });
      return;
    }
    if (previewAnalysis.exactEdgeExists) {
      args.pushStatus("Already connected.", "info", { source: "graph" });
      return;
    }
    if (previewAnalysis.targetOccupied) {
      if (args.requestConnectionReplacement(
        { kind: "add-node", node: previewNode, connection: previewConnection },
        { returnFocus: picker.returnFocus },
      )) {
        args.setPicker(null);
        args.setQuery("");
      }
      return;
    }

    let createdId: string | null = null;
    args.updateGraph((current) => {
      const node = draftAtPicker(current);
      createdId = node.id;
      const withNode = { ...current, nodes: [...current.nodes, node] };
      const connection = option.connectionSide === "target"
        ? {
            source: picker.connection.nodeId,
            sourceHandle: picker.connection.handleId,
            target: node.id,
            targetHandle: option.portKey,
          }
        : {
            source: node.id,
            sourceHandle: option.portKey,
            target: picker.connection.nodeId,
            targetHandle: picker.connection.handleId,
          };
      return applyConnectionToGraph(withNode, args.nodeTypeMap, connection);
    });
    if (createdId) args.setSelectedNodeId(createdId);
    args.setPicker(null);
    args.setQuery("");
    args.pushStatus(`Added ${option.nodeType.title} and connected it`, "success", { source: "graph" });
  }, [args.graph, args.nodeTypeMap, args.onConnect, args.pushStatus, args.requestConnectionReplacement, args.setPicker, args.setQuery, args.setSelectedNodeId, args.updateGraph]);

  const onKeyDown = useCallback((event: React.KeyboardEvent<HTMLInputElement>) => {
    if (!args.results.length) {
      if (event.key === "Escape") args.setPicker(null);
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      args.setIndex((current) => (current + 1) % args.results.length);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      args.setIndex((current) => (current - 1 + args.results.length) % args.results.length);
    } else if (event.key === "Enter") {
      event.preventDefault();
      const result = args.results[args.index] || args.results[0];
      if (result && args.picker) pick(result, args.picker);
    } else if (event.key === "Escape") {
      args.setPicker(null);
    }
  }, [args.index, args.picker, args.results, args.setIndex, args.setPicker, pick]);
  return { onConnectionPickerPick: pick, onConnectionPickerKeyDown: onKeyDown };
}
