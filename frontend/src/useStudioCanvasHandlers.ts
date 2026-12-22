import { useCallback, useRef, type DragEvent, type KeyboardEvent, type MouseEvent as ReactMouseEvent } from "react";
import { applyNodeChanges, type Connection, type FinalConnectionState, type HandleType, type NodeChange } from "@xyflow/react";
import { analyzeConnection } from "./studio-connection-logic";
import type { CatalogNodeType, GraphNode, GraphSpec } from "./studio-types";
import { placeAddedNode, resolveNodeOverlaps } from "./studio-layout";
import { createNodeDraft } from "./studio-flow";
import { applyConnectionToGraph } from "./studio-flow-connections";
import { edgeId } from "./studio-utils";
import type { UseStudioCanvasHandlersArgs } from "./studio-canvas-handler-types";

export function useStudioCanvasHandlers({
  graph,
  nodeTypeMap,
  reactFlow,
  awaitingSize: sharedAwaitingSize,
  draggedTypeRef,
  searchRef,
  contextMenu,
  contextResults,
  contextIndex,
  activeConnection,
  updateGraph,
  updateGraphTransient,
  requestConnectionReplacement,
  setActiveSelectedNodeId,
  setActiveConnection,
  setConnectionPicker,
  setConnectionPickerIndex,
  setConnectionPickerQuery,
  setSidebarOpen,
  setStatusMessage,
  setContextMenu,
  setContextQuery,
  setContextIndex,
}: UseStudioCanvasHandlersArgs) {
  const localAwaitingSize = useRef(new Set<string>());
  const awaitingSize = sharedAwaitingSize ?? localAwaitingSize;
  const addNode = useCallback(
    (nodeType: CatalogNodeType, position?: { x: number; y: number }, initialParams?: Record<string, unknown>) => {
      let targetPosition = position;
      if (!targetPosition && reactFlow) {
        const canvasEl = typeof document !== "undefined" ? document.querySelector(".studio-graph-view .react-flow") : null;
        const rect = canvasEl?.getBoundingClientRect();
        const clientPoint = rect && rect.width > 0 && rect.height > 0
          ? { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 }
          : { x: typeof window !== "undefined" ? window.innerWidth / 2 : 640, y: typeof window !== "undefined" ? window.innerHeight / 2 : 360 };
        const center = reactFlow.screenToFlowPosition(clientPoint);
        targetPosition = {
          x: Math.round(center.x - 120),
          y: Math.round(center.y - 60),
        };
      }
      const drafted = createNodeDraft(graph, nodeType, targetPosition);
      const nextNode = initialParams
        ? { ...drafted, params: { ...drafted.params, ...initialParams } }
        : drafted;
      awaitingSize.current.add(nextNode.id);
      updateGraph((current) => ({
        ...current,
        nodes: [...current.nodes, placeAddedNode(nextNode, current.nodes, nodeTypeMap)],
      }));
      setActiveSelectedNodeId(nextNode.id);
      setContextMenu(null);
      setSidebarOpen(false);
      setStatusMessage(`Added ${nodeType.title}`, "info");
    },
    [graph, nodeTypeMap, reactFlow, setActiveSelectedNodeId, setContextMenu, setSidebarOpen, setStatusMessage, updateGraph],
  );

  const onConnect = useCallback(
    (connection: Connection) => {
      setActiveConnection(null);
      setConnectionPicker(null);
      const analysis = analyzeConnection({
        connection,
        graph,
        graphNodeMap: new Map(graph.nodes.map((node) => [node.id, node])),
        nodeTypeMap,
      });
      const sourceHandle = connection.sourceHandle ?? null;
      const targetHandle = connection.targetHandle ?? null;
      if (!connection.source || !connection.target || !sourceHandle || !targetHandle) {
        setStatusMessage(analysis.reason || "Invalid connection.", "warning");
        return;
      }
      if (analysis.exactEdgeExists) {
        setStatusMessage("Already connected.", "info");
        return;
      }
      if (!analysis.semanticCompatible) {
        setStatusMessage(analysis.reason || "Invalid connection.", "warning");
        return;
      }

      const targetNode = graph.nodes.find((node) => node.id === connection.target) || null;
      if (!targetNode) {
        return;
      }
      if (analysis.targetOccupied) {
        requestConnectionReplacement({ kind: "connect", connection });
        return;
      }
      updateGraph((current) => applyConnectionToGraph(current, nodeTypeMap, connection));
    },
    [setActiveConnection, setConnectionPicker, graph, nodeTypeMap, requestConnectionReplacement, setStatusMessage, updateGraph],
  );

  const onConnectStart = useCallback(
    (
      _event: MouseEvent | TouchEvent,
      params: { nodeId: string | null; handleId: string | null; handleType: HandleType | null },
    ) => {
      if (!params.nodeId || !params.handleId || !params.handleType) {
        setActiveConnection(null);
        return;
      }
      setActiveConnection({
        nodeId: params.nodeId,
        handleId: params.handleId,
        handleType: params.handleType,
      });
    },
    [setActiveConnection],
  );

  const onConnectEnd = useCallback(
    (event: MouseEvent | TouchEvent, connectionState: FinalConnectionState) => {
      const pendingConnection = activeConnection;
      setActiveConnection(null);
      if (!pendingConnection || connectionState.toHandle || !connectionState.pointer) {
        return;
      }
      const touch = "changedTouches" in event ? event.changedTouches[0] : null;
      const clientX = touch?.clientX ?? ("clientX" in event ? event.clientX : null);
      const clientY = touch?.clientY ?? ("clientY" in event ? event.clientY : null);
      if (clientX === null || clientY === null) {
        return;
      }
      const canvasPoint = reactFlow.screenToFlowPosition({ x: clientX, y: clientY });
      setContextMenu(null);
      setConnectionPickerQuery("");
      setConnectionPickerIndex(0);
      setConnectionPicker({
        x: clientX,
        y: clientY,
        canvasX: canvasPoint.x,
        canvasY: canvasPoint.y,
        connection: pendingConnection,
      });
    },
    [activeConnection, reactFlow, setActiveConnection, setConnectionPicker, setConnectionPickerIndex, setConnectionPickerQuery, setContextMenu],
  );

  const onNodesChange = useCallback(
    (changes: NodeChange[]) => {
      let nextSelectedNodeId: string | null | undefined;
      for (const change of changes) {
        if (change.type === "select") {
          nextSelectedNodeId = change.selected ? change.id : null;
        }
      }

      // React Flow reports removals separately before the combined onDelete.
      const graphChanges = changes.filter(change => change.type !== "select" && change.type !== "remove");
      if (!graphChanges.length) {
        if (nextSelectedNodeId !== undefined) setActiveSelectedNodeId(nextSelectedNodeId);
        return;
      }
      const hasPositionChange = graphChanges.some((change) => change.type === "position");
      const positionFinished = graphChanges.some(
        (change) => change.type === "position" && change.dragging === false,
      );
      const additions = new Set<string>();
      for (const change of graphChanges) {
        if (change.type === "position") awaitingSize.current.delete(change.id);
        if (change.type === "dimensions" && change.dimensions && awaitingSize.current.delete(change.id)) {
          additions.add(change.id);
        }
      }
      const applyChanges = (current: GraphSpec) => {
        const nextNodes = applyNodeChanges(graphChanges, current.nodes as never[]) as unknown as GraphNode[];
        // Only reposition the newly measured card. Never reflow its neighbors.
        for (const id of additions) {
          const index = nextNodes.findIndex(node => node.id === id);
          if (index >= 0) nextNodes[index] = placeAddedNode(nextNodes[index], nextNodes.filter(n => n.id !== id), nodeTypeMap);
        }
        // Dimension-only updates are transient, including collision corrections.
        if (graphChanges.every(change => change.type === "dimensions") && !nextNodes.some(node => node.dragging)) {
          const grew = nextNodes.some((node, index) => {
            const before = current.nodes[index].measured;
            const after = node.measured;
            return before && after && (after.height > before.height + 4 || after.width > before.width + 4);
          });
          if (grew) return { ...current, nodes: resolveNodeOverlaps(nextNodes, nodeTypeMap, { gapX: 0, gapY: 0 }) };
        }
        const nextNodeIds = new Set(nextNodes.map((node) => node.id));
        return {
          ...current,
          nodes: nextNodes,
          edges: current.edges.filter((edge) => nextNodeIds.has(edge.source) && nextNodeIds.has(edge.target)),
        };
      };
      if (graphChanges.every((change) => change.type === "position" || change.type === "dimensions")) {
        if (positionFinished) updateGraph(applyChanges);
        else updateGraphTransient(applyChanges, hasPositionChange);
      } else {
        updateGraph(applyChanges);
      }

      if (nextSelectedNodeId !== undefined) {
        setActiveSelectedNodeId(nextSelectedNodeId);
      }
    },
    [nodeTypeMap, setActiveSelectedNodeId, updateGraph, updateGraphTransient],
  );

  const onDelete = useCallback(
    ({ nodes, edges }: { nodes: { id: string }[]; edges: { id: string }[] }) => {
      const removedNodes = new Set(nodes.map(node => node.id));
      const removedEdges = new Set(edges.map(edge => edge.id));
      for (const id of removedNodes) awaitingSize.current.delete(id);
      updateGraph(current => ({
        ...current,
        nodes: current.nodes.filter(node => !removedNodes.has(node.id)),
        edges: current.edges.filter(edge => !removedNodes.has(edge.source)
          && !removedNodes.has(edge.target) && !removedEdges.has(edgeId(edge))),
      }));
      if (nodes.length) setActiveSelectedNodeId(null);
    },
    [awaitingSize, setActiveSelectedNodeId, updateGraph],
  );

  const onPaneContextMenu = useCallback(
    (event: ReactMouseEvent<Element> | MouseEvent) => {
      event.preventDefault();
      const canvasPoint = reactFlow.screenToFlowPosition({
        x: event.clientX,
        y: event.clientY,
      });
      setSidebarOpen(false);
      setContextMenu({
        x: event.clientX,
        y: event.clientY,
        canvasX: canvasPoint.x,
        canvasY: canvasPoint.y,
      });
      setContextQuery("");
      setContextIndex(0);
      setConnectionPicker(null);
      window.setTimeout(() => searchRef.current?.focus(), 40);
    },
    [reactFlow, searchRef, setConnectionPicker, setContextIndex, setContextMenu, setContextQuery, setSidebarOpen],
  );

  const onContextMenuKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setContextMenu(null);
        return;
      }
      if (!contextResults.length) {
        return;
      }
      if (event.key === "ArrowDown") {
        event.preventDefault();
        setContextIndex((current) => (current + 1) % contextResults.length);
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        setContextIndex((current) => (current - 1 + contextResults.length) % contextResults.length);
      } else if (event.key === "Enter") {
        event.preventDefault();
        const result = contextResults[contextIndex] || contextResults[0];
        if (result && !result.blocked && contextMenu) {
          addNode(result.nodeType, { x: contextMenu.canvasX, y: contextMenu.canvasY });
        }
      }
    },
    [addNode, contextIndex, contextMenu, contextResults, setContextIndex, setContextMenu],
  );

  const onDragStart = useCallback((event: DragEvent, nodeType: CatalogNodeType) => {
    draggedTypeRef.current = nodeType.type;
    event.dataTransfer.setData("application/x-arrietty-node-type", nodeType.type);
    event.dataTransfer.setData("text/plain", nodeType.type);
    event.dataTransfer.effectAllowed = "copy";
  }, [draggedTypeRef]);

  const onDragEnd = useCallback(() => {
    draggedTypeRef.current = null;
    setSidebarOpen(false);
  }, [draggedTypeRef, setSidebarOpen]);

  const onCanvasDragOver = useCallback((event: DragEvent<Element>) => {
    event.preventDefault();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = "copy";
    }
  }, []);

  const onCanvasDrop = useCallback(
    (event: DragEvent<Element>) => {
      event.preventDefault();
      const typeKey = event.dataTransfer?.getData("application/x-arrietty-node-type") || draggedTypeRef.current || event.dataTransfer?.getData("text/plain") || "";
      draggedTypeRef.current = null;
      if (!typeKey) {
        return;
      }
      const nodeType = nodeTypeMap.get(typeKey);
      if (!nodeType) {
        return;
      }
      const position = reactFlow.screenToFlowPosition({
        x: event.clientX,
        y: event.clientY,
      });
      addNode(nodeType, position);
    },
    [addNode, draggedTypeRef, nodeTypeMap, reactFlow],
  );

  return {
    addNode,
    onConnect,
    onConnectStart,
    onConnectEnd,
    onNodesChange,
    onDelete,
    onPaneContextMenu,
    onContextMenuKeyDown,
    onDragStart,
    onDragEnd,
    onCanvasDragOver,
    onCanvasDrop,
  };
}
