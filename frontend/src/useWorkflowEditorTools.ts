import { useCallback, useEffect, useMemo, useState, type RefObject } from "react";
import type { ReactFlowInstance } from "@xyflow/react";
import { validateConnection as validateConnectionForGraph } from "./studio-flow";
import { readLocalItem, writeLocalItem } from "./studio-storage";
import type { CatalogNodeType, GraphNode, GraphSpec, PushStatus } from "./studio-types";
import type { ContextMenuState } from "./studio-ui";
import { workflowStage, type EdgeVisibility, type WorkflowStage } from "./WorkflowCanvasToolbar";

type Args = {
  graph: GraphSpec;
  tabsLength: number;
  selectedNodeId: string | null;
  awaitingSize?: RefObject<Set<string>>;
  selectedIds?: ReadonlySet<string>;
  graphNodeMap: Map<string, GraphNode>;
  nodeTypeMap: Map<string, CatalogNodeType>;
  reactFlow: ReactFlowInstance;
  searchRef: RefObject<HTMLInputElement | null>;
  updateGraph: (updater: (graph: GraphSpec) => GraphSpec) => void;
  setContextMenu: (value: ContextMenuState) => void;
  setContextQuery: (value: string) => void;
  pushStatus: PushStatus;
  undo: () => void;
  redo: () => void;
};

export function useWorkflowEditorTools(args: Args) {
  const [focusMode, setFocusMode] = useState(false);
  const [edgeVisibility, setEdgeVisibility] = useState<EdgeVisibility>("all");
  const [collapsedStages, setCollapsedStages] = useState<Set<WorkflowStage>>(new Set());
  const revealStage = useCallback((nodeId: string) => {
    const node = args.graphNodeMap.get(nodeId);
    if (!node) return;
    const stage = workflowStage(args.nodeTypeMap.get(node.type));
    setCollapsedStages((current) => {
      if (!current.has(stage)) return current;
      const next = new Set(current);
      next.delete(stage);
      return next;
    });
  }, [args.graphNodeMap, args.nodeTypeMap]);
  const toggleStage = useCallback((stage: WorkflowStage) => {
    setCollapsedStages((current) => {
      const next = new Set(current);
      if (next.has(stage)) next.delete(stage); else next.add(stage);
      return next;
    });
  }, []);
  const selectedPath = useMemo(() => {
    if ((!focusMode && edgeVisibility !== "focus") || !args.selectedNodeId) return null;
    const nodeIds = new Set([args.selectedNodeId]);
    const edges = new Set<GraphSpec["edges"][number]>();
    for (const [from, to] of [["source", "target"], ["target", "source"]] as const) {
      const adjacency = new Map<string, GraphSpec["edges"]>();
      for (const edge of args.graph.edges) {
        const adjacent = adjacency.get(edge[from]) ?? [];
        adjacent.push(edge);
        adjacency.set(edge[from], adjacent);
      }
      const visited = new Set([args.selectedNodeId]);
      const pending = [args.selectedNodeId];
      while (pending.length) {
        for (const edge of adjacency.get(pending.pop()!) ?? []) {
          edges.add(edge);
          nodeIds.add(edge[to]);
          if (visited.has(edge[to])) continue;
          visited.add(edge[to]);
          pending.push(edge[to]);
        }
      }
    }
    return { nodeIds, edges };
  }, [args.graph.edges, args.selectedNodeId, edgeVisibility, focusMode]);
  const focusedNodeIds = focusMode ? selectedPath?.nodeIds ?? null : null;

  const visibleGraph = useMemo(() => {
    const hiddenIds = new Set(args.graph.nodes.filter((node) => collapsedStages.has(workflowStage(args.nodeTypeMap.get(node.type)))).map((node) => node.id));
    const edges = args.graph.edges.filter((edge, index) => {
      if (hiddenIds.has(edge.source) || hiddenIds.has(edge.target)) return false;
      if (edgeVisibility === "focus") return selectedPath?.edges.has(edge) ?? true;
      if (edgeVisibility === "all") return true;
      return !validateConnectionForGraph({
        connection: { source: edge.source, sourceHandle: edge.source_port, target: edge.target, targetHandle: edge.target_port },
        graph: { ...args.graph, edges: args.graph.edges.filter((_, position) => position !== index) },
        graphNodeMap: args.graphNodeMap,
        nodeTypeMap: args.nodeTypeMap,
      }).ok;
    });
    return { ...args.graph, edges };
  }, [args.graph, args.graphNodeMap, args.nodeTypeMap, collapsedStages, edgeVisibility, selectedPath]);

  const openCommandPalette = useCallback(() => {
    const x = Math.round(window.innerWidth / 2 - 180);
    const y = Math.round(Math.min(window.innerHeight * 0.22, 180));
    const canvas = args.reactFlow.screenToFlowPosition({ x: window.innerWidth / 2, y: window.innerHeight / 2 });
    args.setContextMenu({ x, y, canvasX: canvas.x, canvasY: canvas.y });
    args.setContextQuery("");
    window.setTimeout(() => args.searchRef.current?.focus(), 0);
  }, [args.reactFlow, args.searchRef, args.setContextMenu, args.setContextQuery]);

  const copySelectedNode = useCallback(() => {
    const node = args.selectedNodeId ? args.graphNodeMap.get(args.selectedNodeId) : null;
    if (!node) return false;
    if (!writeLocalItem("arrietty:node-clipboard", JSON.stringify(node))) {
      args.pushStatus("Node clipboard storage is unavailable", "warning", { source: "workflow" });
      return false;
    }
    args.pushStatus(`Copied ${node.id}`, "info", { source: "workflow" });
    return true;
  }, [args.graphNodeMap, args.pushStatus, args.selectedNodeId]);
  const pasteNode = useCallback(() => {
    const raw = readLocalItem("arrietty:node-clipboard");
    if (!raw) return args.pushStatus("Node clipboard is empty", "warning", { source: "workflow" });
    try {
      const copied = JSON.parse(raw) as GraphNode;
      args.updateGraph((current) => {
        const stem = copied.id.replace(/-copy(?:-\d+)?$/, "");
        let suffix = 1;
        let id = `${stem}-copy`;
        while (current.nodes.some((node) => node.id === id)) id = `${stem}-copy-${++suffix}`;
        return { ...current, nodes: [...current.nodes, { ...copied, id, selected: false, position: { x: copied.position.x + 42, y: copied.position.y + 42 } }] };
      });
      args.pushStatus("Pasted node", "success", { source: "workflow" });
    } catch { args.pushStatus("Node clipboard is invalid", "error", { source: "workflow" }); }
  }, [args.pushStatus, args.updateGraph]);
  const duplicateSelectedNode = useCallback(() => {
    if (!args.selectedNodeId) return;
    const selected = args.selectedIds?.has(args.selectedNodeId) ? args.selectedIds : new Set([args.selectedNodeId]);
    const ids = new Map<string, string>();
    const used = new Set(args.graph.nodes.map(node => node.id));
    const clones = args.graph.nodes.filter(node => selected.has(node.id)).map(node => {
      const stem = node.id.replace(/-copy(?:-\d+)?$/, "");
      let id = stem + "-copy";
      let suffix = 1;
      while (used.has(id)) id = stem + "-copy-" + ++suffix;
      used.add(id);
      ids.set(node.id, id);
      args.awaitingSize?.current.add(id);
      return { ...structuredClone(node), measured: undefined, id, position: { x: node.position.x + 36, y: node.position.y + 36 } };
    });
    args.updateGraph(current => {
      const links = current.edges.filter(edge => ids.has(edge.source) && ids.has(edge.target))
        .map(edge => ({ ...edge, source: ids.get(edge.source)!, target: ids.get(edge.target)! }));
      return { ...current, nodes: [...current.nodes, ...clones], edges: [...current.edges, ...links] };
    });
  }, [args.graph.nodes, args.awaitingSize, args.selectedIds, args.selectedNodeId, args.updateGraph]);
  const mergeSubgraph = useCallback((nodes: GraphNode[], edges: GraphSpec["edges"]) => {
    args.updateGraph((current) => {
      const ids = new Map<string, string>();
      for (const node of nodes) {
        const stem = node.id.replace(/-copy(?:-\d+)?$/, "");
        let suffix = 1;
        let id = `${stem}-copy`;
        while (current.nodes.some((entry) => entry.id === id) || [...ids.values()].includes(id)) id = `${stem}-copy-${++suffix}`;
        ids.set(node.id, id);
      }
      return {
        ...current,
        nodes: [...current.nodes, ...nodes.map((node) => ({ ...node, id: ids.get(node.id)!, position: { x: node.position.x + 64, y: node.position.y + 64 } }))],
        edges: [...current.edges, ...edges.map((edge) => ({ ...edge, source: ids.get(edge.source)!, target: ids.get(edge.target)! }))],
      };
    });
    args.pushStatus("Inserted reusable subgraph", "success", { source: "workflow" });
  }, [args.pushStatus, args.updateGraph]);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      if (event.defaultPrevented || document.querySelector('[aria-modal="true"]:not([hidden])')) return;
      const editing = target?.closest("input, textarea, select, [contenteditable]:not([contenteditable=false])");
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") { event.preventDefault(); openCommandPalette(); }
      else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "d" && !editing) { event.preventDefault(); duplicateSelectedNode(); }
      else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y" && !editing) { event.preventDefault(); args.redo(); }
      else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !editing) { event.preventDefault(); event.shiftKey ? args.redo() : args.undo(); }
      else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "c" && args.selectedNodeId && !editing) { event.preventDefault(); copySelectedNode(); }
      else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "v" && !editing) { event.preventDefault(); pasteNode(); }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [args.redo, args.selectedNodeId, args.undo, duplicateSelectedNode, copySelectedNode, openCommandPalette, pasteNode]);

  return { focusMode, setFocusMode, edgeVisibility, setEdgeVisibility, collapsedStages, toggleStage, revealStage, focusedNodeIds, visibleGraph, openCommandPalette, copySelectedNode, pasteNode, duplicateSelectedNode, mergeSubgraph };
}
