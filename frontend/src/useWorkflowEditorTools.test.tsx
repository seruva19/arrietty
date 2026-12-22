import { StrictMode } from "react";
import { useStudioTabs } from "./useStudioTabs";
import { act, fireEvent, renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { useWorkflowEditorTools } from "./useWorkflowEditorTools";
import type { CatalogNodeType, GraphSpec } from "./studio-types";
import { GRAPH_VERSION } from "./studio-version";

function editorArgs(graph: GraphSpec, types: CatalogNodeType[] = []): Parameters<typeof useWorkflowEditorTools>[0] {
  return {
    graph, tabsLength: 1, selectedNodeId: null,
    graphNodeMap: new Map(graph.nodes.map((node) => [node.id, node])),
    nodeTypeMap: new Map(types.map((type) => [type.type, type])),
    reactFlow: {} as Parameters<typeof useWorkflowEditorTools>[0]["reactFlow"], searchRef: { current: null },
    updateGraph: vi.fn(), setContextMenu: vi.fn(), setContextQuery: vi.fn(), pushStatus: vi.fn(),
    undo: vi.fn(), redo: vi.fn(),
  };
}

it("keeps the active path on its selected branch and restores all links when selection clears", () => {
  const graph: GraphSpec = {
    name: "Two outputs", version: GRAPH_VERSION,
    nodes: ["input", "left", "right", "left-output", "right-output"].map((id) => ({
      id, type: "sample", params: {}, position: { x: 0, y: 0 },
    })),
    edges: [["input", "left"], ["left", "left-output"], ["input", "right"], ["right", "right-output"]]
      .map(([source, target]) => ({ source, target, source_port: "out", target_port: "in" })),
  };
  const args = editorArgs(graph);
  const { result, rerender } = renderHook((selectedNodeId: string | null) => useWorkflowEditorTools({ ...args, selectedNodeId }),
    { initialProps: "left" as string | null });
  act(() => result.current.setEdgeVisibility("focus"));
  expect(result.current.visibleGraph.edges).toEqual(graph.edges.slice(0, 2));
  rerender("right");
  expect(result.current.visibleGraph.edges).toEqual(graph.edges.slice(2));
  rerender(null);
  expect(result.current.visibleGraph.edges).toEqual(graph.edges);
});

it("shows a broken link without flagging a valid saved link as its own duplicate", () => {
  const nodes = ["input", "left", "right"].map((id) => ({ id, type: "sample", params: {}, position: { x: 0, y: 0 } }));
  const valid = { source: "input", source_port: "out", target: "left", target_port: "in" };
  const broken = { ...valid, target: "right", target_port: "missing" };
  const graph: GraphSpec = { name: "Two outputs", version: GRAPH_VERSION, nodes, edges: [valid, broken] };
  const args = editorArgs(graph, [{ type: "sample", title: "Sample", category: "data", description: "",
    inputs: [{ key: "in", label: "In", kind: "dataset" }], outputs: [{ key: "out", label: "Out", kind: "dataset" }] }]);
  const { result } = renderHook(() => useWorkflowEditorTools(args));
  act(() => result.current.setEdgeVisibility("errors"));
  expect(result.current.visibleGraph.edges).toEqual([broken]);
});

it.each(["z", "y"])("duplicates directly and keeps redo via %s across measurements in Strict Mode", key => {
  const graph: GraphSpec = { name: "Test", version: GRAPH_VERSION, edges: [],
    nodes: [{ id: "one", type: "sample", params: {}, position: { x: 10, y: 20 } }] };
  const args = editorArgs(graph);
  const { result, unmount } = renderHook(() => {
    const tabs = useStudioTabs(args.pushStatus);
    useWorkflowEditorTools({ ...args, ...tabs, selectedNodeId: "one" });
    return tabs;
  }, { wrapper: StrictMode });
  act(() => result.current.openGraphInNewTab(graph, "test"));
  localStorage.setItem("arrietty:node-clipboard", "preserved");
  const input = document.body.appendChild(document.createElement("input"));
  expect(fireEvent.keyDown(input, { ctrlKey: true, key: "d" })).toBe(true);
  input.remove();
  expect(result.current.graph.nodes).toHaveLength(1);
  expect(fireEvent.keyDown(window, { ctrlKey: true, key: "d" })).toBe(false);
  const edited = result.current.graph;
  expect(edited.nodes[1]).toMatchObject({ id: "one-copy", position: { x: 46, y: 56 } });
  expect(localStorage.getItem("arrietty:node-clipboard")).toBe("preserved");
  localStorage.removeItem("arrietty:node-clipboard");
  fireEvent.keyDown(window, { ctrlKey: true, key: "z" });
  expect(result.current.graph).toEqual(graph);
  expect(result.current.canRedo).toBe(true);
  act(() => result.current.updateGraphTransient(g => ({ ...g, nodes: g.nodes.map(n => ({ ...n, measured: { width: 100, height: 80 } })) }), false));
  expect(result.current.canRedo).toBe(true);
  fireEvent.keyDown(window, { ctrlKey: true, shiftKey: key === "z", key });
  expect(result.current.graph).toEqual(edited);
  expect(result.current.canRedo).toBe(false);
  unmount();
});

it("duplicates the selected subgraph with unique IDs and internal links", () => {
  const graph: GraphSpec = { name: "Group", version: GRAPH_VERSION,
    nodes: ["a", "b", "a-copy"].map((id, i) => ({ id, type: "sample", params: {}, position: { x: 400 * i, y: 0 } })),
    edges: [{ source: "a", source_port: "out", target: "b", target_port: "in" }] };
  const args = editorArgs(graph);
  let next = graph;
  const { unmount } = renderHook(() => useWorkflowEditorTools({
    ...args, selectedNodeId: "a", selectedIds: new Set(["a", "b"]), updateGraph: update => { next = update(graph); },
  }));
  fireEvent.keyDown(window, { metaKey: true, key: "d" });
  expect(next.nodes.map(n => n.id)).toEqual(["a", "b", "a-copy", "a-copy-2", "b-copy"]);
  expect(next.edges[1]).toMatchObject({ source: "a-copy-2", target: "b-copy" });
  unmount();
});
