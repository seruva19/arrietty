import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useStudioTabs } from "./useStudioTabs";
import { makeEditorTab } from "./studio-ui";
import { GRAPH_VERSION } from "./studio-version";
import type { GraphSpec } from "./studio-types";

const graph: GraphSpec = {
  version: GRAPH_VERSION,
  name: "Original",
  nodes: [{ id: "one", type: "dataset_source", params: {}, position: { x: 0, y: 0 } }],
  edges: [],
};

describe("useStudioTabs history", () => {
  it("keeps opening callback stable and never replaces an inactive blank tab", () => {
    const pushStatus = vi.fn();
    const { result } = renderHook(() => useStudioTabs(pushStatus));
    const open = result.current.openGraphInNewTab;
    const blank = { ...graph, name: "Workflow", nodes: [] };
    act(() => {
      result.current.setTabs([makeEditorTab(blank, "startup"), makeEditorTab(blank, "other")]);
      result.current.setActiveTabId("startup");
    });
    expect(result.current.openGraphInNewTab).toBe(open);
    act(() => result.current.setActiveTabId("other"));
    expect(result.current.openGraphInNewTab).toBe(open);
    act(() => open(graph, "Opened", "startup"));
    expect(result.current.tabs.map((tab) => tab.id).slice(0, 2)).toEqual(["startup", "other"]);
    expect(result.current.tabs).toHaveLength(3);
    expect(result.current.openGraphInNewTab).toBe(open);
  });

  it("undoes and redoes graph changes per tab", () => {
    const { result } = renderHook(() => useStudioTabs(vi.fn()));
    act(() => {
      result.current.setTabs([makeEditorTab(graph, "tab-one")]);
      result.current.setActiveTabId("tab-one");
    });
    act(() => result.current.updateGraph((current) => ({ ...current, name: "Changed" })));
    expect(result.current.graph.name).toBe("Changed");
    expect(result.current.canUndo).toBe(true);
    act(() => result.current.undo());
    expect(result.current.graph.name).toBe("Original");
    expect(result.current.canRedo).toBe(true);
    act(() => result.current.redo());
    expect(result.current.graph.name).toBe("Changed");
  });

  it("groups transient drag updates into one undo step", () => {
    const { result } = renderHook(() => useStudioTabs(vi.fn()));
    act(() => {
      result.current.setTabs([makeEditorTab(graph, "tab-drag")]);
      result.current.setActiveTabId("tab-drag");
    });
    const moveTo = (x: number) => (current: GraphSpec): GraphSpec => ({
      ...current,
      nodes: current.nodes.map((node) => ({ ...node, position: { x, y: 0 } })),
    });
    act(() => result.current.updateGraphTransient(moveTo(40)));
    act(() => result.current.updateGraphTransient(moveTo(80)));
    act(() => result.current.updateGraph(moveTo(100)));

    expect(result.current.graph.nodes[0].position.x).toBe(100);
    act(() => result.current.undo());
    expect(result.current.graph.nodes[0].position.x).toBe(0);
    expect(result.current.canUndo).toBe(false);
  });
});
