import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { graphWithNodeParams, resetNodeParams } from "./studio-node-presets";
import { makeEditorTab } from "./studio-ui";
import { GRAPH_VERSION } from "./studio-version";
import type { CatalogNodeType, GraphSpec } from "./studio-types";
import { useStudioTabs } from "./useStudioTabs";

describe("batched node parameter history", () => {
  it("restores a multi-field reset with one canonical undo step", () => {
    const initialParams = {
      enabled: false,
      batch: 2,
      optional: "custom",
      unknown_false: false,
      unknown_zero: 0,
    };
    const graph: GraphSpec = {
      version: GRAPH_VERSION,
      name: "Workflow",
      nodes: [{ id: "node", type: "editable", params: initialParams, position: { x: 0, y: 0 } }],
      edges: [],
    };
    const type: CatalogNodeType = {
      type: "editable",
      title: "Editable",
      category: "training",
      fields: [
        { key: "enabled", label: "Enabled", kind: "boolean", default: true },
        { key: "batch", label: "Batch", kind: "integer", default: 8 },
        { key: "optional", label: "Optional", kind: "string", default: "" },
      ],
    };
    const view = renderHook(() => useStudioTabs(vi.fn()));
    act(() => view.result.current.setTabs([makeEditorTab(graph, "tab")]));
    act(() => view.result.current.setActiveTabId("tab"));

    const reset = resetNodeParams(type, initialParams);
    act(() => view.result.current.updateGraph((current) => graphWithNodeParams(current, "node", reset)));
    expect(view.result.current.graph.nodes[0].params).toEqual({
      enabled: true,
      batch: 8,
      optional: "",
      unknown_false: false,
      unknown_zero: 0,
    });
    expect(view.result.current.canUndo).toBe(true);

    act(() => view.result.current.undo());
    expect(view.result.current.graph.nodes[0].params).toEqual(initialParams);
    act(() => view.result.current.redo());
    expect(view.result.current.graph.nodes[0].params).toEqual({
      enabled: true,
      batch: 8,
      optional: "",
      unknown_false: false,
      unknown_zero: 0,
    });
  });
});
