import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useStudioFlowRendering } from "./useStudioFlowRendering";
import type { GraphSpec } from "./studio-types";

vi.mock("./studio-node-telemetry", () => ({ useNodeTelemetry: () => ({}) }));
vi.mock("./useWorkflowReviewData", () => ({ useWorkflowReviewData: () => ({ artifacts: [], boundRuns: [] }) }));
vi.mock("./studio-flow", () => ({
  buildFlowNodes: (args: { onRunComparison: (nodeId?: string) => Promise<void> }) => [{ id: "sink", position: { x: 0, y: 0 }, type: "arrietty", data: { id: "sink", onRunComparison: () => void args.onRunComparison("sink") } }],
  buildFlowEdges: () => [],
}));

describe("inspector flow data", () => {
  it("forwards keyboard activation and preserves the explicit sink callback without launching", () => {
    const graph: GraphSpec = { version: 8, name: "Workflow", nodes: [], edges: [] };
    const open = vi.fn();
    const launch = vi.fn(async (_nodeId?: string) => {});
    const args: Parameters<typeof useStudioFlowRendering>[0] = {
      graph, runs: [], nodeTypeMap: new Map(), selectedNodeId: null, expandAllNodes: false,
      selectedEdgeId: null, edgePathStyle: "curve", setSelectedEdgeId: vi.fn(), activeConnection: null,
      runActivity: { activeNodeId: null, stageLabel: "" } as Parameters<typeof useStudioFlowRendering>[0]["runActivity"],
      launchingSink: undefined, focusedNodeIds: null, collapsedStages: new Set(), visibleGraph: graph,
      launchGraphForSink: launch, updateGraph: vi.fn(), setSelectedNodeId: vi.fn(), updateNodeParam: vi.fn(),
      onOpenInspector: open, pushStatus: vi.fn(),
    };
    const { result } = renderHook(() => useStudioFlowRendering(args));
    expect(launch).not.toHaveBeenCalled();
    expect(open).not.toHaveBeenCalled();
    const data = result.current.rfNodes[0].data;
    expect(data.onOpenInspector).toBe(open);
    data.onOpenInspector?.("sink");
    expect(open).toHaveBeenCalledWith("sink");
    data.onRunComparison?.();
    expect(launch).toHaveBeenCalledOnce();
    expect(launch).toHaveBeenCalledWith("sink");
  });
});
