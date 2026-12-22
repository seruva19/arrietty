import { renderHook } from "@testing-library/react";
import type { ReactFlowInstance } from "@xyflow/react";
import { describe, expect, it, vi } from "vitest";
import { useStudioDerivedModel } from "./useStudioDerivedModel";
import type { GraphCatalog, GraphSpec, RunRecord } from "./studio-types";
import { GRAPH_VERSION } from "./studio-version";

const catalog: GraphCatalog = { version: 8, node_types: [], templates: [], saved_workflows: [] };
const graph: GraphSpec = { version: GRAPH_VERSION, name: "Demo", nodes: [], edges: [] };
const run = (run_id: string, workflow_name: string | null, project_name: string): RunRecord => ({
  run_id, workflow_name, project_name, output_dir: "", status: "completed", stage: "Done",
  current_step: 1, total_steps: 1, latest_metrics: {},
});
const foreign = run("foreign", "Other", "Demo");
const own = run("own", "Demo", "Another project");
const legacy = run("legacy", null, "Demo");

describe("workflow-scoped selected run", () => {
  it("ignores a foreign selected ID and falls back only to a run of the current workflow", () => {
    const { result, rerender } = renderHook(({ currentGraph, runs, selectedRunId }) => useStudioDerivedModel({
      catalog, graph: currentGraph, runs, selectedRunId, sidebarQuery: "", sidebarGrouping: "type",
      reactFlow: { fitView: vi.fn() } as unknown as ReactFlowInstance,
    }), { initialProps: { currentGraph: graph, runs: [foreign, own, legacy], selectedRunId: "foreign" as string | null } });
    expect(result.current.selectedRun).toBe(own);
    rerender({ currentGraph: graph, runs: [foreign, own, legacy], selectedRunId: "legacy" });
    expect(result.current.selectedRun).toBe(legacy);
    rerender({ currentGraph: { ...graph, name: "Unrelated" }, runs: [foreign, own, legacy], selectedRunId: "own" });
    expect(result.current.selectedRun).toBeNull();
    const unnamed = run("unnamed", null, "Workflow");
    rerender({ currentGraph: { ...graph, name: "" }, runs: [foreign, unnamed], selectedRunId: null });
    expect(result.current.selectedRun).toBe(unnamed);
  });
});
