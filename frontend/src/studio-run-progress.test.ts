import { describe, expect, it } from "vitest";
import { describeRunActivity, runStatusLabel } from "./studio-run-progress";
import { computeRunProgress } from "./studio-utils";
import { compactStatusText } from "./StudioShell";
import { GRAPH_VERSION } from "./studio-version";
import type { CatalogNodeType, GraphSpec, RunRecord } from "./studio-types";

describe("runStatusLabel", () => {
  it("collapses the duplicated idle status and stage", () => {
    expect(runStatusLabel("idle", "Idle")).toBe("idle");
    expect(runStatusLabel("idle", "idle")).toBe("idle");
  });

  it("keeps a distinct active stage beside the status", () => {
    expect(runStatusLabel("running", "Training adapter")).toBe("running · Training adapter");
    expect(runStatusLabel("starting", "Submitting workflow")).toBe("starting · Submitting workflow");
  });

  it("drops an empty stage instead of leaving a dangling separator", () => {
    expect(runStatusLabel("completed", " ")).toBe("completed");
    expect(runStatusLabel("completed", "")).toBe("completed");
  });
});

describe("describeRunActivity", () => {
  const graph: GraphSpec = { version: GRAPH_VERSION, name: "Demo", nodes: [], edges: [] };
  const nodeTypeMap = new Map<string, CatalogNodeType>();

  it("tracks the actual generation sink and never estimates a fixed percentage", () => {
    const nodes = ["first", "second"].map((id) => ({ id, type: "inference_demo", params: {}, position: { x: 0, y: 0 } }));
    const run = { run_id: "r", project_name: "Demo", output_dir: "out", status: "running",
      run_mode: "generate", sink_node_id: "second", stage: "generate", current_step: 2, total_steps: 8, latest_metrics: {} };
    expect(describeRunActivity(run, { ...graph, nodes }, nodeTypeMap, false).activeNodeId).toBe("second");
    expect(computeRunProgress(run)).toBe("25%");
    expect(computeRunProgress({ ...run, total_steps: 0 })).toBe("—");
    expect(describeRunActivity({ ...run, status: "failed" }, { ...graph, nodes }, nodeTypeMap, false).activeNodeId).toBeNull();
  });

  it("labels an absent run as Idle", () => {
    const activity = describeRunActivity(null, graph, nodeTypeMap, false);
    expect(activity.stageLabel).toBe("Idle");
    expect(activity.activeNodeId).toBeNull();
  });

  it("labels a launch submission distinctly from the run status", () => {
    const activity = describeRunActivity(null, graph, nodeTypeMap, true);
    expect(activity.stageLabel).toBe("Submitting workflow");
  });

  it("keeps a meaningful stage label for an active run", () => {
    const run = {
      run_id: "r1", project_name: "Demo", output_dir: "out", status: "running",
      stage: "train", current_step: 1, total_steps: 10, latest_metrics: {},
    };
    const activity = describeRunActivity(run, graph, nodeTypeMap, false);
    expect(activity.stageLabel).toBe("Training adapter");
    expect(runStatusLabel(run.status, activity.stageLabel)).toBe("running · Training adapter");
  });
});

describe("compactStatusText", () => {
  it("deduplicates identical status and stage for completed runs", () => {
    const run: RunRecord = {
      run_id: "r1",
      project_name: "Demo",
      output_dir: "out",
      status: "completed",
      stage: "completed",
      current_step: 10,
      total_steps: 10,
      latest_metrics: {},
    };
    expect(compactStatusText(run, "100%")).toBe("completed · 100%");
  });

  it("keeps distinct status and stage for active runs", () => {
    const run: RunRecord = {
      run_id: "r2",
      project_name: "Demo",
      output_dir: "out",
      status: "running",
      stage: "train",
      current_step: 5,
      total_steps: 10,
      latest_metrics: {},
    };
    expect(compactStatusText(run, "50%")).toBe("running · train · 50%");
  });
});
